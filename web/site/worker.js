// Runs the speech model in a Web Worker so the page stays responsive.
// Model files come from the Hugging Face model repo and are kept in the browser cache.
const MODEL_BASE = "https://huggingface.co/stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings/resolve/main/onnx/";
const FILES = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"];
const CACHE = "maryland-asr-model-v1";
const SR = 16000;

let resolveRuntime;
const runtimeReady = new Promise((r) => (resolveRuntime = r));
self.Module = {
  locateFile: (path, dir) => dir + path,
  onRuntimeInitialized: () => resolveRuntime(),
  print: () => {},
  printErr: () => {},
};
importScripts("sherpa-onnx-asr.js", "sherpa-onnx-vad.js", "sherpa-onnx-wasm-main-vad-asr.js");

let recognizer = null;

// Write a response body straight into the wasm file system, one chunk at a time.
// Phones (iPhone especially) kill the tab if the 652 MB encoder is held in memory more than once,
// so we never join the chunks into one big array or copy the whole file.
async function bodyToFS(resp, path, onBytes) {
  const FS = Module.FS;
  const stream = FS.open(path, "w");
  try {
    const total = Number(resp.headers.get("content-length")) || 0;
    if (total) FS.ftruncate(stream.fd, total);  // allocate once, at the right size
    const reader = resp.body.getReader();
    let pos = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      FS.write(stream, value, 0, value.length, pos);
      pos += value.length;
      onBytes(value.length);
    }
    if (total && pos !== total) throw new Error("Download was cut short for " + path + " (" + pos + " of " + total + " bytes)");
  } finally {
    FS.close(stream);
  }
}

// Copy a saved file into the wasm file system in 1 MB slices. Browsers keep large saved files
// on disk, so only a little is in memory at a time.
async function blobToFS(blob, path, onBytes) {
  const FS = Module.FS, SLICE = 1024 * 1024;
  const stream = FS.open(path, "w");
  try {
    FS.ftruncate(stream.fd, blob.size);
    for (let pos = 0; pos < blob.size; pos += SLICE) {
      const part = new Uint8Array(await blob.slice(pos, pos + SLICE).arrayBuffer());
      FS.write(stream, part, 0, part.length, pos);
      onBytes(part.length);
    }
  } finally {
    FS.close(stream);
  }
}

// Download a file straight into the browser's saved copy (Cache API), counting bytes for the
// progress bar. The browser writes to disk as the data arrives, so it never piles up in memory.
// (Splitting the download to save a copy while also reading it could buffer the whole 652 MB
// encoder in memory whenever saving fell behind.)
async function downloadToCache(cache, url, onBytes) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error("Download failed (" + resp.status + ") for " + url);
  const counted = resp.body.pipeThrough(new TransformStream({
    transform(chunk, ctl) { onBytes(chunk.length); ctl.enqueue(chunk); },
  }));
  await cache.put(url, new Response(counted, { headers: resp.headers }));
}

// Puts the file at path in the wasm file system. Returns true if it came from the saved copy.
async function fetchToFS(url, path, onBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) { /* cache not available */ }
  if (cache) {
    let hit = await cache.match(url), fresh = false, counted = 0;
    if (!hit) {
      try {
        await downloadToCache(cache, url, (n) => { counted += n; onBytes(n); });
        hit = await cache.match(url);
        fresh = true;
      } catch (e) {
        postMessage({ type: "warn", text: "Couldn't save " + url.split("/").pop() + " for next time: " + e });
        try { await cache.delete(url); } catch (e2) { /* ignore */ }
      }
    }
    if (hit) {
      try {
        // A fresh download already moved the progress bar, so don't count it twice.
        await blobToFS(await hit.blob(), path, fresh ? () => {} : onBytes);
        return !fresh;
      } catch (e) {
        await cache.delete(url);  // a damaged saved copy: download it again below
      }
    }
    onBytes(-counted);  // undo progress from a download we couldn't keep
  }
  // No saved copy possible (for example, private browsing): stream straight into the file system.
  const resp = await fetch(url);
  if (!resp.ok) throw new Error("Download failed (" + resp.status + ") for " + url);
  await bodyToFS(resp, path, onBytes);
  return false;
}

async function load() {
  await runtimeReady;
  let loaded = 0, fromCache = true;
  for (const f of FILES) {
    const cached = await fetchToFS(MODEL_BASE + f, "/m-" + f, (bytes) => {
      loaded += bytes;
      postMessage({ type: "progress", loaded });
    });
    fromCache = fromCache && cached;
  }
  postMessage({ type: "status", text: "Starting the model..." });
  recognizer = new OfflineRecognizer({
    modelConfig: {
      transducer: {
        encoder: "/m-encoder.int8.onnx",
        decoder: "/m-decoder.int8.onnx",
        joiner: "/m-joiner.int8.onnx",
      },
      tokens: "/m-tokens.txt",
      modelType: "nemo_transducer",
      numThreads: 1,
      provider: "cpu",
      debug: 0,
    },
    decodingMethod: "greedy_search",
  }, Module);
  for (const f of FILES.slice(0, 3)) Module.FS.unlink("/m-" + f);  // free the file copies
  postMessage({ type: "ready", fromCache });
}

// Split at pauses with Silero VAD, then merge neighbouring speech into chunks of up to 60 s.
// The model was trained on ~2-minute clips, so longer chunks keep more context.
function chunks(samples, targetS = 60) {
  const vad = createVad(Module, {
    sileroVad: { model: "./silero_vad.onnx", threshold: 0.5, minSilenceDuration: 0.5,
                 minSpeechDuration: 0.25, maxSpeechDuration: 30, windowSize: 512 },
    tenVad: { model: "", threshold: 0.5, minSilenceDuration: 0.5, minSpeechDuration: 0.25,
              maxSpeechDuration: 20, windowSize: 256 },
    sampleRate: SR, numThreads: 1, provider: "cpu", debug: 0, bufferSizeInSeconds: 60,
  });
  const spans = [];
  const drain = () => {
    while (!vad.isEmpty()) {
      const seg = vad.front();
      spans.push([seg.start, seg.start + seg.samples.length]);
      vad.pop();
    }
  };
  for (let i = 0; i < samples.length; i += 512) {
    vad.acceptWaveform(samples.subarray(i, i + 512));
    drain();
  }
  vad.flush();
  drain();
  vad.free();
  const merged = [];
  for (const [a, b] of spans) {
    if (merged.length && b - merged[merged.length - 1][0] <= targetS * SR) merged[merged.length - 1][1] = b;
    else merged.push([a, b]);
  }
  return merged;
}

function transcribe(samples) {
  const t0 = performance.now();
  const spans = chunks(samples);
  postMessage({ type: "chunks", total: spans.length });
  spans.forEach(([a, b], i) => {
    const stream = recognizer.createStream();
    stream.acceptWaveform(SR, samples.subarray(a, b));
    recognizer.decode(stream);
    const r = recognizer.getResult(stream);
    stream.free();
    postMessage({ type: "chunk", index: i, total: spans.length, start: a / SR, end: b / SR,
                  text: r.text || "", tokens: r.tokens || [], timestamps: r.timestamps || [] });
  });
  postMessage({ type: "done", seconds: (performance.now() - t0) / 1000, audioSeconds: samples.length / SR });
}

onmessage = async (e) => {
  try {
    if (e.data.type === "load") await load();
    if (e.data.type === "transcribe") transcribe(e.data.samples);
  } catch (err) {
    postMessage({ type: "error", text: String(err && err.message || err) });
  }
};
