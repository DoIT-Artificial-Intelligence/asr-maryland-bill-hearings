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

async function fetchCached(url, onBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) { /* cache not available */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onBytes(buf.length, true);
      return buf;
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error("Download failed (" + resp.status + ") for " + url);
  // Stream a copy straight into the cache while we read the other copy for progress.
  const saving = cache
    ? cache.put(url, resp.clone()).catch((e) => postMessage({ type: "warn", text: "Couldn't save " + url.split("/").pop() + " for next time: " + e }))
    : Promise.resolve();
  const reader = resp.body.getReader();
  const parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onBytes(value.length, false);
  }
  const buf = new Uint8Array(n);
  let off = 0;
  for (const p of parts) { buf.set(p, off); off += p.length; }
  await saving;
  return buf;
}

async function load() {
  await runtimeReady;
  let loaded = 0, fromCache = true;
  for (const f of FILES) {
    const data = await fetchCached(MODEL_BASE + f, (bytes, cached) => {
      loaded += bytes;
      fromCache = fromCache && cached;
      postMessage({ type: "progress", loaded });
    });
    Module.FS.writeFile("/m-" + f, data);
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
