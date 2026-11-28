const $ = (id) => document.getElementById(id);
const SR = 16000;
const MAX_MINUTES = 60;
const worker = new Worker("worker.js");
let lines = [];
let busy = false;

function setInputs(enabled) {
  $("fileInput").disabled = !enabled;
  $("fileInput").parentElement.classList.toggle("disabled", !enabled);
  $("recordBtn").disabled = !enabled;
  $("sampleBtn").disabled = !enabled;
}
setInputs(false);

function stamp(sec) {
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = Math.floor(sec % 60);
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? h + ":" : "") + mm + ":" + String(s).padStart(2, "0");
}

// One line per sentence, stamped with the time of its first token.
function sentences(start, tokens, timestamps) {
  const out = [];
  let cur = "", t = null;
  tokens.forEach((tok, i) => {
    if (t === null) t = start + (timestamps[i] || 0);
    cur += tok;
    if (/[.?!]\s*$/.test(cur)) { out.push("[" + stamp(t) + "] " + cur.trim()); cur = ""; t = null; }
  });
  if (cur.trim()) out.push("[" + stamp(t) + "] " + cur.trim());
  return out;
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") {
    $("progress").value = m.loaded;
    $("loadStatus").textContent = "Downloading the model: " + Math.round(m.loaded / 1e6) + " of about 662 MB";
  } else if (m.type === "warn") {
    console.warn(m.text);
  } else if (m.type === "status") {
    $("loadStatus").textContent = m.text;
  } else if (m.type === "ready") {
    $("progress").hidden = true;
    $("loadStatus").textContent = m.fromCache ? "The model is ready. (Loaded from your browser's saved copy.)" : "The model is ready.";
    $("loadBtn").textContent = "Model loaded";
    setInputs(true);
  } else if (m.type === "chunks") {
    $("workStatus").textContent = m.total ? "Transcribing part 1 of " + m.total + "..." : "We didn't hear any speech in this recording.";
    if (!m.total) { busy = false; setInputs(true); }
  } else if (m.type === "chunk") {
    lines.push(...sentences(m.start, m.tokens, m.timestamps));
    $("stamped").value = lines.join("\n");
    $("stamped").scrollTop = $("stamped").scrollHeight;
    if (m.index + 1 < m.total) $("workStatus").textContent = "Transcribing part " + (m.index + 2) + " of " + m.total + "...";
  } else if (m.type === "done") {
    busy = false;
    setInputs(true);
    $("copyBtn").disabled = $("downloadBtn").disabled = lines.length === 0;
    $("workStatus").textContent = "Done. Transcribed " + (m.audioSeconds / 60).toFixed(1) + " minutes of audio in " + Math.round(m.seconds) + " seconds.";
  } else if (m.type === "error") {
    busy = false;
    setInputs(!!$("loadBtn").disabled);
    $("workStatus").textContent = $("loadStatus").textContent = "Something went wrong: " + m.text;
  }
};

$("loadBtn").onclick = () => {
  $("loadBtn").disabled = true;
  $("progress").hidden = false;
  $("loadStatus").textContent = "Starting the download...";
  worker.postMessage({ type: "load" });
};

async function to16kMono(arrayBuffer) {
  const ctx = new AudioContext();
  const decoded = await ctx.decodeAudioData(arrayBuffer);
  ctx.close();
  const off = new OfflineAudioContext(1, Math.ceil(decoded.duration * SR), SR);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0);
}

async function run(arrayBuffer) {
  if (busy) return;
  busy = true;
  setInputs(false);
  lines = [];
  $("stamped").value = "";
  $("copyBtn").disabled = $("downloadBtn").disabled = true;
  $("workStatus").textContent = "Reading the recording...";
  let samples;
  try {
    samples = await to16kMono(arrayBuffer);
  } catch (err) {
    busy = false; setInputs(true);
    $("workStatus").textContent = "We couldn't read that file. Try a WAV, MP3, M4A, FLAC, or MP4 file.";
    return;
  }
  const minutes = samples.length / SR / 60;
  if (minutes > MAX_MINUTES) {
    busy = false; setInputs(true);
    $("workStatus").textContent = "This recording is " + Math.round(minutes) + " minutes long. The limit is " + MAX_MINUTES + " minutes.";
    return;
  }
  $("workStatus").textContent = "Finding speech in the recording...";
  worker.postMessage({ type: "transcribe", samples }, [samples.buffer]);
}

$("fileInput").onchange = async () => {
  const f = $("fileInput").files[0];
  if (f) run(await f.arrayBuffer());
  $("fileInput").value = "";
};

$("sampleBtn").onclick = async () => {
  $("workStatus").textContent = "Getting the sample clip...";
  run(await (await fetch("examples/house-rules-committee.flac")).arrayBuffer());
};

let recorder = null, chunksRec = [];
$("recordBtn").onclick = async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorder = new MediaRecorder(stream);
    chunksRec = [];
    recorder.ondataavailable = (e) => chunksRec.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      $("recordBtn").textContent = "Record from microphone";
      run(await new Blob(chunksRec).arrayBuffer());
    };
    recorder.start();
    $("fileInput").disabled = $("sampleBtn").disabled = true;
    $("recordBtn").textContent = "Stop recording";
    $("workStatus").textContent = "Recording... Select Stop recording when you finish.";
  } catch (err) {
    $("workStatus").textContent = "We couldn't use your microphone. Check your browser's permission settings.";
  }
};

$("copyBtn").onclick = async () => {
  await navigator.clipboard.writeText($("stamped").value);
  $("workStatus").textContent = "Copied the text.";
};

$("downloadBtn").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([$("stamped").value], { type: "text/plain" }));
  a.download = "transcript.txt";
  a.click();
};
