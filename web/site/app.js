const $ = (id) => document.getElementById(id);
// Titles and abbreviations that end in a period but don't end a sentence.
const ABBREV = /\b(Mr|Mrs|Ms|Dr|Sen|Del|Rep|Gov|Lt|Gen|St|Jr|Sr|No|vs|Prof|Hon)\.$/i;
const endsSentence = (s) => /[.?!]$/.test(s.trim()) && !ABBREV.test(s.trim());
const SR = 16000;
const MAX_MINUTES = 60;
const worker = new Worker("worker.js");
let lines = [];
let cues = [];  // subtitle cues: {start, end, text}
let busy = false;
let modelReady = false;

function setInputs(enabled) {
  $("fileInput").disabled = !enabled;
  $("fileInput").parentElement.classList.toggle("disabled", !enabled);
  $("recordBtn").disabled = !enabled;
  $("sampleBtn").disabled = !enabled;
  $("choices").classList.toggle("locked", !modelReady);
  $("lockNote").hidden = modelReady;
}
setInputs(false);

// Clicking a locked box explains why and takes you to Step 1.
$("choices").addEventListener("click", () => {
  if (modelReady) return;
  const note = $("lockNote");
  note.textContent = $("loadBtn").disabled
    ? "The model is still loading. These buttons turn on when it's ready."
    : "Load the model in Step 1 first. These buttons turn on when it's ready.";
  note.classList.remove("flash"); void note.offsetWidth; note.classList.add("flash");
  if (!$("loadBtn").disabled) { $("loadBtn").scrollIntoView({ behavior: "smooth", block: "center" }); $("loadBtn").focus(); }
});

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
    if (endsSentence(cur)) { out.push("[" + stamp(t) + "] " + cur.trim()); cur = ""; t = null; }
  });
  if (cur.trim()) out.push("[" + stamp(t) + "] " + cur.trim());
  return out;
}

// Subtitle cues: break at sentence ends, or before a cue passes 76 characters or 7 seconds.
// Words start with a space in the model's tokens, so we only break between words.
const MAX_CHARS = 76, MAX_SECONDS = 7, LINE_CHARS = 42, TAIL = 0.6;  // 76 leaves room to split into two 42-character lines
function makeCues(start, end, tokens, timestamps) {
  const out = [];
  let text = "", t0 = null, tLast = null;
  const close = (nextStart) => {
    if (!text.trim()) return;
    out.push({ start: t0, end: Math.min(nextStart, tLast + TAIL), text: text.trim() });
    text = ""; t0 = null;
  };
  tokens.forEach((tok, i) => {
    const t = start + (timestamps[i] || 0);
    const newWord = tok.startsWith(" ") || text === "";
    if (newWord && t0 !== null && (text.length + tok.length > MAX_CHARS || t - t0 > MAX_SECONDS)) {
      // Don't strand the last 1-3 words of a sentence on their own; let this cue run a bit long instead.
      let j = i, rest = "";
      while (j < tokens.length) { rest += tokens[j]; if (endsSentence(text + rest)) break; j++; }
      const endsSoon = j < tokens.length && rest.trim().split(/\s+/).length <= 3 && text.length + rest.length <= MAX_CHARS + 12;
      if (!endsSoon) close(t);
    }
    if (t0 === null) t0 = t;
    text += tok;
    tLast = t;
    if (endsSentence(text)) {
      const next = i + 1 < tokens.length ? start + timestamps[i + 1] : end;
      close(next);
    }
  });
  close(end);
  return out;
}

// Wrap a cue onto two lines. Prefer the split nearest the middle where both lines fit in 42 characters.
function wrap(text) {
  if (text.length <= LINE_CHARS) return text;
  const mid = text.length / 2;
  let best = -1, bestFits = false;
  for (let i = 0; i < text.length; i++) {
    if (text[i] !== " ") continue;
    const fits = i <= LINE_CHARS && text.length - i - 1 <= LINE_CHARS;
    if (best < 0 || (fits && !bestFits) || (fits === bestFits && Math.abs(i - mid) < Math.abs(best - mid))) { best = i; bestFits = fits; }
  }
  return best < 0 ? text : text.slice(0, best) + "\n" + text.slice(best + 1);
}

function srtTime(sec) {
  const ms = Math.max(0, Math.round(sec * 1000));
  const h = Math.floor(ms / 3600000), m = Math.floor((ms % 3600000) / 60000), s = Math.floor((ms % 60000) / 1000);
  const p = (n, w = 2) => String(n).padStart(w, "0");
  return p(h) + ":" + p(m) + ":" + p(s) + "," + p(ms % 1000, 3);
}

function toSrt(list) {
  return list.map((c, i) => (i + 1) + "\n" + srtTime(c.start) + " --> " + srtTime(Math.max(c.end, c.start + 0.3)) + "\n" + wrap(c.text) + "\n").join("\n");
}

let baseName = "transcript";

// ---- Play along: highlight each word as the recording plays ----
let words = [];        // {start, end, el}, in time order
let mediaEl = null, mediaUrl = null, current = -1;
let mediaReady = false;  // the player stays locked until the transcript is finished

function lockMedia(locked) {
  mediaReady = !locked;
  if (!mediaEl) return;
  mediaEl.classList.toggle("pending", locked);
  mediaEl.tabIndex = locked ? -1 : 0;
  if (locked) mediaEl.setAttribute("aria-disabled", "true"); else mediaEl.removeAttribute("aria-disabled");
  $("playNote").hidden = !locked;
}
let kLine = null, kWord = null;  // the paragraph and word being built

// If the browser can't play the original file (iPhone Safari can't play some formats, such as
// FLAC or WebM), play a WAV copy of the decoded audio instead. WAV plays everywhere.
let wavUrl = null, mediaFailed = false;

function wavBlob(s) {
  const n = s.length, v = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SR, true); v.setUint32(28, SR * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s[i])) * 0x7fff, true);
  return new Blob([v], { type: "audio/wav" });
}

function buildMedia(tag, url) {
  $("mediaBox").innerHTML = "";
  mediaEl = document.createElement(tag);
  mediaEl.controls = true;
  mediaEl.preload = "metadata";
  mediaEl.playsInline = true;
  mediaEl.className = "media";
  mediaEl.src = url;
  $("mediaBox").appendChild(mediaEl);
  const sync = () => highlight(mediaEl.currentTime);
  mediaEl.addEventListener("timeupdate", sync);
  mediaEl.addEventListener("seeked", sync);
  mediaEl.addEventListener("play", () => {
    if (!mediaReady) { mediaEl.pause(); return; }  // e.g. a keyboard media key
    requestAnimationFrame(tick);
  });
  mediaEl.addEventListener("error", () => { if (url !== wavUrl) { mediaFailed = true; useWavFallback(); } });
}

function useWavFallback() {
  if (!mediaFailed || !wavUrl || !mediaEl || mediaEl.dataset.fallback) return;
  const wasVideo = mediaEl.tagName === "VIDEO";
  buildMedia("audio", wavUrl);
  mediaEl.dataset.fallback = "1";
  lockMedia(!mediaReady);  // keep the current locked or unlocked state
  if (wasVideo) {
    const p = document.createElement("p");
    p.className = "note";
    p.textContent = "This browser can't play the video, so the player uses its sound only.";
    $("mediaBox").appendChild(p);
  }
}

function setMedia(url, isVideo) {
  if (mediaUrl && mediaUrl.startsWith("blob:")) URL.revokeObjectURL(mediaUrl);
  if (wavUrl) URL.revokeObjectURL(wavUrl);
  mediaUrl = url;
  wavUrl = null;
  mediaFailed = false;
  buildMedia(isVideo ? "video" : "audio", url);
  $("karaoke").innerHTML = "";
  words = []; current = -1; kLine = null; kWord = null;
  lockMedia(true);
  $("player").hidden = false;
}

function tick() {
  if (!mediaEl || mediaEl.paused || mediaEl.ended) return;
  highlight(mediaEl.currentTime);
  requestAnimationFrame(tick);
}

function highlight(t) {
  // Last word that started at or before t (binary search); none during long pauses.
  let lo = 0, hi = words.length - 1, idx = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (words[mid].start <= t) { idx = mid; lo = mid + 1; } else hi = mid - 1; }
  if (idx >= 0 && t > words[idx].end + 1.0) idx = -1;
  if (idx === current) return;
  if (current >= 0) { words[current].el.classList.remove("now"); words[current].el.removeAttribute("aria-current"); }
  current = idx;
  if (idx < 0) return;
  const el = words[idx].el, box = $("karaoke");
  el.classList.add("now");
  el.setAttribute("aria-current", "true");
  if (el.offsetTop < box.scrollTop || el.offsetTop + el.offsetHeight > box.scrollTop + box.clientHeight) {
    box.scrollTop = el.offsetTop - box.clientHeight / 3;
  }
}

function addWords(start, end, tokens, timestamps) {
  const box = $("karaoke");
  let lastT = start;
  tokens.forEach((tok, i) => {
    const t = start + (timestamps[i] || 0);
    lastT = t;
    if (!kLine) {
      kLine = document.createElement("p");
      const ts = document.createElement("span");
      ts.className = "ts";
      ts.textContent = stamp(t);
      kLine.appendChild(ts);
      box.appendChild(kLine);
      kWord = null;
    }
    if (!kWord || tok.startsWith(" ")) {
      if (words.length) words[words.length - 1].end = Math.min(words[words.length - 1].end, t);
      if (kWord) kLine.appendChild(document.createTextNode(" "));
      kWord = document.createElement("span");
      kWord.className = "w";
      kWord.dataset.i = words.length;
      kWord.textContent = tok.trim();
      kLine.appendChild(kWord);
      words.push({ start: t, end: Infinity, el: kWord });
    } else {
      kWord.textContent += tok;
    }
    if (endsSentence(kLine.textContent)) { kLine = null; kWord = null; }
  });
  if (words.length) words[words.length - 1].end = Math.min(end, lastT + TAIL);
}

$("karaoke").addEventListener("click", (e) => {
  const w = e.target.closest(".w");
  if (!w || !mediaEl || !mediaReady) return;
  mediaEl.currentTime = words[+w.dataset.i].start;
  mediaEl.play();
});
function download(text, name, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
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
    modelReady = true;
    setInputs(true);
  } else if (m.type === "chunks") {
    $("workStatus").textContent = m.total ? "Transcribing part 1 of " + m.total + "..." : "We didn't hear any speech in this recording.";
    if (!m.total) { busy = false; setInputs(true); }
  } else if (m.type === "chunk") {
    lines.push(...sentences(m.start, m.tokens, m.timestamps));
    cues.push(...makeCues(m.start, m.end, m.tokens, m.timestamps));
    addWords(m.start, m.end, m.tokens, m.timestamps);
    $("stamped").value = lines.join("\n");
    $("stamped").scrollTop = $("stamped").scrollHeight;
    if (m.index + 1 < m.total) $("workStatus").textContent = "Transcribing part " + (m.index + 2) + " of " + m.total + "...";
  } else if (m.type === "done") {
    busy = false;
    lockMedia(false);
    setInputs(true);
    $("copyBtn").disabled = $("downloadBtn").disabled = $("srtBtn").disabled = lines.length === 0;
    $("workStatus").textContent = "Done. Transcribed " + (m.audioSeconds / 60).toFixed(1) + " minutes of audio in " + Math.round(m.seconds) + " seconds.";
  } else if (m.type === "error") {
    busy = false;
    setInputs(!!$("loadBtn").disabled);
    $("workStatus").textContent = $("loadStatus").textContent = "Something went wrong: " + m.text;
  }
};

$("loadBtn").onclick = () => {
  $("loadBtn").disabled = true;
  $("lockNote").textContent = "The model is loading. These buttons turn on when it's ready.";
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

async function run(arrayBuffer, url, isVideo = false) {
  if (busy) return;
  busy = true;
  setMedia(url, isVideo);
  setInputs(false);
  lines = [];
  cues = [];
  $("stamped").value = "";
  $("copyBtn").disabled = $("downloadBtn").disabled = $("srtBtn").disabled = true;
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
  wavUrl = URL.createObjectURL(wavBlob(samples));  // before samples move to the worker
  useWavFallback();
  $("workStatus").textContent = "Finding speech in the recording...";
  worker.postMessage({ type: "transcribe", samples }, [samples.buffer]);
}

$("fileInput").onchange = async () => {
  const f = $("fileInput").files[0];
  if (f) {
    baseName = f.name.replace(/\.[^.]+$/, "") || "transcript";
    run(await f.arrayBuffer(), URL.createObjectURL(f), f.type.startsWith("video/"));
  }
  $("fileInput").value = "";
};

$("sampleBtn").onclick = async () => {
  baseName = "sample-clip";
  $("workStatus").textContent = "Getting the sample clip...";
  const url = "examples/house-rules-committee.flac";
  run(await (await fetch(url)).arrayBuffer(), url);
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
      baseName = "recording";
      const blob = new Blob(chunksRec, { type: recorder.mimeType });
      run(await blob.arrayBuffer(), URL.createObjectURL(blob));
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

$("downloadBtn").onclick = () => download($("stamped").value, baseName + ".txt", "text/plain");
$("srtBtn").onclick = () => download(toSrt(cues), baseName + ".srt", "application/x-subrip");
