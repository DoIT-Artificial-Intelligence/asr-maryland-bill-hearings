"""Try the Maryland bill hearings speech-to-text model in your browser.

Runs the int8 ONNX export of stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings
on CPU with sherpa-onnx. Silero VAD splits long audio into speech segments.
"""
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import gradio as gr
import numpy as np
import sherpa_onnx
from huggingface_hub import snapshot_download

MODEL_REPO = "stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings"
VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
SR = 16000
MAX_MINUTES = 20

model_dir = Path(snapshot_download(MODEL_REPO, allow_patterns=["onnx/*"])) / "onnx"
vad_path = Path("silero_vad.onnx")
if not vad_path.exists():
    urllib.request.urlretrieve(VAD_URL, vad_path)

recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(model_dir / "encoder.int8.onnx"),
    decoder=str(model_dir / "decoder.int8.onnx"),
    joiner=str(model_dir / "joiner.int8.onnx"),
    tokens=str(model_dir / "tokens.txt"),
    model_type="nemo_transducer",
    num_threads=2,
)


def load_audio(path: str) -> np.ndarray:
    """Decode any audio or video file to 16 kHz mono float32 with ffmpeg."""
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def speech_segments(samples: np.ndarray, target_s: float = 60.0):
    """Split audio at pauses, then merge neighbouring speech into chunks of up to ~target_s seconds.

    The model was trained on ~2-minute clips, so longer chunks keep more context than short VAD pieces.
    Returns (start_sec, samples) per chunk; the samples include the short pauses between pieces.
    """
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(vad_path)
    cfg.silero_vad.min_silence_duration = 0.5
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 30
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    win = cfg.silero_vad.window_size
    segs = []

    def drain():
        while not vad.empty():
            segs.append((vad.front.start / SR, np.array(vad.front.samples, dtype=np.float32)))
            vad.pop()

    for i in range(0, len(samples), win):
        vad.accept_waveform(samples[i:i + win])
        drain()
    vad.flush()
    drain()
    chunks = []  # [start_idx, end_idx] in samples
    for st, seg in segs:
        s0, s1 = int(st * SR), int(st * SR) + len(seg)
        if chunks and s1 - chunks[-1][0] <= target_s * SR:
            chunks[-1][1] = s1
        else:
            chunks.append([s0, s1])
    return [(a / SR, samples[a:b]) for a, b in chunks]


MAX_CHARS, MAX_SECONDS, LINE_CHARS, TAIL = 76, 7.0, 42, 0.6
# Titles and abbreviations that end in a period but don't end a sentence.
ABBREV = re.compile(r"\b(Mr|Mrs|Ms|Dr|Sen|Del|Rep|Gov|Lt|Gen|St|Jr|Sr|No|vs|Prof|Hon)\.$", re.I)


def ends_sentence(s):
    s = s.strip()
    return s.endswith((".", "?", "!")) and not ABBREV.search(s)


def make_cues(start, end, tokens, timestamps):
    """Subtitle cues: break at sentence ends, or before a cue passes 76 characters or 7 seconds."""
    cues, text, t0, t_last = [], "", None, None

    def close(next_start):
        nonlocal text, t0
        if text.strip():
            cues.append((t0, min(next_start, t_last + TAIL), text.strip()))
        text, t0 = "", None

    for i, (tok, ts) in enumerate(zip(tokens, timestamps)):
        t = start + ts
        new_word = tok.startswith(" ") or not text
        if new_word and t0 is not None and (len(text) + len(tok) > MAX_CHARS or t - t0 > MAX_SECONDS):
            # Don't strand the last 1-3 words of a sentence on their own; let this cue run a bit long instead.
            j, rest = i, ""
            while j < len(tokens):
                rest += tokens[j]
                if ends_sentence(text + rest):
                    break
                j += 1
            ends_soon = j < len(tokens) and len(rest.split()) <= 3 and len(text) + len(rest) <= MAX_CHARS + 12
            if not ends_soon:
                close(t)
        if t0 is None:
            t0 = t
        text += tok
        t_last = t
        if ends_sentence(text):
            close(start + timestamps[i + 1] if i + 1 < len(tokens) else end)
    close(end)
    return cues


def wrap(text):
    """Two lines, split nearest the middle where both lines fit in 42 characters."""
    if len(text) <= LINE_CHARS:
        return text
    spaces = [i for i, c in enumerate(text) if c == " "]
    if not spaces:
        return text
    fits = [i for i in spaces if i <= LINE_CHARS and len(text) - i - 1 <= LINE_CHARS]
    i = min(fits or spaces, key=lambda i: abs(i - len(text) / 2))
    return text[:i] + "\n" + text[i + 1:]


def srt_time(sec):
    ms = max(0, round(sec * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"


def to_srt(cues):
    return "\n".join(f"{n}\n{srt_time(a)} --> {srt_time(max(b, a + 0.3))}\n{wrap(t)}\n"
                     for n, (a, b, t) in enumerate(cues, 1))


def stamp(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def transcribe(path):
    if not path:
        raise gr.Error("Upload a recording or record from your microphone first.")
    try:
        samples = load_audio(path)
    except subprocess.CalledProcessError:
        raise gr.Error("We couldn't read that file. Try a WAV, MP3, M4A, FLAC, or MP4 file.")
    minutes = len(samples) / SR / 60
    if minutes > MAX_MINUTES:
        raise gr.Error(f"This recording is {minutes:.0f} minutes long. The limit is {MAX_MINUTES} minutes.")
    t0 = time.perf_counter()
    segs = speech_segments(samples)
    if not segs:
        return "", "", None, "We didn't hear any speech in this recording."
    streams = []
    for _, seg in segs:
        s = recognizer.create_stream()
        s.accept_waveform(SR, seg)
        streams.append(s)
    recognizer.decode_streams(streams)
    texts = [s.result.text.strip() for s in streams]
    took = time.perf_counter() - t0
    full = " ".join(t for t in texts if t)
    # One line per sentence, stamped with the time of its first token.
    lines = []
    for (st, _), s in zip(segs, streams):
        cur, t_start = "", None
        for tok, ts in zip(s.result.tokens, s.result.timestamps):
            if t_start is None:
                t_start = st + ts
            cur += tok
            if ends_sentence(cur):
                lines.append(f"[{stamp(t_start)}] {cur.strip()}")
                cur, t_start = "", None
        if cur.strip():
            lines.append(f"[{stamp(t_start)}] {cur.strip()}")
    stamped = "\n".join(lines)
    cues = []
    for (st, seg), s in zip(segs, streams):
        cues += make_cues(st, st + len(seg) / SR, s.result.tokens, s.result.timestamps)
    srt_path = Path(tempfile.mkdtemp()) / (Path(path).stem + ".srt")
    srt_path.write_text(to_srt(cues), encoding="utf-8")
    info = f"Transcribed {minutes:.1f} minutes of audio in {took:.0f} seconds."
    return full, stamped, str(srt_path), info


EXAMPLES = sorted(str(p) for p in Path("examples").glob("*.flac"))

with gr.Blocks(title="Maryland bill hearings speech-to-text") as demo:
    gr.Markdown(
        """
# Maryland bill hearings speech-to-text

Turn a recording of a Maryland General Assembly hearing into text.

1. Upload a recording, or record from your microphone.
2. Select **Transcribe**.

The model runs on a basic computer processor, so a 10-minute recording takes about 1 to 3 minutes.
It works best on English speech from hearings and meetings.
Have a person check the text before you use it as an official record.
"""
    )
    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Recording")
    btn = gr.Button("Transcribe", variant="primary")
    info = gr.Markdown()
    with gr.Tab("Text"):
        full = gr.Textbox(label="Transcript", lines=12, buttons=["copy"])
    with gr.Tab("Text with times"):
        stamped = gr.Textbox(label="Transcript with start times", lines=12, buttons=["copy"])
    srt_file = gr.File(label="Subtitles (SRT) for YouTube, video players, and video editors")
    btn.click(transcribe, inputs=audio, outputs=[full, stamped, srt_file, info])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=audio, label="Sample hearing clips")
    gr.Markdown(
        f"""
**About the model.** This demo uses [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}).
It is NVIDIA's Parakeet TDT 0.6B v2, fine-tuned on Maryland bill hearings.
On our benchmark it gets about 3 of every 100 words wrong.
[See how we tested it.](https://github.com/DoIT-Artificial-Intelligence/asr-maryland-bill-hearings)

The sample clips come from the [Maryland bill hearings dataset](https://huggingface.co/datasets/stateofmaryland/maryland-bill-hearings).
We don't store your recordings.
"""
    )

if __name__ == "__main__":
    demo.queue(max_size=20).launch()
