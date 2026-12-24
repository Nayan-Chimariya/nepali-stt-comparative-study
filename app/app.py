"""Web page to try the trained models: record or upload Nepali speech and compare transcripts.

uv run python app/app.py            # opens on http://127.0.0.1:7860, runs on the CPU
"""
import argparse
import difflib
import html
import re
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import VOCAB, Clips, LogMel, load_split  # noqa: E402
from prep import ROOT, SR, clean_text, trim  # noqa: E402
from train import MODELS, front_end, greedy, scores  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"v1": "Scratch v1 (CNN + BiGRU)", "v2": "Scratch v2 (Conformer)", "ft": "Fine-tuned wav2vec 2.0",
          "ft-lora": "wav2vec 2.0 + LoRA"}
p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
p.add_argument("--port", type=int, default=7860)
args = p.parse_args()
loaded, test = {}, {}


def available():
    names = sorted(f.parent.name for f in (ROOT / "models").glob("*/best.pt"))
    return [(LABELS.get(n, n), n) for n in names]


def model_choices():
    return {"choices": available(), "value": [n for _, n in available() if n in LABELS]}


def get(name):
    """Load a model, again if its checkpoint has changed since."""
    f = ROOT / "models" / name / "best.pt"
    if loaded.get(name, (None,))[0] != f.stat().st_mtime:
        c = torch.load(f, map_location="cpu", weights_only=False)
        assert c["vocab"] == VOCAB, "model was trained with another vocabulary"
        kind = c["args"]["model"]
        model = MODELS[kind](len(VOCAB)).to(args.device).eval()
        model.load_state_dict(c["model"])
        loaded[name] = f.stat().st_mtime, model, front_end(kind).to(args.device)
    return loaded[name][1:]


def prepare(audio):
    """Same audio steps as in training: mono, 16 kHz, silence trimmed."""
    sr, x = audio
    x = x.astype(np.float32) / (np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1)
    if x.ndim == 2:
        x = x.mean(1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return trim(x)


def pieces(x, longest=15):
    """Training examples were at most about 15 s, so cut longer audio at the quietest point near each limit."""
    out = []
    while len(x) > longest * SR:
        a, b = int((longest - 5) * SR), longest * SR
        energy = np.convolve(x[a:b] ** 2, np.ones(3200) / 3200, "valid")
        cut = a + int(energy.argmin()) + 1600
        out.append(x[:cut])
        x = x[cut:]
    return out + [x]


@torch.no_grad()
def transcribe(name, x):
    model, front = get(name)
    text = []
    for part in pieces(x):
        wav, n = torch.from_numpy(part.copy())[None].to(args.device), torch.tensor([len(part)], device=args.device)
        text += greedy(*model(*front(wav, n)))
    return " ".join(" ".join(text).split())


def letters(s):
    """Split into written letters, so vowel signs and conjuncts stay attached to their consonant."""
    return re.findall(r"(?:[\u0915-\u0939\u0958-\u095F]\u094D)*[^\u0900-\u0903\u093A-\u094F][\u0900-\u0903\u093A-\u094F]*|.", s)


def marked(ref, hyp):
    """The transcript with wrong characters in red and missing ones struck through."""
    out, ref, hyp = [], letters(ref), letters(hyp)
    for op, a, b, c, d in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(html.escape("".join(hyp[c:d])))
            continue
        if b > a:
            out.append(f"<del>{html.escape(''.join(ref[a:b]))}</del>")
        if d > c:
            out.append(f"<mark>{html.escape(''.join(hyp[c:d]))}</mark>")
    return "".join(out)


def spectrogram(x):
    x = x[: 30 * SR]
    mel, _ = LogMel()(torch.from_numpy(x.copy())[None], torch.tensor([len(x)]))
    fig, ax = plt.subplots(figsize=(9, 2.4), layout="constrained")
    ax.imshow(mel[0].T, origin="lower", aspect="auto", cmap="magma", extent=[0, len(x) / SR, 0, 80])
    ax.set(xlabel="seconds", ylabel="mel band")
    plt.close(fig)
    return fig


def run(audio, names, reference):
    if audio is None:
        raise gr.Error("Record or upload some speech first.")
    if not names:
        raise gr.Error("Choose at least one model.")
    x = prepare(audio)
    if len(x) < SR // 4:
        raise gr.Error("That recording is too short.")
    ref, blocks = clean_text(reference or ""), []
    for name in names:
        t = time.time()
        hyp = transcribe(name, x)
        note = f"{time.time() - t:.1f} s"
        if ref:
            s = scores(ref, hyp)
            note = f"WER {s['wer']:.0f}% · CER {s['cer']:.0f}% · {note}"
        text = (marked(ref, hyp) if ref else html.escape(hyp)) or "<i>nothing recognised</i>"
        blocks.append(f"<div class='result'><b>{html.escape(LABELS.get(name, name))}</b><small>{note}</small><p>{text}</p></div>")
    return "".join(blocks), spectrogram(x)


def random_clip(kind):
    """A held-out clip that no model was trained on, with its true text."""
    if kind not in test:
        d = load_split(kind)
        test[kind] = d, Clips(d)
    d, clips = test[kind]
    i = np.random.default_rng().integers(len(d))
    return (SR, (clips.audio(i) * 32767).astype(np.int16)), d.text[i]


CSS = """
.result {border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 12px 16px; margin-bottom: 10px}
.result small {float: right; opacity: .7}
.result p {font-size: 1.35em; line-height: 1.9; margin: 6px 0 0}
.result mark {background: #d6453d33; color: inherit; border-bottom: 2px solid #d6453d}
.result del {opacity: .5}
"""

with gr.Blocks(title="Nepali speech to text") as demo:
    gr.Markdown("# Automatic Speech Recognition for Nepali\nRecord or upload Nepali speech and compare the models side by side.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speech")
            with gr.Row():
                short = gr.Button("Random test clip")
                long = gr.Button("Random FLEURS sentence")
            reference = gr.Textbox(label="Correct text (optional, to measure errors)", lines=2)
            names = gr.CheckboxGroup(**model_choices(), label="Models")
            go = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            result = gr.HTML(label="Transcripts")
            gr.Markdown("With a correct text: underlined red is wrong or extra, struck through is missing.")
            picture = gr.Plot(label="Log-mel spectrogram (input to the scratch models)")
    demo.load(lambda: gr.CheckboxGroup(**model_choices()), None, names)
    short.click(lambda: random_clip("test"), None, [audio, reference])
    long.click(lambda: random_clip("fleurs"), None, [audio, reference])
    go.click(run, [audio, names, reference], [result, picture], api_name="run")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=args.port, css=CSS, share=False)
