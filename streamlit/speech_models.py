"""The two trained models, ready to turn speech into Nepali text.

Audio preparation and decoding are the same as in preprocessing.ipynb, scratch_conformer.ipynb and
finetune_whisper.ipynb. If something changes there, change it here too, or accuracy drops.
"""
import math
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODELS = Path(__file__).resolve().parent.parent / "models/bikin"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
SR = 16_000
LONGEST = 28  # seconds; Whisper hears at most 30 and was trained on up to 28


# ---------- Audio ----------

def load_audio(file):
    """Read an audio file as 16 kHz mono."""
    x, _ = librosa.load(file, sr=SR, mono=True)
    if len(x) < 0.3 * SR or np.abs(x).max() < 1e-3:
        raise ValueError("The recording is silent or shorter than 0.3 seconds.")
    return x


def cut_silence(x):
    """Cut the silence at both ends, keeping 0.2 s."""
    _, (start, end) = librosa.effects.trim(x, top_db=35, frame_length=400, hop_length=160)
    margin = int(0.2 * SR)
    return x[max(0, start - margin): end + margin]


def split_audio(x):
    """Cut long audio into parts of at most LONGEST seconds, each time at the quietest moment of the last 8 seconds."""
    parts = []
    while len(x) > LONGEST * SR:
        a, b = (LONGEST - 8) * SR, LONGEST * SR
        window = SR // 5  # 0.2 s
        loudness = np.convolve(x[a:b] ** 2, np.ones(window), "valid")
        cut = a + int(loudness.argmin()) + window // 2
        parts.append(x[:cut])
        x = x[cut:]
    return [*parts, x]


# ---------- Conformer, as in scratch_conformer.ipynb ----------

def halved(frames):
    return (frames + 1) // 2


class Shrink(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1)
        self.out = nn.Linear(64 * 20, width)

    def forward(self, mel, frames):
        x = F.silu(self.conv1(mel[:, None]))
        inside = torch.arange(x.size(2), device=x.device)[None] < halved(frames)[:, None]
        x = F.silu(self.conv2(x * inside[:, None, :, None]))
        return self.out(x.transpose(1, 2).flatten(2))


def rotate(x, angles):
    a, b = x.chunk(2, -1)
    return torch.cat([a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()], -1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.question_key_value = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, inside):
        n, steps, width = x.shape
        q, k, v = self.question_key_value(self.norm(x)).view(n, steps, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        half = q.size(-1) // 2
        speed = 10000 ** (-torch.arange(half, device=x.device) / half)
        angles = torch.arange(steps, device=x.device)[:, None] * speed
        x = F.scaled_dot_product_attention(rotate(q, angles), rotate(k, angles), v, attn_mask=inside[:, None, None])
        return self.out(x.transpose(1, 2).reshape(n, steps, width))


class Convolution(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.widen = nn.Linear(width, 2 * width)
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.norm2 = nn.LayerNorm(width)
        self.out = nn.Linear(width, width)

    def forward(self, x, inside):
        x = F.glu(self.widen(self.norm(x)), -1) * inside[..., None]
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.out(F.silu(self.norm2(x)))


def feed_forward(width, dropout):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * width, width))


class Block(nn.Module):
    def __init__(self, width, heads, kernel, dropout):
        super().__init__()
        self.feed1, self.feed2 = feed_forward(width, dropout), feed_forward(width, dropout)
        self.attention = Attention(width, heads)
        self.convolution = Convolution(width, kernel)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, inside):
        x = x + 0.5 * self.feed1(x)
        x = x + self.attention(x, inside)
        x = x + self.convolution(x, inside)
        x = x + 0.5 * self.feed2(x)
        return self.norm(x)


class Conformer(nn.Module):
    def __init__(self, cfg, n_symbols):
        super().__init__()
        self.shrink = Shrink(cfg["width"])
        self.blocks = nn.ModuleList(Block(cfg["width"], cfg["heads"], cfg["kernel"], cfg["dropout"]) for _ in range(cfg["blocks"]))
        self.out = nn.Linear(cfg["width"], n_symbols)

    def forward(self, mel, frames):
        x = self.shrink(mel, frames)
        inside = torch.arange(x.size(1), device=x.device)[None] < halved(halved(frames))[:, None]
        for block in self.blocks:
            x = block(x, inside)
        return self.out(x)


class ConformerTranscriber:
    def __init__(self):
        saved = torch.load(MODELS / "scratch-conformer/best.pt", map_location="cpu", weights_only=True)
        self.vocab, self.symbols = saved["vocab"], list(saved["vocab"])
        self.model = Conformer(saved["cfg"], len(self.vocab))
        self.model.load_state_dict(saved["model"])
        self.model.to(DEVICE).eval()
        self.mel_filters = torch.tensor(librosa.filters.mel(sr=SR, n_fft=400, n_mels=80))

    def decode(self, ids):
        """CTC rule: merge repeats, then remove blanks."""
        merged = [i for i, before in zip(ids, [None, *ids]) if i != before]
        skip, space = (self.vocab["[PAD]"], self.vocab["[UNK]"]), self.vocab["|"]
        return " ".join("".join(" " if i == space else self.symbols[i] for i in merged if i not in skip).split())

    @torch.inference_mode()
    def __call__(self, x):
        frames = len(x) // 160
        x = F.pad(torch.from_numpy(x), (0, math.ceil(len(x) / SR) * SR - len(x)))  # whole seconds, as in training
        power = torch.stft(x, n_fft=400, hop_length=160, window=torch.hann_window(400), return_complex=True)[..., :-1].abs() ** 2
        mel = (self.mel_filters @ power).clamp(min=1e-10).log().T
        mel = (mel - mel[:frames].mean(0)) / (mel[:frames].std(0) + 1e-5)
        mel[frames:] = 0
        n = torch.tensor([frames])
        ids = self.model(mel[None].to(DEVICE), n.to(DEVICE)).argmax(-1)[0].cpu().tolist()
        return self.decode(ids[:halved(halved(frames))])


# ---------- Whisper, as in finetune_whisper.ipynb ----------

def clean_text(s):
    s = unicodedata.normalize("NFC", s).replace("\u200c", "").replace("\u200d", "")
    s = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in s)
    s = re.sub(r"[।॥॰]", " ", s)
    return " ".join(re.sub(r"[^\u0900-\u097F0-9]+", " ", s).split())


class WhisperTranscriber:
    def __init__(self):
        folder = MODELS / "whisper-small/best"
        self.processor = WhisperProcessor.from_pretrained(folder)
        self.model = WhisperForConditionalGeneration.from_pretrained(folder, dtype=torch.float32, attn_implementation="sdpa").to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, x):
        features = self.processor.feature_extractor([x], sampling_rate=SR, return_tensors="pt").input_features
        limit = min(440, 20 + int(40 * len(x) / SR))  # stops endless repetition
        ids = self.model.generate(input_features=features.to(DEVICE), language="ne", task="transcribe",
                                  num_beams=5, max_length=limit + 4, use_cache=True)
        return clean_text(self.processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0])
