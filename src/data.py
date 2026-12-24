"""Batches of cached audio, log-mel features and augmentation."""
import json

import numpy as np
import pandas as pd
import torch
import torchaudio

from prep import CACHE, ROOT, SR

VOCAB = json.load(open(ROOT / "data/vocab.json", encoding="utf8"))
ID2CHAR = {i: c for c, i in VOCAB.items()}


def load_split(name):
    if name.startswith("fleurs"):
        return pd.read_parquet(ROOT / f"data/{name}.parquet")  # fleurs or fleursdev
    d = pd.read_parquet(ROOT / "data/clips.parquet")
    return d[d.split.isin(name.split("+"))].reset_index(drop=True)


class Clips:
    """Reads clips by row number. `groups` lists the rows that make up each training example."""

    def __init__(self, df):
        self.files = {f: np.memmap(CACHE / ("fleurs.pcm" if f == "fleurs" else f"{f}.pcm"), dtype="<i2", mode="r")
                      for f in df.file.unique()}
        self.df, self.file = df, df.file.tolist()
        self.off, self.len, self.text = df.offset.to_numpy(), df.samples.to_numpy(), df.text.tolist()

    def audio(self, i):
        return self.files[self.file[i]][self.off[i]: self.off[i] + self.len[i]].astype(np.float32) / 32768

    def example(self, rows):
        return np.concatenate([self.audio(i) for i in rows]), " ".join(self.text[i] for i in rows)


def join_groups(df, rng, max_seconds):
    """Join random clips of the same speaker. Target lengths are uniform, so short clips stay represented."""
    if not max_seconds:
        return [[i] for i in range(len(df))]
    length, groups = df.samples.to_numpy() / SR, []
    for rows in df.groupby("speaker_id").indices.values():
        cur, total, target = [], 0.0, rng.uniform(0, max_seconds)
        for i in rng.permutation(rows):
            if cur and total + length[i] > target:
                groups.append(cur)
                cur, total, target = [], 0.0, rng.uniform(0, max_seconds)
            cur.append(int(i))
            total += length[i]
        groups.append(cur)
    return groups


def batches(clips, groups, max_seconds, rng=None, max_clips=64, bucket=0):
    """Batches of similar length, limited by padded audio length. Yields padded audio, lengths and texts.

    `bucket` rounds padded lengths up to a multiple of that many seconds. Fewer distinct shapes save GPU memory.
    """
    size = np.array([clips.len[g].sum() for g in groups])
    if bucket:
        true, step = size, int(bucket * SR)
        size = -(-size // step) * step
    order = np.argsort((true if bucket else size) * (rng.uniform(0.9, 1.1, len(size)) if rng is not None else 1))
    out, cur, longest = [], [], 0
    for i in order:
        longest = max(longest, size[i])
        if cur and (longest * (len(cur) + 1) > max_seconds * SR or len(cur) >= max_clips):
            out.append(cur)
            cur, longest = [], size[i]
        cur.append(i)
    out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    for b in out:
        ex = [clips.example(groups[i]) for i in b]
        n = [len(x) for x, _ in ex]
        wav = np.zeros((len(ex), max(size[i] for i in b)), np.float32)
        for row, (x, _) in zip(wav, ex):
            row[: len(x)] = x
        yield torch.from_numpy(wav), torch.tensor(n), [t for _, t in ex], b


def encode(texts):
    ids = [[VOCAB[c] for c in t if c in VOCAB] for t in texts]
    return torch.tensor([i for t in ids for i in t]), torch.tensor([len(t) for t in ids])


class LogMel(torch.nn.Module):
    """80-band log-mel, 25 ms window, 10 ms step, normalized per example over real frames only."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        self.register_buffer("fb", torchaudio.functional.melscale_fbanks(201, 0.0, 8000.0, 80, SR))

    @torch.no_grad()
    def forward(self, wav, n):
        s = torch.stft(wav, 400, 160, window=self.window, center=True, pad_mode="constant", return_complex=True)
        x = ((s.real ** 2 + s.imag ** 2).transpose(1, 2) @ self.fb).clamp_min(1e-8).log()
        n = n // 160
        x = x[:, : int(n.max())]
        mask = (torch.arange(x.size(1), device=x.device)[None] < n[:, None])[..., None]
        count = n[:, None, None] * 80
        mean = (x * mask).sum((1, 2), keepdim=True) / count
        std = (((x - mean) ** 2 * mask).sum((1, 2), keepdim=True) / count).sqrt()
        return (x - mean) / (std + 1e-5) * mask, n


def speed_perturb(wav, n, rng):
    """Play the whole batch at 0.9x, 1.0x or 1.1x speed (Ko et al. 2015)."""
    f = rng.choice([0.9, 1.0, 1.1])
    if f == 1.0:
        return wav, n
    size = int(wav.size(1) / f)
    out = torch.nn.functional.interpolate(wav[:, None], size=size, mode="linear", align_corners=False)[:, 0]
    return out, (n / f).long().clamp(max=size)


def spec_augment(x, n, rng, freq=(2, 20), time_width=0.08, time_every=150):
    """Blank out random bands and time spans (Park et al. 2019). One time mask per 1.5 s of audio."""
    keep = np.ones((x.size(0), x.size(1), x.size(2)), np.float32)
    for k, t in zip(keep, n.tolist()):
        for _ in range(freq[0]):
            w = rng.integers(0, freq[1] + 1)
            s = rng.integers(0, 80 - w + 1)
            k[:, s: s + w] = 0
        for _ in range(max(1, t // time_every)):
            w = rng.integers(0, max(1, int(min(t, 400) * time_width)) + 1)
            s = rng.integers(0, t - w + 1)
            k[s: s + w] = 0
    return x * torch.from_numpy(keep).to(x.device)
