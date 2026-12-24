"""Prepare the FLEURS Nepali dev set. It is only used to choose between v2 designs, never for training or final scores.

Files from https://huggingface.co/datasets/google/fleurs (data/ne_np/dev.tsv, data/ne_np/audio/dev.tar.gz).
"""
import io
import tarfile

import numpy as np
import pandas as pd
import soundfile as sf

from data import load_split
from prep import CACHE, ROOT, SR, clean_text, trim

d = ROOT / "data/raw/fleurs_dev"
ref = {r[1]: r[2] for r in (line.split("\t") for line in open(d / "dev.tsv", encoding="utf8").read().splitlines())}
rows, off = [], 0
with tarfile.open(d / "dev.tar.gz") as tar, open(CACHE / "fleursdev.pcm", "wb") as out:
    for m in tar:
        name = m.name.split("/")[-1]
        if name in ref:
            x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
            assert sr == SR
            x = trim(x)
            out.write((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            rows.append((name, ref[name], clean_text(ref[name]), len(x), off))
            off += len(x)
f = pd.DataFrame(rows, columns=["utterance_id", "raw", "text", "samples", "offset"]).assign(file="fleursdev")
f["no_digits"] = ~f.raw.str.contains(r"[0-9०-९A-Za-z]")
f.to_parquet(ROOT / "data/fleursdev.parquet")
print(f"{len(f)} of {len(ref)} clips, {f.samples.sum() / SR / 3600:.2f} h, mean {f.samples.mean() / SR:.1f} s; sentences shared with:",
      {s: int(f.text.isin(set(load_split(s).text)).sum()) for s in ("fleurs", "train")})
