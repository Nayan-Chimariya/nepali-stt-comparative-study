"""Text cleaning, silence trimming and the audio cache."""
import io
import re
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RAW, CACHE = ROOT / "data/raw/slr54", ROOT / "data/cache"
SR = 16000


def clean_text(s):
    """NFC, no punctuation or Latin, single spaces. Vowel signs and halant are kept. Digits become 0-9."""
    s = unicodedata.normalize("NFC", s).replace("\u200c", "").replace("\u200d", "")
    s = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in s)
    s = re.sub(r"[।॥॰]", " ", s)
    s = re.sub(r"[^\u0900-\u097F0-9]+", " ", s)
    return " ".join(s.split())


def trim(x, margin=0.2, drop_db=35):
    """Cut silence at both ends, keeping `margin` seconds. Frames within `drop_db` of the peak are speech."""
    n = len(x) // 160
    if n < 10:
        return x
    db = 10 * np.log10((x[: n * 160].reshape(n, 160) ** 2).mean(1) + 1e-10)
    db = np.convolve(db, np.ones(3) / 3, "same")  # ignore single clicks
    loud = np.where(db[1:-1] > db[1:-1].max() - drop_db)[0] + 1
    m = int(margin * 100)
    return x[max(0, loud[0] - m) * 160 : min(n, loud[-1] + 1 + m) * 160]


def cache_shard(name):
    """Decode one parquet shard to trimmed 16-bit audio. Returns [(utterance_id, length), ...]."""
    out, pf = [], pq.ParquetFile(RAW / name)
    with open(CACHE / f"{name}.pcm", "wb") as f:
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["utterance_id", "utterance"])
            for uid, a in zip(t["utterance_id"].to_pylist(), t["utterance"].to_pylist()):
                x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
                assert sr == SR
                x = trim(x)
                f.write((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
                out.append((uid, len(x)))
    return out
