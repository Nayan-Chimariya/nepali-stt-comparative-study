import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from huggingface_hub import HfFileSystem

OUT = Path(__file__).resolve().parent.parent / "data/raw/open_bible"
REV = "775aaeaa1e486b84c43757ccbdacd8b5f7305b22"
ROOT = f"datasets/multilingual-tts/open-bible@{REV}/Nepali/"
MIN_S, MAX_S, HOURS_EACH, SEED = 20, 29.5, 10, 42
fs = HfFileSystem(token=False)
TEXT = [
    "text",
    "testament",
    "book",
    "chapter",
    "verse",
    "duration_seconds",
    "speaker_id",
]


def read_meta(path):
    with fs.open(path, cache_type="none") as f:
        q = pq.ParquetFile(f, pre_buffer=True)
        return pd.concat(
            q.read_row_group(k, columns=TEXT)
            .to_pandas()
            .assign(file=path.split("/")[-1], block=k, row=lambda t: range(len(t)))
            for k in range(q.num_row_groups)
        )


def select():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as ex:
        d = pd.concat(
            ex.map(read_meta, sorted(fs.glob(ROOT + "*.parquet"))), ignore_index=True
        )
    d["v"] = pd.to_numeric(d.verse, errors="coerce")
    d = (
        d.dropna(subset=["v"])
        .sort_values(["book", "chapter", "v"])
        .reset_index(drop=True)
    )
    passage, n, total, prev = [], -1, 0, None
    for r in d.itertuples():
        key = (r.book, r.chapter, r.speaker_id)
        if (
            prev is None
            or key != prev[0]
            or r.v != prev[1] + 1
            or total + r.duration_seconds > MAX_S
        ):
            n, total = n + 1, 0
        total += r.duration_seconds
        passage.append(n)
        prev = (key, r.v)
    d["passage"] = passage
    p = d.groupby("passage").agg(
        seconds=("duration_seconds", "sum"),
        book=("book", "first"),
        speaker_id=("speaker_id", "first"),
    )
    p = p[p.seconds.between(MIN_S, MAX_S)].sample(frac=1, random_state=SEED)
    p["turn"] = p.groupby("book").cumcount()  # one passage per book per round
    p = p.sort_values("turn", kind="stable")
    before = p.groupby("speaker_id").seconds.cumsum() - p.seconds
    p = p[before < HOURS_EACH * 3600]
    d = d[d.passage.isin(p.index)].copy()
    d["audio"] = [
        "audio/" + f"{b}_{c}_{v}.flac".replace(" ", "-")
        for b, c, v in zip(d.book, d.chapter, d.verse)
    ]
    assert d.audio.is_unique
    d.drop(columns="v").to_parquet(OUT / "selection.parquet", index=False)
    print(
        len(p),
        "passages,",
        len(d),
        "verses,",
        round(p.seconds.sum() / 3600, 1),
        "h,",
        d.groupby(["file", "block"]).ngroups,
        "blocks",
    )
    print(
        p.groupby("speaker_id").agg(
            passages=("seconds", "size"),
            hours=("seconds", lambda s: round(s.sum() / 3600, 1)),
            books=("book", "nunique"),
        )
    )


def fetch(file, block, rows):
    rows = [r for r in rows.itertuples() if not (OUT / r.audio).exists()]
    if not rows:
        return 0
    for attempt in range(5):
        try:
            with fs.open(ROOT + file, cache_type="none") as f:
                a = pq.ParquetFile(f, pre_buffer=True).read_row_group(
                    block, columns=["audio.bytes"]
                )["audio"]
            break
        except Exception as e:
            if attempt == 4:
                raise
            print("retry", file, block, repr(e)[:120], flush=True)
            time.sleep(10 * (attempt + 1))
    for r in rows:
        x, sr = sf.read(
            io.BytesIO(a[r.row].as_py()["bytes"]), dtype="float32", always_2d=True
        )
        x = soxr.resample(x.mean(1), sr, 16000)
        assert abs(len(x) / 16000 - r.duration_seconds) < 0.1, (
            r.audio,
            len(x) / 16000,
            r.duration_seconds,
        )
        tmp = OUT / (r.audio + ".part")
        sf.write(tmp, x, 16000, format="FLAC", subtype="PCM_16")
        os.replace(tmp, OUT / r.audio)
    return len(rows)


def download(limit=None):
    (OUT / "audio").mkdir(exist_ok=True)
    blocks = list(
        pd.read_parquet(OUT / "selection.parquet").groupby(["file", "block"])
    )[:limit]
    start, saved, failed = time.time(), 0, 0
    with ThreadPoolExecutor(4) as ex:
        jobs = {ex.submit(fetch, *k, g): k for k, g in blocks}
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                saved += j.result()
            except Exception as e:
                failed += 1
                print("FAILED", jobs[j], repr(e)[:200], flush=True)
            if i % 10 == 0 or i == len(blocks):
                print(
                    f"{i}/{len(blocks)} blocks, {saved} verses saved, {(time.time() - start) / 60:.1f} min",
                    flush=True,
                )
    print(
        "DONE" if not failed else f"INCOMPLETE: {failed} blocks failed, rerun to retry",
        flush=True,
    )
    sys.exit(bool(failed))


if __name__ == "__main__":
    (
        select()
        if sys.argv[1:] == ["select"]
        else download(int(sys.argv[1]) if sys.argv[1:] else None)
    )
