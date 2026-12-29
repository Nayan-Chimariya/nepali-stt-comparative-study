"""Write the text for the n-gram language models: training transcripts, and training transcripts plus Nepali Wikipedia.

Wikipedia sentences that contain a validation or test phrase (3 words or more), or share 6 words in a row with one, are
left out, so the language model never sees the answers.

uv run python src/lm_text.py WIKIPEDIA.parquet OUT_DIR      # wikimedia/wikipedia, 20231101.ne
"""
import re
import sys
from pathlib import Path

import pandas as pd

from data import load_split
from prep import clean_text

wiki, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
train = load_split("train").text.drop_duplicates().tolist()
held = [t.split() for s in ("val", "test", "fleurs", "fleursdev") for t in load_split(s).text]
grams = {n: {tuple(w[i: i + n]) for w in held for i in range(len(w) - n + 1)} if n == 6 else
         {tuple(w) for w in held if len(w) == n} for n in range(3, 7)}
grams[6] |= {tuple(w) for w in held if len(w) == 6}
seen, kept, dropped = set(), [], 0
for page in pd.read_parquet(wiki, columns=["text"]).text:
    for line in re.split(r"[।॥?!\n]", page):
        letters = [c for c in line if c.isalpha()]
        if not letters or sum("\u0900" <= c <= "\u097f" for c in letters) < 0.9 * len(letters):
            continue  # mostly another script
        t = clean_text(line)
        w = t.split()
        if len(w) < 3 or t in seen:
            continue
        seen.add(t)
        if any(tuple(w[i: i + n]) in g for n, g in grams.items() for i in range(len(w) - n + 1)):
            dropped += 1
        else:
            kept.append(t)
(out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf8")
(out / "wiki.txt").write_text("\n".join(train + kept) + "\n", encoding="utf8")
print(f"{len(train)} training sentences; Wikipedia: {len(kept)} sentences kept, {dropped} dropped for overlap")
for name, text in (("train", train), ("train + Wikipedia", train + kept)):
    vocab = {w for t in text for w in t.split()}
    for s in ("val", "test", "fleurs"):
        ws = [w for t in load_split(s).text for w in t.split()]
        print(f"{name}: {len(vocab)} words, {100 * sum(w not in vocab for w in ws) / len(ws):.1f}% of {s} words unknown")
