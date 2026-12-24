"""Transcribe a test set with a trained model and save every prediction.

uv run python src/evaluate.py v1 ft          # test and FLEURS
uv run python src/evaluate.py v1 --sets val --limit 200
"""
import argparse

import torch

from data import VOCAB, load_split
from prep import ROOT
from train import MODELS, front_end, predict, scores

p = argparse.ArgumentParser()
p.add_argument("names", nargs="+")
p.add_argument("--sets", nargs="+", default=["test", "fleurs"])
p.add_argument("--limit", type=int)
a = p.parse_args()
dev, out = torch.device("mps"), ROOT / "reports/predictions"
out.mkdir(parents=True, exist_ok=True)
for name in a.names:
    c = torch.load(ROOT / "models" / name / "best.pt", map_location="cpu", weights_only=False)
    assert c["vocab"] == VOCAB, "model was trained with another vocabulary"
    kind = c["args"]["model"]
    model, mel = MODELS[kind](len(VOCAB)).to(dev), front_end(kind).to(dev)
    model.load_state_dict(c["model"])
    for s in a.sets:
        d = load_split(s)
        if a.limit:
            d = d.sample(a.limit, random_state=0).reset_index(drop=True)
        d = d.assign(hyp=predict(model, mel, d, dev, 40))
        d.drop(columns=["file", "row", "offset"], errors="ignore").to_parquet(out / f"{name}__{s}.parquet")
        print(name, s, len(d), {k: round(v, 2) for k, v in scores(d.text.tolist(), d.hyp.tolist()).items()}, flush=True)
