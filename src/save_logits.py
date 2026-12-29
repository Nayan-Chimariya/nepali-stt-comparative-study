"""Save the CTC log probabilities of trained models, so decoders can be compared without running the models again.

uv run python src/save_logits.py v1 v2 ft ft-clean      # val, fleursdev, test and fleurs
"""
import argparse
import pickle

import numpy as np
import torch

import train
from data import VOCAB, load_split
from prep import ROOT

p = argparse.ArgumentParser()
p.add_argument("names", nargs="+")
p.add_argument("--sets", nargs="+", default=["val", "fleursdev", "test", "fleurs"])
a = p.parse_args()
dev, out = torch.device("mps"), ROOT / "data/cache/logits"
out.mkdir(parents=True, exist_ok=True)
plain = train.greedy


def keep(logp, lengths):
    """Greedy text together with the log probabilities. `predict` puts both back in clip order."""
    return list(zip(plain(logp, lengths), [x[:n].astype(np.float16) for x, n in zip(logp.float().cpu().numpy(), lengths.tolist())]))


train.greedy = keep
for name in a.names:
    c = torch.load(ROOT / "models" / name / "best.pt", map_location="cpu", weights_only=False)
    assert c["vocab"] == VOCAB, "model was trained with another vocabulary"
    kind = c["args"]["model"]
    model, mel = train.MODELS[kind](len(VOCAB)).to(dev), train.front_end(kind).to(dev)
    model.load_state_dict(c["model"])
    for s in a.sets:
        d = load_split(s)
        text, logp = zip(*train.predict(model, mel, d, dev, 40))
        pickle.dump(dict(text=d.text.tolist(), greedy=list(text), logp=list(logp)), open(out / f"{name}__{s}.pkl", "wb"))
        print(name, s, len(d), {k: round(v, 2) for k, v in train.scores(d.text.tolist(), list(text)).items()}, flush=True)
