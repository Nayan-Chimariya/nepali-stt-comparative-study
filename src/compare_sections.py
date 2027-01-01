"""Compare the models of both pipelines on test clips that neither pipeline trained on.

The pipelines split SLR54 differently, so their own SLR54 scores are not comparable. Both shuffled the speakers with the
same seed, so the test sets overlap: those shared clips are scored here. FLEURS is the same 533 clips without digits.

uv run python src/compare_sections.py      # writes reports/shared_comparison.csv
"""
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED, RUNS = ROOT / "reports/predictions", ROOT / "models/bikin"
SECTION2 = {"CNN+GRU": "v1", "Section 2 Conformer": "v2", "wav2vec 2.0, full, 85 h": "ft-clean", "wav2vec 2.0, full, 15 h": "f2-full",
            "wav2vec 2.0 + LoRA": "f2-lora", "Whisper-small + LoRA": "whisper-small-lora", "Whisper-medium + LoRA": "whisper-medium-lora",
            "Whisper-medium + QLoRA": "whisper-medium-qlora", "Whisper-small, untouched": "whisper-small", "Whisper-medium, untouched": "whisper-medium"}
SECTION3 = {"Conformer": "scratch-conformer", "Whisper-small, full": "whisper-small"}


def section2(run, part):
    d = pd.read_parquet(PRED / f"{run}__{part}.parquet")
    return d.set_index(d.utterance_id.str.removesuffix(".wav"))


def section3(run, part):
    file = "slr54_test" if part == "test" else "fleurs_test"
    d = pd.read_csv(RUNS / run / f"{file}_predictions.csv", dtype=str, encoding="utf-8-sig").set_index("clip_id")
    return d.assign(hyp=d.prediction.fillna(""))


def score(ref, hyp, group):
    """WER with a 95% bootstrap interval over groups (speakers for SLR54, clips for FLEURS), CER and error types."""
    w = [jiwer.process_words(r, h) for r, h in zip(ref, hyp)]
    n = ref.str.split().str.len().to_numpy()
    sub, miss, extra = (np.array([getattr(x, k) for x in w]) for k in ("substitutions", "deletions", "insertions"))
    g = pd.DataFrame({"g": group, "e": sub + miss + extra, "n": n}).groupby("g").sum().to_numpy()
    s = g[np.random.default_rng(0).integers(0, len(g), (1000, len(g)))].sum(1)
    low, high = np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5])
    share = lambda e: 100 * e.sum() / n.sum()
    return {"clips": len(ref), "WER": share(sub + miss + extra), "low": low, "high": high, "CER": 100 * jiwer.cer(ref.tolist(), hyp.tolist()),
            "wrong words %": share(sub), "missed %": share(miss), "extra %": share(extra), "clips fully correct %": 100 * (ref == hyp).mean()}


base = {p: section2("v1", p) for p in ("test", "fleurs")}
in_section3 = set(section3("whisper-small", "test").index)
ids = {"test": [i for i in base["test"].index if i in in_section3], "fleurs": base["fleurs"].index[base["fleurs"].no_digits].tolist()}
rows = []
for part, name in (("test", "SLR54, shared clips"), ("fleurs", "FLEURS, plain")):
    b = base[part].loc[ids[part]]
    group = b.speaker_id.to_numpy() if part == "test" else np.arange(len(b))
    for models, read in ((SECTION2, section2), (SECTION3, section3)):
        for label, run in models.items():
            d = read(run, part).loc[ids[part]]
            assert (d.text == b.text).all(), "reference texts differ"
            rows.append({"set": name, "model": label, **score(d.text, d.hyp, group)})
out = pd.DataFrame(rows).sort_values(["set", "WER"], ascending=[False, True]).round(2)
out.to_csv(ROOT / "reports/shared_comparison.csv", index=False)
print(out.to_string(index=False))
