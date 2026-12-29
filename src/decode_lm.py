"""CTC beam search with a word n-gram language model, on log probabilities saved by save_logits.py.

A finished word adds alpha * log P(word | previous words) + beta, and `unk` more if the language model does not know it.
The three weights are chosen on validation clips only, then used unchanged on both test sets. Those clips hold about
3 words, so `--tune fleursdev` chooses weights for full sentences instead, on the FLEURS dev set, and scores FLEURS.

uv run python src/decode_lm.py v2 --lm wiki            # tune on val, then score test and fleurs
"""
import argparse
import itertools
import json
import pickle
from multiprocessing import Pool

import jiwer
import kenlm
import numpy as np

from data import ID2CHAR, load_split
from prep import ROOT

LN10 = float(np.log(10))
SPACE = next(i for i, c in ID2CHAR.items() if c == " ")


def beam_search(logp, lm, alpha, beta, unk, beam=32, cut=-7.0):
    """Best text for one clip. A beam is (finished words, current word); it keeps separate scores for ending in a
    blank and in a character, as CTC needs."""
    start = kenlm.State()
    lm.BeginSentenceWrite(start)
    info = {(): (0.0, start)}  # finished words -> language model score and state

    def words_score(words):
        if words not in info:
            before, state = info[words[:-1]]
            new = kenlm.State()
            s = lm.BaseScore(state, words[-1], new) * LN10
            info[words] = before + alpha * s + beta + (0 if words[-1] in lm else unk), new
        return info[words][0]

    beams = {((), "", -1): (0.0, -np.inf)}  # (words, current word, last character) -> (ends in blank, ends in character)
    for row in logp.astype(np.float64):
        best = np.flatnonzero(row > cut)
        if len(best) == 0:
            best = [int(row.argmax())]
        new = {}

        def add(key, blank, char):
            b, c = new.get(key, (-np.inf, -np.inf))
            new[key] = np.logaddexp(b, blank), np.logaddexp(c, char)

        for key, (b, c) in beams.items():
            words, cur, last = key
            total = np.logaddexp(b, c)
            for i in best:
                i, p = int(i), row[i]
                if i == 0:
                    add(key, total + p, -np.inf)
                    continue
                if i == last:
                    add(key, -np.inf, c + p)
                    p, source = p, b  # a repeat is a new character only after a blank
                else:
                    source = total
                if source == -np.inf:
                    continue
                if i == SPACE:
                    grown = (words + (cur,), "", i) if cur else (words, "", i)
                else:
                    grown = (words, cur + ID2CHAR[i], i)
                add(grown, -np.inf, source + p)
        ranked = sorted(new.items(), key=lambda kv: -(np.logaddexp(*kv[1]) + words_score(kv[0][0])))
        beams = dict(ranked[:beam])
    final = {}
    for (words, cur, _), (b, c) in beams.items():
        words = words + (cur,) if cur else words
        final[words] = np.logaddexp(final.get(words, -np.inf), np.logaddexp(b, c))
    return " ".join(max(final, key=lambda w: final[w] + words_score(w)))


def setup(lm_path, clips):
    global LM, CLIPS
    LM, CLIPS = kenlm.Model(lm_path), clips


def job(args):
    s, i, weights, beam = args
    return beam_search(CLIPS[s][i], LM, *weights, beam=beam)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--lm", default="wiki", help="file in data/cache/lm, without .bin")
    p.add_argument("--tune", choices=["val", "fleursdev"], default="val")
    p.add_argument("--tune-clips", type=int, default=2000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tune-only", action="store_true")
    a = p.parse_args()
    data = {s: pickle.load(open(ROOT / f"data/cache/logits/{a.name}__{s}.pkl", "rb")) for s in (a.tune, "test", "fleurs")}
    tag = f"{a.name}-lm-{a.lm}" + ("-dev" if a.tune == "fleursdev" else "")
    lm_path = str(ROOT / f"data/cache/lm/{a.lm}.bin")
    pick = np.random.default_rng(0).choice(len(data[a.tune]["text"]), min(a.tune_clips, len(data[a.tune]["text"])), replace=False).tolist()
    ref = [data[a.tune]["text"][i] for i in pick]
    with Pool(a.workers, setup, (lm_path, {s: d["logp"] for s, d in data.items()})) as pool:
        def run(s, rows, weights, beam):
            return pool.map(job, [(s, i, weights, beam) for i in rows], chunksize=8)

        def tune(grid):
            return [(100 * jiwer.wer(ref, run(a.tune, pick, w, 16)), w) for w in grid]

        tried = dict((w, e) for e, w in tune(itertools.product((0.3, 0.6), (0.5, 2.0), (-4.0, 0.0))))
        step = np.array([0.15, 0.75, 2.0])
        while step[0] > 0.04:  # move to the best neighbour; halve the steps when there is none
            centre = min(tried, key=tried.get)
            near = [tuple((np.array(centre) + s * step * np.eye(3)[k]).round(4).tolist()) for k in range(3) for s in (-1, 1)]
            tried.update((w, e) for e, w in tune([w for w in near if w not in tried and w[0] > 0]))
            if min(tried, key=tried.get) == centre:
                step = step / 2
        weights = min(tried, key=tried.get)
        wer = tried[weights]
        plain = 100 * jiwer.wer(ref, [data[a.tune]["greedy"][i] for i in pick])
        print(f"{a.name} + {a.lm}: {a.tune} {plain:.2f} greedy -> {wer:.2f}, alpha {weights[0]:.2f} beta {weights[1]:.2f} unk {weights[2]:.1f}", flush=True)
        if a.tune_only:
            return
        result = dict(name=a.name, lm=a.lm, tuned_on=a.tune, alpha=weights[0], beta=weights[1], unk=weights[2], val_greedy=plain, val=wer)
        for s in ("test", "fleurs") if a.tune == "val" else ("fleurs",):
            d = data[s]
            hyp = run(s, range(len(d["text"])), weights, 32)
            result[s] = {k: 100 * f(d["text"], hyp) for k, f in (("wer", jiwer.wer), ("cer", jiwer.cer))}
            load_split(s).assign(hyp=hyp).drop(columns=["file", "row", "offset"], errors="ignore").to_parquet(
                ROOT / f"reports/predictions/{tag}__{s}.parquet")
            print(f"{a.name} + {a.lm}: {s} {100 * jiwer.wer(d['text'], d['greedy']):.2f} greedy -> {result[s]['wer']:.2f}, "
                  f"CER {100 * jiwer.cer(d['text'], d['greedy']):.2f} -> {result[s]['cer']:.2f}", flush=True)
        json.dump(result, open(ROOT / f"reports/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
