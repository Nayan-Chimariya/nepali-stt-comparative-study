"""Train a model, scratch or pretrained. Resumes by itself if models/NAME/last.pt exists.

uv run python src/train.py --name v1 --model v1 --hours 15
"""
import argparse
import itertools
import json
import math
import os
import time

import jiwer
import numpy as np
import torch
import torch.nn.functional as F

from data import ID2CHAR, VOCAB, Clips, LogMel, batches, encode, join_groups, load_split, spec_augment, speed_perturb
from finetuned import FineTuned, WavNorm
from models import ScratchV1, ScratchV2
from prep import ROOT, SR

MODELS = {"v1": ScratchV1, "v2": ScratchV2, "ft": FineTuned, "ft-lora": lambda v: FineTuned(v, lora=True)}


def front_end(kind):
    return WavNorm() if kind.startswith("ft") else LogMel()


def bucket(mel):
    """wav2vec 2.0 batches use whole-second lengths: with a new shape every batch, MPS memory use kept growing."""
    return 1 if isinstance(mel, WavNorm) else 0


def greedy(logp, lengths):
    """Best path decoding: merge repeats, drop blanks."""
    out = []
    for ids, n in zip(logp.argmax(-1).cpu().numpy(), lengths.tolist()):
        ids = ids[:n]
        keep = ids[np.r_[True, ids[1:] != ids[:-1]] & (ids != 0)]
        out.append(" ".join("".join(ID2CHAR[i] for i in keep).split()))
    return out


@torch.no_grad()
def predict(model, mel, df, dev, max_seconds=100):
    """Greedy transcripts, in the order of df."""
    model.eval()
    clips, hyp = Clips(df), [""] * len(df)
    for wav, n, _, idx in batches(clips, [[i] for i in range(len(df))], max_seconds, bucket=bucket(mel)):
        todo = [(wav, n, idx)]
        while todo:
            wav, n, idx = todo.pop()
            texts = None
            try:
                texts = greedy(*model(*mel(wav.to(dev), n.to(dev))))
            except RuntimeError as e:
                if "out of memory" not in str(e) or len(idx) == 1:
                    raise
            if texts is None:  # outside the except block, so the failed batch is already released
                torch.mps.empty_cache()
                h = len(idx) // 2
                todo += [(wav[:h], n[:h], idx[:h]), (wav[h:], n[h:], idx[h:])]
                continue
            for i, t in zip(idx, texts):
                hyp[i] = t
    return hyp


def batch_loss(model, mel, wav, n, texts, augment, rng):
    if augment:
        wav, n = speed_perturb(wav, n, rng)
    x, n = mel(wav, n)
    if augment and x.ndim == 3:  # wav2vec 2.0 applies its own masking
        x = spec_augment(x, n, rng)
    logp, m = model(x, n)
    y, k = encode(texts)
    return F.ctc_loss(logp.float().transpose(0, 1).cpu(), y, m.cpu(), k, zero_infinity=True)


def halves(batch):
    """Split a batch in two. A single clip is returned as it is."""
    wav, n, texts = batch
    h = len(texts) // 2
    if not h:
        return [batch]
    return [(wav[s], n[s], texts[s]) for s in (slice(0, h), slice(h, None))]


def accumulate(model, mel, group, dev, augment, rng):
    """Add the gradient of the mean loss over the batches in `group`. Returns their losses, or None if out of memory."""
    losses = []
    try:
        for parts in group:
            clips = sum(len(t) for _, _, t in parts)
            total = 0.0
            for wav, n, texts in parts:
                loss = batch_loss(model, mel, wav.to(dev), n.to(dev), texts, augment, rng)
                share = len(texts) / clips
                (loss * share / len(group)).backward()
                total += loss.item() * share
            losses.append(total)
        return losses
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
    return None


def scores(ref, hyp):
    return {"wer": 100 * jiwer.wer(ref, hyp), "cer": 100 * jiwer.cer(ref, hyp)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--train", default="train", help="split labels joined by +")
    p.add_argument("--hours", type=float, help="audio hours to use; default all")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch-seconds", type=float, default=100)
    p.add_argument("--accum", type=int, default=1, help="batches per optimizer step")
    p.add_argument("--augment", action="store_true", help="SpecAugment and speed perturbation")
    p.add_argument("--join", type=float, default=0, help="join clips up to this many seconds")
    p.add_argument("--augment-from", type=int, default=1, help="first epoch with augmentation")
    p.add_argument("--join-from", type=int, default=1, help="first epoch with joined clips; earlier ones use single clips")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--memory-gb", type=float, default=8, help="GPU memory cap")
    p.add_argument("--max-steps", type=int, help="stop early, for smoke tests")
    a = p.parse_args()

    out = ROOT / "models" / a.name
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps")
    torch.mps.set_per_process_memory_fraction(min(1.0, a.memory_gb * 2**30 / torch.mps.recommended_max_memory()))
    torch.manual_seed(a.seed)

    df = load_split(a.train)
    if a.hours:
        df = df.sample(frac=1, random_state=a.seed)
        df = df[df.samples.cumsum() <= a.hours * 3600 * SR].reset_index(drop=True)
    val = load_split("val").sample(1500, random_state=0).reset_index(drop=True)
    clips, mel = Clips(df), front_end(a.model).to(dev)
    model = MODELS[a.model](len(VOCAB)).to(dev)
    params = [q for q in model.parameters() if q.requires_grad]
    print(f"{sum(q.numel() for q in params)/1e6:.1f}M of {sum(q.numel() for q in model.parameters())/1e6:.1f}M trained", flush=True)
    decay = [q for q in params if q.ndim > 1]
    rest = [q for q in params if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98))
    per_epoch = math.ceil(df.samples.sum() / SR / (0.93 * a.batch_seconds))  # estimate, only shapes the schedule
    total, warm = a.epochs * per_epoch, min(1000, a.epochs * per_epoch // 10)

    step, start, best, log, pending = 0, 0, float("inf"), [], None
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        assert all(getattr(a, k) == v for k, v in c["args"].items()), f"settings differ from the saved run: {c['args']}"
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        step, start, best, log = c["step"], c["epoch"], c["best"], c["log"]
        if len(log) < start:  # stopped between training and validation: only validate this epoch
            pending = c["pending"]
            start -= 1
        print("resumed after epoch", start, flush=True)
    print(f"{a.name}: {len(df)} clips, {df.samples.sum()/SR/3600:.1f} h, about {per_epoch} steps per epoch", flush=True)

    def save(epoch, pending=None):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "args": vars(a), "step": step,
                    "epoch": epoch, "best": best, "log": log, "pending": pending}, out / "last.tmp")
        os.replace(out / "last.tmp", out / "last.pt")  # a crash while saving cannot corrupt the checkpoint

    def train_epoch(epoch):
        nonlocal step
        rng = np.random.default_rng([a.seed, epoch])
        model.train()
        t0, losses, skipped, split = time.time(), [], 0, 0
        stream = ((w, n, t) for w, n, t, _ in batches(clips, join_groups(df, rng, a.join if epoch + 1 >= a.join_from else 0), a.batch_seconds, rng,
                                                      bucket=bucket(mel)))
        while group := [[b] for b in itertools.islice(stream, a.accum)]:
            frac = min(1.0, max(0, step - warm) / max(1, total - warm))
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / warm) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * frac)))
            for attempt in range(4):  # out of memory: start this update again with batches half the size
                done = accumulate(model, mel, group, dev, a.augment and epoch + 1 >= a.augment_from, rng)
                if done is not None:
                    break
                opt.zero_grad()
                torch.mps.empty_cache()
                split += attempt == 0
                group = [[h for b in parts for h in halves(b)] for parts in group]
            if done is None:
                skipped += len(group)
                continue
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(norm):
                opt.step()
            else:
                skipped += len(group)
            opt.zero_grad()
            losses += done
            before, step = step, step + len(group)
            if step // 200 > before // 200:
                print(f"  step {step} loss {np.mean(losses[-200:]):.3f} {(time.time()-t0)/len(losses):.2f} s/step "
                      f"split {split} skipped {skipped}", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        return {"loss": float(np.mean(losses)), "minutes": (time.time() - t0) / 60, "split": split, "skipped": skipped,
                "peak_gb": torch.mps.driver_allocated_memory() / 2**30}  # cache included, so close to the peak

    for epoch in range(start, a.epochs):
        if pending is None:
            pending = train_epoch(epoch)
            torch.mps.empty_cache()
            save(epoch + 1, pending)
        hyp = predict(model, mel, val, dev, a.batch_seconds)
        torch.mps.empty_cache()
        r = {"epoch": epoch + 1, "loss": pending["loss"], **scores(val.text.tolist(), hyp), **pending}
        pending = None
        log.append(r)
        print(" ".join(f"{k} {v:.3g}" for k, v in r.items()), "|", val.text[0], "->", hyp[0], flush=True)
        json.dump({"args": vars(a), "log": log}, open(out / "log.json", "w"), indent=1)
        if r["wer"] < best:
            best = r["wer"]
            torch.save({"model": model.state_dict(), "args": vars(a), "vocab": VOCAB}, out / "best.pt")
        save(epoch + 1)
        if a.max_steps and step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
