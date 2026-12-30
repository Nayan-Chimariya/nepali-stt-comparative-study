"""Whisper on the Mac: score it before fine-tuning, or train LoRA layers and score that. Resumes by itself.

uv run python src/whisper_lora.py --name whisper-small                 # before fine-tuning
uv run python src/whisper_lora.py --name whisper-small-lora --lora     # same 15 h and LoRA settings as colab/whisper_medium_colab.ipynb
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import WhisperForConditionalGeneration, WhisperProcessor, logging

from data import Clips, join_groups, load_split
from prep import ROOT, SR, clean_text
from train import scores

logging.set_verbosity_error()
logging.disable_progress_bar()
LONGEST = 28  # seconds; Whisper sees at most 30

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--lora", action="store_true")
p.add_argument("--base", default="openai/whisper-small")
p.add_argument("--hours", type=float, default=15)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--batch", type=int, default=4, help="30 s windows per batch")
p.add_argument("--accum", type=int, default=4, help="batches per optimizer step; batch x accum is 16 as on Colab")
p.add_argument("--score-batch", type=int, default=16, help="windows per batch when transcribing")
p.add_argument("--memory-gb", type=float, default=8, help="GPU memory cap")
p.add_argument("--save-minutes", type=float, default=10)
p.add_argument("--max-batches", type=int, help="stop after this many batches and skip scoring, for speed tests")
p.add_argument("--limit", type=int, help="score this many clips per set and save no transcripts, for tests")
a = p.parse_args()
KEEP = ("base", "hours", "epochs", "lr", "rank", "batch", "accum")
settings = {k: getattr(a, k) for k in KEEP}
out, dev = ROOT / "models" / a.name, torch.device("mps")
torch.mps.set_per_process_memory_fraction(min(1.0, a.memory_gb * 2**30 / torch.mps.recommended_max_memory()))
processor = WhisperProcessor.from_pretrained(a.base, language="nepali", task="transcribe")
tok, extract = processor.tokenizer, processor.feature_extractor


def build():
    torch.manual_seed(0)
    net = WhisperForConditionalGeneration.from_pretrained(a.base, dtype=torch.float32).to(dev)
    if not a.lora:
        return net
    net.gradient_checkpointing_enable({"use_reentrant": False})
    return get_peft_model(net, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))


def features(xs):
    return extract(xs, sampling_rate=SR, return_tensors="pt").input_features


def pieces(x):
    """Cut audio over 28 s at its quietest point."""
    done = []
    while len(x) > LONGEST * SR:
        start = (LONGEST - 8) * SR
        e = np.convolve(x[start: LONGEST * SR] ** 2, np.ones(3200) / 3200, "valid")
        cut = start + int(e.argmin()) + 1600
        done.append(x[:cut])
        x = x[cut:]
    return done + [x]


@torch.no_grad()
def transcribe(net, df, batch=a.score_batch):
    """Greedy transcripts, in the order of df."""
    net.eval()
    clips, found = Clips(df), {}
    parts = [(len(q), k, j) for k in range(len(df)) for j, q in enumerate(pieces(clips.audio(k)))]
    parts.sort()
    for s in range(0, len(parts), batch):
        now = parts[s: s + batch]
        cap = min(440, int(30 + 20 * now[-1][0] / SR))  # normal speech needs about 8 tokens per second
        ids = net.generate(input_features=features([pieces(clips.audio(k))[j] for _, k, j in now]).to(dev), language="ne",
                           task="transcribe", max_new_tokens=cap, num_beams=1, do_sample=False)
        for (_, k, j), t in zip(now, tok.batch_decode(ids, skip_special_tokens=True)):
            found.setdefault(k, {})[j] = t
    torch.mps.empty_cache()
    return [clean_text(" ".join(t for _, t in sorted(found[k].items()))) for k in range(len(df))]


def gradients(net, params, x, y):
    """Loss and gradients of one batch, or None if out of memory. Leaves .grad alone, so a failed try adds nothing."""
    try:
        loss = net(input_features=x.to(dev), labels=y.to(dev), use_cache=False).loss
        return loss.item(), torch.autograd.grad(loss, params)
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
    return None


def add_gradients(net, params, x, y, weight, retry=True):
    """Add the batch's gradient times weight to .grad. Out of memory: clear the cache and try again, then in halves.
    Returns the mean loss and whether the batch was split."""
    got = gradients(net, params, x, y)
    if got is None:  # outside the except block, so the failed batch is already released
        torch.mps.empty_cache()
        if retry:
            return add_gradients(net, params, x, y, weight, retry=False)
        h = len(x) // 2
        assert h, "a single window does not fit in memory"
        total, tokens = 0.0, (y != -100).sum().item()
        for part in (slice(None, h), slice(h, None)):
            share = (y[part] != -100).sum().item() / tokens  # the loss is a mean over tokens
            total += share * add_gradients(net, params, x[part], y[part], weight * share, retry=False)[0]
        return total, True
    loss, grads = got
    for q, g in zip(params, grads):
        q.grad = g * weight if q.grad is None else q.grad.add_(g, alpha=weight)
    return loss, False


def fit(net):
    out.mkdir(parents=True, exist_ok=True)
    df = load_split("train").sample(frac=1, random_state=0)  # the same 15 h as f2-full and f2-lora
    df = df[df.samples.cumsum() <= a.hours * 3600 * SR].reset_index(drop=True)
    val = load_split("val").sample(1500, random_state=0).head(a.limit or 300).reset_index(drop=True)
    clips = Clips(df)
    params = [q for q in net.parameters() if q.requires_grad]
    print(f"{sum(q.numel() for q in params)/1e6:.1f}M of {sum(q.numel() for q in net.parameters())/1e6:.1f}M trained, "
          f"{len(df)} clips, {df.samples.sum()/SR/3600:.1f} h", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    s = dict(epoch=0, batch=0, step=0, minutes=0.0, losses=[], log=[], skipped=0, split=0, peak=0.0)
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert c["settings"] == settings, f"settings differ from the saved run: {c['settings']}"
        set_peft_model_state_dict(net, c["lora"])
        opt.load_state_dict(c["opt"])
        s = {"split": 0, **c["state"]}
        print(f"resumed at epoch {s['epoch'] + 1}, batch {s['batch']}", flush=True)

    def save():
        torch.save(dict(lora=get_peft_model_state_dict(net), opt=opt.state_dict(), state=s, settings=settings), out / "last.tmp")
        os.replace(out / "last.tmp", out / "last.pt")

    def plan(epoch):
        rng = np.random.default_rng([0, epoch])
        g = join_groups(df, rng, LONGEST)
        rng.shuffle(g)
        return [g[i: i + a.batch] for i in range(0, len(g), a.batch)]

    updates = a.epochs * math.ceil(len(plan(0)) / a.accum)  # shapes the schedule
    while s["epoch"] < a.epochs or len(s["log"]) < s["epoch"]:
        if len(s["log"]) == s["epoch"]:  # otherwise it stopped during validation: only validate
            todo, net_start, saved, first = plan(s["epoch"]), time.time(), time.time(), s["batch"]
            before = s["minutes"]
            net.train()
            for group in todo[first:]:
                xs, texts = zip(*(clips.example(g) for g in group))
                y = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok(t).input_ids[1:]) for t in texts], batch_first=True,
                                                    padding_value=-100)  # the model adds the start token itself
                assert y.size(1) < 448, "text is too long for Whisper"
                loss, split = add_gradients(net, params, features(list(xs)), y, 1 / a.accum)
                s["losses"].append(loss)
                s["split"] += split
                s["batch"] += 1
                last = s["batch"] == len(todo)
                if s["batch"] % a.accum == 0 or last:
                    f = min(1, s["step"] / updates)
                    for g in opt.param_groups:
                        g["lr"] = a.lr * min(1, (s["step"] + 1) / (0.1 * updates)) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * f)))
                    if torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)):
                        opt.step()
                    else:
                        s["skipped"] += 1
                    opt.zero_grad()
                    s["step"] += 1
                    s["minutes"] = before + (time.time() - net_start) / 60
                    s["peak"] = max(s["peak"], torch.mps.driver_allocated_memory() / 2**30)
                    if time.time() - saved > a.save_minutes * 60 and not last:
                        save()
                        saved = time.time()
                done = s["batch"] - first
                if done == 20 or done % 100 == 0:
                    each = (time.time() - net_start) / done
                    left = each * (len(todo) - s["batch"] + (a.epochs - 1 - s["epoch"]) * len(todo)) / 3600
                    print(f"  epoch {s['epoch'] + 1} batch {s['batch']}/{len(todo)} loss {np.mean(s['losses'][-50:]):.3f} {each:.2f} s/batch, "
                          f"about {left:.1f} h of training left, {s['peak']:.1f} GB, split {s['split']}, skipped {s['skipped']}", flush=True)
                if a.max_batches and done >= a.max_batches:
                    save()
                    return False
            s["epoch"] += 1
            s["epoch_batches"], s["batch"] = len(todo), 0
            torch.mps.empty_cache()
            save()  # before validation, so a crash there loses nothing
        hyp = transcribe(net, val)
        spent = s["minutes"] - sum(r["minutes"] for r in s["log"])
        r = dict(epoch=s["epoch"], loss=float(np.mean(s["losses"][-s["epoch_batches"]:])), **scores(val.text.tolist(), hyp),
                 minutes=spent, split=s["split"], skipped=s["skipped"], peak_gb=s["peak"])
        s["log"].append(r)
        print(" ".join(f"{k} {v:.3g}" for k, v in r.items()), "|", val.text[0], "->", hyp[0], flush=True)
        json.dump({"args": {**vars(a), "model": "whisper"}, "log": s["log"], "losses": s["losses"]}, open(out / "log.json", "w"), indent=1)
        save()
    return True


net = build()
if a.lora and not fit(net):
    raise SystemExit
for part in ("test", "fleurs"):
    path = ROOT / "reports/predictions" / f"{a.name}__{part}.parquet"
    if path.exists() and not a.limit:
        print(part, "already scored")
        continue
    d, t0 = load_split(part), time.time()
    if a.limit:
        d = d.sample(a.limit, random_state=0).reset_index(drop=True)
    d = d.assign(hyp=transcribe(net, d))
    if not a.limit:
        d.drop(columns=["file", "row", "offset"], errors="ignore").to_parquet(path)
    print(a.name, part, len(d), {k: round(v, 2) for k, v in scores(d.text.tolist(), d.hyp.tolist()).items()},
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
