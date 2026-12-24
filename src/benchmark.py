"""Time one training setup on random data of realistic shape: python src/benchmark.py NAME

Reports hours of audio trained per wall-clock hour, and peak Metal memory. Run one at a time.
"""
import sys
import time

import torch
import torch.nn.functional as F

from models import ScratchV1, ScratchV2

BATCH, SECONDS, VOCAB, LABELS = 16, 3.2, 80, 18
WARMUP, STEPS = 3, 12
BUDGET_GB = 8

dev = torch.device("mps")
torch.mps.set_per_process_memory_fraction(
    min(1.0, BUDGET_GB * 2**30 / torch.mps.recommended_max_memory()))
torch.manual_seed(0)
name = sys.argv[1]
labels = torch.randint(5, VOCAB, (BATCH, LABELS))
label_len = torch.full((BATCH,), LABELS)


def ctc(logp, lengths):
    # CTC runs on the CPU, where it is well tested.
    return F.ctc_loss(logp.float().transpose(0, 1).cpu(), labels, lengths.cpu(), label_len, zero_infinity=True)


if name in ("v1", "v2"):
    model = (ScratchV1 if name == "v1" else ScratchV2)(VOCAB).to(dev)
    frames = int(SECONDS * 100)
    x, n = torch.randn(BATCH, frames, 80, device=dev), torch.full((BATCH,), frames, device=dev)
    step = lambda: ctc(*model(x, n))
elif name == "w2v2":
    # Same size as IndicWav2Vec base; random weights are enough to measure speed.
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
    model = Wav2Vec2ForCTC(Wav2Vec2Config(vocab_size=VOCAB)).to(dev)
    model.freeze_feature_encoder()
    x = torch.randn(BATCH, int(SECONDS * 16000), device=dev)

    def step():
        logp = model(x).logits.log_softmax(-1)
        return ctc(logp, torch.full((BATCH,), logp.size(1)))
elif name == "whisper-lora":
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    cfg = WhisperConfig(vocab_size=51865, d_model=768, encoder_layers=12, decoder_layers=12,
                        encoder_attention_heads=12, decoder_attention_heads=12,
                        encoder_ffn_dim=3072, decoder_ffn_dim=3072)
    model = get_peft_model(WhisperForConditionalGeneration(cfg),
                           LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"])).to(dev)
    x = torch.randn(BATCH, 80, 3000, device=dev)  # Whisper always pads to 30 s
    y = torch.randint(5, 50000, (BATCH, 40), device=dev)
    step = lambda: model(input_features=x, labels=y).loss
else:
    sys.exit(f"unknown setup: {name}")

model.train()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4)
peak = 0
for i in range(WARMUP + STEPS):
    if i == WARMUP:
        torch.mps.synchronize()
        start = time.time()
    opt.zero_grad()
    loss = step()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    peak = max(peak, torch.mps.driver_allocated_memory())
torch.mps.synchronize()
sec = (time.time() - start) / STEPS
total = sum(p.numel() for p in model.parameters())
print(f"{name}: {total/1e6:.1f}M params ({sum(p.numel() for p in params)/1e6:.1f}M trained), "
      f"{sec:.2f} s/step, {BATCH*SECONDS/sec:.0f} audio-h per hour, peak {peak/2**30:.1f} GB, loss {loss.item():.2f}")
