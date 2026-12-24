"""Checks that a clip's output does not depend on padding, on CPU and on Metal."""
import torch

from models import ScratchV1, ScratchV2

for dev in ("cpu", "mps"):
    for Model in (ScratchV1, ScratchV2):
        torch.manual_seed(0)
        m, x = Model(80).to(dev).eval(), torch.randn(2, 320, 80, device=dev)
        with torch.no_grad():
            a, _ = m(x, torch.tensor([320, 200], device=dev))
            b, n = m(x[1:, :200], torch.tensor([200], device=dev))
        diff = (a[1, :n[0]] - b[0]).abs().max().item()
        print(dev, Model.__name__, f"{sum(p.numel() for p in m.parameters())/1e6:.2f}M", f"padding effect {diff:.1e}")
        assert diff < 1e-3
