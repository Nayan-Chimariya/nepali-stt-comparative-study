"""Nayan's trained models as ready-made transcribers. Each one is called like the classes in speech_models.py:

    from nayan_models import CTCTranscriber, WhisperAdapterTranscriber
    model = CTCTranscriber("ft-clean")     # or "v1", "v2"; add lm=True for the 3-gram language model
    text = model(audio)                    # float32 numpy array, 16 kHz, mono

It uses the code in src/, so keep this file anywhere inside the project folder.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
FILES = ROOT / "models/nayan"
SR = 16_000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
# Language model weights (alpha, beta, unknown word), chosen on full sentences from the FLEURS dev set
LM_WEIGHTS = {"v1": (0.15, 5.75, -4.0), "v2": (0.3, 3.875, -1.0), "ft-clean": (0.15, 3.5, -4.0)}


def pieces(x, longest):
    """Cut long audio at the quietest point near each limit."""
    out = []
    while len(x) > longest * SR:
        a, b = int((longest - 5) * SR), longest * SR
        cut = a + int(np.convolve(x[a:b] ** 2, np.ones(3200) / 3200, "valid").argmin()) + 1600
        out.append(x[:cut])
        x = x[cut:]
    return [*out, x]


class CTCTranscriber:
    """v1 (CNN-BiGRU), v2 (Conformer) or ft-clean (wav2vec 2.0, full fine-tuning), all trained on 85 h."""

    def __init__(self, name, lm=False):
        from data import VOCAB
        from train import MODELS, front_end, greedy
        c = torch.load(FILES / name / "best.pt", map_location="cpu", weights_only=True)
        assert c["vocab"] == VOCAB, "data/vocab.json does not belong to this model"
        self.name, self.greedy = name, greedy
        self.model = MODELS[c["args"]["model"]](len(VOCAB))
        self.model.load_state_dict(c["model"])
        self.model.to(DEVICE).eval()
        self.front = front_end(c["args"]["model"]).to(DEVICE)
        self.lm = None
        if lm:
            import kenlm
            self.lm = kenlm.Model(str(FILES / "lm/wiki.bin"))

    @torch.no_grad()
    def __call__(self, x):
        text = []
        for part in pieces(np.asarray(x, dtype=np.float32), 15):
            wav, n = torch.from_numpy(part.copy())[None].to(DEVICE), torch.tensor([len(part)], device=DEVICE)
            logp, m = self.model(*self.front(wav, n))
            if self.lm is None:
                text += self.greedy(logp, m)
            else:
                from decode_lm import beam_search
                text.append(beam_search(logp[0, : int(m[0])].float().cpu().numpy(), self.lm, *LM_WEIGHTS[self.name]))
        return " ".join(" ".join(text).split())


class WhisperAdapterTranscriber:
    """whisper-small-lora, whisper-medium-lora or whisper-medium-qlora, all trained on 15 h."""

    def __init__(self, name):
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        c = torch.load(FILES / name / "adapter.pt", map_location="cpu", weights_only=True)
        self.processor = WhisperProcessor.from_pretrained(c["base"], language="nepali", task="transcribe")
        net = WhisperForConditionalGeneration.from_pretrained(c["base"], dtype=torch.float32)
        net = get_peft_model(net, LoraConfig(r=c["rank"], lora_alpha=2 * c["rank"], target_modules=["q_proj", "v_proj"]))
        problem = set_peft_model_state_dict(net, c["lora"])
        assert not problem.unexpected_keys, problem.unexpected_keys[:3]
        self.model = net.merge_and_unload().to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, x):
        from prep import clean_text
        text = []
        for part in pieces(np.asarray(x, dtype=np.float32), 28):
            f = self.processor.feature_extractor([part], sampling_rate=SR, return_tensors="pt").input_features.to(DEVICE)
            ids = self.model.generate(input_features=f, language="ne", task="transcribe", num_beams=1, do_sample=False,
                                      max_new_tokens=min(440, int(30 + 20 * len(part) / SR)))
            text += self.processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return clean_text(" ".join(text))
