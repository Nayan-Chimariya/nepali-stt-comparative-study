"""Pretrained Indic wav2vec 2.0 with a CTC head over our character vocabulary."""
import torch
import torch.nn as nn
from transformers import Wav2Vec2ForCTC

from data import VOCAB

BASE = "Harveenchadha/hindi_base_wav2vec2"


class FineTuned(nn.Module):
    def __init__(self, vocab_size, lora=False, base=BASE):
        super().__init__()
        from huggingface_hub import hf_hub_download
        import json
        self.net = Wav2Vec2ForCTC.from_pretrained(
            base, attn_implementation="sdpa", layerdrop=0.0, apply_spec_augment=True,
            mask_time_prob=0.05, mask_time_length=10, mask_feature_prob=0.0)
        # Keep the Hindi model's output weights for the characters both languages share.
        old, old_vocab = self.net.lm_head, json.load(open(hf_hub_download(base, "vocab.json"), encoding="utf8"))
        new, self.reused = nn.Linear(old.in_features, vocab_size), 0
        with torch.no_grad():
            for ch, i in VOCAB.items():
                j = {"<blank>": self.net.config.pad_token_id, " ": old_vocab.get("|")}.get(ch, old_vocab.get(ch))
                if j is not None:
                    new.weight[i], new.bias[i] = old.weight[j], old.bias[j]
                    self.reused += 1
        self.net.lm_head = new
        self.net.config.vocab_size = vocab_size
        self.net.freeze_feature_encoder()
        if lora:
            from peft import LoraConfig, get_peft_model
            self.net = get_peft_model(self.net, LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], modules_to_save=["lm_head"]))

    def forward(self, wav, lengths):
        # This checkpoint was trained on zero-padded audio without an attention mask.
        logits = self.net(wav).logits
        return logits.log_softmax(-1), self.net._get_feat_extract_output_lengths(lengths).clamp(max=logits.size(1))


class WavNorm(nn.Module):
    """Zero mean and unit variance per example, over real samples only."""

    def forward(self, wav, n):
        mask = torch.arange(wav.size(1), device=wav.device)[None] < n[:, None]
        mean = (wav * mask).sum(1, keepdim=True) / n[:, None]
        var = ((wav - mean) ** 2 * mask).sum(1, keepdim=True) / n[:, None]
        return (wav - mean) / (var + 1e-7).sqrt() * mask, n
