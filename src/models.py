"""Scratch Nepali ASR models. Both map log-mel frames to per-frame character log-probabilities (CTC)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def length_mask(lengths, max_len):
    """True where a frame is real, False where it is padding."""
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class ConvSubsample(nn.Module):
    """Two stride-2 convolutions: 10 ms frames in, 40 ms frames out."""

    def __init__(self, n_mels, channels, d_out):
        super().__init__()
        self.c1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.proj = nn.Linear(channels * ((n_mels + 3) // 4), d_out)

    def forward(self, x, lengths):  # x: (batch, time, mels)
        x = x.unsqueeze(1)
        for conv in (self.c1, self.c2):
            x = F.gelu(conv(x))
            lengths = (lengths + 1) // 2
            # Zero the padding so that results do not depend on what a clip is batched with.
            x = x * length_mask(lengths, x.size(2))[:, None, :, None]
        b, c, t, f = x.shape
        return self.proj(x.transpose(1, 2).reshape(b, t, c * f)), lengths


def reverse_padded(x, lengths):
    """Reverse each sequence in time, leaving its padding at the end."""
    t = torch.arange(x.size(1), device=x.device)[None, :]
    idx = torch.where(t < lengths[:, None], lengths[:, None] - 1 - t, t)
    return x.gather(1, idx[..., None].expand_as(x))


class BiGRU(nn.Module):
    """Bidirectional GRU layer whose backward pass starts at the last real frame, not in the padding."""

    def __init__(self, d_in, hidden):
        super().__init__()
        self.fwd = nn.GRU(d_in, hidden, batch_first=True)
        self.bwd = nn.GRU(d_in, hidden, batch_first=True)

    def forward(self, x, lengths):
        back = self.bwd(reverse_padded(x, lengths))[0]
        return torch.cat((self.fwd(x)[0], reverse_padded(back, lengths)), -1)


class ScratchV1(nn.Module):
    """Baseline: CNN + bidirectional GRU + CTC, in the style of DeepSpeech 2."""

    def __init__(self, vocab_size, n_mels=80, channels=32, hidden=384, layers=3, dropout=0.1):
        super().__init__()
        self.sub = ConvSubsample(n_mels, channels, hidden)
        self.rnn = nn.ModuleList(BiGRU(hidden if i == 0 else 2 * hidden, hidden) for i in range(layers))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(2 * hidden)
        self.head = nn.Linear(2 * hidden, vocab_size)

    def forward(self, x, lengths):
        x, lengths = self.sub(x, lengths)
        for layer in self.rnn:
            x = self.drop(layer(x, lengths))
        return self.head(self.norm(x)).log_softmax(-1), lengths


def rotary(x):
    """Rotary position encoding. x: (batch, heads, time, dim)."""
    t, d = x.size(2), x.size(3)
    freq = 10000 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class FeedForward(nn.Sequential):
    def __init__(self, d, dropout):
        super().__init__(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(dropout),
                         nn.Linear(4 * d, d), nn.Dropout(dropout))


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.norm, self.qkv, self.out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotary(q), rotary(k), v, attn_mask=mask[:, None, None, :],
                                           dropout_p=self.p if self.training else 0.0)
        return F.dropout(self.out(y.transpose(1, 2).reshape(b, t, d)), self.p, self.training)


class ConvModule(nn.Module):
    """Conformer convolution. LayerNorm replaces BatchNorm, which is skewed by padding and small batches."""

    def __init__(self, d, kernel, dropout):
        super().__init__()
        self.norm, self.up = nn.LayerNorm(d), nn.Linear(d, 2 * d)
        self.depth = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.mid, self.down, self.p = nn.LayerNorm(d), nn.Linear(d, d), dropout

    def forward(self, x, mask):
        x = F.glu(self.up(self.norm(x)), dim=-1) * mask[..., None]
        x = self.depth(x.transpose(1, 2)).transpose(1, 2)
        return F.dropout(self.down(F.silu(self.mid(x))), self.p, self.training)


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, kernel, dropout):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(d, dropout), FeedForward(d, dropout)
        self.att, self.conv = Attention(d, heads, dropout), ConvModule(d, kernel, dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x, mask)
        x = x + self.conv(x, mask)
        return self.norm(x + 0.5 * self.ff2(x))


class ScratchV2(nn.Module):
    """Conformer-CTC: attention for long context, convolution for local detail."""

    def __init__(self, vocab_size, n_mels=80, channels=32, d=192, layers=10, heads=4, kernel=15, dropout=0.1):
        super().__init__()
        self.sub = ConvSubsample(n_mels, channels, d)
        self.blocks = nn.ModuleList(ConformerBlock(d, heads, kernel, dropout) for _ in range(layers))
        self.head = nn.Linear(d, vocab_size)

    def forward(self, x, lengths):
        x, lengths = self.sub(x, lengths)
        mask = length_mask(lengths, x.size(1))
        for block in self.blocks:
            x = block(x, mask)
        return self.head(x).log_softmax(-1), lengths
