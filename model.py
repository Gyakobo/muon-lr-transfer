"""Small GPT (nanoGPT-style) in standard parameterisation.

Width varies; depth and head dimension are fixed. Q, K and V are separate matrices so
that Muon orthogonalises each one independently. Initialisation is fixed-std (0.02) for
all widths, i.e. standard parameterisation (SP), not muP: the study asks how far the
optimal learning rate drifts under the setup most people actually use.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # GPT-2 vocab padded to a multiple of 64
    seq_len: int = 512
    n_layer: int = 6
    width: int = 256
    head_dim: int = 64

    @property
    def n_head(self) -> int:
        assert self.width % self.head_dim == 0
        return self.width // self.head_dim


class Attention(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.nh, self.hd = c.n_head, c.head_dim
        self.q = nn.Linear(c.width, c.width, bias=False)
        self.k = nn.Linear(c.width, c.width, bias=False)
        self.v = nn.Linear(c.width, c.width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (m(x).view(B, T, self.nh, self.hd).transpose(1, 2) for m in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(c.width, 4 * c.width, bias=False)
        self.proj = nn.Linear(4 * c.width, c.width, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.width, bias=False)
        self.attn = Attention(c)
        self.ln2 = nn.LayerNorm(c.width, bias=False)
        self.mlp = MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.cfg = c
        self.wte = nn.Embedding(c.vocab_size, c.width)
        self.wpe = nn.Embedding(c.seq_len, c.width)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.width, bias=False)
        self.lm_head = nn.Linear(c.width, c.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):  # residual projections, GPT-2 style
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))

    def param_groups(self):
        """Split parameters into hidden matrices, embeddings and gains."""
        hidden, embed, gains = [], [], []
        for name, p in self.named_parameters():  # tied lm_head is yielded once, as wte
            if name.startswith(("wte", "wpe")):
                embed.append(p)
            elif p.ndim == 2:
                hidden.append(p)
            else:
                gains.append(p)
        return hidden, embed, gains

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel() + self.wpe.weight.numel()
        return n
