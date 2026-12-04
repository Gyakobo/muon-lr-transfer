"""Standalone Muon optimizer (Jordan et al., 2024), numerically matching torch.optim.Muon.

Muon is applied only to 2-D hidden weight matrices. Embeddings, the (tied) output head
and normalisation gains are trained with AdamW (see train.py).

Two update-scale rules are supported:
  * "match_rms_adamw" (Moonshot / Liu et al., 2025): lr_eff = lr * 0.2 * sqrt(max(A, B)).
    Intended to give an update RMS close to AdamW's, so AdamW's lr and weight decay can be reused.
  * "original" (Keller Jordan's reference): lr_eff = lr * sqrt(max(1, A / B)).
"""
import math

import torch
from torch import Tensor

NS_COEFFS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def zeropower_via_newtonschulz(G: Tensor, steps: int = 5, eps: float = 1e-7,
                               dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Approximate orthogonalisation U S' V^T of a 2-D matrix with a quintic Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = NS_COEFFS
    X = G.to(dtype=dtype, copy=True)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X.div_(X.norm().clamp(min=eps))  # spectral norm <= Frobenius norm <= 1
    for _ in range(steps):
        A = X @ X.T
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a)
    if transposed:
        X = X.T
    return X


def adjust_lr(lr: float, rule: str, shape) -> float:
    A, B = shape[:2]
    if rule == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(A, B))
    if rule == "original":
        return lr * math.sqrt(max(1, A / B))
    raise ValueError(f"unknown Muon lr rule: {rule}")


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True,
                 ns_steps=5, eps=1e-7, adjust_lr_fn="match_rms_adamw", ns_dtype=torch.bfloat16):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, eps=eps, adjust_lr_fn=adjust_lr_fn)
        super().__init__(params, defaults)
        self.ns_dtype = ns_dtype
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError("Muon only handles 2-D parameters")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, mu = group["lr"], group["weight_decay"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - mu)
                update = g.lerp(buf, mu) if group["nesterov"] else buf
                O = zeropower_via_newtonschulz(update, group["ns_steps"], group["eps"], self.ns_dtype)
                p.mul_(1 - lr * wd)  # decoupled weight decay
                p.add_(O.to(p.dtype), alpha=-adjust_lr(lr, group["adjust_lr_fn"], p.shape))
        return loss
