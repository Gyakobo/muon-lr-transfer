"""python -m pytest tests -q   (or: python tests/test_muon.py)"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from muon import Muon, zeropower_via_newtonschulz  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


def test_newton_schulz_orthogonalises():
    torch.manual_seed(0)
    for shape in [(64, 64), (64, 256), (256, 64)]:
        O = zeropower_via_newtonschulz(torch.randn(*shape), dtype=torch.float32)
        sv = torch.linalg.svdvals(O)
        # the tuned quintic pushes singular values into roughly (0.5, 1.5), not exactly 1; a square
        # Gaussian matrix has a few near-zero ones that 5 steps cannot lift, so check the bulk
        assert sv.max() < 1.6, (shape, sv.max())
        assert (sv > 0.5).float().mean() > 0.9, (shape, (sv > 0.5).float().mean())


def test_matches_torch_muon():
    if not hasattr(torch.optim, "Muon"):
        return  # older PyTorch: nothing to compare against
    for rule in ("match_rms_adamw", "original"):
        torch.manual_seed(0)
        w1 = torch.nn.Parameter(torch.randn(48, 96))
        w2 = torch.nn.Parameter(w1.detach().clone())
        o1 = Muon([w1], lr=0.01, weight_decay=0.1, adjust_lr_fn=rule, ns_dtype=torch.bfloat16)
        o2 = torch.optim.Muon([w2], lr=0.01, weight_decay=0.1, adjust_lr_fn=rule)
        for _ in range(5):
            g = torch.randn(48, 96)
            w1.grad, w2.grad = g.clone(), g.clone()
            o1.step()
            o2.step()
        assert torch.allclose(w1, w2, atol=1e-6), (rule, (w1 - w2).abs().max())


def test_rms_matched_update_scale():
    """Moonshot's rule should give an update RMS near 0.2 * lr for a square-ish matrix."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(256, 1024))
    opt = Muon([w], lr=1.0, weight_decay=0.0, adjust_lr_fn="match_rms_adamw", ns_dtype=torch.float32)
    w.grad = torch.randn_like(w)
    opt.step()
    rms = w.detach().pow(2).mean().sqrt().item()
    assert 0.1 < rms < 0.3, rms


def test_param_groups_cover_everything_once():
    m = GPT(GPTConfig(width=128, n_layer=2, seq_len=32))
    hidden, embed, gains = m.param_groups()
    ids = [id(p) for p in hidden + embed + gains]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    assert all(p.ndim == 2 for p in hidden) and len(hidden) == 2 * 6  # q,k,v,proj,fc,proj per layer
    assert m.lm_head.weight is m.wte.weight


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
