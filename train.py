"""Train one model and write results/<run_id>.json.

Usage:
  python train.py --cfg '{"opt": "muon", "width": 256, "lr": 0.002}'
  python train.py --config configs/0_smoke.yaml   # first run of that grid (debugging)

Optimiser arms ("opt"):
  adamw        AdamW on every parameter.
  muon         Muon (Moonshot "match_rms_adamw" scale) on hidden matrices, AdamW on embeddings
               and gains. Both use the same lr, as Moonshot's rule intends.
  muon_keller  Muon (Keller's "original" scale) on hidden matrices; AdamW parts use adamw_lr.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch

from model import GPT, GPTConfig
from muon import Muon

DEFAULTS = dict(
    opt="adamw", width=256, n_layer=6, head_dim=64, seq_len=512,
    batch_size=32, grad_accum=1, tokens=50_000_000,
    lr=1e-3, adamw_lr=None,  # adamw_lr: lr for the AdamW part of Muon runs (None -> lr)
    warmup_frac=0.05, min_lr_frac=0.1,  # linear warm-up, then cosine to min_lr_frac * lr
    weight_decay=0.1, beta1=0.9, beta2=0.95, adam_eps=1e-8,
    muon_momentum=0.95, ns_steps=5, grad_clip=1.0,
    eval_interval=250, eval_batches=40, log_update_rms=True,
    seed=0, data_dir="data/tinystories", out_dir="results",
    compile=True, device="auto", run_id=None,
)


def run_id_of(cfg):
    return cfg.get("run_id") or f"{cfg['opt']}_w{cfg['width']}_lr{cfg['lr']:.3e}_s{cfg['seed']}"


# Where to look for an existing TinyStories tokenisation (GPT-2 BPE, uint16, EOT between stories)
# when data_dir has none: $MUON_DATA_DIR, then the sibling repos that already made one.
DATA_FALLBACKS = [os.environ.get("MUON_DATA_DIR", ""), "../wsd-replication/data", "../loss-curve-laws/data"]


def resolve_data_dir(data_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    for d in [data_dir] + DATA_FALLBACKS:
        if not d:
            continue
        d = d if os.path.isabs(d) else os.path.join(here, d)
        if all(os.path.exists(os.path.join(d, f"{s}.bin")) for s in ("train", "val")):
            return os.path.normpath(d)
    raise FileNotFoundError(f"no train.bin/val.bin in {data_dir} or {DATA_FALLBACKS}: "
                            "set MUON_DATA_DIR or run prepare_data.py")


class Batches:
    def __init__(self, data_dir, seq_len, batch_size, device, seed):
        data_dir = resolve_data_dir(data_dir)
        print(f"[data] {data_dir}")
        self.paths = {s: os.path.join(data_dir, f"{s}.bin") for s in ("train", "val")}
        self.T, self.B, self.device = seq_len, batch_size, device
        self.rng = np.random.default_rng(seed)

    def _mm(self, split):  # re-open each call to avoid the np.memmap memory leak
        return np.memmap(self.paths[split], dtype=np.uint16, mode="r")

    def _make(self, data, ix):
        x = torch.from_numpy(np.stack([data[i:i + self.T].astype(np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + self.T].astype(np.int64) for i in ix]))
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x.to(self.device), y.to(self.device)

    def train(self):
        data = self._mm("train")
        return self._make(data, self.rng.integers(0, len(data) - self.T - 1, self.B))

    def val_set(self, n_batches):
        """Fixed validation batches, identical for every run."""
        data = self._mm("val")
        rng = np.random.default_rng(1234)
        return [self._make(data, rng.integers(0, len(data) - self.T - 1, self.B)) for _ in range(n_batches)]


def lr_mult(step, total, warmup, min_frac):
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog))


def build_optimizers(model, cfg, ns_dtype):
    hidden, embed, gains = model.param_groups()
    wd, betas = cfg["weight_decay"], (cfg["beta1"], cfg["beta2"])
    if cfg["opt"] == "adamw":
        groups = [dict(params=hidden + embed, weight_decay=wd, base_lr=cfg["lr"]),
                  dict(params=gains, weight_decay=0.0, base_lr=cfg["lr"])]
        return [torch.optim.AdamW(groups, lr=cfg["lr"], betas=betas, eps=cfg["adam_eps"])]
    rule = {"muon": "match_rms_adamw", "muon_keller": "original"}[cfg["opt"]]
    if cfg["opt"] == "muon_keller" and cfg["adamw_lr"] is None:
        raise ValueError("muon_keller needs adamw_lr (its lr is on a different scale from AdamW's)")
    alr = cfg["adamw_lr"] if cfg["adamw_lr"] is not None else cfg["lr"]
    muon = Muon([dict(params=hidden, base_lr=cfg["lr"])], lr=cfg["lr"], weight_decay=wd,
                momentum=cfg["muon_momentum"], ns_steps=cfg["ns_steps"], adjust_lr_fn=rule,
                ns_dtype=ns_dtype)
    adam = torch.optim.AdamW([dict(params=embed, weight_decay=wd, base_lr=alr),
                              dict(params=gains, weight_decay=0.0, base_lr=alr)],
                             lr=alr, betas=betas, eps=cfg["adam_eps"])
    return [muon, adam]


@torch.no_grad()
def evaluate(model, val, ctx):
    model.eval()
    losses = []
    for x, y in val:
        with ctx:
            losses.append(model(x, y).item())
    model.train()
    return float(np.mean(losses))


def main(cfg):
    cfg = {**DEFAULTS, **cfg}
    rid = run_id_of(cfg)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    out_path = os.path.join(cfg["out_dir"], f"{rid}.json")
    if os.path.exists(out_path):
        print(f"[skip] {rid} already done")
        return

    device = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        ns_dtype = torch.bfloat16
    else:
        from contextlib import nullcontext
        ctx, ns_dtype = nullcontext(), torch.float32

    mcfg = GPTConfig(seq_len=cfg["seq_len"], n_layer=cfg["n_layer"], width=cfg["width"], head_dim=cfg["head_dim"])
    model = GPT(mcfg).to(device)
    n_params, n_nonemb = model.num_params(False), model.num_params(True)
    opts = build_optimizers(model, cfg, ns_dtype)
    hidden = model.param_groups()[0]
    use_compile = cfg["compile"] and device == "cuda"
    if use_compile and not (os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")):
        # torch.compile -> Triton needs a C compiler; without one every forward pass fails
        print("[warn] no C compiler found (apt install build-essential): running without torch.compile")
        use_compile = False
    fwd = torch.compile(model) if use_compile else model

    data = Batches(cfg["data_dir"], cfg["seq_len"], cfg["batch_size"], device, cfg["seed"])
    val = data.val_set(cfg["eval_batches"])
    tok_per_step = cfg["batch_size"] * cfg["seq_len"] * cfg["grad_accum"]
    total = max(1, cfg["tokens"] // tok_per_step)
    warmup = max(1, int(cfg["warmup_frac"] * total))

    print(f"[run] {rid}: {n_params / 1e6:.2f}M params ({n_nonemb / 1e6:.2f}M non-emb), "
          f"{total} steps x {tok_per_step} tok, device={device}")
    curve, rms_log = [], []
    diverged, t0, train_ema = False, time.time(), None
    init_val = evaluate(fwd, val, ctx)
    curve.append(dict(step=0, tokens=0, train=None, val=init_val))

    for step in range(total):
        m = lr_mult(step, total, warmup, cfg["min_lr_frac"])
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * m
        loss_acc = 0.0
        for _ in range(cfg["grad_accum"]):
            x, y = data.train()
            with ctx:
                loss = fwd(x, y) / cfg["grad_accum"]
            loss.backward()
            loss_acc += loss.item()
        if not math.isfinite(loss_acc):
            diverged = True
            print(f"[diverged] non-finite loss at step {step}")
            break
        if cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])

        log_now = (step + 1) % cfg["eval_interval"] == 0 or step == total - 1
        snap = [p.detach().clone() for p in hidden] if (log_now and cfg["log_update_rms"]) else None
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        train_ema = loss_acc if train_ema is None else 0.95 * train_ema + 0.05 * loss_acc

        if snap is not None:
            # RMS of the realised hidden-matrix update divided by the scheduled lr: the quantity
            # Moonshot's rule is designed to match between Muon and AdamW.
            cur_lr = cfg["lr"] * m
            r = [((p.detach() - s).float().pow(2).mean().sqrt().item()) / cur_lr for p, s in zip(hidden, snap)]
            rms_log.append(dict(step=step + 1, mean=float(np.mean(r)), median=float(np.median(r))))
            del snap
        if log_now:
            v = evaluate(fwd, val, ctx)
            el = time.time() - t0
            curve.append(dict(step=step + 1, tokens=(step + 1) * tok_per_step, train=train_ema, val=v))
            print(f"  step {step + 1}/{total} train {train_ema:.4f} val {v:.4f} "
                  f"({(step + 1) * tok_per_step / el:,.0f} tok/s)")
            if not math.isfinite(v) or v > init_val + 0.5:
                diverged = True
                print("[diverged] val loss exploded")
                break

    wall = time.time() - t0
    vals = [c["val"] for c in curve if c["val"] is not None and math.isfinite(c["val"])]
    res = dict(run_id=rid, cfg=cfg, compiled=use_compile, n_params=n_params, n_params_nonemb=n_nonemb, steps=total,
               tokens_per_step=tok_per_step, diverged=diverged,
               final_val=(curve[-1]["val"] if not diverged else float("nan")),
               best_val=(min(vals) if vals else float("nan")),
               curve=curve, update_rms=rms_log, wall_time_s=wall,
               tok_per_s=(curve[-1]["tokens"] / wall if curve[-1]["tokens"] else None),
               torch_version=torch.__version__,
               gpu=(torch.cuda.get_device_name(0) if device == "cuda" else "cpu"))
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(tmp, out_path)  # atomic: an interrupted run never leaves a half-written result
    print(f"[done] {rid}: final val {res['final_val']:.4f} in {wall / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="{}", help="JSON dict of overrides")
    ap.add_argument("--config", default=None, help="grid YAML: run its first combination")
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    if a.config:
        from sweep import expand
        cfg = {**expand(a.config)[0], **cfg}
    main(cfg)
