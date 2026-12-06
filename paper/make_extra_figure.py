"""Figure 6: the Keller arm's optimal lr vs width with a per-width embedding lr (main sweep) and with one
fixed embedding lr (round C), Muon-RMS for reference.

  cd paper && python make_extra_figure.py    # -> ../figures/fig6_keller_embedding.{png,pdf}
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from analyze import drift_slopes, load, summarise  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

main = summarise(load(os.path.join(ROOT, "results")), results_dir=os.path.join(ROOT, "results"))
fixed_dir = os.path.join(ROOT, "results_keller_fixed_emb")
fixed = summarise(load(fixed_dir), results_dir=fixed_dir)
w_fixed = sorted(fixed.width.unique())

series = [
    ("Muon (original), per-width emb. lr", main[main.opt == "muon_keller"], "#55A868", "o-"),
    ("Muon (original), fixed emb. lr $2^{-8}$", fixed.assign(opt="muon_keller"), "#55A868", "s--"),
    ("Muon (RMS-matched)", main[main.opt == "muon"], "#DD8452", "o-"),
]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for label, g, col, sty in series:
    g = g.sort_values("width")
    b, se = drift_slopes(g)["muon_keller" if "original" in label else "muon"]
    sub = g[g.width.isin(w_fixed)]
    b4, se4 = drift_slopes(sub)[sub.opt.iloc[0]]
    ax.plot(g.width, g.lr_star, sty, color=col, ms=4,
            label=f"{label}\n  slope {b4:+.2f} $\\pm$ {se4:.2f} (d=128-512)")
widths = sorted(main.width.unique())
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xticks(widths, [str(w) for w in widths])
ax.set_xlabel("model width")
ax.set_ylabel("optimal learning rate")
ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(ROOT, "figures", f"fig6_keller_embedding.{ext}"))
plt.close(fig)
print("-> figures/fig6_keller_embedding.png")
