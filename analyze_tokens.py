"""Round D: how each arm's optimal lr and best loss change with the token budget (25M, 50M, 100M).

  python analyze_tokens.py      # -> analysis/tokens.csv, figures/fig5_lr_star_vs_tokens.{png,pdf}

50M comes from results/ (core sweep, all seeds), the others from results_tokens_{25,100}M/.
"""
import os

import numpy as np
import pandas as pd

from analyze import OPT_LABEL, load, summarise

DIRS = {25: "results_tokens_25M", 50: "results", 100: "results_tokens_100M"}
WIDTHS = (128, 512)


def main():
    rows = []
    for tok, d in DIRS.items():
        if not os.path.isdir(d) or not os.listdir(d):
            print(f"[skip] {d}: no results")
            continue
        s = summarise(load(d), results_dir=d)
        s = s[s.width.isin(WIDTHS)]
        s.insert(0, "tokens_M", tok)
        rows.append(s)
    t = pd.concat(rows, ignore_index=True)
    os.makedirs("analysis", exist_ok=True)
    t.to_csv("analysis/tokens.csv", index=False)
    pd.set_option("display.width", 200)
    print(t[["tokens_M", "opt", "width", "lr_grid", "lr_star", "at_edge", "best_loss", "basin_oct", "n_failed"]]
          .sort_values(["opt", "width", "tokens_M"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nSlope of log2(lr*) on log2(tokens), per arm and width:")
    for (o, w), g in t.groupby(["opt", "width"]):
        if g.tokens_M.nunique() >= 2:
            b = np.polyfit(np.log2(g.tokens_M), np.log2(g.lr_star), 1)[0]
            print(f"  {o:12s} d={w}: {b:+.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
    ocol = {"adamw": "#4C72B0", "muon": "#DD8452", "muon_keller": "#55A868"}
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for (o, w), g in t.groupby(["opt", "width"]):
        g = g.sort_values("tokens_M")
        ax.plot(g.tokens_M, g.lr_star, "o-" if w == WIDTHS[0] else "s--", color=ocol[o], ms=4,
                label=f"{OPT_LABEL[o]}, d={w}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(sorted(t.tokens_M.unique()), [f"{v}M" for v in sorted(t.tokens_M.unique())])
    ax.set_xlabel("training tokens")
    ax.set_ylabel("optimal learning rate")
    ax.legend(fontsize=6, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/fig5_lr_star_vs_tokens.{ext}")
    plt.close(fig)
    print("\n-> analysis/tokens.csv, figures/fig5_lr_star_vs_tokens.png")


if __name__ == "__main__":
    main()
