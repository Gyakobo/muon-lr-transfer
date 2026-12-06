"""Aggregate results/*.json into tables and figures.

  python analyze.py                                  # results/ -> analysis/, figures/
  python analyze.py --results results_smoke --out analysis_smoke --figs figures_smoke

Per optimiser and width, from the final validation loss averaged over seeds:
  lr_grid      best grid learning rate
  lr_star      vertex of a parabola through the best grid point and its two neighbours, in
               log2(lr) (flagged at_edge if the best point is the first or last of the grid)
  basin_oct    width, in octaves, of the lr range whose loss is within --tol (relative) of the best
  regret_transfer  loss at this width using the smallest width's best grid lr, minus the best loss
  regret_adamw_lr  (Muon arms) loss at AdamW's best grid lr for this width, minus Muon's best
                   loss: the direct test of "Muon can reuse AdamW's learning rate"
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

OPT_LABEL = {"adamw": "AdamW", "muon": "Muon (RMS-matched)", "muon_keller": "Muon (original scale)"}


def load(results_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p) as f:
            r = json.load(f)
        c = r["cfg"]
        rows.append(dict(run_id=r["run_id"], opt=c["opt"], width=c["width"], lr=c["lr"], seed=c["seed"],
                         adamw_lr=c.get("adamw_lr"), tokens=c["tokens"], diverged=r["diverged"],
                         final_val=r["final_val"] if not r["diverged"] else np.inf,
                         n_params=r["n_params"], n_params_nonemb=r["n_params_nonemb"],
                         wall_time_s=r["wall_time_s"], tok_per_s=r["tok_per_s"]))
    if not rows:
        raise SystemExit(f"no results in {results_dir}")
    return pd.DataFrame(rows)


def curves(results_dir):
    out = {}
    for p in glob.glob(os.path.join(results_dir, "*.json")):
        with open(p) as f:
            r = json.load(f)
        c = r["cfg"]
        out[(c["opt"], c["width"], c["lr"], c["seed"])] = r
    return out


def mean_over_seeds(df):
    g = df.groupby(["opt", "width", "lr"])["final_val"]
    m = g.mean().rename("loss").to_frame()  # any diverged seed -> inf (conservative)
    m["sd"] = g.std().replace(np.inf, np.nan)
    m["n_seeds"] = g.size()
    return m.reset_index()


def basin_octaves(x, y, best, tol):
    """Octaves of log2-lr over which linear interpolation of y stays <= best*(1+tol)."""
    thr = best * (1 + tol)
    i = int(np.nanargmin(y))
    lo = hi = x[i]
    for step in (-1, 1):
        j = i
        while 0 <= j + step < len(x):
            k = j + step
            if y[k] <= thr:
                j = k
                continue
            if np.isfinite(y[k]):  # interpolate to the crossing
                frac = (thr - y[j]) / (y[k] - y[j])
            else:
                frac = 0.0
            edge = x[j] + frac * (x[k] - x[j])
            break
        else:
            edge = x[j]
        lo, hi = (edge, hi) if step == -1 else (lo, edge)
    return hi - lo


# A run above its optimum's lr that ends > FAIL_MARGIN nats above the best loss at that width (either
# optimiser): training went unstable and never recovered (slow low-lr runs are not counted)
FAIL_MARGIN = 0.5


def update_rms(results_dir):
    """Median hidden-matrix update RMS / lr per run, ignoring the first fifth of training (warm-up)."""
    out = {}
    for (opt, w, lr, seed), r in curves(results_dir).items():
        u = r.get("update_rms") or []
        if u:
            out[(opt, w, lr, seed)] = float(np.median([x["median"] for x in u[len(u) // 5:]]))
    return out


def summarise(df, tol=0.01, results_dir=None):
    m = mean_over_seeds(df)
    best_w = m.groupby("width").loss.min()
    rms = update_rms(results_dir) if results_dir else {}
    rows = []
    for (opt, w), g in m.groupby(["opt", "width"]):
        g = g.sort_values("lr")
        x, y = np.log2(g["lr"].values), g["loss"].values
        if not np.isfinite(y).any():
            continue
        i = int(np.nanargmin(np.where(np.isfinite(y), y, np.nan)))
        at_edge = i in (0, len(x) - 1)
        if not at_edge and np.isfinite(y[i - 1]) and np.isfinite(y[i + 1]):
            a, b, _ = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
            xs = float(np.clip(-b / (2 * a), x[i - 1], x[i + 1])) if a > 0 else x[i]
        else:
            xs = x[i]
        rows.append(dict(opt=opt, width=w, lr_grid=2.0 ** x[i], lr_star=2.0 ** xs, at_edge=at_edge,
                         best_loss=y[i], best_sd=g["sd"].values[i], n_seeds=int(g["n_seeds"].values[i]),
                         basin_oct=basin_octaves(x, y, y[i], tol), n_lrs=len(x),
                         n_diverged=int((~np.isfinite(y)).sum()),
                         n_failed=int((~(y[i + 1:] <= best_w[w] + FAIL_MARGIN)).sum()),
                         rms_per_lr=rms.get((opt, w, 2.0 ** x[i], 0), np.nan)))
    s = pd.DataFrame(rows)
    look = m.set_index(["opt", "width", "lr"])["loss"]
    regs, regs_a = [], []
    for _, r in s.iterrows():
        w0 = s[s.opt == r.opt].width.min()
        lr0 = s[(s.opt == r.opt) & (s.width == w0)].lr_grid.iloc[0]
        regs.append(look.get((r.opt, r.width, lr0), np.nan) - r.best_loss)
        a = s[(s.opt == "adamw") & (s.width == r.width)]
        if r.opt == "muon" and len(a):
            regs_a.append(look.get((r.opt, r.width, a.lr_grid.iloc[0]), np.nan) - r.best_loss)
        else:
            regs_a.append(np.nan)
    s["regret_transfer"], s["regret_adamw_lr"] = regs, regs_a
    return s.sort_values(["opt", "width"]).reset_index(drop=True)


def drift_slopes(s):
    """Slope of log2(lr_star) vs log2(width): 0 = perfect transfer, -1 = lr* ~ 1/width."""
    out = {}
    for opt, g in s.groupby("opt"):
        if len(g) >= 2:
            X, Y = np.log2(g.width.values), np.log2(g.lr_star.values)
            if len(g) >= 3:
                coef, cov = np.polyfit(X, Y, 1, cov=True)
                out[opt] = (coef[0], float(np.sqrt(cov[0, 0])))
            else:
                out[opt] = (np.polyfit(X, Y, 1)[0], np.nan)
    return out


def gaps(s):
    a = s[s.opt == "adamw"].set_index("width").best_loss
    rows = []
    for opt in s.opt.unique():
        if opt == "adamw":
            continue
        b = s[s.opt == opt].set_index("width").best_loss
        for w in sorted(set(a.index) & set(b.index)):
            rows.append(dict(opt=opt, width=w, adamw_best=a[w], best=b[w], gap=b[w] - a[w]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- figures
def figures(df, s, results_dir, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
    os.makedirs(fig_dir, exist_ok=True)
    m = mean_over_seeds(df)
    widths = sorted(df.width.unique())
    cmap = plt.get_cmap("viridis")
    wcol = {w: cmap(0.1 + 0.75 * i / max(1, len(widths) - 1)) for i, w in enumerate(widths)}
    opts = [o for o in OPT_LABEL if o in df.opt.unique()]
    ocol = {"adamw": "#4C72B0", "muon": "#DD8452", "muon_keller": "#55A868"}
    save = lambda fig, name: [fig.savefig(os.path.join(fig_dir, f"{name}.{ext}")) for ext in ("png", "pdf")]

    # 1. loss vs lr, one panel per optimiser, shared y-axis
    finite = m.loss[np.isfinite(m.loss)]
    ylo, yhi = finite.min() - 0.05, min(finite.max(), finite.min() + 1.0) + 0.05
    fig, axs = plt.subplots(1, len(opts), figsize=(3.3 * len(opts), 2.8), sharey=True, squeeze=False)
    for ax, opt in zip(axs[0], opts):
        for w in widths:
            g = m[(m.opt == opt) & (m.width == w)].sort_values("lr")
            if g.empty:
                continue
            fin = np.isfinite(g.loss)
            inr = fin & (g.loss <= yhi)
            ax.plot(g.lr, g.loss.where(inr), "o-", ms=3, color=wcol[w], label=f"d={w}")
            if (g.sd > 0).any():
                ax.errorbar(g.lr[inr], g.loss[inr], yerr=g.sd[inr], fmt="none", color=wcol[w], lw=0.8)
            off = fin & ~inr
            stag = yhi + (0.02 + 0.022 * widths.index(w)) * (yhi - ylo)  # staggered band above the cut
            ax.plot(g.lr[off], [stag] * off.sum(), "^", color=wcol[w], ms=4)
            ax.plot(g.lr[~fin], [yhi] * (~fin).sum(), "x", color=wcol[w], ms=5, clip_on=False)
            r = s[(s.opt == opt) & (s.width == w)]
            if len(r):
                ax.axvline(r.lr_star.iloc[0], color=wcol[w], lw=0.6, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_ylim(ylo, yhi + 0.11 * (yhi - ylo))
        ax.axhline(yhi, color="0.6", lw=0.6, ls="--")
        ax.set_xlabel("peak learning rate")
        ax.set_title(OPT_LABEL[opt], fontsize=9)
    axs[0][0].set_ylabel("final validation loss (nats)")
    axs[0][-1].legend(title=f"width\n(\u25b2 = above {yhi:.2f})", fontsize=7, title_fontsize=7,
                      loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "fig1_loss_vs_lr")
    plt.close(fig)

    # 2. lr* vs width
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    sl = drift_slopes(s)
    for opt in opts:
        g = s[s.opt == opt]
        lab = OPT_LABEL[opt] + (f" (slope {sl[opt][0]:+.2f})" if opt in sl else "")
        ax.plot(g.width, g.lr_star, "o-", color=ocol[opt], label=lab)
        e = g[g.at_edge]
        ax.plot(e.width, e.lr_star, "s", mfc="none", mec="k", ms=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(widths, [str(w) for w in widths])
    ax.set_xlabel("model width")
    ax.set_ylabel("optimal learning rate")
    ax.legend(fontsize=7)
    save(fig, "fig2_lr_star_vs_width")
    plt.close(fig)

    # 3. regrets
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for opt in opts:
        g = s[s.opt == opt]
        ax.plot(g.width, g.regret_transfer, "o-", color=ocol[opt], label=f"{OPT_LABEL[opt]}: lr from d={widths[0]}")
    g = s[s.opt == "muon"]
    if g.regret_adamw_lr.notna().any():
        ax.plot(g.width, g.regret_adamw_lr, "s--", color=ocol["muon"], label="Muon at AdamW's best lr")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_yscale("symlog", linthresh=0.01)  # Muon's regrets are ~0.01 nats, AdamW's can be > 1
    ax.set_ylim(bottom=-0.002)
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths, [str(w) for w in widths])
    ax.set_xlabel("model width")
    ax.set_ylabel("loss above best (nats, symlog)")
    ax.legend(fontsize=6.5)
    save(fig, "fig3_regret")
    plt.close(fig)

    # 4. validation curves at each width's best lr; 5. update RMS / lr during training
    cv = curves(results_dir)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for _, r in s.iterrows():
        if r.opt not in ("adamw", "muon"):
            continue
        run = cv.get((r.opt, r.width, r.lr_grid, 0))
        if run is None:
            continue
        c = [p for p in run["curve"] if p["tokens"] > 0]
        axs[0].plot([p["tokens"] / 1e6 for p in c], [p["val"] for p in c], color=wcol[r.width],
                    ls="-" if r.opt == "adamw" else "--", lw=1)
        u = run.get("update_rms", [])
        if u:
            tps = run["tokens_per_step"] / 1e6
            axs[1].plot([p["step"] * tps for p in u], [p["median"] for p in u], color=wcol[r.width],
                        ls="-" if r.opt == "adamw" else "--", lw=1)
    axs[0].set_xlabel("tokens (M)")
    axs[0].set_ylabel("validation loss (nats)")
    axs[0].set_ylim(ylo, ylo + 1.5)
    axs[1].set_xlabel("tokens (M)")
    axs[1].set_ylabel("hidden-matrix update RMS / lr")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="k", ls="-", label="AdamW"), Line2D([], [], color="k", ls="--", label="Muon")]
    h += [Line2D([], [], color=wcol[w], label=f"d={w}") for w in widths]
    axs[1].legend(handles=h, fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "fig4_curves_and_update_rms")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--tol", type=float, default=0.01, help="relative tolerance for basin width")
    a = ap.parse_args()
    df = load(a.results)
    s = summarise(df, a.tol, a.results)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    s.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    gp = gaps(s)
    gp.to_csv(os.path.join(a.out, "gaps.csv"), index=False)
    sl = drift_slopes(s)
    tab = mean_over_seeds(df).pivot_table(index=["opt", "width"], columns="lr", values="loss")
    tab.to_csv(os.path.join(a.out, "loss_table.csv"))
    tab.columns = [f"2^{int(round(np.log2(c)))}" for c in tab.columns]
    pd.set_option("display.width", 200)
    print("Final validation loss (mean over seeds) by learning rate:")
    print(tab.to_string(float_format=lambda v: f"{v:.3f}"), "\n")
    print(f"n_failed: runs above the optimal lr ending > {FAIL_MARGIN} nats above the best loss at that width\n")
    print(f"{len(df)} runs ({int(df.diverged.sum())} diverged)\n")
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nBest-loss gap vs AdamW (negative = better than AdamW):")
    print(gp.to_string(index=False, float_format=lambda v: f"{v:.4f}") if len(gp) else "  (none)")
    print("\nDrift of optimal lr with width, slope of log2(lr*) on log2(width) (0 = transfers):")
    for o, (b, se) in sl.items():
        print(f"  {o:12s} {b:+.3f}" + (f" +/- {se:.3f} (SE)" if np.isfinite(se) else ""))
    if s.at_edge.any():
        print("\nWARNING: best lr at the edge of the grid for:",
              ", ".join(f"{r.opt}/d={r.width}" for r in s[s.at_edge].itertuples()), "- extend the grid")
    with open(os.path.join(a.out, "slopes.json"), "w") as f:
        json.dump({o: dict(slope=b, se=se) for o, (b, se) in sl.items()}, f, indent=1)
    figures(df, s, a.results, a.figs)
    print(f"\ntables -> {a.out}/, figures -> {a.figs}/")


if __name__ == "__main__":
    main()
