"""Run every combination of a grid config, one subprocess per run. Re-running skips finished runs.

  python sweep.py configs/1_core.yaml            # run it
  python sweep.py configs/1_core.yaml --list     # show runs and how many are done
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

import yaml

from train import DEFAULTS, run_id_of

ORDER = ["width", "opt", "lr", "seed"]  # small widths finish first, so partial sweeps are usable


def expand(path):
    with open(path) as f:
        spec = yaml.safe_load(f)
    base = spec.get("base", {})
    grids = spec["grid"] if isinstance(spec["grid"], list) else [spec["grid"]]
    runs, seen = [], set()
    for grid in grids:
        keys = sorted(grid, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))
        for combo in itertools.product(*(grid[k] for k in keys)):
            cfg = {**base, **dict(zip(keys, combo))}
            unknown = set(cfg) - set(DEFAULTS)
            if unknown:
                raise KeyError(f"unknown config keys {unknown} in {path}")
            rid = run_id_of({**DEFAULTS, **cfg})
            if rid not in seen:
                seen.add(rid)
                runs.append(cfg)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    runs = expand(a.config)
    out_dir = lambda c: c.get("out_dir", DEFAULTS["out_dir"])
    done = lambda c: os.path.exists(os.path.join(out_dir(c), run_id_of({**DEFAULTS, **c}) + ".json"))
    todo = [c for c in runs if not done(c)]
    print(f"{a.config}: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to go")
    if a.list:
        for c in runs:
            print(("  [x] " if done(c) else "  [ ] ") + run_id_of({**DEFAULTS, **c}))
        return
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        print(f"\n=== {i}/{len(todo)} ===", flush=True)
        r = subprocess.run([sys.executable, "train.py", "--cfg", json.dumps(c)])
        if r.returncode != 0:
            print(f"[error] run failed (exit {r.returncode}); continuing", flush=True)
        el = time.time() - t0
        print(f"[sweep] {i}/{len(todo)} in {el / 3600:.2f} h; ~{el / i * (len(todo) - i) / 3600:.2f} h left "
              f"(rough: later runs may be wider)", flush=True)


if __name__ == "__main__":
    main()
