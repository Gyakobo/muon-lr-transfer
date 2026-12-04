"""Tokenise TinyStories with the GPT-2 BPE into data/tinystories/{train,val}.bin (uint16).

  python prepare_data.py                      # needs `datasets` and `tiktoken`
  python prepare_data.py --synthetic          # random tokens, for smoke tests only

If you already have TinyStories .bin files from wsd-replication / loss-curve-laws in the same
format (GPT-2 tokens, uint16, EOT between stories), just point data_dir at them instead.
"""
import argparse
import os

import numpy as np


def synthetic(out, n_train=2_000_000, n_val=200_000, vocab=50257):
    rng = np.random.default_rng(0)
    # Zipf-ish token stream so the loss actually falls during a smoke test
    probs = 1.0 / np.arange(1, 2001) ** 1.1
    probs /= probs.sum()
    for name, n in (("train", n_train), ("val", n_val)):
        rng.choice(2000, size=n, p=probs).astype(np.uint16).tofile(os.path.join(out, f"{name}.bin"))


def tinystories(out, num_proc):
    import tiktoken
    from datasets import load_dataset
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("roneneldan/TinyStories")

    def tok(ex):
        ids = enc.encode_ordinary(ex["text"]) + [enc.eot_token]
        return {"ids": ids, "len": len(ids)}

    for split, name in (("train", "train"), ("validation", "val")):
        d = ds[split].map(tok, remove_columns=["text"], num_proc=num_proc, desc=f"tokenising {split}")
        total = int(np.sum(d["len"], dtype=np.uint64))
        arr = np.memmap(os.path.join(out, f"{name}.bin"), dtype=np.uint16, mode="w+", shape=(total,))
        i = 0
        for shard in range(64):
            chunk = d.shard(64, shard, contiguous=True).with_format("numpy")
            ids = np.concatenate(chunk["ids"]) if len(chunk) else np.array([], dtype=np.uint16)
            arr[i:i + len(ids)] = ids
            i += len(ids)
        arr.flush()
        print(f"{name}: {total:,} tokens")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tinystories")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--num_proc", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    synthetic(a.out) if a.synthetic else tinystories(a.out, a.num_proc)
