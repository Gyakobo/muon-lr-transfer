# muon-lr-transfer

**Can Muon reuse AdamW's learning rate, and does that learning rate transfer across width? A small-scale study on a single consumer GPU.**

Liu et al. (2025, *Muon is Scalable for LLM Training*) scale Muon's update by `0.2·sqrt(max(A,B))` so that its
update RMS matches AdamW's, and report that Muon can then reuse the learning rate and weight decay tuned for AdamW.
Qiu et al. (2025) study learning-rate transfer for matrix-preconditioned optimisers (Muon included) under µP at
larger scale. This repo tests the practical, standard-parameterisation version of the question at the scale
an individual researcher can afford: GPT models of width 128-512 on TinyStories, one RTX 3070 Ti.

## Research questions
1. **RQ1 (shared optimum):** with the RMS-matching rule, is Muon's best learning rate the same as AdamW's at each width?
   Metric: `regret_adamw_lr`, Muon's loss at AdamW's best lr minus Muon's best loss.
2. **RQ2 (transfer across width):** how far does each optimiser's best lr drift from width 128 to 512 under
   standard parameterisation? Metrics: slope of log2(lr\*) vs log2(width), and `regret_transfer`, the loss paid
   for using the width-128 optimum at larger widths.
3. **RQ3 (robustness):** how wide is each optimiser's basin, in octaves of lr within 1 % of the best loss?
4. **RQ4 (does it match):** does the realised update RMS per unit lr actually agree between the two optimisers
   during training? (logged every eval step)
5. **Secondary:** the best-vs-best loss gap between Muon and AdamW at each width.

## Setup (fixed across all runs)
- GPT, 6 layers, head dim 64 (2-8 heads), width ∈ {128, 256, 384, 512}, tied embeddings, no biases, standard
  parameterisation (init std 0.02), GPT-2 BPE, context 512.
- TinyStories, 50M training tokens per run (same for every width), 16,384 tokens/step, bf16 autocast.
- Linear warm-up (5 %) then cosine decay to 10 % of the peak lr; weight decay 0.1; grad-norm clip 1.0.
- **AdamW arm:** AdamW (β = 0.9, 0.95) on all parameters.
- **Muon arm:** Muon (momentum 0.95, Nesterov, 5 Newton-Schulz steps, RMS-matched scale) on hidden matrices
  (Q, K, V, attention output, MLP); AdamW on embeddings and LayerNorm gains, **with the same lr**.
- Same lr grid for both arms: 2^-11 ... 2^-4 in octave steps. Final validation loss on 40 fixed batches
  (655k tokens), identical for every run.

`muon.py` is a standalone implementation; `tests/test_muon.py` checks that it matches `torch.optim.Muon`
step for step where that exists (PyTorch ≥ 2.9 or so).

## Running it
```bash
pip install -r requirements.txt
python tests/test_muon.py                      # unit tests (CPU, seconds)
python prepare_data.py                         # only if no existing tokenisation is found (see below)
python sweep.py configs/0_smoke.yaml           # pipeline check, a few minutes on GPU
python sweep.py configs/1_core.yaml            # main grid: 64 runs
python analyze.py                              # tables -> analysis/, figures -> figures/
python make_followups.py                       # writes configs/2_seeds.yaml and configs/3_keller.yaml
python sweep.py configs/2_seeds.yaml           # seeds 1,2 around each optimum (48 runs; --no_neighbours: 16)
python sweep.py configs/3_keller.yaml          # optional appendix: Keller's original Muon scale (32 runs)
python analyze.py                              # final tables and figures
```
- Sweeps are resumable: finished runs (`results/<run_id>.json`) are skipped, so stop and restart freely.
- `python sweep.py <config> --list` shows what is done.
- Out of memory at width 512: set `batch_size: 16` and `grad_accum: 2` in the config (same tokens/step).
- `torch.compile` is on by default (CUDA only) and needs a C compiler (`sudo apt install build-essential python3-dev`).
  Without one, train.py warns and runs uncompiled. Keep the same setting for every run of the study
  (each result records `compiled`).
- Data: if `data/tinystories/` has no `.bin` files, train.py uses `$MUON_DATA_DIR`, then
  `../wsd-replication/data`, then `../loss-curve-laws/data` (same tokenisation: GPT-2 BPE, uint16, EOT
  between stories). It prints the directory it used. Run `prepare_data.py` only if none exists.

**Time budget.** Check the tok/s printed by the smoke run at width 512, then
`total hours ≈ Σ over runs of 50M / tok_s / 3600`. The smaller widths are much faster than 512; the sweep
script prints a running estimate. If the core grid is too slow, lower `tokens` (e.g. 25M) for **every** config
before starting: it must be the same across all runs.

## Extra rounds (`run_extra.sh`, done: 388 runs in total, 44 GPU-hours)
| round | config | question |
|---|---|---|
| A | `5_keller_seeds.yaml` (generated) | seeds 1,2 for the Keller arm |
| C | `6_keller_fixed_emb.yaml` | does the Keller arm's flat optimum survive one fixed embedding lr (2^-8)? |
| B | `4_widths.yaml` + generated follow-ups | widths 64 and 768 (range 4x -> 12x), all arms, seeds |
| D | `7_tokens_25M.yaml`, `8_tokens_100M.yaml` | do the optima move with the training budget? (widths 128, 512) |

Rounds C and D write to their own `results_*` folders; `analyze_tokens.py` combines D with the 50M sweep.

## Manuscript
The paper, *Shared or Transferable? Muon's Learning-Rate Scaling Rules at Small Scale*, is under review.

`paper/`: the LaTeX source, written for the MDPI template (`main.tex` holds the front and back matter),
with `body.tex`, `references.tex`, and `tables/*.tex`
generated by `cd paper && python make_tables.py` (run `analyze.py` and `analyze_tokens.py` first);
`make_extra_figure.py` draws Figure 6. Numbers quoted in the text come from the same analysis and must be
updated by hand if results change.

## Outputs
| file | content |
|---|---|
| `results/*.json` | per run: config, loss curve, update-RMS log, wall time, GPU |
| `analysis/summary.csv` | per optimiser and width: lr\*, basin width, regrets |
| `analysis/gaps.csv`, `analysis/slopes.json` | Muon-vs-AdamW gaps, lr-drift slopes with SE |
| `figures/fig1_loss_vs_lr` | loss vs lr per width, one panel per optimiser (RQ1, RQ3) |
| `figures/fig2_lr_star_vs_width` | optimal lr vs width with drift slope (RQ2) |
| `figures/fig3_regret` | transfer regret and Muon-at-AdamW-lr regret (RQ1, RQ2) |
| `figures/fig4_curves_and_update_rms` | validation curves at the optimum; update RMS / lr (RQ4) |

## Limitations to state in the paper
Widths span only 4× and models are ≤ ~45M parameters (mostly embedding at small widths); one dataset; one
token budget; standard parameterisation only (no µP arm); one seed in the core grid, three around each optimum.

## References
- K. Jordan et al. (2024). Muon: An optimizer for hidden layers in neural networks. Blog post.
- J. Liu et al. (2025). Muon is Scalable for LLM Training. arXiv:2502.16982.
- S. Qiu, Z. Chen, H. Phan, Q. Lei, A. G. Wilson (2025). Hyperparameter Transfer Enables Consistent Gains of
  Matrix-Preconditioned Optimizers Across Scales. arXiv:2512.05620.
- G. Yang et al. (2022). Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer.
- R. Eldan, Y. Li (2023). TinyStories. arXiv:2305.07759.
