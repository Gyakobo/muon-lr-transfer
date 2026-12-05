#!/usr/bin/env bash
# Extra experiment rounds, in priority order. Resumable: re-run the script and finished runs are skipped.
#   nohup bash run_extra.sh > extra.log 2>&1 &
# Rough time on an RTX 3070 Ti (50M-token runs: ~2.5 min at d=64 ... ~16 min at d=768): ~30 h in total.
# Each round is useful on its own, so stopping early still leaves complete results for the rounds done.
set -u
export TRITON_DEFAULT_FP_FUSION=1
step() { echo; echo "######## $(date '+%F %T')  $*"; }

step "A. Keller-arm seeds at widths 128-512 (~24 runs, ~2 h)"
python analyze.py > /dev/null
python make_followups.py
python sweep.py configs/5_keller_seeds.yaml

step "C. Keller arm with one fixed embedding lr (32 runs, ~3 h)"
python sweep.py configs/6_keller_fixed_emb.yaml

step "B1. Widths 64 and 768, AdamW + Muon-RMS (32 runs, ~5 h)"
python sweep.py configs/4_widths.yaml

step "B2. Seeds and Keller arm for the new widths (~40 runs, ~7 h)"
python analyze.py > /dev/null
python make_followups.py
python sweep.py configs/2_seeds.yaml
python sweep.py configs/3_keller.yaml

step "B3. Keller seeds for the new widths (~12 runs, ~2 h)"
python analyze.py > /dev/null
python make_followups.py
python sweep.py configs/5_keller_seeds.yaml

step "D1. 25M-token budget (48 runs, ~2.5 h)"
python sweep.py configs/7_tokens_25M.yaml

step "D2. 100M-token budget (48 runs, ~9 h)"
python sweep.py configs/8_tokens_100M.yaml

step "Final analysis"
python analyze.py
python analyze.py --results results_keller_fixed_emb --out analysis_keller_fixed_emb --figs figures_keller_fixed_emb
python analyze_tokens.py
step "done"
