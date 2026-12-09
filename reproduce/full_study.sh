#!/usr/bin/env bash
# The complete MetaMathQA study behind results/metamathqa, ending with report figures 00-05
# in $ROOT/figures (compare with results/figures/).
# Cost measured from the committed records on 1x H100 80GB: ~77 GPU-h LR tuning (40 screening
# runs + 16 continuations), ~161 GPU-h confirmation (48 runs), ~29 GPU-h GSM8K testing:
# ~270 GPU-hours in total. The team split conditions across four machines; each command below
# can run in its own allocation and output root, then roots are merged with
# `python -m dora_spectral.reporting.export ROOT COLLECTION` (see docs/RUNNING.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="${ROOT:-outputs/metamathqa}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   # one GPU, as in the paper
hours="${WALL_HOURS:-16}"   # total budget, counted from now; training stops safely when it runs out
start=$(date +%s)
.venv/bin/python -m experiments.metamathqa prepare --directory "$root"
left=$(awk -v h="$hours" -v s="$start" -v n="$(date +%s)" \
  'BEGIN { r = h - (n - s) / 3600; if (r <= 0.01) exit 1; printf "%.3f", r }') ||
  { echo "WALL_HOURS used up; run the same command again to resume." >&2; exit 1; }
# All eight conditions: tune -> confirm (6 seeds) -> test. Repeat the same command to resume.
.venv/bin/python -m experiments.metamathqa run --directory "$root" --wall-hours "$left"
.venv/bin/python -m dora_spectral.reporting "$root"

# Inference cost of each condition's seed-606 adapter (report figure 04), as for the paper.
for condition in A-S A-R D-S D-R E-S E-R L0 D0; do
  .venv/bin/python -m experiments.inference_cost "$root/confirmation/${condition}-s606/checkpoint-9375" \
    --output "$root/inference/${condition}-s606.json"
done

# The report figures 00-05, drawn from this study (compare with results/figures/).
for plot in condition_accuracy h1_calculation h2_calculation training_cost convergence; do
  STUDY_DIR="$root" FIGURES_DIR="$root/figures" .venv/bin/python "scripts/plot_$plot.py"
done
INFERENCE_DIR="$root/inference" FIGURES_DIR="$root/figures" .venv/bin/python scripts/plot_inference_cost.py
echo "Report figures: $root/figures/"
