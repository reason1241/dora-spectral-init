#!/usr/bin/env bash
# Claim 1, re-execution (1x H100, ~8-9 h for the default pair): retrain and test one paired
# seed from scratch with the paper's code, data and locked learning rates, then compare with
# the committed runs of the same name.
#
#   bash reproduce/claim1_rerun_pair_gpu.sh                 # D-S and D-R, seed 101
#   bash reproduce/claim1_rerun_pair_gpu.sh "A-S A-R" 202   # any conditions / seed
#
# Steps: (1) download and prepare the pinned MetaMathQA/GSM8K data on CPU (~5-30 min depending on download speed,
# several GB of Hugging Face cache) and check that the frozen settings.json, which hashes the
# prepared examples and measurement plans, is byte-identical to the paper's; (2) install the
# paper's locked LR selections; (3) train 9,375 steps per run (~3.3-3.9 h each on H100);
# (4) evaluate on the 1,319 GSM8K test questions (~0.5-0.65 h each).
# Re-running the same command resumes interrupted work.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
read -r -a conditions <<< "${1:-D-S D-R}"
seed="${2:-101}"
root="${ROOT:-outputs/reproduce/metamathqa-rerun}"
hours="${WALL_HOURS:-24}"   # total budget for this script; it stops safely when it runs out
start=$(date +%s)
remaining() {  # hours left of WALL_HOURS
  awk -v h="$hours" -v s="$start" -v n="$(date +%s)" 'BEGIN { r = h - (n - s) / 3600; if (r <= 0.01) exit 1; printf "%.3f", r }'
}

.venv/bin/python -m experiments.metamathqa prepare --directory "$root"
if ! cmp -s "$root/settings.json" results/metamathqa/settings.json; then
  echo "settings.json differs from results/metamathqa/settings.json: prepared data or" >&2
  echo "settings do not match the paper's; refusing to continue." >&2
  exit 1
fi
echo "Prepared data and frozen settings match the paper's (settings.json identical)."

for condition in "${conditions[@]}"; do
  mkdir -p "$root/tuning/$condition"
  cp results/metamathqa/tuning/"$condition"/{selection,promotions}.json "$root/tuning/$condition/"
done
# The pretrained BASE reference is not part of the comparison; reuse the paper's record
# instead of spending ~55 GPU-minutes regenerating it.
if [[ ! -d "$root/test/BASE" ]]; then
  mkdir -p "$root/test" && cp -R results/metamathqa/test/BASE "$root/test/BASE"
fi

for step in confirm test; do
  left=$(remaining) || { echo "WALL_HOURS used up; run the same command again to resume." >&2; exit 1; }
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" .venv/bin/python -m experiments.metamathqa \
    "$step" --conditions "${conditions[@]}" --seeds "$seed" --directory "$root" --wall-hours "$left"
done

.venv/bin/python reproduce/verify_metamathqa.py --rerun "$root"
