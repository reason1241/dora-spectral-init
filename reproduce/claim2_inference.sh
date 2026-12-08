#!/usr/bin/env bash
# Claim 2: inference cost of base / unmerged / merged adapters (report: inference-latency.png).
#
#   bash reproduce/claim2_inference.sh --plot-only   # CPU, seconds: figure + table from the
#                                                     # committed results/inference/*.json
#   bash reproduce/claim2_inference.sh               # 1x H100, ~2-3 min per condition
#   bash reproduce/claim2_inference.sh A-S D-S       # a subset of conditions
#
# The GPU mode benchmarks freshly attached rank-16 adapters (`--untrained`): latency depends on
# adapter shapes and the forward rule, not on trained values. To benchmark a trained adapter,
# pass a checkpoint directly:  .venv/bin/python -m experiments.inference_cost PATH/checkpoint-9375 --output X.json
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out="${OUT:-outputs/reproduce/inference}"
if [[ "${1:-}" == "--plot-only" ]]; then
  .venv/bin/python -m experiments.plot_inference results/inference --output "$out/inference-latency.png"
  exit 0
fi
conditions=("$@")
[[ ${#conditions[@]} -gt 0 ]] || conditions=(A-S A-R D-S D-R E-S E-R L0 D0)
mkdir -p "$out"
for condition in "${conditions[@]}"; do
  echo "== $condition"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" .venv/bin/python -m experiments.inference_cost \
    --untrained "$condition" --seed 606 --output "$out/${condition}-s606.json"
done
.venv/bin/python -m experiments.plot_inference "$out"
echo
echo "Paper values for comparison:"
.venv/bin/python -m experiments.plot_inference results/inference --output "$out/paper-inference-latency.png"
