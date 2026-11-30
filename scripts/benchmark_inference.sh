#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

model_size="${1:-1.5b}"
if (($#)); then
  shift
fi
if (($#)); then
  seeds=("$@")
else
  seeds=(606)
fi

benchmark() {
  local study="$1" step="$2"
  shift 2
  for seed in "${seeds[@]}"; do
    for condition in "$@"; do
      time .venv/bin/python -m experiments.inference_cost \
        "outputs/${study}/confirmation/${condition}-s${seed}/checkpoint-${step}" \
        --output "${report_dir}/${condition}-s${seed}.json"
    done
  done
}

case "$model_size" in
  1.5b)
    report_dir="reports/team/inference"
    benchmark metamathqa-baselines-mb8-h100 9375 L0 D0
    benchmark metamathqa-es-er-mb8 9375 E-S E-R
    ;;
  7b)
    report_dir="reports/mchoi345/inference/7b"
    benchmark metamathqa-7b 3125 A-S A-R D-S D-R E-S E-R L0 D0
    ;;
  *)
    echo 'Usage: bash scripts/benchmark_inference.sh [1.5b|7b] [seed ...]' >&2
    exit 2
    ;;
esac
