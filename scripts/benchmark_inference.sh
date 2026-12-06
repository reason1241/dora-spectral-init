#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

report_dir="reports/team/inference"

for condition in L0 D0; do
  time .venv/bin/python -m experiments.inference_cost \
    "outputs/metamathqa-baselines-mb8-h100/confirmation/${condition}-s606/checkpoint-9375" \
    --output "${report_dir}/${condition}-s606.json"
done

for condition in E-S E-R; do
  time .venv/bin/python -m experiments.inference_cost \
    "outputs/metamathqa-es-er-mb8/confirmation/${condition}-s606/checkpoint-9375" \
    --output "${report_dir}/${condition}-s606.json"
done
