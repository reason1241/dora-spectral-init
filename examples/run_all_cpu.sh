#!/usr/bin/env bash
# Run every CPU example in order (~30 s). Exits non-zero if any check fails.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONWARNINGS=ignore
for example in 01_matched_initialization 02_exact_vs_detached_dora 03_tiny_finetune; do
  echo "================ examples/${example}.py"
  .venv/bin/python "examples/${example}.py"
done
echo "================ examples/05_study_plan.sh"
bash examples/05_study_plan.sh | head -n 20
echo "... (truncated)"
echo
echo "All CPU examples passed."
