#!/usr/bin/env bash
# Example 5: print the paper's full experiment plan without loading data, models or a GPU.
# Shows the frozen settings (model/data revisions, rank 16, gamma 1, 3 epochs, LR grid),
# the eight conditions and the confirmation seeds that the MetaMathQA study runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/python -m experiments.metamathqa run --dry-run
