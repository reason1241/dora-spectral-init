#!/usr/bin/env bash
# Claim 1 (CPU, < 1 minute): regenerate every MetaMathQA table, statistic and figure in the
# report from the committed raw evidence (per-run GSM8K generations, measurements, LR search).
#
# Report artifacts produced (in outputs/reproduce/metamathqa/analysis/):
#   condition-results.csv, figures/final-accuracy.png   per-condition GSM8K test accuracy
#   contrasts.csv, figures/contrasts.png                delta_A/D/E, J (primary), I, ...
#   statistics.json                                     intervals, bootstrap, LR choices
#   lr-search.csv, figures/lr-search.png                per-condition LR screening
#   measurements.csv, convergence.csv,
#   figures/development-{step,cumulative_input_tokens}.png  development curves
# plus outputs/reproduce/metamathqa/elapsed-time.png (training time by step).
#
# The committed results are never modified: they are copied to a scratch root first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
work="${1:-outputs/reproduce/metamathqa}"
rm -rf "$work"
mkdir -p "$work"
# Copy the evidence, but not the committed analysis, so everything below is regenerated.
(cd results/metamathqa && tar cf - --exclude ./analysis .) | (cd "$work" && tar xf -)

echo "== Regenerating analysis from raw evidence in $work"
.venv/bin/python -m dora_spectral.reporting "$work"
.venv/bin/python -m dora_spectral.reporting.elapsed_time "$work" --output "$work/elapsed-time.png" >/dev/null

echo "== Verifying against results/metamathqa/analysis"
.venv/bin/python reproduce/verify_metamathqa.py "$work/analysis"
echo "Regenerated figures: $work/analysis/figures/ and $work/elapsed-time.png"
