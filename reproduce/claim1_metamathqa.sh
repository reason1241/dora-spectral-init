#!/usr/bin/env bash
# Claim 1 (CPU, < 1 minute): regenerate every MetaMathQA table and statistic from the committed
# raw evidence (per-run GSM8K generations, measurements, LR search), check them against the
# committed analysis, then redraw the report's figures.
#
# Step 1, outputs/reproduce/metamathqa/analysis/ (checked against results/metamathqa/analysis):
#   condition-results.csv, seed-results.csv   per-condition and per-seed GSM8K test accuracy
#   contrasts.csv, statistics.json            delta_A/D/E, J (H1, primary), I (H2), intervals
#   lr-search.csv, measurements.csv, convergence.csv, figures/   LR search, development curves
# Step 2, report figures in outputs/reproduce/metamathqa/figures/ (originals: results/figures/):
#   00-condition-accuracy.png   01-h1-calculation.png   02-h2-calculation.png
#   03-training-cost.png        05-convergence.png      (04 is claim 2)
#
# The committed results are never modified: they are copied to a scratch root first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
work="${1:-outputs/reproduce/metamathqa}"
# The folder is cleared first, so only accept one under the scratch outputs/ tree.
case "$work" in
  outputs/*[!/]*) [[ "$work" != *..* ]] ;;
  *) false ;;
esac || { echo "refusing to clear $work: choose a folder under outputs/" >&2; exit 2; }
rm -rf "$work"
mkdir -p "$work"
# Copy the evidence, but not the committed analysis, so everything below is regenerated.
(cd results/metamathqa && tar cf - --exclude ./analysis .) | (cd "$work" && tar xf -)

echo "== Regenerating analysis from raw evidence in $work"
.venv/bin/python -m dora_spectral.reporting "$work"

echo "== Verifying against results/metamathqa/analysis"
.venv/bin/python reproduce/verify_metamathqa.py "$work/analysis"

# Drawn from the tables just regenerated in $work, not the committed ones.
echo "== Drawing the report figures"
for plot in condition_accuracy h1_calculation h2_calculation training_cost convergence; do
  STUDY_DIR="$work" FIGURES_DIR="$work/figures" .venv/bin/python "scripts/plot_$plot.py" >/dev/null
done
echo "Report figures: $work/figures/ (compare with results/figures/)"
