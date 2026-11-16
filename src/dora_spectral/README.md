# Source layout

| Package | Files and responsibilities |
| --- | --- |
| `adapters/` | `initialization.py`: spectral and matched-random factors. `model.py`: PEFT adapter construction, forward rules, and adapter state. |
| `engine/` | `data.py`: generic padding/batching. `training.py`: optimization and checkpoints. `tracking.py`: scheduled development measurements and state preservation. `diagnostics.py`: effective-weight measurements and counterfactual probes. |
| `tasks/` | `gsm8k.py`: splits, formatting, encoding, and evaluation. `gsm8k_answers.py`: numeric parsing/scoring. `gsm8k_data.py`: GSM8K cache preparation. `metamathqa.py`: sampled training preprocessing. `datasets.py`: independent data specifications and composition. |
| `models.py`, `evaluation.py` | Explicit model/tokenizer loading; task-independent NLL and generation. |
| `workflows/` | `execution.py`: run identity, validation, and allocation budgets. `runs.py`: typed run inputs and single-run execution. `records.py`: metadata and attempts. `gsm8k_evaluation.py`: development evaluation callbacks. `math_metrics.py`: separate MetaMathQA/GSM8K measurements. `tuning.py`: ranking, promotion, and LR locking. `config.py`: legacy search configuration and validation. `experiment.py`: prepare data and execute one run. `study.py`: staged search, selection, confirmation, and test access. `validation.py`: model and numerical correctness gates. |
| `reporting/` | `archive.py`: explicit checksummed archives and restore. `export.py`: shareable experiment evidence and figures. `statistics.py`: pure paired comparisons and intervals. `comparisons.py`: endpoint, runtime, and diagnostic tables/figures shared by the new experiments. `results.py`: prediction validation and saved-result readers. `historical.py`: read-only historical manifests, test validation, and runtime ledgers. `analysis.py`: standalone historical study reports. `fixed_setting_report.py`: fixed-setting reports. `tuned_math.py`: tuned MetaMathQA results and convergence. `curves.py`: learning-curve tables and plots. |
| `common/` | `conditions.py`: shared condition names and validation. `streams.py`: deterministic random streams. `schedules.py`: optimizer-step markers and measurement subsets. `numerics.py`: numerical comparison helpers. `provenance.py`: source fingerprints, environment, and source snapshots. `io.py`: JSON and CSV artifacts. |

The active entry points are [`experiments/rank_sensitivity.py`](../../experiments/rank_sensitivity.py)
and [`experiments/metamathqa.py`](../../experiments/metamathqa.py). They compose data,
models, training, measurements, and independent reporting. `records.py` saves attempts and exports run evidence. Experiment sessions export
the full result tree, including decisions and charts, to tracked `reports/`.
`reporting/archive.py` explicitly packages results for analysis or resume.
See [outputs](../../docs/OUTPUTS.md) for the artifact layout.

`config.py`, `study.py`, `experiment.py`, and YAML recipes remain as the earlier
execution path pending retirement. Historical reporting uses `reporting/historical.py`
and `reporting/analysis.py` directly. New experiments author settings in Python.
The retired wrapper scripts and their instructions are available at the
[recorded historical revision](../../docs/HISTORICAL_RESULTS.md#retired-launchers).

Source fingerprints use package-relative paths and include every nested Python module.
Existing frozen studies retain their original fingerprints and require their original code
for continued execution. Historical analysis reads recorded evidence through
`python -m dora_spectral.reporting.analysis --directory PATH --output NEW_PATH`.
It validates saved provenance without requiring the current execution version.
