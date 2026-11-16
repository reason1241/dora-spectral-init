# Source layout

| Package | Files and responsibilities |
| --- | --- |
| `adapters/` | `initialization.py`: spectral and matched-random factors. `model.py`: PEFT adapter construction, forward rules, and adapter state. |
| `engine/` | `data.py`: generic padding/batching. `training.py`: optimization and checkpoints. `tracking.py`: scheduled development measurements and state preservation. `diagnostics.py`: effective-weight measurements and counterfactual probes. |
| `tasks/` | `gsm8k.py`: splits, formatting, encoding, and evaluation. `gsm8k_answers.py`: numeric parsing/scoring. `gsm8k_data.py`: GSM8K cache preparation. `metamathqa.py`: sampled training preprocessing. `datasets.py`: independent data specifications and composition. |
| `models.py`, `evaluation.py` | Explicit model/tokenizer loading; task-independent NLL and generation. |
| `workflows/` | `execution.py`: run identity, validation, and allocation budgets. `runs.py`: typed run inputs and single-run execution. `records.py`: metadata and attempts. `gsm8k_evaluation.py`: development evaluation callbacks. `math_metrics.py`: separate MetaMathQA/GSM8K measurements. `tuning.py`: ranking, promotion, and LR locking. `config.py`: search ranges and measurement schedules. `experiment.py`: prepare data and execute one run. `study.py`: staged search, selection, confirmation, and test access. `validation.py`: model and numerical correctness gates. |
| `reporting/` | `export.py`: export run evidence and environment metadata. `statistics.py`: pure paired comparisons and intervals. `results.py`: prediction validation and saved-result readers. `analysis.py`: tuned-study reports. `fixed_setting_report.py`: fixed-setting reports. `tuned_math.py`: tuned MetaMathQA results and convergence. `curves.py`: learning-curve tables and plots. |
| `common/` | `conditions.py`: shared condition names and validation. `streams.py`: deterministic random streams. `numerics.py`: numerical comparison helpers. `provenance.py`: source fingerprints. `io.py`: JSON and CSV artifacts. |

The study workflow schedules individual experiments. Experiments assemble adapters and invoke
the training engine, which records diagnostics and evaluation results. Reporting exports the
evidence and analyzes completed studies. The shared helpers support these components.

The fixed-setting rank comparison is defined in
[`experiments/rank_sensitivity.py`](../../experiments/rank_sensitivity.py).
The tuned study launcher remains `scripts/run_study.py`. Direct module commands are:

```sh
python -m dora_spectral.workflows.experiment --help
python -m dora_spectral.workflows.validation --help
python -m dora_spectral.workflows.study --help
python -m dora_spectral.reporting.export --help
```

Search ranges, rank, and measurement schedules come from YAML, parsed by `workflows/config.py`.
The staged protocol and selection rules live in `workflows/study.py`. The runner keeps one rank
and three epochs per study. All eight conditions are the default; YAML `conditions` selects
a subset. `study_mode: fixed` locks single-value LR/gamma grids without search/promotion.
Analysis computes only contrasts supported by the selected conditions. See [the study guide](../../docs/RUN_STUDY.md)
for the original and fixed-gamma recipes.

Source fingerprints use package-relative paths and include every nested Python module.
Existing frozen studies retain their original fingerprints and require their original code
for continued execution. Offline analysis can still read historical evidence through the
study's `analyze` command; recorded results and provenance are not rewritten.
