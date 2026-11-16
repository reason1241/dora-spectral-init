# Experiments

- [Tuned MetaMathQA → GSM8K study](METAMATHQA.md): rank 16, all eight conditions,
  per-condition LR selection and six confirmation seeds.
- The fixed-setting GSM8K rank comparison is described below.

## Fixed-setting rank comparison

Run these commands from the repository root after installing the CUDA, model, and
analysis dependencies described in [setup](../docs/SETUP.md).

`rank_sensitivity.py` defines settings and the stage sequence. Source components handle
training and evaluation (`workflows/runs.py`), GSM8K measurements
(`workflows/gsm8k_evaluation.py`), execution and validation (`workflows/execution.py`),
and fixed-setting reports (`reporting/fixed_setting_report.py`).

The experiment compares Qwen2.5-1.5B on GSM8K,
A-S/A-R/D-S/D-R, seeds 101/202/303, LR `1e-4`, gamma `1`, and three epochs.
Change `SETTINGS`, `MEASUREMENTS`, and the run-plan constants to define a new experiment, and use a new output
directory for changed settings or code.

Preview the training runs without downloading data or creating output files:

```bash
.venv/bin/python -m experiments.rank_sensitivity run --ranks 4 8 16 32 --dry-run
```

Run the experiment in an allocated GPU session:

```bash
.venv/bin/python -m experiments.rank_sensitivity run --ranks 4 8 16 32 \
  --directory outputs/rank-sensitivity --wall-hours 16
```

Training and evaluation use separate dataset specifications, both pinned to GSM8K.
This experiment uses its complete prepared GSM8K training split. The separate MetaMathQA experiment is documented in [METAMATHQA.md](METAMATHQA.md);
its preprocessing helpers are available in
`tasks/metamathqa.py` and `tasks/datasets.py`.

MetaMathQA preparation reserves 500 normalized `original_question` groups for
same-source development by default (`DatasetSpec.development_groups`). All variants
of a source question receive the same split assignment before sampling. Groups are
ordered by a seeded SHA-256 digest; `sample_size` limits only retained training rows.
The development example count depends on the number of augmentations per group.
Length filtering applies to both splits and its exclusions are recorded.

`load_prepared()` supplies MetaMathQA development rows as `training_development`;
`development` remains GSM8K development data. The MetaMathQA experiment measures loss on the former using generic `answer_nll()`. Its count, row-ID
and source-group digests, and encoded-data checksum are recorded under
`datasets.training.development`. Training has its own checksum and group identity.
The preparation version and split policy are saved, and changing the group count
or seed requires compatible new preparation rather than silently reusing a cache.

The ranks run sequentially and share the invocation's time budget. Repeat the same
command to resume: completed runs are skipped, and interrupted training restores
its checkpoint and retries pending measurements. Testing restarts an interrupted
generation pass from its saved adapter checkpoint. One process owns the output
directory at a time.

The commands are also available individually:

```bash
.venv/bin/python -m experiments.rank_sensitivity prepare --ranks 4
.venv/bin/python -m experiments.rank_sensitivity validate --ranks 4
.venv/bin/python -m experiments.rank_sensitivity train --ranks 4
.venv/bin/python -m experiments.rank_sensitivity test --ranks 4
.venv/bin/python -m experiments.rank_sensitivity analyze --ranks 4
```

The `analyze` stage reads each rank's saved `settings.json` and result files. It does
not require the prepared training cache or checkpoints, and does not compare the
recorded run to the current training configuration.

These examples use the default `outputs/rank-sensitivity` directory. Supply the same
`--directory` and `--ranks` to each stage when using another destination or rank list.

Run a single planned case after preparation and validation:

```bash
.venv/bin/python -m experiments.rank_sensitivity train --ranks 4 \
  --conditions D-R --seeds 101
```

These filters select work from the fixed paired study; they do not change its saved
plan. Testing still requires all twelve training runs at that rank, and analysis
requires all paired test results. Use `train` for partial work and `run` for the full
study.

The script's `train_one()` explicitly loads the model/tokenizer, attaches the adapter,
builds a development evaluator, and passes the model and prepared rows to `train_run()`.
`RunSpec` identifies a case; `RunSettings` defines model/data/training settings;
`Measurements` defines evaluation policy. `RunResult` returns completion, completed
steps, metrics, and checkpoint location. The optimizer loop receives a plain dictionary
only at its internal compatibility boundary.

Testing receives an explicit checkpoint path and settings-file path. Fixed-setting
results are bound to `settings.json`. Changes confined to reporting modules do not
invalidate training checkpoints; changes to execution code or scientific settings
require a new output directory.

Preparation saves one shared set of tokenized examples. Validation runs the numerical
GPU gates for each rank; failed or interrupted attempts remain in separate directories.
Training requires matching successful validation. All twelve paired training runs at
a rank must finish before official-test data is loaded for that rank.

Development loss is measured on the same 500 examples at steps 0/10/25/50/100,
epoch boundaries, and the final step. Development generation evaluates the first
128 examples after epochs 1 and 2 and all 500 after epoch 3. Training keeps one
optimizer and the full three-epoch learning-rate schedule throughout. Accuracy curves
use the first 128 development examples at every epoch, including the final epoch;
the complete 500-example final evaluation remains in the saved metrics. Loss curves
use the 500-example development set.

Each rank contains:

```text
rank-4/
    provenance.json           # environment and source snapshot checksum
    provenance/source.tar.gz  # source files, entry point, package metadata, lockfile
    settings.json             # resolved settings, seeds, source and both dataset identities
    validation.json           # successful GPU validation evidence
    validation-1/             # complete validation attempt records
    confirmation/A-S-s101/     # checkpoint, training logs, development measurements
    test/BASE/                # base-model predictions and metrics
    test/A-S-s101/             # adapter predictions and metrics
    analysis/                 # statistics, seed table, loss curves
```

Predictions, metrics, checkpoints, and training records retain their established
formats. `analysis` uses the shared result reader and statistical functions. It also writes
per-condition and contrast tables, final accuracy and primary interaction plots,
runtime/failure summaries, and available adapter diagnostic tables and figures.
The measurement schedule above is unchanged.
Shareable evidence, CSV tables, and figures are automatically exported to
`reports/<user>/rank-sensitivity/`. Teammates can rerun `analyze` directly on that
report tree without your outputs. See [reports and archives](../docs/OUTPUTS.md).

This experiment locks its settings before training. Its `run` command performs GPU
validation but does not run the historical pilot/forecast stages or automatically
run CPU tests. Run CPU checks separately before GPU execution; see the
[run guide](../docs/RUN_STUDY.md). Historical studies keep their original
directories and source identities; the [historical inventory](../docs/HISTORICAL_RESULTS.md#retired-launchers)
documents their execution reference. Use this experiment's `analyze` command
for its outputs and report copies.
