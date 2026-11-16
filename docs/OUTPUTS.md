# Outputs and archives

New experiments keep one authoritative output root:

- `outputs/rank-sensitivity/`: shared `data/` plus one `rank-N/` directory per rank.
- `outputs/metamathqa/`: `data/`, tuning candidates and decisions, confirmations,
  official-test results, and `analysis/`.

Use `--directory PATH` to choose another root, and use that same path for every
stage and resume. Changing the default does not move existing runs. Existing runs
retain their recorded implementation identity; this commit does not make older
checkpoints compatible with changed execution code.

Each experiment (each rank for the rank sweep) saves `settings.json`,
`provenance.json`, and `provenance/source.tar.gz`. The snapshot contains package
sources, the experiment entry point, `pyproject.toml`, and `uv.lock` as they existed
at initialization. Provenance records checksums and the environment, including Git
revision and tracked changes. Analysis also saves its own source snapshot and
environment under `analysis/`, updated when analysis is rerun.

Individual runs retain `run.json`, `status.json`, `invocations.jsonl`, training
logs, checkpoints, and measurements. After each run, its evidence is automatically
copied to `reports/<user>/...`.
Each experiment command also exports the full result tree on exit, including when
interrupted or failed. This captures settings, preparation metadata, validation,
tuning decisions and failures, training and measurement logs, development/test
predictions, source snapshots, and analysis statistics, CSV tables, and figures.
The directory layout below `outputs/` is preserved: for example,
`outputs/metamathqa/analysis/` becomes `reports/<user>/metamathqa/analysis/`.
Custom roots outside `outputs/` and `runs/` use an `external/<name>-<path-hash>/`
subdirectory; the command prints the destination.

`reports/` is tracked by Git; commit and push it to share evidence. Checkpoints,
prepared examples, model weights, and caches stay in ignored `outputs/`. Local
archives are also ignored. Nothing is committed, uploaded, or deleted automatically.

## Share and analyze reports

For a completed experiment, a teammate can regenerate tables, statistics, and
charts from the report copy alone:

```bash
.venv/bin/python -m experiments.metamathqa analyze --directory reports/USERNAME/metamathqa
.venv/bin/python -m experiments.rank_sensitivity analyze \
  --directory reports/USERNAME/rank-sensitivity --ranks 4 8 16 32
```

Analysis reads saved settings and results; it needs no original output directory,
prepared examples, checkpoints, model downloads, or GPU. It writes directly into
the report copy. Reports include individual predictions and measurements, not just
summary charts, so comparisons can be recomputed from the saved observations.

If a process was killed before cleanup, explicitly refresh the complete report tree:

```bash
.venv/bin/python -m dora_spectral.reporting.export --runs outputs/metamathqa
```

Export preserves existing condition folders and rejects conflicting saved run or
experiment identities. It does not merge different users' directories automatically.
Separately executed conditions must use the same full saved plan, implementation,
data identity, and paired seeds before placing their condition folders in one study
tree for analysis. Partial evidence remains partial; missing tests still block
complete-study analysis. Reports support inspection and analysis, while training
resume and generating new test predictions require the original checkpoints or a
resume archive.

## Create and verify an archive

Stop the experiment before archiving. The command refuses an output root whose
existing experiment lock is held. Archive the whole rank-sensitivity root, including
its shared `data/`, when preserving a rank sweep for resume.

```bash
# Results, decisions, logs, predictions, analysis, and source snapshots.
# Excludes prepared data, caches, and model/checkpoint weight files.
.venv/bin/python -m dora_spectral.reporting.archive create \
  --source outputs/metamathqa --archive archives/metamathqa-analysis.tar.gz --mode analysis

# Includes prepared data, caches, and checkpoints as well.
.venv/bin/python -m dora_spectral.reporting.archive create \
  --source outputs/metamathqa --archive archives/metamathqa-resume.tar.gz --mode resume

.venv/bin/python -m dora_spectral.reporting.archive verify \
  --archive archives/metamathqa-resume.tar.gz
```

Both modes preserve partial logs as recorded and omit lock and temporary files.
The manifest lists the size and SHA-256 of each file. Creation verifies the archive
before publishing it and leaves original files intact. Archives are never overwritten.
A resume archive requires prepared-data metadata, valid source snapshots, and a
checkpoint beside every saved training summary. This checks artifact presence and
integrity; it cannot certify that every possible future experiment stage will succeed.

Copy the verified archive to durable team storage. A local archive is only a local
copy. Retain the originals until the stored copy has been verified and restored.

## Restore and use

```bash
.venv/bin/python -m dora_spectral.reporting.archive restore \
  --archive archives/metamathqa-analysis.tar.gz --directory outputs/restored-metamathqa

.venv/bin/python -m experiments.metamathqa analyze \
  --directory outputs/restored-metamathqa
```

Restore verifies every file and writes into a new directory; it refuses an existing
destination. Creation, verification, and restoration need only Python's standard
library. Analysis needs the analysis dependencies, not prepared data or checkpoints.
The experiment's normal completion and test-eligibility requirements still apply:
a partial archive remains partial.

For training resume, restore a `resume` archive, use the saved source version and
locked dependencies, and pass the restored root to the original experiment command.
The nested source snapshot is evidence, not automatically installed or executed.
You still need compatible hardware and access to the pinned base model/tokenizer
and any externally downloaded datasets. Model downloads in the global Hugging Face
cache are not bundled. Environment records describe the original machine; they do
not recreate it.

Historical report exports are analysis evidence, not resumable backups. See the
[historical inventory](HISTORICAL_RESULTS.md) before making reproducibility claims.

## Generated analysis

Both experiments save per-seed results, per-condition summaries, paired contrast
intervals, final-accuracy figures, and the applicable primary/secondary interaction
figures. Tables include `condition-results.csv`, `contrasts.csv`, `failures.csv`,
`cost-by-stage.csv`, `cost-components.csv`, and `runtime-accounting.json`.
Recorded invocation totals include failed/interrupted attempts; they are not total
allocated GPU hours. Component timings are partial and must not be added to invocation
totals as extra cost.

When diagnostics were recorded, analysis also writes
`effective-weight-diagnostics.csv`, `diagnostic-summary.csv`, and plots of weight
movement/angles, update norms, and DoRA magnitude changes. Summaries use the common
recorded layers within each run; these are descriptive measurements, not full-model
claims. `diagnostics-coverage.csv` identifies runs without recorded diagnostics.
No diagnostic values or charts are invented for those runs.

MetaMathQA additionally reports `lr-search.csv` and an LR-search figure showing
one-epoch screening and three-epoch finalist results, numerical failures and the
selected LR. `convergence.csv` and its figure retain unreached loss thresholds as
unreached, rather than assigning a successful crossing time.

Intermediate GSM8K subset accuracy is measured only during MetaMathQA
confirmation, at step 100 and every 1,000 updates, with step-0 and epoch-boundary
subset results reused from full evaluations. Tuning retains full-development
accuracy at step 0 and epoch boundaries.

Learning curves use individual seed lines, means, and ±1 seed SD bands. Final
accuracy plots also show seed values and ±1 seed SD; interaction plots use paired-seed
95% t intervals and the practical margin. Question and two-way bootstrap intervals
remain available in `statistics.json` and `contrasts.csv`.
