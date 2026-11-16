# Historical result inventory

The following eight studies exist in this checkout, each with `study.json` and
`analysis/statistics.json`. This inventory records artifact availability, not an
audit that every planned run completed or that every result is numerically valid.
All use Qwen2.5-1.5B and confirmation seeds 101/202/303. Their protocols differ;
do not combine them into one homogeneous rank comparison.

| Report path under `reports/` | Design | Recorded source revision |
| --- | --- | --- |
| `bshook9/rank-4-validation300/study` | Rank 4, LR × gamma search, eight conditions | `9839c41343c53913d7e9152c47e9b00d2c81a64c` |
| `mchoi345/rank-8/study` | Rank 8, LR × gamma search, eight conditions | `9839c41343c53913d7e9152c47e9b00d2c81a64c` |
| `mchoi345/study-main` | Rank 16, LR × gamma search, eight conditions | `f17bc5e1cf12ed1c375960efb185b7e637900915` |
| `mchoi345/reduced-rank-sweep/rank-4/study` | Fixed gamma 1, four conditions | `295d2d7063761d4d3898d32a61edf886c94b1bb7` |
| `mchoi345/reduced-rank-sweep/rank-8/study` | Fixed gamma 1, four conditions | `295d2d7063761d4d3898d32a61edf886c94b1bb7` |
| `mchoi345/reduced-rank-sweep/rank-16/study` | Fixed gamma 1, four conditions | `4482161c133fd4bfeee76711bb6e67b50ee82512` |
| `mchoi345/reduced-rank-sweep/rank-32/study` | Fixed gamma 1, four conditions | `4482161c133fd4bfeee76711bb6e67b50ee82512` |
| `mchoi345/reduced-rank-sweep/rank-64/study` | Fixed gamma 1, four conditions | `4482161c133fd4bfeee76711bb6e67b50ee82512` |

The search studies record gamma choices 0.1/0.3/1. The reduced studies use
A-S/A-R/D-S/D-R. Consult each saved manifest and selections for its complete settings.
No local `.pt` checkpoints exist within these eight report trees. Saved metadata
points to cluster data under:

- Bryan's rank 4: `/storage/ice1/9/6/bshook9/dora-spectral-init/runs/rank-4/data`.
- Myeongsun's studies: `/storage/ice1/1/3/mchoi345/cs6222-SMR/dora-spectral-init/runs/`,
  with `rank-8/data`, `data`, or `reduced-rank-sweep/rank-N/data` as appropriate.

These paths are metadata references; their current remote availability has not
been verified. Report-only archives can preserve local evidence but cannot recover
missing checkpoints or prepared data. Use the recorded source revision for historical
execution and inspect saved provenance for any tracked changes at execution time.

`reports/pilot.md` describes an older dense FP32 arithmetic path and a later BF16
investigation. Its cited `runs/legacy-pilot-source.tar.gz` is absent locally.
Those numbers are historical and do not establish behavior of the current code.

No historical reports or raw evidence were moved or deleted in this output migration.
Archive tooling is documented in [outputs](OUTPUTS.md). Before deleting any originals,
locate the raw evidence and checkpoints, inventory completion/failures/selections,
store an archive in durable team storage, and verify a restore.

## Retired launchers

The last revision containing both `scripts/run_pipeline.py` and
`scripts/run_study.py`, their polling/Telegram helpers, the example notification
configuration, and the full launcher instructions in `docs/RUN_STUDY.md` is:

```text
89ee6a4390c62a62fc89bf60a99a34e87efe5264
```

Read those instructions without changing the current checkout:

```bash
git show 89ee6a4390c62a62fc89bf60a99a34e87efe5264:docs/RUN_STUDY.md
```

That revision is a reference for the removed launchers, not a universal resume
revision for historical results. Actual historical execution must use the source
revision and dependencies recorded by that study, including any execution-time
source changes preserved in its snapshot. The table above records known study
revisions; local report copies do not provide their missing checkpoints.

Use a separate checkout for historical execution. For example, replace
`RECORDED_REVISION` with the study's recorded commit before running:

```bash
git worktree add --detach ../dora-spectral-historical RECORDED_REVISION
```

Historical analysis reads saved evidence independently of the retired execution
modules. New work uses the Python
experiments in the [run guide](RUN_STUDY.md). Historical reports, YAML recipes,
and raw evidence were preserved during launcher removal. The Git-ignored local
notification-credentials file, if present, is not part of the tracked cleanup.

## Offline analysis

Historical studies use `study.json`, selections, confirmation summaries,
predictions, measurements, diagnostics, and ledgers. They have a separate analysis
entry point from the new Python experiments:

```bash
.venv/bin/python -m dora_spectral.reporting.analysis \
  --directory reports/mchoi345/study-main \
  --output outputs/historical-analysis/study-main \
  --resamples 10000 --two-way
```

An explicit new `--output` destination preserves the original report tree. Without
it, analysis uses the existing report-analysis destination, as the earlier command
did. `--two-way` adds paired seed/question bootstrap intervals; seed and question
intervals are always reported.

Analysis imports NumPy, SciPy, Matplotlib, and PyYAML for the saved YAML config copy.
It does not import Torch, Transformers, PEFT, dataset loading, training, or study
execution. Saved config copies, frozen identities, selections, test provenance and
versions, full shared settings, question pairing, strict answer scoring, and runtime
ledger definitions are checked against the saved evidence, not current training
code or installed model-library versions. No checkpoint or base model is required.

The read-only reader is `reporting/historical.py`; charts and tables remain in
`reporting/analysis.py`. The new experiments continue to use their own report paths.

Migration verification reproduced all eight local studies against a pre-extraction
baseline with 100 bootstrap resamples and two-way intervals. Summary values matched
apart from the updated analysis-source fingerprint, and every generated CSV/PNG
matched byte for byte. Both runs wrote only to temporary destinations; the original
reports were unchanged. The smaller resample count was for implementation comparison;
the command above retains the normal 10,000-resample reporting setting.

## Retired execution modules

The last revision containing `workflows/study.py`, `workflows/experiment.py`,
`workflows/config.py`, and `engine/tracking.py`'s training wrapper is:

```text
6745bb1b3ad1acf021259a006dbd7b95c9fc79e0
```

Use this as a reference for the removed implementation. Actual historical resume
requires the study's recorded source and environment, as described above; this
revision does not replace that identity.

The current tree retains generic tracking/measurement functions, training,
checkpoint handling, GPU validation, and the independent historical reader/reporter.
Original reports and evidence are unchanged. The YAML files under `configs/` remain
as reference recipes; `configs/experiment.yaml` is also the default input to the
standalone validation CLI. Python experiments pass their prepared data and settings
to validation directly. Historical report readers still check saved YAML copies.

Existing output/checkpoint compatibility checks continue to require matching
execution fingerprints. Removing source files changes those fingerprints even
when the numerical implementation is preserved; use the original code for an
already frozen run rather than editing its saved identity.
