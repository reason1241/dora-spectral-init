# Tuned MetaMathQA experiment

Run from the repository root with the CUDA, model, and analysis dependencies installed.
The entry point is `python -m experiments.metamathqa`.

## Study recipe

- Qwen2.5-1.5B base, pinned to the revision in `SETTINGS`.
- Rank 16; gamma 1; query/value projections; adapter dropout 0.
- A-S/A-R, D-S/D-R, E-S/E-R, and ordinary L0/D0 baselines.
- 100K retained MetaMathQA training rows; data seed 42; 500 held-out source-question groups.
- GSM8K development data and final official testing, with overlap exclusions during preparation.
- Three epochs, effective batch 32, microbatch 4, AdamW, 3% warmup, cosine decay.
- Tuning seed 10; confirmation seeds 101/202/303/404/505/606.

All inputs and the execution implementation are recorded in `settings.json` before
training. Conditions and seeds passed on the CLI select work from this complete plan.
Modify the Python constants before preparation to define another study, then use a new
output directory. Choose the microbatch size for the GPU before freezing the study.
Spectrum matching applies to S/R pairs; L0/D0 retain ordinary zero-factor initialization.

## Commands

Preview a condition's plan without downloads or output files:

```bash
.venv/bin/python -m experiments.metamathqa tune --conditions D-S --dry-run
```

Prepare data on CPU, then validate in an allocated GPU session:

```bash
.venv/bin/python -m experiments.metamathqa prepare
.venv/bin/python -m experiments.metamathqa validate --wall-hours 4
```

Tune and confirm one condition, or one confirmation seed:

```bash
.venv/bin/python -m experiments.metamathqa tune --conditions D-S --wall-hours 16
.venv/bin/python -m experiments.metamathqa confirm --conditions D-S --wall-hours 16
.venv/bin/python -m experiments.metamathqa confirm --conditions E-R --seeds 101 --wall-hours 16
```

The default directory is `outputs/metamathqa`. Use the same `--directory` for every
stage. Repeat an interrupted command to resume its checkpoint and pending measurements.
One process owns that directory at a time; work can be continued across allocations.

Run the full sequence, or finish testing and analysis separately:

```bash
.venv/bin/python -m experiments.metamathqa run --wall-hours 16
.venv/bin/python -m experiments.metamathqa test --wall-hours 16
.venv/bin/python -m experiments.metamathqa analyze
```

`run` with condition/seed filters finishes the requested training work and leaves final
testing pending. Explicit `test` requires all 48 planned confirmations and their frozen
LR selections. `analyze` requires the base-model test result and all 48 adapter test
results. Analysis reads archived settings/results and needs neither training caches nor
checkpoints. Filtered `test` commands can score conditions after the global gate passes.

The validation overfit check defaults to 100 updates. If it needs a longer validation-only
attempt, rerun `validate --validation-overfit-steps 300`; earlier attempts are retained.
The pass thresholds and scientific training recipe stay fixed.

## Learning-rate selection

Every condition receives the same five initial candidates:

```text
1e-5, 2e-5, 2e-4, 5e-4, 2e-3
```

1. Screen all five for one epoch using seed 10 and all 500 GSM8K development examples.
2. Rank by descending accuracy, ascending answer NLL, then ascending LR.
3. Freeze the top two candidates, then continue them to three total epochs.
4. Rank their final development results with the same rule and freeze the winner.
5. Confirm that condition from scratch on its six fresh seeds.

The learning-rate schedule always has the full three-epoch horizon. Promotion restores
the optimizer and random state and continues for two additional epochs. It does not
restart training or change the horizon. Across eight conditions, there are 40 screening
trajectories, up to 16 continuations, and 48 fresh confirmation trajectories.

A nonfinite training/development loss or gradient norm is recorded as a numerical
candidate failure. Infrastructure errors and interruptions block progress until resolved;
they are not interpreted as poor model performance. Promotion choices are saved before
continuation, so retries retain the same two candidates. If none succeeds, selection fails.

Boundary winners are reported in the console, selection records, and analysis. The
result is tuning within this bounded grid. Expanding the grid requires a new study before
confirmation; the implementation does not silently add trials or adjust confirmed LRs.

## Measurements

- Training loss, LR, gradient norm, tokens, and timings: every optimizer step.
- MetaMathQA development NLL: step 0, every 500 steps, and epoch boundaries, on one fixed
  seeded 500-example subset (or the complete split when smaller).
- Full MetaMathQA development NLL: the final third-epoch boundary.
- GSM8K full-development NLL and generated-answer accuracy: step 0 and every epoch
  boundary, on all 500 examples. Only the predefined epoch-1 and epoch-3 endpoints
  determine LR selection.
- Confirmation-only GSM8K fixed-subset accuracy: step 0, step 100, every 1,000
  optimizer updates, and epoch boundaries, using the same first 128 development
  questions throughout.
  Epoch-boundary subset results reuse the full-development predictions. Additional
  step measurements are descriptive and do not select LRs or checkpoints. Tuning
  candidates do not run these subset evaluations.
- GSM8K official-test NLL and accuracy: after the complete confirmation gate passes,
  on all 1,319 questions, plus one untouched base-model reference.

Metrics contain dataset, split, completed step, example IDs/count, supervised-token
count, and training/evaluation timings. NLL is measured in nats per supervised answer
token. Interrupted measurements resume from the checkpoint saved before evaluation.
Completed metric files are reused. `accuracy_steps`, `accuracy_subset_size`, and
`accuracy_scope: confirmation` are saved in `settings.json`. With 100,000 training rows and batch 32, full evaluations
occur at steps 0/3125/6250/9375. Confirmation subset generation additionally runs at
step 100 and steps 1000/2000/3000/4000/5000/6000/7000/8000/9000. This adds 1,280
question generations per complete confirmation trajectory; tuning generation is
unchanged. Changing the measurement schedule requires a new experiment identity; historical missing
measurements are not backfilled or interpolated.

Convergence targets are predefined as 90% and 80% of each run's step-0 MetaMathQA subset
loss. Reports record the first *observed* crossing, its optimizer step, tokens, and
training time. Unreached targets remain censored; no interpolation fills missing steps.
Full-split loss is reported separately from the fixed-subset trajectory.

## Outputs

```text
settings.json
data/
validation.json
validation-1/
tuning/D-S/lr-0.0002/
tuning/D-S/promotions.json
tuning/D-S/selection.json
confirmation/D-S-s101/
    checkpoint.pt
    training.jsonl
    measurements/metamathqa-development/step-500/metrics.json
    measurements/metamathqa-development-full/step-9375/metrics.json
    measurements/gsm8k-development/step-3125/metrics.json
    measurements/gsm8k-development/step-3125/predictions.json
test/BASE/
test/D-S-s101/
analysis/
    statistics.json
    seed-results.csv
    measurements.csv
    convergence.csv
    condition-results.csv
    contrasts.csv
    lr-search.csv
    failures.csv
    cost-by-stage.csv
    cost-components.csv
    runtime-accounting.json
    effective-weight-diagnostics.csv
    diagnostic-summary.csv
    diagnostics-coverage.csv
    figures/
```

Statistics use paired seeds and question identities. They report spectral/random gaps,
the detached-DoRA versus additive interaction J, and exact-gradient secondary contrasts.
Seed intervals condition on the benchmark and selected configurations; item bootstrap
intervals condition on trained models. The magnitude control is matching initialization
spectra. Effective update magnitudes can evolve differently and diagnostics retain those
trajectories.

## Sharing results

Runs export their evidence automatically. On command exit the complete result tree,
including settings, tuning decisions, measurements, predictions, CSV tables, and
figures, is refreshed under `reports/<user>/metamathqa/` for the default output root.
Commit and push that directory to share results. A teammate can run `analyze` with
that report directory without your prepared data or checkpoints. See
[reports and archives](../docs/OUTPUTS.md) for details and partial-result limitations.

The figure set includes separate full-development and fixed-subset GSM8K curves,
MetaMathQA loss curves (each against steps, tokens, and training seconds), final
accuracy, primary/secondary interaction intervals, LR search, loss-threshold
convergence, and available adapter diagnostics. Full-development and subset accuracy
are never combined into one trajectory. Plotting is offline and uses saved reports.
The fixed-setting GSM8K experiment retains its existing measurement schedule.
