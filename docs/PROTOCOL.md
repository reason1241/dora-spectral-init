# Scientific protocol: the tuned MetaMathQA study

This is the protocol behind every result in the report. Settings are Python constants at
the top of [experiments/metamathqa.py](../experiments/metamathqa.py). The resolved
settings and exact measurement IDs are frozen in `settings.json` when a new output
directory is prepared. The paper's copy is
[results/metamathqa/settings.json](../results/metamathqa/settings.json).

## Design

- Base: Qwen/Qwen2.5-1.5B, revision `8faed761d45a263340a0528343f099c05c9a4323`.
- Train: 100,000 retained MetaMathQA examples, source-group-disjoint development split,
  excluding reserved GSM8K questions. The pinned dataset revisions, exclusion policy,
  retained IDs and sample counts are recorded during preparation.
- Evaluate: GSM8K development for selection; official 1,319-example test for final outcomes.
- Rank 16, query/value adapters, gamma 1, adapter dropout 0, FP32 adapters and BF16 backbone.
- Maximum training length 1,024; greedy generation up to 512 tokens.
- Three epochs, effective batch 32, microbatch 8, cosine schedule, 3% warmup, AdamW.
- Conditions: A-S/A-R, D-S/D-R, E-S/E-R, L0 and D0. S/R have matched initial factor
  spectra. A is additive, D detaches the direction norm, E differentiates through it.
  L0/D0 are ordinary LoRA/detached DoRA references.

All eight conditions are required. Attached versus detached is part of the study.
Initial spectra are matched; later effective-update magnitudes are not constrained equal.

## LR selection and confirmation

Each condition screens LRs `1e-5, 2e-5, 2e-4, 5e-4, 2e-3` with tuning seed 10.
All candidates use the full three-epoch schedule and stop at epoch one. The top two
continue their saved optimizer/scheduler/RNG state to epoch three. Rank by development
accuracy, then answer-token NLL, then smaller LR. Freeze the final choice before testing.
Numerical failures are recorded explicitly; infrastructure errors interrupt the command.
This is a budgeted screening procedure, not an exhaustive three-epoch LR optimum.

Confirmation starts fresh at the selected LR on paired seeds
101, 202, 303, 404, 505 and 606. That is 40 screening runs, 16 continuations and
48 fresh confirmation runs across the complete study.

```bash
.venv/bin/python -m experiments.metamathqa prepare --directory outputs/metamathqa-v4
.venv/bin/python -m experiments.metamathqa run --conditions E-S \
  --directory outputs/metamathqa-v4 --wall-hours 16
```

`run` tunes, confirms and tests the requested condition/seeds. Individual commands are
`prepare`, `tune`, `confirm`, `test`, and `analyze`. `--dry-run` describes the requested
work without loading data/models or creating output. Repeat the same command to resume.
Use `CUDA_VISIBLE_DEVICES` to select one native-BF16 CUDA GPU per process.

Teammates can run different conditions in separate output roots, using the same committed
source and frozen settings. Official testing requires the requested run's completed
checkpoint and its condition's locked LR. It does not require other conditions' weights.
Analysis requires all planned paired results. See [combining runs](RUNNING.md#combine-teammates-runs).

## Measurements

Optimizer steps are completed updates, after gradient accumulation. For 100K examples
and effective batch 32 there are 3,125 updates/epoch and 9,375 total.

| Measurement | Examples | Completed optimizer steps |
| --- | --- | --- |
| MetaMathQA development answer-token NLL | Fixed 500, seed 42 | 0, every 500, epoch ends |
| MetaMathQA full development NLL | Entire development split | Final |
| GSM8K development accuracy + NLL | Entire 500 | 0, every epoch end |
| GSM8K accuracy trajectory, confirmation only | Fixed first 128 development IDs | 0, 100, every 1,000, epoch ends |
| GSM8K official test accuracy + NLL | All 1,319 | Completed confirmation only |

At overlapping steps, subset accuracy reuses full-development predictions; no second
generation pass is needed. NLL is global loss sum divided by supervised answer tokens,
including EOS. It is not an unweighted mean of batch losses. Accuracy is a percentage;
parse failures and truncated responses count as incorrect. Exact IDs and schedules are
saved in `measurement_plans`, copied to each run's `measurement_plan`, and read by reports.

Trainer owns loss/LR/gradient history. Development records include step, input-token and
example counts. Token axes count non-padding input tokens, including prompts. Reports do
not claim comparable cumulative training wall time across resumed invocations.

## Analysis

Report spectral-minus-random gaps delta_A, delta_D and delta_E; J = delta_D − delta_A;
attached-minus-detached within spectral and random initialization; and I = delta_E − delta_D.
Also report exact-minus-additive, delta_E − delta_A. Its mean equals I + J, but it is
estimated directly because interval bounds cannot be added; it is descriptive, and adding
it makes no further confirmatory claim.
J remains primary and I secondary in the inferential hierarchy. Secondary does not mean optional.
Paired-seed Student-t intervals describe uncertainty over training seeds on the fixed
benchmark, conditional on the selected LRs. Do not infer equivalence from a nonsignificant
result; use the prespecified practical margin of 2 percentage points and interval width.

Offline analysis produces tidy outcomes, contrasts, measurements, LR search records and
focused endpoint/development figures. It requires no model weights, prepared cache or GPU.
Confirmation runs also keep adapter weights at each epoch boundary (`snapshot_steps`) for
later weight-movement analysis; they change no training, selection or report.

```bash
.venv/bin/python -m dora_spectral.reporting outputs/metamathqa-v4
# The paper's analysis, from the committed evidence:
.venv/bin/python -m dora_spectral.reporting outputs/reproduce/metamathqa  # see reproduce/claim1_metamathqa.sh
```

## Before the full allocation

Run the opt-in [actual-model GPU smoke test](RUNNING.md#gpu-smoke-test) (`examples/06_gpu_smoke.sh`). It checks a longest
batch, finite updates, frozen backbone, compact save/load/resume and records throughput,
peak memory and checkpoint bytes. Generation latency must also be measured on the intended
GPU before scheduling the full study. The 21.6M training-example exposures alone require
60 examples/second to fit 100 GPU-hours; evaluation/initialization/I/O are additional.
No full-study runtime is guaranteed by the CPU tests. The completed study actually used
about 270 H100 GPU-hours: 77 for tuning, 161 for confirmation and 29 for testing.
