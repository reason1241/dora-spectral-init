# Study guide and checklist

This guide describes the earlier YAML workflow. Start new work with the
[Python experiments](../experiments/README.md). See [outputs](OUTPUTS.md) for explicit archives.

Use the checkboxes below as a template; record completion with each study's report data.
Keep this shared guide unchecked. See the [test plan](TEST_PLAN.md) for experiment details.
Default core: one configured rank (default 16), eight conditions, three confirmation seeds.
The rank-sensitivity extension uses four conditions and directly locked fixed settings.

Run from the repository root. Commands use explicit example paths; edit them for your study.
No environment-variable setup or shell shortcut is required.

Keep code, dependencies, and data fixed. GPU stage commands use a 16-hour cap;
reduce it if the remaining allocation is shorter.
Repeat a stage command to resume; finished jobs are skipped. Finish each stage before the next.
Choose fresh validation/study directories for new runs, or point to compatible existing evidence.
Runtime is recorded automatically. Unknown allocated GPU-hours and idle time are omitted.
GPU stages use `scripts/run_study.py` to show evaluation counts and evidence-copy progress.
It calls the study runner and exports the recorded evidence.

## Automatic pipeline for each team member

Install the environment once with `bash scripts/setup_pace.sh cuda`, then run the following
from the repository root **inside an allocated GPU session**. Each teammate changes only
the rank, using the same recipe and code revision:

```bash
.venv/bin/python scripts/run_pipeline.py --rank 8 --wall-hours 16
```

The launcher runs CPU tests → data preparation → GPU validation → study initialization →
pilot → freeze → diagnostics → screening → promotion → selection → confirmation →
official-test evaluation → analysis (including two-way bootstrap intervals). Each stage
starts automatically after the previous stage succeeds. Existing validation, pilot,
provenance, selection-lock, and confirmation gates still apply. Test data opens only after
locked confirmation completes. Decide the team's ranks and recipe before test inspection.

CPU tests run once per new rank directory; completed tests are reused on restart. To omit
them for every requested rank, add `--skip-unit-tests`. This flag can also be added when
resuming an existing pipeline. It records `unit-tests` under `skipped` in `pipeline.json`,
without marking tests as passed. GPU validation and study gates still run. Omit the flag
on a later invocation to run previously skipped tests.

Each stage prints its UTC start/finish timestamps and elapsed wall-clock time (`HH:MM:SS`).
Every rank also saves `stage-timings.csv` and the same records in `pipeline.json` under
`stage_timings`, with a separate row for each attempt, including failures and retries.
These durations include CPU work, I/O, model loading, and subprocess runtime, rather than
only GPU compute. Skipped tests have a `skipped` row with zero duration. Queue time and
idle time between invocations are excluded. Already completed stages from older runs have
no timing rows; a forced kill can leave an attempt with unknown finish time and duration.

The default recipe is `configs/experiment.yaml` (LR × gamma search). To use fixed gamma
and early confirmation curves, everyone should instead use:

```bash
.venv/bin/python scripts/run_pipeline.py --rank 8 \
  --config configs/fixed_gamma.yaml --wall-hours 16
```

`runs/rank-8/` contains the copied rank-specific configuration, isolated data/SVD cache,
numbered validation attempts, `study/`, `unit-tests.xml`, and `pipeline.json` with current
status and completed stages. Rank 32 uses `runs/rank-32/`, and so on. Report evidence and
analysis remain in the output directory; checkpoints stay
under the pipeline's `study/`. Keep the whole run directory to resume. For another study
at the same rank, choose a fresh `--directory runs/rank-8-fixed-gamma`.

`--wall-hours` is the **total budget for this invocation**, including tests, preparation,
validation, and all study stages. Set it below the time remaining in your GPU allocation.
The default is 16 hours; it does not mean a whole study will finish within 16 hours.
The launcher reserves two minutes for shutdown and does not submit or renew scheduler jobs.
Run the same command in the next allocation to skip completed stages and resume unfinished
training. A timeout or failed gate/job stops the pipeline with a nonzero exit code; inspect
the error before restarting. Interrupted or failed GPU validation restarts in a fresh
numbered directory, preserving previous evidence. Finished validation is reused.

The default per-worker cap is 57,600 seconds, shortened to fit the remaining allocation;
`--job-seconds` overrides it. GPU validation has its own cap, `--validation-seconds 7200`.
The validation-only 32-example overfit probe defaults to 100 updates. If this learning
gate fails, inspect the retained `validation-N/validation.json` and `criteria.json`.
The absolute final-NLL threshold remains 0.1 and the final/initial ratio must be below
0.2; a low rank may require more updates to meet both. Retry in the same pipeline
directory with `--validation-overfit-steps 200` to investigate, without relaxing either
threshold. A fresh numbered validation attempt records the new probe length; this
does not change the study's three training epochs or its LR/gamma recipe. Previously
passed validation is reused. Increasing the probe length does not guarantee a pass;
repeated failure still requires investigation rather than disabling the gate.
Increasing either cap on restart is allowed. Changing the recipe, rank, package versions,
or package source requires a new directory. The launcher prevents simultaneous runs in
the same pipeline directory. Optional `--data runs/data` reuses compatible prepared data;
prepare it before sharing it between concurrent launchers.

For a persistent console record, redirect output in your scheduler job or use:

```bash
mkdir -p logs
.venv/bin/python -u scripts/run_pipeline.py --rank 8 --wall-hours 16 \
  > logs/rank-8.log 2>&1
```

Individual stage commands remain available below for investigation. The pipeline manages
its own new study; it does not adopt an existing manually run study directory. Existing
optional Telegram stage alerts continue through `scripts/run_study.py`.

### Run several ranks automatically with fixed settings

The same launcher accepts `--ranks` in place of `--rank` and runs them sequentially on
the allocated GPU. The supplied rank-sensitivity recipe fixes gamma at 1 and the base
learning rate at `1e-4` for all ranks and conditions (gamma is unused by L0/D0). The
warmup/cosine schedule remains active. Agree on the recipe values before launching.

```bash
.venv/bin/python scripts/run_pipeline.py --ranks 4 8 16 32 \
  --config configs/rank_sensitivity.yaml \
  --directory runs/fixed-rank-sweep --wall-hours 16
```

Each rank completes the full pipeline before the next starts. Evidence and checkpoints
are isolated under `runs/fixed-rank-sweep/rank-4/`, `rank-8/`, etc. The **whole sweep
shares the 16-hour invocation budget**. Failures stop the sweep; rerun the same command
to skip finished ranks/stages and resume unfinished work in the next allocation. This
does not submit scheduler jobs or guarantee that every rank fits into one allocation.
This recipe uses A-S/A-R/D-S/D-R and three fresh confirmation seeds: twelve replicas per
rank. It locks the configured LR/gamma directly, skipping screening and promotion; there
are no tuning-seed candidate runs. The pilot profiles only the active conditions. Separate
exact-versus-detached diagnostic trajectories are skipped because the exact arms are absent;
the GPU correctness validation and per-run weight diagnostics remain active. The launcher
also accepts other recipes for rank sweeps; `--ranks` itself does not fix the search grid.

The new recipe records development NLL during confirmation at optimizer steps
`0, 10, 25, 50, 100, epochs, final` on the same 500 development examples. It adds no
early answer generation; the standard epoch-end accuracy evaluations remain in place.
The previous rank-8/rank-16 studies used empty tracking schedules, so they contain only
epoch-end development NLL rather than these early measurements.

### Configure conditions and fixed versus searched settings

When `conditions` is omitted, all eight conditions remain the default, in their original
order: A-S/A-R/D-S/D-R/E-S/E-R/L0/D0. A nonempty list of unique supported names restricts
the study's pilot, search, confirmation, test jobs, forecasts, tables, and plots. For example:

```yaml
conditions: [A-S, A-R, D-S, D-R]
study_mode: fixed
search:
  gammas: [1.0]
  learning_rates: [0.0001]
  baseline_learning_rates: [0.0001]
```

`study_mode` defaults to `search`, preserving screening, promotion, and selection. Setting
it to `fixed` requires exactly one LR and (for controlled arms) one gamma in the applicable
grids; specified values are locked after pilot/freeze without tuning-seed training. Ordinary
L0/D0 use only `baseline_learning_rates` and ignore gamma. The three-epoch schedule, paired
seeds, checkpoint resume, tracking checks, and test-access gates are preserved in both modes.
Correctness validation still checks the adapter implementations, including exact DoRA.
The separate `diagnose` stage runs only exact/detached pairs that are both selected.

The four-condition analysis reports ΔA, ΔD, and J. It omits unavailable exact-gradient
contrasts and plots; fixed mode produces no search-surface plot. Subsets without all four
primary cells cannot estimate J. This is a focused extension, with no claims about omitted
conditions; retain all original results when reporting completed eight-condition studies.

Start these new experiments in fresh directories. Existing frozen studies remain tied to
their original package sources and configuration; use their original code to continue them.
Historical evidence remains readable for offline analysis. Do not edit old manifests or
remove completed conditions to convert an existing study into the reduced protocol.

### Shared settings and condition names

These are the current [configuration](../configs/experiment.yaml) and [runner](../src/dora_spectral/workflows/study.py) defaults;
an existing study uses its saved `config.yaml` and `study.json`.

| Setting | Used throughout, unless a step says otherwise |
| --- | --- |
| Model/data | Revision-pinned Qwen2.5-1.5B **base** and GSM8K `main` |
| Adapters | Configured rank on every `q_proj`/`v_proj`; alpha = rank (multiplier 1); backbone frozen |
| Training | Three epochs; batch 32, microbatch 4 (eight accumulation chunks per full batch); answer/EOS-token loss only |
| Optimizer | AdamW: betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay 0; global gradient clipping 1.0; one LR for factors and DoRA magnitudes |
| Schedule | 3% warmup, then cosine decay over the **full three-epoch horizon**, including during short runs |
| Numerics | BF16 backbone computation; FP32 adapters/norms; dropout off; SDPA; gradient checkpointing off |
| Lengths/scoring | Training limit 1,024 tokens; greedy generation, at most 512 new tokens, evaluation batch 4; exact numeric answer after the last `####`; malformed/truncated outputs count as wrong |

`A-S/A-R` = additive adapters; `E-S/E-R` = DoRA with exact denominator gradients;
`D-S/D-R` = DoRA with the denominator detached. `S` uses principal SVD directions;
`R` uses random orthonormal directions with matching singular values. In these six controlled
arms, gamma scales the initial factor product (each factor scales by √gamma), and the frozen
initial product is subtracted so every arm starts at the base model's effective weights.
`L0/D0` are ordinary LoRA/detached DoRA with Kaiming-uniform A and zero B.

Evaluation counts below refer to generated answers. Selection and epoch-end pilot/development answer NLL
(negative log-likelihood) use the full corresponding 500-example split. Additional tracked
measurements use the fixed prefixes configured below.

An **epoch** is one pass through the training set; an **optimizer step** updates the
adapter parameters using a batch of up to 32 examples, accumulated in microbatches of 4.
For the completed rank-8 study, all 6,473 training examples were retained:
`ceil(6473 / 32) = 203` steps per epoch. Thus the three-epoch confirmation endpoints
are steps 203, 406, and 609. A 100-step pilot/diagnostic run is less than one epoch;
it is not 100 epochs. Actual epoch boundaries are calculated from the retained data.

**Training loss** is answer-token NLL on the current training batch, computed for gradient
updates; the examples change from step to step. **Development NLL** uses the same loss
definition on the fixed held-out development set, with no gradient updates. Development
is the validation set used to compare settings; the official test set is separate. Both
NLL measurements score reference solution tokens with the reference prefix provided
(teacher forcing), rather than grading a freely generated numerical answer. The separate
500-example pilot split is held out for feasibility checks. The GPU *validation stage*
checks implementation correctness and is distinct from the development/validation dataset.

## 1. Install and check

```bash
bash scripts/setup_pace.sh cuda
.venv/bin/python -m pytest -q --junitxml="reports/$USER/unit-tests.xml"
```

- [x] Install locked dependencies, pass CPU tests, and save their JUnit results.

Install Python 3.11 dependencies with the PyTorch 2.6.0 CUDA 12.6 build and PEFT 0.18.1.
CPU tests check adapter initialization/gradients, data and scoring, training/resume,
diagnostics, study locks, reporting, and launcher behavior. No hyperparameters are tuned here.

## 2. Prepare data

```bash
.venv/bin/python -m dora_spectral.workflows.experiment prepare --data runs/data
```

- [x] Create or verify the pinned training/pilot/development splits (`prepared.json`).

Hash-sort GSM8K's 7,473 training examples into 500 pilot, 500 development, and 6,473 training
examples before length filtering; keep normalized-question duplicate groups together.
Remove calculator annotations, mask prompt/padding tokens, and append EOS. Exclude training
examples exceeding 1,024 tokens and record their IDs; retain every pilot/development example.
Save split IDs, lengths, revisions, and checksums. Official-test data stays unopened.

## 3. Validate on H100

```bash
.venv/bin/python -m dora_spectral.workflows.validation \
  --data runs/data --directory runs/validation-h100 --seconds 7200
```

- [x] Pass initialization, gradient, overfit, memory, and resume gates (`validation.json`: `passed: true`).

Use LR `1e-4`, gamma `1`, seed `0`, and the shared settings:

- Check base-weight/logit equality for all eight conditions and cache SVDs at the configured rank. Verify additive/exact/detached gradients against independent dense references, plus an FP64 exact-DoRA gradcheck.
- Overfit `E-S` on the same 32 training examples for 100 updates (schedule horizon 100); require final answer NLL < `0.1` and < 20% of its initial value, with backbone weights unchanged.
- Run one update on the 32 longest retained training examples; require ≥10% GPU memory headroom.
- Compare `E-R` trained uninterrupted for six updates with a three-update checkpoint resumed to six; require matching adapter states.
- Record base NLL on all 500 pilot examples and generation on the first 16 for later feasibility/timing comparisons.

Reuse a passed validation only when its runtime code, configuration, data, and package versions match.
Orchestration/analysis-only edits do not require another GPU validation.
Otherwise validate in a fresh directory; compatible prepared data/SVD caches can be reused.

## 4. Initialize the study

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main init \
  --data runs/data --validation runs/validation-h100 \
  --target-hours 100
```

- [x] Save the configuration, grid, planning target, and seeds in a fresh study directory (`study.json`).

Register all eight conditions, the YAML search grid (defaults in step 8), tuning seed `10`, confirmation seeds
`101/202/303`, and a practical interaction margin of **2 percentage points** (`--margin 2`).
Compute steps per epoch as `ceil(retained_training_count / 32)` and the full horizon as three
times that count: normally **203/609 updates**. Bind the study to validation, source, package,
and data hashes; this step launches no training.

Point `--validation` to the validation directory that passed for this study.
100 hours is a planning estimate, not a limit: exceeding it never blocks jobs or shortens training.
Each option uses the specified epochs; per-job/allocation time limits allow checkpoint resume.

## 5. Run the measured pilot

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main pilot \
  --wall-hours 16 --job-seconds 3600
```

- [x] Finish short profiles and the slowest condition's three-epoch pilot (`pilot.json`: `passed: true`).

All pilot jobs use LR `1e-4`, gamma `1`:

- Run `D-S/D-R/E-S/E-R` for 100 updates each on seeds `0/1/2` (12 profiles).
- Run `A-S/A-R/L0/D0` for 20 updates each on seed `0` (four profiles).
- Generate answers for the first 16 pilot questions per profile. Choose the condition with
  the highest mean training seconds/update, resume its seed-0 run to three epochs, and score all 500 pilot questions.

The full pilot must beat base-model pilot NLL, achieve **5–90% accuracy**, and have ≤1% truncation.
`--wall-hours` caps this stage invocation; `--job-seconds` caps each child attempt, including evaluation.
Training resumes from checkpoints; unfinished evaluation restarts. Increase `--job-seconds`
if evaluation alone cannot finish within that limit.

## 6. Freeze the study

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main freeze
```

- [x] Pass the pilot, save a runtime forecast, and freeze the protocol (`frozen.json`).

Verify validation/pilot success and lock the study manifest. Forecast remaining search,
confirmation, diagnostic, and test cost using the slowest measured training/evaluation rates
and measured overhead. No training or hyperparameter selection occurs here.

## 7. Run mechanism diagnostics

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main diagnose \
  --wall-hours 16 --job-seconds 1800
```

- [x] Finish four DoRA runs comparing exact/detached updates at steps 0/50/100 (`counterfactuals.jsonl`).

Train `E-S/E-R/D-S/D-R` for 100 updates with **seed `40`, LR `1e-4`, gamma `1`**;
generate answers for the first 16 pilot questions afterward. At updates 0/50/100, use the
same two training examples and saved model/AdamW state to try both exact and detached,
clipped updates, then restore the state. Compare effective-weight step norms/directions,
answer-NLL changes, and token KL, including local probes scaled to 0.1× the smaller step norm.
These probes explain local update behavior; they do not select settings.

## 8. Screen, then promote

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main screen \
  --wall-hours 16 --job-seconds 3600
.venv/bin/python scripts/run_study.py --directory runs/study-main promote \
  --wall-hours 16 --job-seconds 3600
```

- [x] `screen`: finish 96 one-epoch candidates, scoring 256 development questions (`search/`).
- [x] `promote`: continue up to 24 finalists to three epochs and score all 500 (`promotions.json`).

| Conditions | Settings screened per condition, all on seed `10` |
| --- | --- |
| Six controlled arms (`A-S/A-R/D-S/D-R/E-S/E-R`) | Gamma `{0.1, 0.3, 1}` × LR `{2e-5, 1e-4, 5e-4, 2e-3}` = 12 candidates each |
| Ordinary baselines (`L0/D0`) | 12 log-spaced LRs from `2e-6` to `2e-3` inclusive (`2e-6 × 1000^(i/11)`, `i=0…11`); gamma fixed at 1 and unused by zero-B initialization |

Screen for one epoch (normally 203 updates), using the first 256 saved development IDs for
accuracy. Rank by higher accuracy, then lower full-development NLL, lower LR, and lower gamma.
For each controlled arm promote the best LR **at each gamma**; for each baseline promote its
top three LRs. Resume those checkpoints/optimizer states to three total epochs (normally 609
updates), then rerank using all 500 development questions. Initialization and data order are
paired across conditions/settings within each seed; their random streams are separate.

Retain numerical failures; require a usable finalist for every condition.

## 9. Select, then confirm

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main select
.venv/bin/python scripts/run_study.py --directory runs/study-main confirm \
  --wall-hours 16 --job-seconds 3600
```

- [x] `select`: lock eight winning configurations (`selection.json`, `selection-lock.json`).
- [x] `confirm`: finish 24 full runs on seeds 101/202/303, with development checks each epoch (`confirmation/`).

Select one three-epoch finalist per condition by the same accuracy/NLL/LR/gamma ranking;
record whether its LR/gamma lies at a grid boundary. A single-value grid is labeled fixed,
not a search-boundary warning. Freeze each winner's LR and gamma.
Train **eight conditions × three fresh paired seeds** from initialization for three epochs;
score the first 128 development questions after epochs 1 and 2 and all 500 after epoch 3.
Use the final checkpoint for every run. Intermediate checks do not trigger early stopping,
checkpoint selection, or retuning.

## 10. Evaluate the official test

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main test \
  --wall-hours 16 --job-seconds 3600
```

- [x] After all confirmations finish, score the base and final replicas on all 1,319 questions (`test/`).

Verify all locked confirmation results, then evaluate **25 models**: the unadapted base once
and all 24 final confirmation checkpoints. Use the shared greedy/512-token/strict-answer
rules and compute answer NLL on all 1,319 examples. Save per-question predictions, correctness,
truncation, and provenance for paired analysis.

Keep settings, scoring rules, and seeds unchanged after opening the test.

## 11. Analyze on CPU

```bash
.venv/bin/python scripts/run_study.py --directory runs/study-main analyze \
  --resamples 10000 --two-way
```

- [x] Verify paired predictions and inspect statistics, CSV tables, and PNG figures (`analysis/` in the report folder).

Recompute strict correctness and verify identical question IDs/references across all models.
Compute spectral-minus-random accuracy gaps `ΔA`, `ΔD`, and `ΔE`; the primary interaction is
`J = ΔD − ΔA`, and the secondary detachment interaction is `I = ΔE − ΔD`.
Report paired-seed Student-t 95% intervals against the frozen ±2-point margin, 10,000 paired-question
bootstrap resamples (seed `722`), and, with `--two-way`, joint seed/question bootstrap intervals.
Seed intervals condition on this test set and selected settings; question bootstrap intervals
condition on the trained models. Export accuracy/seed variability, search boundaries, failures,
mechanism measurements, runtime/memory tables, and figures; no further model tuning occurs.

<details>
<summary>Analyze copied results on your laptop instead</summary>

```bash
uv sync --locked --extra cpu --extra models --extra analysis
.venv/bin/python scripts/run_study.py \
  --directory "reports/<execution-user>/<study>" analyze --resamples 10000 --two-way
```

Replace the placeholders with the original execution username and study name.

</details>

## Status and saving

```bash
.venv/bin/python -m dora_spectral.workflows.study --directory runs/study-main status
.venv/bin/python -m dora_spectral.reporting.export --runs runs/study-main
```

`status` shows recorded runtime and lock state. Evidence remains in the output directory;
`reporting.export` creates a report copy when requested. Commit the report folder when ready.
Back up checkpoints in `runs/` separately for resume. Check a milestone only after all required jobs finish.

## Telegram alerts (optional)

Create a bot with [@BotFather](https://t.me/BotFather), then open your bot and press **Start**.
Get your chat ID from `message.chat.id` in the bot's
[getUpdates response](https://core.telegram.org/bots/api#getupdates).

```bash
cp configs/telegram.example.json configs/telegram.local.json
chmod 600 configs/telegram.local.json
```

This creates a Git-ignored credentials file readable only by your account. Edit its `bot_token`
and `chat_id`, then send a test alert from the cluster:

```bash
.venv/bin/python scripts/run_study.py --telegram-test
```

Run the study commands above normally. Each invocation from `init` through `analyze` sends one
completion or stop alert with its stage, study path, execution user/host, and elapsed time.
`screen` and `promote` each send their own alert. Direct installation, preparation, and
validation commands do not send stage alerts. `scripts/run_pipeline.py` additionally sends
a pipeline-failure alert for caught errors or interruptions, including its direct CPU-test,
preparation, and validation stages. The alert identifies the rank and stage when state is
available, using the same local credentials. Study-stage failures can produce both the
existing study alert and a pipeline-failure summary. Delivery failures do not change the
pipeline exit code. Forced process kills or node loss can prevent any in-process alert.
Telegram failures do not change experiment outcomes. Forced termination or node loss may prevent alerts.
Alerts apply when a command is next launched or resumed; already-running processes keep their old code.
Remove the local credentials file to disable alerts; no environment variables are required.
These launcher-only changes preserve existing studies and checkpoints.

## Different rank

The runner accepts positive integer ranks supported by the target weight dimensions.
Use **one rank per study**; each rank gets its own search and confirmation. No code edit is needed.
The selected conditions, three epochs, and required per-run diagnostics stay the same.

Example for rank 8:

1. Copy the configuration, then change `rank: 16` to `rank: 8` in the copy.

   ```bash
   cp configs/experiment.yaml configs/rank8.yaml
   ```

2. Validate that rank on H100 using a fresh directory.

   ```bash
   .venv/bin/python -m dora_spectral.workflows.validation --config configs/rank8.yaml \
     --data runs/data --directory runs/validation-r8 --seconds 7200
   ```

3. After passing validation, initialize a separate study.

   ```bash
   .venv/bin/python scripts/run_study.py --directory runs/study-r8 init \
     --config configs/rank8.yaml --data runs/data --validation runs/validation-r8
   ```

Repeat steps 5–11 with `runs/study-r8`, independently tuning LR × gamma for that rank.
Reuse prepared data; SVD caches are separated by rank. Alpha automatically equals rank.
Choose the ranks to compare before official-test inspection, and keep each rank's results separate.


## Search settings and fixed gamma

`configs/experiment.yaml` preserves the original rank-16 LR × gamma grid, selection rules,
and epoch-end evaluations. `configs/fixed_gamma.yaml` sets gamma to 1 and adds early
confirmation measurements. Copy either recipe to change settings before validation:

```yaml
rank: 8
search:
  gammas: [1.0]                    # One value fixes gamma; multiple values search it.
  learning_rates: [0.00002, 0.0001, 0.0005, 0.002]
  baseline_learning_rates: [0.000002, 0.00002, 0.0002, 0.002]
```

These are illustrative ranges, not a guarantee that they contain the optimum. Baselines
`L0/D0` use only `baseline_learning_rates`; gamma does not affect their zero-B initialization.
A single learning rate also works as a fixed setting. Omitting `search` retains the original
ranges. Supplied lists must contain distinct finite positive numbers.

The screen contains `6 × number of gammas × number of controlled LRs + 2 × number of baseline LRs`
candidates. Promotion keeps one LR per gamma in each controlled condition and up to three
LRs per baseline. The supplied fixed-gamma recipe therefore screens 48 candidates and promotes
up to 12, versus 96 and 24 in the original recipe. Confirmation still selects one winner per
condition, with LR tuned independently. Rank is not selected inside that search.

For the supplied fixed-gamma recipe, validate and initialize with the same configuration:

```bash
.venv/bin/python -m dora_spectral.workflows.validation --config configs/fixed_gamma.yaml \
  --data runs/data --directory runs/validation-fixed-gamma --seconds 7200
.venv/bin/python scripts/run_study.py --directory runs/study-fixed-gamma init \
  --config configs/fixed_gamma.yaml --data runs/data --validation runs/validation-fixed-gamma
```

Then use that study directory for steps 5–11. Subsequent stages read the saved configuration;
editing the source YAML does not change an initialized study. Use a new study directory for
any changed protocol. This code update changes runtime fingerprints: old frozen runs require
their original code to resume. Historical evidence remains readable for offline analysis.

## Additional measurements

The fixed-gamma recipe uses:

```yaml
diagnostic_steps: [0, 1, 10, 50, 100, epochs, final]
tracking:
  accuracy:
    steps: [0, 25, 50, 100, epochs, final]
    examples: 128
  loss:
    steps: [0, 10, 25, 50, 100, epochs, final]
    examples: 500
```

Integers mean completed optimizer updates; 0 is initialization. `epochs` resolves to each
epoch end and `final` to the full training horizon. Duplicate points are removed. Each metric
uses the same ordered development prefix across conditions, seeds, and steps. Counts must be
between 1 and 500. `tracking: {}` preserves the original epoch-end evaluations. A metric with
no steps requests no additional measurements for that metric.

Extra accuracy/loss evaluations run **only during confirmation**. The selection evaluations
remain unchanged. A standalone `experiment run` opts in with `--track --split development`.
Measurements do not select checkpoints or trigger early stopping. Evaluation restores model
mode and RNG state; training continues with the full three-epoch LR schedule. Epoch-end
predictions and full-development loss are reused when they cover the requested subset.

Generation adds compute, particularly at step 0. Loss is cheaper but still has a cost.
Scheduled points use the existing checkpoint/resume path and add checkpoint overhead.
The forecast estimates extra generation and loss from measured rates; absent a loss timing,
it uses an overhead-based approximation. Checkpoint and diagnostic overhead remain approximate.
`diagnostic_steps` applies to training runs with diagnostics enabled, not only confirmation;
the final geometric measurement is always retained.

The following evidence is recorded in each run; use the explicit exporter above
when retaining a historical report copy:

| File | Contents |
| --- | --- |
| `training.jsonl` | Existing loss/LR/gradient/clipping records, plus examples and supervised answer/EOS tokens processed, cumulative counts, and training seconds |
| `tracking/step-N/loss.json` | Development NLL, fixed subset IDs/count, selected settings, cumulative training counts/times |
| `tracking/step-N/accuracy.json` and `predictions.json` | Accuracy, truncation/parse-failure rates, greedy decoding settings, and per-question outputs |
| `training-timing.json`, `evaluation-timing.json`, `invocations.jsonl` | Training, diagnostic, checkpoint, and evaluation durations; invocation wall time remains the overall accounting source |
| `analysis/learning-curves.csv` | Measurements with rank, gamma, LR, subset IDs/counts, steps, tokens, and time |
| `analysis/figures/learning-curves-*.png` | Accuracy/NLL against steps, supervised tokens, and recorded training seconds; individual seeds, mean, and ±1 seed SD |

Training seconds exclude evaluation, diagnostics, and checkpoint I/O. Evaluation seconds are
cumulative measured evaluation cost, including retries; reused endpoint measurements contribute
once to tracking totals. Invocation phase `tracking_endpoint` covers any extra endpoint evaluation
and record writing; reused evaluations are already charged to `answer_nll`/`generation`.
Counted examples/tokens describe committed training updates; time can include interrupted work.
Time-curve means use corresponding checkpoints' mean training time, not interpolation to equal
wall time. Seed SD bands describe variability, not confidence intervals.

Historical results retain their available epoch-end measurements. Their elapsed training times
include diagnostic/checkpoint work, and the CSV labels that definition; missing token counts and
early measurements are not reconstructed. New plots distinguish fixed gamma from independently
selected gamma. Fixed gamma matches initial controlled-arm spectra at a given rank; it does not
force later effective update norms to match.
