# Running the experiments

This guide covers running the study yourself on a GPU. To reproduce the report's claims, start with [Reproducing the paper](../README.md#reproducing-the-paper). The scientific settings are in [PROTOCOL.md](PROTOCOL.md).

## Setup

### Local machine (uv)

You need Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run every command from the repository root.

```bash
uv sync --locked --extra cpu  --extra models --extra analysis   # CPU, macOS or Linux
bash scripts/setup_pace.sh cuda                                 # Linux + NVIDIA (CUDA 12.6 build of torch 2.6)
uv sync --locked --extra analysis                               # analysis only: no torch/transformers needed
uv sync --locked --extra cpu --extra models --extra analysis --group notebooks   # + Jupyter for example 4
```

Docker is an alternative; see the [README](../README.md#setup-and-examples) and `compose.yaml`.

### Georgia Tech PACE ICE (how the paper was run)

1. On GT VPN, open [PACE-ICE OnDemand](https://ondemand-ice.pace.gatech.edu/pun/sys/dashboard) and launch **Microsoft VS Code** with these settings:
   - Node type: **H100** for experiments, or any CUDA 12/13 node for quick tests
   - 1 GPU, 8 CPUs, 128 GB memory
   - Quality of service: default or COC-ICE
2. Clone the repository into `~/scratch/`, which has more space than home. Then run `bash scripts/setup_pace.sh cuda`.
3. Run CPU checks with `.venv/bin/python -m pytest -q`, and the GPU smoke test with `bash examples/06_gpu_smoke.sh`.

## Running the MetaMathQA study

```bash
# Prepare/tokenize the pinned datasets on CPU (writes settings.json, data/prepared.json).
.venv/bin/python -m experiments.metamathqa prepare --directory outputs/metamathqa

# Inspect the eight-arm plan without loading models or writing outputs.
.venv/bin/python -m experiments.metamathqa run --dry-run

# In a single-GPU allocation: tune, confirm (6 seeds) and test one condition.
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m experiments.metamathqa run \
  --conditions E-S --directory outputs/metamathqa --wall-hours 16

# Or run the phases separately.
.venv/bin/python -m experiments.metamathqa tune    --conditions E-S --directory outputs/metamathqa
.venv/bin/python -m experiments.metamathqa confirm --conditions E-S --seeds 101 --directory outputs/metamathqa
.venv/bin/python -m experiments.metamathqa test    --conditions E-S --seeds 101 --directory outputs/metamathqa

# Analyze once all 8 conditions x 6 seeds are present.
.venv/bin/python -m dora_spectral.reporting outputs/metamathqa
```

- **Resume.** Repeat a command to resume interrupted work. Completed runs are skipped. A saved update whose evaluation was interrupted is measured again before training continues. A hard kill resumes from the latest save; there is no mid-accumulation recovery.
- **Allocation.** `--wall-hours` is the total allocation for that invocation. An orderly stop saves a completed update, and SIGINT/SIGTERM request a safe stop.
- **One writer per root.** A second process cannot write to the same root at the same time, so teammates use separate roots.
- **Testing and analysis.** Official tests need only the requested run's completed checkpoint and its condition's locked LR. `run` analyzes automatically only when all conditions and seeds were requested.
- **Costs (1× H100).**

  | Phase | Cost |
  |---|---|
  | Screening run | ~1.2 h (epoch 1) |
  | Promoted continuation | ~2.5 h more |
  | Confirmation run, 3 epochs | 2.6–3.9 h |
  | GSM8K test pass | 0.4–0.65 h |
  | Whole study | ~270 GPU-h |

## Outputs

`outputs/` is Git-ignored working state. `results/` holds exported, reviewable evidence. One experiment root looks like this:

```text
settings.json                Frozen scientific protocol + explicit measurement plans
environment.json             Initial root environment
data/prepared.json           Pinned inputs, sampling/split policy, data identity
data/prepared/, data/svd/    Arrow cache and reusable SVD factors (working state only)
tuning/<condition>/
  promotions.json            LRs selected for continuation
  selection.json             Locked LR, finalists, numerical failures
  lr-<rate>/                 Candidate run, same format as confirmation
confirmation/<condition>-s<seed>/
  run.json                   Scientific identity + actual measurement plan
  invocations.jsonl          Attempt statuses, runtimes, git commit, GPU
  status.json                Latest attempt outcome
  initialization.json        Adapter/initialization audit
  trainer_state.json         Stock Trainer history
  training-summary.json      Completed step/input-token/example counts, memory
  checkpoint-<step>/         Adapter + frozen factors, optimizer/scheduler/RNG state
  snapshots/step-<step>/     Adapter weights at each epoch boundary
  measurements/<name>/step-<step>/{metrics,predictions}.json
test/<condition>-s<seed>/    run.json, metrics.json, predictions.json, ...
test/BASE/                   Pretrained reference
analysis/                    Generated tables, statistics and figures
```

Trainer writes compact PEFT checkpoints that include the frozen initial A/B factors. The pinned base model is rebuilt on load, not copied. Only the newest checkpoint is kept. Saves happen every 500 updates, at measurement points and on an allocation stop.

## Combine teammates' runs

Each person runs their assigned conditions from the same committed source, in their own root. Then each person exports their root into one collection, which leaves out data caches, checkpoints and weights:

```bash
.venv/bin/python -m dora_spectral.reporting.export outputs/metamathqa results/metamathqa
.venv/bin/python -m dora_spectral.reporting results/metamathqa
```

The exporter requires identical `settings.json` and run identities. It rejects conflicting completed results instead of overwriting them. `results/metamathqa` was assembled this way from four roots. To resume someone else's *training*, copy their working run, including checkpoints and prepared data, not just the export.

## GPU smoke test

`bash examples/06_gpu_smoke.sh`, which is the same as `RUN_GPU_SMOKE=1 pytest tests/test_gpu_smoke.py`, does the following on one native-BF16 GPU:
1. Loads the pinned Qwen2.5-1.5B with an E-S adapter.
2. Trains a full-length synthetic batch, saving and resuming up to three updates.
3. Checks that losses are finite and the backbone stays frozen.
4. Reloads the compact adapter.
5. Records peak memory, update/save/load latency and one-prompt generation latency in `gpu-pilot.json`.

## Inference cost

```bash
# Freshly attached adapter (what reproduce/claim2_inference.sh does):
.venv/bin/python -m experiments.inference_cost --untrained E-S --output outputs/inference/E-S-s606.json
# A trained checkpoint (run.json must sit beside the checkpoint directory):
.venv/bin/python -m experiments.inference_cost \
  outputs/metamathqa/confirmation/E-S-s606/checkpoint-9375 --output outputs/inference/E-S-s606.json
INFERENCE_DIR=outputs/inference FIGURES_DIR=outputs/inference .venv/bin/python scripts/plot_inference_cost.py
```

The benchmark feeds identical synthetic inputs to the base model, the unmerged adapter, and the same adapter merged into the weights. By default it uses batch 1, a 256-token prompt and exactly 32 generated tokens, with 5 warmups and 20 repeats. It records synchronized CUDA wall time for the prompt forward pass and for generation including prefill. Loading and merging happen outside the timed sections. The committed `results/inference` used the trained seed-606 checkpoints. `scripts/plot_inference_cost.py` prints the latency ratios and draws report figure `04-inference-cost` for whichever conditions are present.

## Qwen2.5-7B check

`--model-size 7b` reruns the eight conditions on Qwen2.5-7B, without tuning, at each condition's locked 1.5B learning rate. It keeps the 3-epoch cosine schedule but stops after epoch 1 (3,125 updates), with microbatch 2 and the same effective batch of 32. The defaults are seed 606 and the root `outputs/metamathqa-7b`. `settings.json` records the learning rates and their source runs.

```bash
.venv/bin/python -m experiments.metamathqa run --model-size 7b --stop-after-epochs 1 --seeds 606
# Inference cost of one trained 7B adapter:
.venv/bin/python -m experiments.inference_cost \
  outputs/metamathqa-7b/confirmation/E-S-s606/checkpoint-3125 --output outputs/inference/7b/E-S-s606.json
```

Repeat the same `--stop-after-epochs` when resuming. For more seeds, pass them explicitly, for example `--seeds 101 606`. The committed results are in `results/metamathqa-7b/` and `results/inference/7b/`.

## Progress output and optional alerts

Trainer prints one line per optimizer step. Generation reports progress at most every 30 s. Set `DORA_PROGRESS_SECONDS` to change the interval, or `0` to print every batch.

Optional Telegram alerts report when a stage, or an inference benchmark, completes, stops or fails. They are off unless credentials exist, and they never change outcomes.

```bash
export TELEGRAM_BOT_TOKEN=... TELEGRAM_CHAT_ID=...   # or the Git-ignored file below
cp configs/telegram.example.json configs/telegram.local.json && chmod 600 configs/telegram.local.json
.venv/bin/python -m dora_spectral.notifications          # delivery test
```
