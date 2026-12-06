# Experiments

Recipes compose dataset preparation, PEFT construction, Trainer, measurements and reporting.
They contain explicit scientific settings; there is no YAML configuration framework.

- [metamathqa.py](metamathqa.py): LR tuning and six-seed confirmation for all eight arms.
  The [protocol](METAMATHQA.md) is authoritative for this study.
- [rank_sensitivity.py](rank_sensitivity.py): separate fixed-setting GSM8K comparison at
  ranks 4/8/16/32, conditions A-S/A-R/D-S/D-R, seeds 101/202/303, LR `1e-4`, gamma 1,
  three epochs. This experiment retains its original research scope.

```bash
.venv/bin/python -m experiments.rank_sensitivity run --ranks 16 \
  --conditions D-R --seeds 101 --directory outputs/ranks-v4 --wall-hours 16
.venv/bin/python -m experiments.metamathqa run --conditions E-S \
  --directory outputs/metamathqa-v4 --wall-hours 16
```

Add `--dry-run` to preview work. Use one native-BF16 CUDA GPU; select it with
`CUDA_VISIBLE_DEVICES`. `--wall-hours` covers the invocation, not each individual run.
Repeat commands against the same directory to resume.

Rank commands are `prepare`, `train`, `test`, `analyze`, `run`. It measures development
NLL at 0/10/25/50/100 and epoch/final steps within the horizon, on up to 500 fixed IDs.
It generates 128 development answers at epochs one and two, and 500 at epoch three.
The fixed 128 trajectory at epoch three reuses those 500 predictions. Official testing
requires the requested run's completed checkpoint; analysis requires all paired runs.

Preparation, analysis and dry runs do not require a GPU. The two recipes use the same
measurement record format and reporter. See [run commands](../docs/RUN_STUDY.md),
[artifacts and sharing](../docs/OUTPUTS.md), and [verification](../docs/TEST_PLAN.md).

## Inference cost

On a single H100, pass a Trainer checkpoint from a run with `run.json` beside the
checkpoint directory. This uses the checkpoint's model revision and adapter settings.

```bash
.venv/bin/python -m experiments.inference_cost \
  outputs/metamathqa-es-er-mb8/confirmation/E-S-s606/checkpoint-9375 \
  --output outputs/inference/E-S-s606.json
```

The benchmark uses identical synthetic inputs for the base model, the unmerged adapter,
and the same adapter merged into the model weights. Default batch size is 1 with a 256-token
prompt and exactly 32 generated tokens. It records synchronized CUDA wall time for the
prompt forward pass and for generation including prefill, using 5 warmups and 20 repeats.
The JSON contains individual timings, median and p95 latency, peak allocated GPU memory,
generation throughput, and a prefill logit comparison between unmerged and merged modes.
Checkpoint loading and merging happen outside the timed sections. These measurements
describe the repository's PyTorch/PEFT implementation.
