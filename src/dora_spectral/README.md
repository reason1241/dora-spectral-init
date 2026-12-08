# Source map

| Module | Responsibility |
| --- | --- |
| `adapters/initialization.py` | SVD once per layer; spectral and spectrum-matched random factors (`decompose`, `initialize_factors`). |
| `adapters/model.py` | `attach()`: stock PEFT LoRA/DoRA layers plus `ControlledVariant`, the small extension that adds frozen initial factors and the exact/detached DoRA rule. |
| `data/` | Pinned datasets, group-disjoint splits and exclusions, prompt masking, Arrow persistence and collation. |
| `models.py` | Pinned tokenizer and backbone construction. |
| `training.py` | One Hugging Face Trainer call, compact checkpoint restore, a measurement/stop callback. |
| `evaluation.py` | Token-weighted answer NLL, greedy generation, state restoration. |
| `measurements/` | Saved development plans, their execution, GSM8K scoring. |
| `runs.py` | Run settings and run-specification values. |
| `tuning.py` | Fixed LR grid, promotion, immutable selection. |
| `tracking.py`, `execution.py` | Run identity, producer context, attempt status, allocation and signal handling. |
| `notifications.py` | Optional, best-effort stage alerts. Never required and never changes outcomes. |
| `reporting/` | Reader and report pipeline, paired statistics, tidy tables and figures (`python -m dora_spectral.reporting ROOT`), evidence export (`reporting.export`), training-time curves (`reporting.elapsed_time`, used by `scripts/plot_training_cost.py`). |
| `common/` | Shared IO, schedules, seed streams, progress lines, numerical setup. |

## How one experiment runs

The entry point is the recipe, [`experiments/metamathqa.py`](../../experiments/metamathqa.py). For one condition it:
1. prepares the declared data;
2. builds a PEFT model with `attach`;
3. passes a saved development-measurement plan to the training callback;
4. calls `training.train`.

`training.train` constructs a stock Hugging Face Trainer, which handles loss, batching, accumulation, optimization, scheduling and checkpoint resume. The callback measures saved optimizer states and requests stops.

`tuning.py` screens LRs, continues the top two from their saved optimizer states, and freezes a choice for each condition. Confirmation builds fresh seeded models.

Test code requires each run's completed, matching checkpoint before it touches the official examples. It rebuilds the pinned base and custom adapter and loads the compact PEFT weights. BASE (the pretrained model) is its own separate condition.

`measurements` computes global answer-token NLL and greedy GSM8K accuracy on saved example IDs. A completed metrics record commits a measurement, and missing work at a saved step is retried before the next update.

`reporting` reads the same plans and prediction records to produce the paired comparisons. It runs without training libraries, caches or weights.

See the [protocol](../../docs/PROTOCOL.md) and [running guide](../../docs/RUNNING.md).
