# Source map

| Module | Responsibility |
| --- | --- |
| `adapters/` | SVD/random matched factors, stock PEFT construction and the narrow controlled forward/gradient extension. |
| `data/` | Pinned datasets, group-disjoint splits/exclusions, prompt masking, Arrow persistence and library collation. |
| `models.py` | Pinned tokenizer/backbone construction. |
| `training.py` | One public Trainer call, compact checkpoint restore, measurement/stop callback. |
| `evaluation.py` | Token-weighted answer NLL, greedy generation and state restoration. |
| `measurements/` | Saved development plans, their execution and GSM8K scoring. |
| `runs.py` | Small recipe settings/run specification values. |
| `tuning.py` | Fixed LR grid, promotion and immutable selection. |
| `tracking.py`, `execution.py` | Run identity, producer context, attempt status, allocation and signal handling. |
| `notifications.py` | Optional, best-effort stage alerts; never required and never outcome-changing. |
| `reporting/` | One reader/report pipeline, paired statistics, tidy tables/figures and explicit evidence collection. |
| `common/` | Small shared IO, schedules, seed streams, progress lines and numerical setup. |

Read a recipe first, then follow its model/data/Trainer calls. The custom math is in the
adapter variant; training is stock Hugging Face Trainer. See the
[study protocol](../../experiments/METAMATHQA.md) and [outputs](../../docs/OUTPUTS.md).
