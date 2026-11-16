# Run the experiments

Install dependencies using [setup](SETUP.md), then run commands from the repository root.
Scientific settings are explicit Python constants in the two recipes. See the
[current tuned study protocol](../experiments/METAMATHQA.md) and
[fixed rank recipe](../experiments/README.md).

```bash
# Prepare/tokenize on CPU.
.venv/bin/python -m experiments.metamathqa prepare --directory outputs/metamathqa-v4

# Inspect the eight-arm plan without loading models or writing outputs.
.venv/bin/python -m experiments.metamathqa run --dry-run

# Within a single-GPU allocation, tune, confirm and test one assigned condition.
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m experiments.metamathqa run \
  --conditions E-S --directory outputs/metamathqa-v4 --wall-hours 16

# Or invoke phases separately.
.venv/bin/python -m experiments.metamathqa tune --conditions E-S --directory outputs/metamathqa-v4
.venv/bin/python -m experiments.metamathqa confirm --conditions E-S --seeds 101 --directory outputs/metamathqa-v4
.venv/bin/python -m experiments.metamathqa test --conditions E-S --seeds 101 --directory outputs/metamathqa-v4

# Separate fixed-setting experiment.
.venv/bin/python -m experiments.rank_sensitivity run --ranks 4 8 16 32 \
  --directory outputs/ranks-v4 --wall-hours 16
```

Use a new output root for schema 4. Repeat a command to resume interrupted work.
`--wall-hours` is the total allocation for that invocation; an orderly stop saves a
completed update. SIGINT/SIGTERM request a safe stop. A second process cannot write the
same root simultaneously; teammates use separate roots.

Official tests need only the requested run's completed checkpoint and locked LR, rather
than all other conditions. The full `run` command analyzes only when all conditions/seeds
are requested. Explicit analysis always requires the complete planned paired collection.

```bash
.venv/bin/python -m dora_spectral.reporting outputs/metamathqa-v4
.venv/bin/python -m dora_spectral.reporting.export \
  outputs/metamathqa-v4 reports/team/metamathqa-v4
```

See [outputs](OUTPUTS.md) for collection without weights, and [tests](TEST_PLAN.md) for
the opt-in GPU pilot required before budgeting the full study. Historical run/report
regeneration uses the revisions listed in [the historical inventory](HISTORICAL_RESULTS.md).

## Progress output

Trainer prints one line per optimizer step. Generation also reports progress, because a
500- or 1,319-question pass is otherwise silent for a long time:

```text
[generate A-S-s101 gsm8k-development/step-3125] generating 128 answers, up to 512 new tokens
[generate A-S-s101 gsm8k-development/step-3125] 64/128 (50%) · 0.4/s · elapsed 2m22s · eta 2m20s
```

Lines appear at most every 30 seconds, plus one at completion. Set
`DORA_PROGRESS_SECONDS` to lengthen the interval for long batch jobs, or to `0` to
report every evaluation batch.

## Optional stage alerts

One alert per stage invocation reports completion, an allocation stop, or a failure.
Alerts are off unless credentials exist, and are never required: delivery failures are
reported on stderr and change no experiment outcome, exit status or report.

```bash
export TELEGRAM_BOT_TOKEN=... TELEGRAM_CHAT_ID=...   # or the Git-ignored file below
cp configs/telegram.example.json configs/telegram.local.json
chmod 600 configs/telegram.local.json
.venv/bin/python -m dora_spectral.notifications          # delivery test
```

The environment takes precedence over the file. `configs/telegram.local.json` is
Git-ignored; never commit a token. Forced termination or node loss may prevent an alert,
so treat `status.json` and `invocations.jsonl` as the authoritative record.
