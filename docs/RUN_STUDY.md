# Run experiments

Run commands from the repository root after following [setup](SETUP.md).
Choose one experiment and keep its output directory, code, dependencies, and
scientific settings fixed throughout execution. Settings live in each Python
experiment and are saved when the experiment is initialized.

## Check before running

Run CPU checks in an appropriate CPU allocation:

```bash
.venv/bin/python -m pytest
```

Full `run` commands perform numerical validation before training; individual
training stages require matching saved validation. Use an allocated GPU session
and set `--wall-hours` below the allocation's remaining time
so training can checkpoint and export evidence before it ends. The default is
16 hours; use a shorter budget when necessary. This budget is per invocation,
not the entire study's lifetime.

## Fixed-setting GSM8K rank comparison

Preview the planned runs without creating outputs or downloading models/data:

```bash
.venv/bin/python -m experiments.rank_sensitivity run --ranks 4 8 16 32 --dry-run
```

Execute preparation, validation, training, official testing, and analysis:

```bash
.venv/bin/python -m experiments.rank_sensitivity run --ranks 4 8 16 32 \
  --directory outputs/rank-sensitivity --wall-hours 16
```

Ranks run sequentially and share the invocation's time budget. A teammate assigned
one rank can use `--ranks 8` with its own output directory. Training compares
A-S/A-R/D-S/D-R on the paired seeds 101/202/303, LR `1e-4`, and gamma `1`.
All paired training runs at a rank must finish before official testing at that rank.

Individual commands are `prepare`, `validate`, `train`, `test`, and `analyze`.
Pass the same `--directory` and rank list to each. Condition/seed filters are useful
for partial `train` work; use the complete plan for the full `run` sequence.
See [the rank experiment](../experiments/README.md) for settings and measurements.

## Tuned MetaMathQA → GSM8K experiment

Preview one condition's plan:

```bash
.venv/bin/python -m experiments.metamathqa tune --conditions D-S --dry-run
```

Run preparation, validation, per-condition LR tuning, fresh-seed confirmation,
official testing, and analysis:

```bash
.venv/bin/python -m experiments.metamathqa run \
  --directory outputs/metamathqa --wall-hours 16
```

The individual commands are `prepare`, `validate`, `tune`, `confirm`, `test`, and
`analyze`. For example, prepare data, validate, then tune an assigned condition:

```bash
.venv/bin/python -m experiments.metamathqa prepare --directory outputs/metamathqa
.venv/bin/python -m experiments.metamathqa validate \
  --directory outputs/metamathqa --wall-hours 4
.venv/bin/python -m experiments.metamathqa tune --conditions D-S \
  --directory outputs/metamathqa --wall-hours 16
.venv/bin/python -m experiments.metamathqa confirm --conditions D-S \
  --directory outputs/metamathqa --wall-hours 16
```

Filters select work from the saved full plan. Filtered `run` commands leave final
testing pending. Official testing requires all 48 confirmations and their frozen
LR selections; analysis requires all planned test results plus the base reference.
See [the MetaMathQA guide](../experiments/METAMATHQA.md) for tuning rules,
confirmation seeds, and measurement schedules.

## Resume, analyze, and share

Repeat the same execution command in a later allocation to resume. Completed runs
are skipped and interrupted training restores checkpoints and pending measurements.
One process owns each output directory at a time. Use separate roots for teammates
running concurrently; sharing a root serializes work through its experiment lock.

New runs keep complete artifacts in ignored `outputs/`. Run evidence exports after
each attempt, and experiment commands refresh the complete report tree on exit,
including settings, selections, predictions, measurements, tables, and figures.
Commit and push `reports/<user>/...` to share results. A hard kill may prevent export;
use the explicit export command documented in [outputs](OUTPUTS.md) to refresh it.

Regenerate analysis directly from a complete report copy on CPU:

```bash
.venv/bin/python -m experiments.rank_sensitivity analyze \
  --directory reports/USERNAME/rank-sensitivity --ranks 4 8 16 32
.venv/bin/python -m experiments.metamathqa analyze \
  --directory reports/USERNAME/metamathqa
```

Analysis needs the installed dependencies and saved evidence, but no GPU, prepared
examples, or checkpoints. Partial result trees remain partial. See
[outputs and archives](OUTPUTS.md) for exporting, collecting condition evidence,
and preserving checkpoints for resume.

## Historical execution

The earlier pipeline/study wrapper scripts, polling helpers, and Telegram alerts
have been retired. Their original source and detailed instructions remain in Git;
see [the historical reference](HISTORICAL_RESULTS.md#retired-launchers). Historical
execution modules are archived at the [recorded revision](HISTORICAL_RESULTS.md#retired-execution-modules).
Historical reporting has an independent [analysis command](HISTORICAL_RESULTS.md#offline-analysis).
YAML recipes remain as historical references and standalone validation inputs.
