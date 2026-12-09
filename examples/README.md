# Examples

These are small, ready-to-run demos of what the repository does. Examples 1–5 need no GPU, no downloads and no prepared data. Run every command from the repository root, after installing as described in the [README](../README.md#setup-and-examples).

```bash
bash examples/run_all_cpu.sh      # runs examples 1, 2, 3 and 5 (~30 s on a laptop CPU)
```

| # | Command | What it shows | Hardware / time |
|---|---|---|---|
| 1 | `.venv/bin/python examples/01_matched_initialization.py` | Spectral (S) and random (R) factors have the **same singular values**, and `W_res + B0A0 = W0` for both. Only the directions differ. | CPU, ~1 s |
| 2 | `.venv/bin/python examples/02_exact_vs_detached_dora.py` | Exact (E) and detached (D) DoRA give **identical outputs but different gradients**. Shown first on a small hand-computed example, then in the repository's PEFT adapter on a tiny Qwen2. | CPU, ~3 s |
| 3 | `.venv/bin/python examples/03_tiny_finetune.py` | All **eight conditions** end to end on a tiny randomly initialized Qwen2. Each adapted model starts exactly at the base model's predictions, then trains with the paper's Trainer wrapper and saves a compact PEFT checkpoint under `outputs/examples/tiny-finetune/`. | CPU, ~10 s |
| 4 | `.venv/bin/jupyter lab examples/04_initialization_checks.ipynb` | Interactive version of 1–2 against the dense mathematical reference used by the tests (`tests/reference.py`). Install first with `uv sync --locked --extra cpu --extra models --extra analysis --group notebooks`. | CPU, seconds |
| 5 | `bash examples/05_study_plan.sh` | Prints the paper's frozen MetaMathQA study plan (pinned model and data revisions, settings, conditions, seeds, LR grid) without loading anything. | CPU, ~2 s |
| 6 | `bash examples/06_gpu_smoke.sh` | The **real Qwen2.5-1.5B** at tiny scale: attach E-S, train three longest-length updates with save and resume, reload, generate once. It writes `gpu-pilot.json` with peak memory, latencies and checkpoint size. | 1× BF16 GPU (A100/H100), ~5–10 min including the ~3 GB model download |

Expected output: each Python example prints a short labelled table and ends with an `OK: ...` line. If any check fails, it exits with a non-zero status.

Example 3's output looks like this (exact losses depend on the CPU's floating-point behaviour):

```text
condition      rule      init start==base loss before loss after  seconds
      A-S  additive  spectral        True      3.5141     2.9310      0.7
      ...
       D0  detached  ordinary        True      3.5141     3.0211      0.8
OK: all eight conditions start at the base model and learn.
```

The toy losses only show that the pipeline works. They say nothing about which method is better. The paper's results come from the full study; see [Reproducing the paper](../README.md#reproducing-the-paper).

`_tiny.py` holds the toy model and tokenizer that examples 2 and 3 share.
