# Verification and release boundary

```bash
uv sync --locked --extra cpu --extra models --extra analysis
.venv/bin/python -m pytest -q
.venv/bin/ruff check src experiments tests
uv lock --locked
```

The CPU suite checks the declared adapter equations against independent dense references,
attached/detached gradients at noninitial states, stock LoRA/DoRA parity, matched spectra,
masking/EOS padding, group-disjoint data and exclusions, token-weighted losses,
unequal/partial accumulation, all-eight-condition FP32/BF16 compact saves, frozen-buffer
restoration, tied embeddings, optimizer/RNG resume, allocation stops and interrupted
measurement retries. It also checks per-condition testing, two-stage tuning with a late
winner, failure handling, portable exports in both merge orders, prediction/identity
mismatches, all required scientific contrasts and analysis without training libraries. It also
checks that optional alerts stay disabled without credentials, never echo a token, and
never replace a stage's own exception, and that generation progress throttles correctly.

## Actual-model GPU smoke/pilot

In an allocated single native-BF16 CUDA GPU session:

```bash
RUN_GPU_SMOKE=1 GPU_PILOT_DIR=outputs/gpu-pilot-v4 \
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest -q -s tests/test_gpu_smoke.py
```

This loads the pinned Qwen model and attached spectral adapter, trains a full-length
synthetic batch, saves/resumes to three updates, checks finite losses and frozen backbone,
restores the compact adapter and records checkpoint size, peak memory, update/save/load
latency and one-prompt generation latency in `gpu-pilot.json`. Use an empty pilot directory.
The normal suite skips this test; CPU BF16 tests do not establish GPU feasibility.

Also measure representative 128- and 500-example development generation on the intended
GPU before reserving the full allocation. Extrapolate using measured examples/input
tokens per second, actual lengths, evaluation schedule and checkpoint latency. This is
an operational measurement, not another application framework or memorization gate.

The finalization plan's GPU acceptance check remains pending until this actual-model
pilot and representative evaluation have run. No CPU-only result certifies a full-study
runtime, memory bound or benchmark outcome.
