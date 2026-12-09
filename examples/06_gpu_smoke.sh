#!/usr/bin/env bash
# Example 6 (GPU, ~5-10 min incl. model download): the real model, end to end, at tiny scale.
# Loads pinned Qwen2.5-1.5B, attaches an exact-DoRA spectral (E-S) rank-16 adapter, trains a
# longest-length synthetic batch for three updates with save/resume, reloads the compact
# checkpoint and generates once. Writes gpu-pilot.json (memory, latency, checkpoint size).
# Requires one native-BF16 CUDA GPU (A100/H100) and internet access to the Hugging Face Hub.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out="${1:-outputs/examples/gpu-smoke}"
# The folder is cleared first, so only accept one under the scratch outputs/ tree.
case "$out" in
  outputs/*[!/]*) [[ "$out" != *..* ]] ;;
  *) false ;;
esac || { echo "refusing to clear $out: choose a folder under outputs/" >&2; exit 2; }
rm -rf "$out"
RUN_GPU_SMOKE=1 GPU_PILOT_DIR="$out" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  .venv/bin/python -m pytest -q -s tests/test_gpu_smoke.py
echo "Pilot record: $out/gpu-pilot.json"
