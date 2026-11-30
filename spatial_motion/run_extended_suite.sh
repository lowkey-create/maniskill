#!/usr/bin/env bash
set -euo pipefail
base=/root/rivermind-data/spatial_rollout_openpi
export OPENPI_DATA_HOME="$base/checkpoints"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$base/jax-cache"
export OMP_NUM_THREADS=1
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYTHONPATH="$base/client-python:$base/openpi-src/packages/openpi-client/src"
run="$base/trials/$(date -u +%Y%m%dT%H%M%SZ)_pi05_libero_extended"
mkdir -p "$run"
printf '%s\n' "$run" >"$base/latest_extended_run"
cd /root/maniskill_project
test -f "$base/model/.download_complete"
test -s "$base/checkpoints/big_vision/paligemma_tokenizer.model"
env -u PYTHONPATH "$base/openpi-src/.venv/bin/python" -u "$base/serve_rollout.py" "$base" >"$run/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for ((i=0; i<300; i++)); do
  kill -0 "$server_pid"
  if curl -fsS --max-time 2 http://127.0.0.1:18000/healthz 2>/dev/null; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 2 http://127.0.0.1:18000/healthz
.venv/bin/python -u -m spatial_motion.eval_rollout --extended --port 18000 --output "$run/suite" >"$run/suite.log" 2>&1
.venv/bin/python -u -m spatial_motion.eval_rollout --extended --expert --output "$run/expert" >"$run/expert.log" 2>&1
touch "$run/.completed"
