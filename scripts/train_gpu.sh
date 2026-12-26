#!/usr/bin/env bash
# Run in tmux for training that survives closing the terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
unset SUMO_HOME
export PATH="$PWD/.venv-gpu/bin:$PATH"
export TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUBLAS_WORKSPACE_CONFIG=:4096:8
gpu_packages=$("$PWD/.venv-gpu/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for library_dir in "$gpu_packages"/nvidia/*/lib; do
    if [[ -d "$library_dir" ]]; then
        export LD_LIBRARY_PATH="$library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
export PATH="$gpu_packages/nvidia/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$gpu_packages/nvidia/cuda_nvcc${XLA_FLAGS:+ $XLA_FLAGS}"
run="${1:-results/training/rtx3050-run}"
if [[ $# -gt 0 ]]; then shift; fi
mkdir -p project_evidence/training_logs
args=()
if [[ -f "$run/configuration.json" ]]; then args+=(--resume); fi
{
    "$PWD/.venv-gpu/bin/python" scripts/verify_gpu.py --output project_evidence/model_information/gpu.json
    "$PWD/.venv-gpu/bin/python" -u main.py train --device gpu --no-gui --output "$run" "${args[@]}" "$@"
    "$PWD/.venv-gpu/bin/python" scripts/export_models.py --run "$run" --output "models/$(basename "$run")"
    "$PWD/.venv-gpu/bin/python" scripts/evidence_index.py
} 2>&1 | tee -a project_evidence/training_logs/rtx3050-training.log
