#!/usr/bin/env bash
# ==============================================================================
# launch_v04_deep512_spark2.sh
# Cleanly stops any prior `principia.cli real-gemma` run and launches the
# strict zero-fallback, zero-spoiler v0.4 512-tick (32-round, 16-Convocation)
# N=256 campaign on DGX Spark #2 (`google/gemma-4-E4B-it` + `Lean 4.36.0`).
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="${1:-results/real_v042_512_n256}"
ARMS="${2:-1_dual_lora_lean,5_personal_loras_only,3_frozen_rag}"
TICKS="${3:-512}"
N_PLAYERS="${4:-256}"

export PATH="${HOME}/.elan/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256

# Stop any prior real-gemma campaign cleanly without matching the shell wrapper
pkill -f "[p]rincipia.cli real-gemma" || true
sleep 2

PY_BIN="${HOME}/miniconda3/envs/PyTorch/bin/python3"
if [[ ! -x "${PY_BIN}" ]]; then
  PY_BIN="$(command -v python3)"
fi

(cd "${REPO_ROOT}/lean" && lake build)
mkdir -p "${OUT_DIR}"

LOG_FILE="${OUT_DIR}/nohup_v04_512.log"
PID_FILE="${OUT_DIR}/nohup_v04_512.pid"

nohup "${PY_BIN}" -u -m principia.cli real-gemma \
  --arms "${ARMS}" \
  --hf-model-id google/gemma-4-E4B-it \
  --device cuda \
  --n-players "${N_PLAYERS}" \
  --ticks "${TICKS}" \
  --day-ticks 16 \
  --convocation-ticks 32 \
  --players-per-wave 16 \
  --max-new-tokens 512 \
  --work-dir "${OUT_DIR}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

PID=$!
echo "${PID}" > "${PID_FILE}"
sleep 2
echo "Launched Principia v0.4 PID=${PID} -> ${OUT_DIR}"
grep -E "^(State|PPid|SigIgn):" "/proc/${PID}/status" || true
