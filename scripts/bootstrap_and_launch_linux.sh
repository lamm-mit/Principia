#!/usr/bin/env bash
# ==============================================================================
# bootstrap_and_launch_linux.sh
# Zero-friction Tailscale / Linux SSH bootstrapper & detached `nohup` launcher
# for `PRINCIPIA` (`N = 256` players on `google/gemma-4-E4B-it` + `Lean 4.36.0`).
#
# Usage on remote Linux GPU box:
#   bash scripts/bootstrap_and_launch_linux.sh results/linux_gemma4_n256 256 1200
# ==============================================================================
set -euo pipefail

OUT_DIR="${1:-results/linux_gemma4_n256}"
N_PLAYERS="${2:-256}"
TICKS="${3:-1200}"
BACKEND="${4:-hf_gemma4}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p "${OUT_DIR}"

# 1. Ensure user-space `elan` + `Lean 4.36.0` is installed & `lean/Principia` is compiled
export PATH="${HOME}/.elan/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
if ! command -v lake >/dev/null 2>&1; then
  echo "[1/4] Installing user-space Lean 4 via elan..."
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:v4.36.0
  export PATH="${HOME}/.elan/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
fi

echo "[2/4] Building precompiled Lean 4 physics kernel (lean/Principia)..."
(cd "${REPO_ROOT}/lean" && lake build)

# 2. Auto-detect CUDA-enabled Python environment
PY_BIN=""
for cand in \
  "${VIRTUAL_ENV:-}/bin/python3" \
  "/tmp/alchemi_rsi_env/bin/python3" \
  "${HOME}/miniconda3/envs/PyTorch/bin/python3" \
  "${HOME}/anaconda3/envs/PyTorch/bin/python3" \
  "$(command -v python3 || true)"; do
  if [[ -n "${cand}" && -x "${cand}" ]] && "${cand}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    PY_BIN="${cand}"
    break
  fi
done

if [[ -z "${PY_BIN}" ]]; then
  echo "WARNING: No CUDA Python detected; falling back to system python3."
  PY_BIN="$(command -v python3)"
fi

echo "[3/4] Installing principia-discovery in editable mode using ${PY_BIN}..."
if "${PY_BIN}" -m pip --version >/dev/null 2>&1; then
  "${PY_BIN}" -m pip install -q -e .
elif command -v uv >/dev/null 2>&1; then
  uv pip install --python "${PY_BIN}" -q -e .
fi

LOG_FILE="${OUT_DIR}/nohup_principia.log"
PID_FILE="${OUT_DIR}/nohup_principia.pid"

echo "[4/4] Launching detached 5-arm PRINCIPIA benchmark (N=${N_PLAYERS}, ticks=${TICKS}, backend=${BACKEND})..."
nohup "${PY_BIN}" -u -m principia.cli benchmark \
  --backend "${BACKEND}" \
  --hf-model-id google/gemma-4-E4B-it \
  --device cuda \
  --n-players "${N_PLAYERS}" \
  --ticks "${TICKS}" \
  --output-dir "${OUT_DIR}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

PID=$!
echo "${PID}" > "${PID_FILE}"
echo "Launched PID=${PID} | Tail logs with: tail -f ${LOG_FILE}"
