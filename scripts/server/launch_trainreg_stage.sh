#!/usr/bin/env bash
# =============================================================================
# Generic interactive tmux + trainreg launcher for SuperMimic x SUGAR on 4090s.
#
# Usage (run in an interactive TTY, e.g. via Invoke-FusionServer.ps1 -Mode Launch):
#   bash launch_trainreg_stage.sh <GPU_INDEX> <STAGE_NAME> <SESSION_NAME> -- <CMD...>
#
# Rules:
# - Never stores or reads personal trainreg keys; user enters key in TTY.
# - Always binds physical GPU index -> UUID (CUDA_DEVICE_ORDER=PCI_BUS_ID).
# - Runs inside a named tmux session so SSH disconnects never stop training.
# =============================================================================
set -euo pipefail

if [[ $# -lt 5 ]]; then
    echo "Usage: bash $0 <GPU_INDEX> <STAGE_NAME> <SESSION_NAME> -- <COMMAND...>" >&2
    exit 2
fi

GPU_IDX="$1"
STAGE_NAME="$2"
SESSION_NAME="$3"
shift 3
if [[ "$1" != "--" ]]; then
    echo "Expected '--' before command." >&2
    exit 2
fi
shift

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
SUGAR_ROOT="${SUGAR_ROOT:-$(cd -- "${REPO_DIR}/.." && pwd -P)}"

if [[ ! -x "${SUGAR_ROOT}/runtime/env/bin/python" ]]; then
    echo "[ERROR] Missing runtime environment at ${SUGAR_ROOT}/runtime/env" >&2
    exit 2
fi

# Re-exec inside tmux if not already in tmux
if [[ -z "${TMUX:-}" ]]; then
    if tmux has-session -t "=${SESSION_NAME}" 2>/dev/null; then
        echo "[tmux] Attaching to existing session '${SESSION_NAME}'..."
        exec tmux attach-session -t "=${SESSION_NAME}"
    fi
    cmd_q=""
    for arg in "$@"; do
        cmd_q+=" $(printf '%q' "$arg")"
    done
    exec tmux new-session -s "${SESSION_NAME}" -c "${REPO_DIR}" \
        "bash $(printf '%q' "${BASH_SOURCE[0]}") $(printf '%q' "${GPU_IDX}") $(printf '%q' "${STAGE_NAME}") $(printf '%q' "${SESSION_NAME}") --${cmd_q}; exec bash -i"
fi

GPU_UUID="$(nvidia-smi -i "${GPU_IDX}" --query-gpu=uuid --format=csv,noheader)"
if [[ "${GPU_UUID}" != GPU-* ]]; then
    echo "[ERROR] Failed to resolve GPU UUID for physical GPU ${GPU_IDX}" >&2
    exit 2
fi

TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="${SUGAR_ROOT}/logs/${STAGE_NAME}_${TS}"
mkdir -p "${RUN_DIR}"
META_FILE="${RUN_DIR}/task_metadata.json"

CMD_STR="$(printf '%q ' "$@")"
cat > "${META_FILE}" <<EOF
{
  "task_name": "SuperMimic x SUGAR - ${STAGE_NAME}",
  "purpose": "SuperMimic x SUGAR v2-speed-opt GPU stage execution (${STAGE_NAME})",
  "training_files": [
    "${REPO_DIR}/scripts/supermimic/train.py",
    "${REPO_DIR}/scripts/supermimic/play.py",
    "${REPO_DIR}/scripts/sugar_il/train.py"
  ],
  "dataset": "OmniCarryBox (DiPLO SBTO + LAFAN1)",
  "log_path": "${RUN_DIR}"
}
EOF

nvidia-smi -i "${GPU_IDX}" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
echo "================================================================"
echo "[Launch] Stage   : ${STAGE_NAME}"
echo "[Launch] Session : ${SESSION_NAME}  (detach: Ctrl+B then D)"
echo "[Launch] GPU     : #${GPU_IDX} (${GPU_UUID})"
echo "[Launch] Run log : ${RUN_DIR}/run.log"
echo "[Launch] Command : ${CMD_STR}"
echo "================================================================"
echo "Enter your personal trainreg key at the hidden prompt and confirm [y/N]:"

source "${SUGAR_ROOT}/env.sh" "${GPU_IDX}"
cd "${REPO_DIR}"
printf '%s\n' "${GPU_UUID}" > "${RUN_DIR}/gpu_uuid"
git rev-parse HEAD > "${RUN_DIR}/source_commit"

exec trainreg --metadata "${META_FILE}" run -- bash -c "
set -eo pipefail
source '${SUGAR_ROOT}/env.sh' '${GPU_IDX}'
cd '${REPO_DIR}'
exec > >(tee -a '${RUN_DIR}/run.log') 2>&1
trap 'rc=\$?; printf \"%s\n\" \"\$rc\" > \"${RUN_DIR}/exit_code\"; echo \"[EXIT] rc=\$rc at \$(date)\"' EXIT
echo \"[START] \$(date) | commit=\$(git rev-parse --short HEAD) | GPU=${GPU_IDX} (${GPU_UUID})\"
${CMD_STR}
"
