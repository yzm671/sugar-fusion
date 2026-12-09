#!/usr/bin/env bash
# =============================================================================
# Stage 1 ONLY: SuperMimic Refiner Training for CarryBox on RTX 4090 (48GB).
#   - 890D privileged obs + 123D SE(2) JointWorldModel + 32-step BPTT
#   - Logs every 10 iters, checkpoints every 500 iters + model_latest.pt
#   - Supports --auto_resume across restarts
#   - Copies final checkpoint to outputs/${TASK_NAME}_${EXP_NAME}/ckpts/refiner.pt
#
# Launch via trainreg inside tmux:
#   bash scripts/server/launch_trainreg_stage.sh 6 stage1_refiner sugar-fusion-stage1 -- bash scripts/server/run_stage1_refiner.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
MOTION_DIR="${MOTION_DIR:-data/OmniCarryBox}"
RL_ITERS="${RL_ITERS:-5001}"
NUM_ENVS="${NUM_ENVS:-4096}"
WM_BATCH="${WM_BATCH:-2048}"
POLICY_BATCH="${POLICY_BATCH:-2048}"
TORSO_SWAY_WEIGHT="${TORSO_SWAY_WEIGHT:-0.0}"
STAND_STILL_WEIGHT="${STAND_STILL_WEIGHT:-0.0}"
LAST_ITER=$((RL_ITERS - 1))

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
LOG_DIR="${OUT_DIR}/logs/refiner"
CKPT_DIR="${OUT_DIR}/ckpts"
mkdir -p "${LOG_DIR}" "${CKPT_DIR}"

echo "================================================================"
echo "[Stage 1 Refiner] TASK=${TASK_NAME} | EXP=${EXP_NAME}"
echo "                  MOTION=${MOTION_DIR} | ENVS=${NUM_ENVS} | ITERS=${RL_ITERS}"
echo "                  WM_BATCH=${WM_BATCH} | POLICY_BATCH=${POLICY_BATCH}"
echo "                  LOG_DIR=${LOG_DIR}"
echo "================================================================"

set +e
python -u scripts/supermimic/train.py \
    --task "Sugar-G129dof-${TASK_NAME}-Refiner" \
    --num_envs "${NUM_ENVS}" \
    --wm_batch_size "${WM_BATCH}" \
    --policy_batch_size "${POLICY_BATCH}" \
    --log_dir "${LOG_DIR}" \
    --max_iterations "${RL_ITERS}" \
    --motion_folder "${MOTION_DIR}" \
    --torso_sway_weight "${TORSO_SWAY_WEIGHT}" \
    --stand_still_weight "${STAND_STILL_WEIGHT}" \
    --compile \
    --compile_mode default \
    --auto_resume \
    --headless
rc=$?
set -e

FINAL_CKPT="${LOG_DIR}/model_${LAST_ITER}.pt"
if [[ ${rc} -ne 0 ]]; then
    if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -f "${FINAL_CKPT}" ]]; then
        echo "[WARN] Isaac Sim teardown exit ${rc}, final checkpoint '${FINAL_CKPT}' is intact."
        rc=0
    fi
fi

if [[ ${rc} -eq 0 && -f "${FINAL_CKPT}" ]]; then
    cp "${FINAL_CKPT}" "${CKPT_DIR}/refiner.pt"
    echo "================================================================"
    echo "[STAGE 1 DONE] Saved -> ${CKPT_DIR}/refiner.pt"
    ls -lh "${CKPT_DIR}/refiner.pt"
    echo "================================================================"
else
    echo "[STAGE 1 FAIL] rc=${rc} (expected ${FINAL_CKPT})"
    if [[ ${rc} -ne 0 ]]; then exit "${rc}"; else exit 1; fi
fi
