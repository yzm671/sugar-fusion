#!/usr/bin/env bash
# =============================================================================
# Stage 3: SuperMimic Tracker Training (510D deployable obs + 32-step BPTT
#          + annealed BC distillation from frozen Stage 1 Refiner).
# Defaults: 4096 envs, 2501 iters (adjustable via RL_ITERS=5001), --compile, --auto_resume.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
MOTION_DIR="${MOTION_DIR:-data/OmniCarryBox}"
RL_ITERS="${RL_ITERS:-2501}"
NUM_ENVS="${NUM_ENVS:-4096}"
WM_BATCH="${WM_BATCH:-2048}"
POLICY_BATCH="${POLICY_BATCH:-2048}"
LAST_ITER=$((RL_ITERS - 1))

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
LOG_DIR="${OUT_DIR}/logs/tracker"
CKPT_DIR="${OUT_DIR}/ckpts"
REFINER_CKPT="${CKPT_DIR}/refiner.pt"
RL_DATASET="${OUT_DIR}/rollout_datasets/refiner/rl_dataset"
mkdir -p "${LOG_DIR}" "${CKPT_DIR}"

for req in "${REFINER_CKPT}" "${RL_DATASET}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Missing prerequisite: ${req}" >&2
        exit 1
    fi
done

echo "================================================================"
echo "[Stage 3 Tracker] TASK=${TASK_NAME} | EXP=${EXP_NAME} | ENVS=${NUM_ENVS} | ITERS=${RL_ITERS}"
echo "================================================================"

set +e
python -u scripts/supermimic/train.py \
    --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
    --num_envs "${NUM_ENVS}" \
    --wm_batch_size "${WM_BATCH}" \
    --policy_batch_size "${POLICY_BATCH}" \
    --teacher_ckpt "${REFINER_CKPT}" \
    --motion_folder "${RL_DATASET}" \
    --teacher_motion_folder "${MOTION_DIR}" \
    --log_dir "${LOG_DIR}" \
    --max_iterations "${RL_ITERS}" \
    --compile \
    --compile_mode default \
    --auto_resume \
    --headless
rc=$?
set -e

FINAL_CKPT="${LOG_DIR}/model_${LAST_ITER}.pt"
if [[ ${rc} -ne 0 ]]; then
    if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -f "${FINAL_CKPT}" ]]; then
        echo "[WARN] Isaac Sim teardown exit ${rc}, checkpoint intact."
        rc=0
    fi
fi

if [[ ${rc} -eq 0 && -f "${FINAL_CKPT}" ]]; then
    cp "${FINAL_CKPT}" "${CKPT_DIR}/tracker.pt"
    echo "[STAGE 3 DONE] Saved -> ${CKPT_DIR}/tracker.pt"
    ls -lh "${CKPT_DIR}/tracker.pt"
else
    echo "[STAGE 3 FAIL] rc=${rc}" >&2
    if [[ ${rc} -ne 0 ]]; then exit "${rc}"; else exit 1; fi
fi
