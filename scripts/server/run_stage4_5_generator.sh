#!/usr/bin/env bash
# =============================================================================
# Stage 4 & 5: Tracker Rollout -> Zarr il_dataset + Diffusion Generator (sugar_il)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
MOTION_DIR="${MOTION_DIR:-data/OmniCarryBox}"
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_EPOCHS="${IL_EPOCHS:-1001}"
LAST_EPOCH=$((IL_EPOCHS - 1))

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${TRACKER_CKPT:-${CKPT_DIR}/tracker.pt}"
RL_DATASET="${OUT_DIR}/rollout_datasets/refiner/rl_dataset"
TRK_ROOT="${OUT_DIR}/rollout_datasets/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"
TRK_IL="${TRK_ROOT}/il_dataset"
GEN_LOG="${OUT_DIR}/logs/generator"

if [[ "${TASK_NAME}" == "CarryBox" || "${TASK_NAME}" == "KickBox" || "${TASK_NAME}" == "PushBox" ]]; then
    USE_TARGET="True"
else
    USE_TARGET="False"
fi

if [[ ! -d "${TRK_IL}" || "${FORCE_REROLLOUT:-0}" == "1" ]]; then
    rm -rf "${TRK_ROOT}"
    mkdir -p "${TRK_RAW}"
    echo ">>> [Stage 4] Tracker Rollout (envs=${ROLLOUT_ENVS})..."
    set +e
    python -u scripts/supermimic/play.py \
        --task "Sugar-G129dof-${TASK_NAME}-Tracker-Rollout" \
        --checkpoint "${TRACKER_CKPT}" \
        --num_envs "${ROLLOUT_ENVS}" \
        --rollout_dir "${TRK_RAW}" \
        --motion_folder "${RL_DATASET}" \
        --teacher_motion_folder "${MOTION_DIR}" \
        --teacher_ckpt "${REFINER_CKPT}" \
        --headless
    rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -d "${TRK_RAW}" ]] && find "${TRK_RAW}" -name "*.npz" -print -quit | grep -q .; then
            echo "[WARN] Isaac Sim teardown exit ${rc}, raw_npz present -> continuing"
        else
            echo "[ERROR] Tracker rollout failed (rc=${rc})" >&2
            exit "${rc}"
        fi
    fi

    echo ">>> [Stage 4] Packing Zarr il_dataset..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}"
fi

echo ">>> [Stage 5] Training Diffusion Command Generator (epochs=${IL_EPOCHS}, use_target=${USE_TARGET})..."
python -u scripts/sugar_il/train.py \
    --config-name train_generator_workspace.yaml \
    task="${TASK_NAME}" \
    use_target="${USE_TARGET}" \
    num_epochs="${IL_EPOCHS}" \
    log_path="${GEN_LOG}" \
    dataset_path="${TRK_IL}"

cp "${GEN_LOG}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt" "${CKPT_DIR}/generator.ckpt"
echo "[STAGE 4+5 DONE] Saved -> ${CKPT_DIR}/generator.ckpt"
ls -lh "${CKPT_DIR}/generator.ckpt"
