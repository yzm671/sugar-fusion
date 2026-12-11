#!/usr/bin/env bash
# =============================================================================
# One-Shot Final Stage: Tracker Rollout (using tracker_stand_ft.pt)
#   -> HER + 10-frame zero-vel tail + causal stand-start Zarr packing
#   -> From-scratch 54D + EMA + 0.40 dropout + 3x terminal precision Generator
#
# Designed for clean new experiments (e.g. CarryBox_sm_unified_v1) where
# Stage 8D (tracker_stand_ft.pt) was already completed, avoiding a redundant
# two-pass Generator run.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/source/sugar_rl:${REPO_DIR}/source/sugar_il${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_unified_v1}"
MOTION_DIR="${MOTION_DIR:-data/CarryBoxUnified_Fusion_Train}"
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_WORKERS="${IL_WORKERS:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-201}"
GEN_LR="${GEN_LR:-5e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
LAST_EPOCH=$((NUM_EPOCHS - 1))

OUT_DIR="${REPO_DIR}/outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
RL_DATASET="${OUT_DIR}/rollout_datasets/refiner/rl_dataset"
REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${TRACKER_CKPT:-${CKPT_DIR}/tracker_stand_ft.pt}"
mkdir -p "${CKPT_DIR}" "${LOG_ROOT}"

for req in "${REFINER_CKPT}" "${TRACKER_CKPT}" "${RL_DATASET}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Missing prerequisite: ${req}" >&2
        exit 1
    fi
done

echo "================================================================"
echo "[One-Shot Stage 4+8B Generator] EXP=${EXP_NAME} | MOTION=${MOTION_DIR}"
echo "  TRACKER=${TRACKER_CKPT}"
echo "  ROLLOUT_ENVS=${ROLLOUT_ENVS} | NUM_EPOCHS=${NUM_EPOCHS} | LR=${GEN_LR}"
echo "================================================================"

# 1. Tracker Rollout using tracker_stand_ft.pt
TRK_ROOT="${OUT_DIR}/rollout_datasets/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"
if [[ "${FORCE_REROLLOUT:-0}" == "1" ]]; then
    rm -rf "${TRK_RAW}"
fi

if [[ -d "${TRK_RAW}" ]] && find "${TRK_RAW}" -name "*.npz" -print -quit | grep -q .; then
    echo "[Skip Rollout] Reusing existing ${TRK_RAW} (set FORCE_REROLLOUT=1 to regenerate)"
else
    echo ">>> [1/3] Tracker Rollout (${TRACKER_CKPT}, envs=${ROLLOUT_ENVS}) -> ${TRK_RAW} ..."
    mkdir -p "${TRK_RAW}"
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
    RAW_CNT=$(find "${TRK_RAW}" -name "*.npz" | wc -l)
    echo "[Rollout Done] tracker/raw_npz count=${RAW_CNT}"
    [[ "${RAW_CNT}" -gt 0 ]] || { echo "[ERROR] raw_npz is empty!" >&2; exit 1; }
fi

# 2. Pack HER + zero-vel tail + causal stand-start Zarr
HER_ZARR_NAME="il_dataset_her_54d_prec"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"
HER_LOG_DIR="${LOG_ROOT}/generator_54d_prec_from_scratch"
HER_OUT_CKPT="${CKPT_DIR}/generator_54d_prec_ft.ckpt"
mkdir -p "${HER_LOG_DIR}"

if [[ "${FORCE_REBUILD_HER:-0}" == "1" ]]; then
    rm -rf "${HER_DATASET_DIR}"
fi

if [[ -f "${HER_DATASET_DIR}/.zgroup" ]]; then
    echo "[Skip Packing] Reusing existing ${HER_DATASET_DIR} (set FORCE_REBUILD_HER=1 to rebuild)"
else
    echo ">>> [2/3] Packing HER + zero-vel tail + causal stand-start -> ${HER_DATASET_DIR} ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start
fi

# 3. Train 54D + EMA + 0.40 dropout + 3x terminal precision Generator from scratch
if [[ -f "${HER_LOG_DIR}/checkpoints/latest.ckpt" ]]; then
    RESUME_FLAG="True"
    echo ">>> [3/3] Resuming Generator from latest.ckpt -> num_epochs=${NUM_EPOCHS} ..."
else
    RESUME_FLAG="False"
    echo ">>> [3/3] Training 54D + EMA + HER Generator from scratch (num_epochs=${NUM_EPOCHS}, lr=${GEN_LR}) ..."
fi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u scripts/sugar_il/train.py \
    --config-name train_generator_workspace.yaml \
    "task=${TASK_NAME}" \
    "use_target=True" \
    "supports_stand_start=True" \
    "use_proprio=False" \
    "training.use_ema=True" \
    "policy.last_action_drop_prob=0.40" \
    "policy.last_action_noise_std=0.04" \
    "terminal_upsample_steps=24" \
    "terminal_upsample_factor=3" \
    "num_epochs=${NUM_EPOCHS}" \
    "optimizer.lr=${GEN_LR}" \
    "training.lr_warmup_steps=${WARMUP_STEPS}" \
    "training.resume=${RESUME_FLAG}" \
    "checkpoint.save_last_ckpt=True" \
    "dataloader.num_workers=${IL_WORKERS}" \
    "val_dataloader.num_workers=${IL_WORKERS}" \
    "log_path=${HER_LOG_DIR}" \
    "dataset_path=${HER_DATASET_DIR}"

BEST_CKPT="$(ls -1 "${HER_LOG_DIR}"/checkpoints/epoch=*-val_loss=*.ckpt 2>/dev/null | sort -t= -k3 -n | head -n 1 || true)"
LATEST_EPOCH_CKPT="${HER_LOG_DIR}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
FINAL_SRC="${LATEST_EPOCH_CKPT}"
if [[ ! -f "${FINAL_SRC}" ]]; then
    FINAL_SRC="${BEST_CKPT}"
fi
[[ -f "${FINAL_SRC}" ]] || { echo "[ERROR] No output checkpoint found!" >&2; exit 1; }

cp -f "${FINAL_SRC}" "${HER_OUT_CKPT}"
echo "================================================================"
echo "[ALL DONE] Exported final Generator -> ${HER_OUT_CKPT}"
echo "           (Final epoch: ${FINAL_SRC})"
echo "           (Lowest val_loss: ${BEST_CKPT:-N/A})"
echo "================================================================"
