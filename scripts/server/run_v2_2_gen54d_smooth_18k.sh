#!/usr/bin/env bash
# =============================================================================
# v2.2 Clean Fix: Full 18k+ Smooth HER Rollout (ROLLOUT_ENVS=2048) + 54-D Precision Generator
#   - Reuses already-verified Stage 2B `rl_dataset_smooth` & Stage 3B `tracker_v2_1_smooth.pt`
#     (which cut open-loop error 10.9 -> 4.8 cm and improved 11-case closed-loop mean 10.7 -> 7.7 cm).
#   - Fixes BOTH v2.1 Stage 4B/5B defects identified by 2x2 factorial ablation:
#       1. `use_proprio=False` (54-D): eliminates the 86-D joint-feedback jitter during pickup/carry.
#       2. `ROLLOUT_ENVS=2048`: collects full ~18,000+ smooth episodes (instead of 4,008 at 512 envs)
#          so Generator never overfits and preserves full +20/+45/+90 deg & knockdown generalization.
#       3. `terminal_upsample_steps=45 / factor=4` + `bs=512, lr=7e-4, 200 epochs` (~300k updates):
#          densely trains the last 3.5s precision approach & smooth put-down without Refiner wz whip.
#
# Launch via trainreg inside tmux on xiaoji-server:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v2_2_gen54d sugar_v2_2 -- \
#       bash scripts/server/run_v2_2_gen54d_smooth_18k.sh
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
EXP_NAME="${EXP_NAME:-sm_v2_partymimic_steered}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered}"

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
ROLLOUT_ROOT="${OUT_DIR}/rollout_datasets"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
SMOOTH_TRACKER_CKPT="${CKPT_DIR}/tracker_v2_1_smooth.pt"
GEN_OUT_CKPT="${CKPT_DIR}/generator_54d_v2_2_smooth_prec.ckpt"

REF_RL_SMOOTH="${ROLLOUT_ROOT}/refiner/rl_dataset_smooth"
TRK_ROLLOUT_ROOT="${ROLLOUT_ROOT}/tracker_v2_2_smooth_18k"
TRK_RAW="${TRK_ROLLOUT_ROOT}/raw_npz"
HER_ZARR_NAME="il_dataset_her_54d_v2_2"
HER_DATASET_DIR="${TRK_ROLLOUT_ROOT}/${HER_ZARR_NAME}"
GEN_LOG="${LOG_ROOT}/generator_54d_v2_2_smooth_prec"

# Full 2048-env rollout (~18,000+ smooth trajectories) + 54-D high-precision Generator
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_EPOCHS="${IL_EPOCHS:-200}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-512}"
GEN_LR="${GEN_LR:-7e-4}"
GEN_WARMUP="${GEN_WARMUP:-1000}"
IL_WORKERS="${IL_WORKERS:-8}"

mkdir -p "${CKPT_DIR}" "${TRK_ROLLOUT_ROOT}" "${GEN_LOG}"

for req in "${REFINER_CKPT}" "${SMOOTH_TRACKER_CKPT}" "${REF_RL_SMOOTH}" "${STEERED_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Missing prerequisite: ${req}" >&2
        exit 1
    fi
done

run_isaac_cmd() {
    local expected_artifact="$1"
    shift
    set +e
    "$@"
    local rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -e "${expected_artifact}" ]]; then
            echo "[WARN] Isaac Sim teardown exit ${rc}, expected artifact intact: ${expected_artifact}"
            return 0
        fi
        echo "[ERROR] Command exited with rc=${rc} (expected: ${expected_artifact})" >&2
        return ${rc}
    fi
}

echo "================================================================"
echo "[v2.2 Smooth 54-D Generator] Full 2048-env Smooth Rollout + 54-D Gen"
echo "  TRACKER  : ${SMOOTH_TRACKER_CKPT}"
echo "  RL_DATA  : ${REF_RL_SMOOTH}"
echo "  ROLLOUT  : ROLLOUT_ENVS=${ROLLOUT_ENVS} -> ${HER_DATASET_DIR}"
echo "  GEN 54-D : use_proprio=False bs=${GEN_BATCH_SIZE} lr=${GEN_LR} ep=${IL_EPOCHS}"
echo "             terminal_upsample=45x4 drop=0.35 noise=0.03"
echo "================================================================"

# Stage 4C: Full 2048-env Smooth Tracker Rollout + HER (~15 min)
if [[ -f "${HER_DATASET_DIR}/.zgroup" && "${FORCE_REPACK_HER:-0}" != "1" ]]; then
    echo "[Skip Stage 4C] Reusing ${HER_DATASET_DIR}"
else
    echo ">>> [Stage 4C] Smooth Tracker Rollout (envs=${ROLLOUT_ENVS}) + HER -> ${HER_DATASET_DIR} ..."
    rm -rf "${TRK_RAW}"
    mkdir -p "${TRK_RAW}"
    run_isaac_cmd "${TRK_RAW}" \
        python -u scripts/supermimic/play.py \
            --task "Sugar-G129dof-${TASK_NAME}-Tracker-Rollout" \
            --checkpoint "${SMOOTH_TRACKER_CKPT}" \
            --num_envs "${ROLLOUT_ENVS}" \
            --rollout_dir "${TRK_RAW}" \
            --motion_folder "${REF_RL_SMOOTH}" \
            --teacher_motion_folder "${STEERED_DIR}" \
            --teacher_ckpt "${REFINER_CKPT}" \
            --headless
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROLLOUT_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --rl_dataset_dir "${REF_RL_SMOOTH}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start \
        --normalizer_quantile 0.999
fi

# Stage 5C: 54-D Precision Diffusion Generator (use_proprio=False, 45x4 terminal upsample, ~5.5h)
LAST_EPOCH=$((IL_EPOCHS - 1))
if [[ -f "${GEN_OUT_CKPT}" && "${FORCE_RETRAIN_GEN:-0}" != "1" ]]; then
    echo "[Skip Stage 5C] Reusing ${GEN_OUT_CKPT}"
else
    RESUME_FLAG="False"
    [[ -f "${GEN_LOG}/checkpoints/latest.ckpt" ]] && RESUME_FLAG="True"
    echo ">>> [Stage 5C] Training 54-D Precision Generator (ep=${IL_EPOCHS}, bs=${GEN_BATCH_SIZE}, lr=${GEN_LR}, resume=${RESUME_FLAG}) ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_il/train.py \
        --config-name train_generator_workspace.yaml \
        "task=${TASK_NAME}" \
        "use_target=True" \
        "supports_stand_start=True" \
        "use_proprio=False" \
        "training.use_ema=True" \
        "policy.last_action_drop_prob=0.35" \
        "policy.last_action_noise_std=0.03" \
        "terminal_upsample_steps=45" \
        "terminal_upsample_factor=4" \
        "num_epochs=${IL_EPOCHS}" \
        "optimizer.lr=${GEN_LR}" \
        "training.lr_warmup_steps=${GEN_WARMUP}" \
        "training.resume=${RESUME_FLAG}" \
        "checkpoint.save_last_ckpt=True" \
        "dataloader.batch_size=${GEN_BATCH_SIZE}" \
        "val_dataloader.batch_size=${GEN_BATCH_SIZE}" \
        "dataloader.num_workers=${IL_WORKERS}" \
        "val_dataloader.num_workers=${IL_WORKERS}" \
        "log_path=${GEN_LOG}" \
        "dataset_path=${HER_DATASET_DIR}"
    LATEST_EP="${GEN_LOG}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
    [[ -f "${LATEST_EP}" ]] || LATEST_EP="$(ls -t "${GEN_LOG}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
    cp -f "${LATEST_EP}" "${GEN_OUT_CKPT}"
fi

echo "================================================================"
echo "[v2.2 DONE] Exported matched Smooth Tracker + 54-D Precision Generator:"
echo "  Smooth Tracker : ${SMOOTH_TRACKER_CKPT}"
echo "  54-D Generator : ${GEN_OUT_CKPT}"
echo "================================================================"
