#!/usr/bin/env bash
# =============================================================================
# v3.5b C2-Symmetric Target-Orientation Generator Fine-Tune (Stage 5 Only!)
#
# Reuses 100% of v3.5 Stages 0-4 (`refiner.pt`, `tracker.pt`, and the 1.54M-frame
# `il_dataset_her_c2_v3_5` Zarr dataset) with ZERO re-rollout:
#   1. Zero-disturbance surgical warm-start from `generator_48d_v3_5_omni.ckpt`
#      (`target_state_net` 3->9 cols, `goal_delta_net` 10->13 cols).
#   2. `use_target_ori=True` + `c2_canonicalize_target=True` (0 deg == 180 deg
#      box equivalence -> max alignment turn <= 90 deg, zero 180-deg deadlock).
#   3. `use_c2_ori_delta=True`: smooth 180-deg-periodic double-angle yaw residual
#      `[sin(2*dpsi), 0.5*(1 - cos(2*dpsi)), tanh(dpsi_c2 / 0.25)]`.
#   4. `ori_align_upsample_factor=4`: 4x oversampling of near-target loaded yaw
#      alignment windows (`d_xy < 0.65 m, |dpsi_c2| > 20 deg`).
#   5. Fast GPU Stage-5 training: `gpu_preload=True` (~0.6 GB VRAM, zero PCIe),
#      `compile_model=True`, `batch_size=2048`, `IL_EPOCHS=60` (~1-1.5h on 4090).
#
# Launch via trainreg inside tmux on xiaoji-server:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_5b_c2ori sugar_v35b -- \
#       bash scripts/server/run_v3_5b_c2_ori_gen.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/source/sugar_rl:${REPO_DIR}/source/sugar_il${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_5_omni}"
OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
HER_DATASET_DIR="${OUT_DIR}/rollout_datasets/tracker/il_dataset_her_c2_v3_5"

WARM_START_CKPT="${WARM_START_CKPT:-${CKPT_DIR}/generator_48d_v3_5_omni.ckpt}"
GEN_LOG="${LOG_ROOT}/generator_54d_v3_5b_c2ori"
GENERATOR_CKPT="${CKPT_DIR}/generator_54d_v3_5b_c2ori.ckpt"

IL_EPOCHS="${IL_EPOCHS:-60}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-2048}"
GEN_LR="${GEN_LR:-6e-4}"
GEN_WARMUP="${GEN_WARMUP:-400}"
IL_WORKERS="${IL_WORKERS:-4}"
GPU_PRELOAD="${GPU_PRELOAD:-True}"
COMPILE_MODEL="${COMPILE_MODEL:-True}"

if [[ ! -d "${HER_DATASET_DIR}" ]]; then
    echo "[ERROR] Missing Stage 4 HER Zarr dataset: ${HER_DATASET_DIR}" >&2
    exit 1
fi
if [[ ! -f "${WARM_START_CKPT}" ]]; then
    echo "[ERROR] Missing v3.5 base checkpoint for surgical warm-start: ${WARM_START_CKPT}" >&2
    exit 1
fi

mkdir -p "${CKPT_DIR}" "${GEN_LOG}"

RESUME_FLAG="False"
START_CKPT_ARG="${WARM_START_CKPT}"
if [[ -f "${GEN_LOG}/checkpoints/latest.ckpt" ]]; then
    RESUME_FLAG="True"
    START_CKPT_ARG="null"
fi

echo "================================================================"
echo "[v3.5b C2-Symmetric Target-Orientation Generator Fine-Tune]"
echo "  DATASET    : ${HER_DATASET_DIR} (reusing Stage 4 Zarr, 0 re-rollout)"
echo "  WARM-START : ${WARM_START_CKPT} (resume=${RESUME_FLAG})"
echo "  FEATURES   : use_target_ori=True, c2_tgt=True, c2_ori_delta=True (13-D), ori_upsample=4x"
echo "  SPEEDUP    : bs=${GEN_BATCH_SIZE}, ep=${IL_EPOCHS}, gpu_preload=${GPU_PRELOAD}, compile=${COMPILE_MODEL}"
echo "  OUTPUT     : ${GENERATOR_CKPT}"
echo "================================================================"

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -u scripts/sugar_il/train.py \
    --config-name train_generator_workspace.yaml \
    "task=${TASK_NAME}" \
    "n_obs_steps=1" \
    "use_target=True" \
    "use_target_ori=True" \
    "c2_canonicalize_obj=True" \
    "c2_canonicalize_target=True" \
    "use_goal_delta=True" \
    "use_c2_ori_delta=True" \
    "supports_stand_start=True" \
    "use_proprio=False" \
    "training.use_ema=True" \
    "training.gpu_preload=${GPU_PRELOAD}" \
    "training.compile_model=${COMPILE_MODEL}" \
    "training.val_every=5" \
    "training.checkpoint_every=5" \
    "training.rollout_every=5" \
    "training.sample_every=5" \
    "policy.start_ckpt_path=${START_CKPT_ARG}" \
    "policy.last_action_drop_prob=0.35" \
    "policy.last_action_noise_std=0.03" \
    "policy.obj_pos_noise_std=0.02" \
    "policy.obj_ori_noise_std=0.03" \
    "policy.target_pos_noise_std=0.015" \
    "terminal_upsample_steps=45" \
    "terminal_upsample_factor=4" \
    "ori_align_upsample_factor=4" \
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

LAST_EPOCH=$((IL_EPOCHS - 1))
BEST_CKPT="$(python -c '
import glob, re
cands = glob.glob("'"${GEN_LOG}"'/checkpoints/epoch=*-val_loss=*.ckpt")
def key(p):
    m = re.search(r"epoch=([0-9]+)-val_loss=([0-9.]+)\.ckpt$", p)
    return (float(m.group(2)), -int(m.group(1))) if m else (999.0, 0)
cands.sort(key=key)
print(cands[0] if cands else "")
')"
LATEST_EP="${GEN_LOG}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
[[ -f "${LATEST_EP}" ]] || LATEST_EP="$(ls -t "${GEN_LOG}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
if [[ -n "${BEST_CKPT}" && -f "${BEST_CKPT}" ]]; then
    echo "[Stage 5 v3.5b] Exporting lowest val_loss checkpoint: ${BEST_CKPT}"
    cp -f "${BEST_CKPT}" "${GENERATOR_CKPT}"
else
    cp -f "${LATEST_EP}" "${GENERATOR_CKPT}"
fi

echo "================================================================"
echo "[v3.5b C2-ORI GENERATOR COMPLETE]"
echo "  Generator: ${GENERATOR_CKPT}"
echo "================================================================"
