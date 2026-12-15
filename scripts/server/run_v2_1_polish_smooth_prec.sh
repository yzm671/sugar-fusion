#!/usr/bin/env bash
# =============================================================================
# v2.1 Polish Pipeline: Anti-Twitch Smooth Tracker FT + High-Precision 86-D Generator
#   Fixes BOTH measured v2 defects without re-running Stage 0 or Stage 1:
#     1. Pre-placement twitch (Refiner's td-38 -2.24 rad/s wz & 6.3 rad/s elbow whip):
#        - Stage 2B (~30s): Zero-phase Savitzky-Golay smoothing of rl_dataset -> rl_dataset_smooth
#        - Stage 3B (~1.5h): 601-iter Tracker warm-start FT on rl_dataset_smooth
#          with ZERO Refiner BC (bc_coef=0.0, bc_anneal_iters=0) and stronger
#          residual rate/jerk smoothness (0.16 / 0.18) + torso_sway=0.08 + Stage 8E
#          level-box/soft-place shaping -> ckpts/tracker_v2_1_smooth.pt
#     2. Normal placement error (10~15 cm -> target <5 cm):
#        - Stage 4B (~15m): Clean Tracker-Rollout + HER on rl_dataset_smooth -> il_dataset_her_86d_v2_1
#        - Stage 5B (~5.5h): 86-D Proprioceptive Generator (use_proprio=True,
#          terminal_upsample_steps=45 / factor=4, last_action_drop=0.25 / noise=0.02,
#          bs=512, lr=7e-4, 200 epochs ~300k updates) -> ckpts/generator_86d_v2_1_prec.ckpt
#
# Launch via trainreg inside tmux on xiaoji-server:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v2_1_polish sugar_v2_1 -- \
#       bash scripts/server/run_v2_1_polish_smooth_prec.sh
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
BASE_TRACKER_CKPT="${CKPT_DIR}/tracker.pt"
SMOOTH_TRACKER_CKPT="${CKPT_DIR}/tracker_v2_1_smooth.pt"
PREC_GEN_CKPT="${CKPT_DIR}/generator_86d_v2_1_prec.ckpt"

REF_RL_RAW="${ROLLOUT_ROOT}/refiner/rl_dataset"
REF_RL_SMOOTH="${ROLLOUT_ROOT}/refiner/rl_dataset_smooth"

TRK_FT_LOG="${LOG_ROOT}/tracker_v2_1_smooth_ft"
TRK_ROLLOUT_ROOT="${ROLLOUT_ROOT}/tracker_v2_1_smooth"
TRK_RAW="${TRK_ROLLOUT_ROOT}/raw_npz"
HER_ZARR_NAME="il_dataset_her_86d_v2_1"
HER_DATASET_DIR="${TRK_ROLLOUT_ROOT}/${HER_ZARR_NAME}"
GEN_LOG="${LOG_ROOT}/generator_86d_v2_1_prec"

# Stage 3B Tracker fine-tune hyperparams (~1.5h on 1x RTX 4090)
TRK_ENVS="${TRK_ENVS:-4096}"
TRK_FT_ITERS="${TRK_FT_ITERS:-601}"
TRK_FT_SAVE="${TRK_FT_SAVE:-200}"
POLICY_ARCH="${POLICY_ARCH:-enc_dec}"
POLICY_HIDDEN="${POLICY_HIDDEN:-2048,1024,512,256}"
WM_HIDDEN="${WM_HIDDEN:-1024,1024,1024}"
OPTIMIZER="${OPTIMIZER:-muon}"
POLICY_EMA_DECAY="${POLICY_EMA_DECAY:-0.995}"

# Stage 4B/5B Rollout & Generator hyperparams (~5.5h on 1x RTX 4090)
ROLLOUT_ENVS="${ROLLOUT_ENVS:-512}"
IL_EPOCHS="${IL_EPOCHS:-200}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-512}"
GEN_LR="${GEN_LR:-7e-4}"
GEN_WARMUP="${GEN_WARMUP:-800}"
IL_WORKERS="${IL_WORKERS:-8}"

mkdir -p "${CKPT_DIR}" "${TRK_FT_LOG}" "${TRK_ROLLOUT_ROOT}" "${GEN_LOG}"

for req in "${REFINER_CKPT}" "${BASE_TRACKER_CKPT}" "${REF_RL_RAW}" "${STEERED_DIR}"; do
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
echo "[v2.1 Polish] Anti-Twitch Smooth Tracker + 86-D Precision Generator"
echo "  OUT_DIR      : ${OUT_DIR}"
echo "  BASE_TRACKER : ${BASE_TRACKER_CKPT}"
echo "  STAGE 3B FT  : iters=${TRK_FT_ITERS} envs=${TRK_ENVS} bc=0.0 rate=0.16 jerk=0.18"
echo "  STAGE 5B GEN : 86-D use_proprio=True bs=${GEN_BATCH_SIZE} lr=${GEN_LR} ep=${IL_EPOCHS}"
echo "                 terminal_upsample=45x4 drop=0.25 noise=0.02"
echo "================================================================"

# Stage 2B: Offline zero-phase Savitzky-Golay smoothing of rl_dataset
if [[ -n "$(find "${REF_RL_SMOOTH}" -maxdepth 1 -type d -name 'data_*' -print -quit 2>/dev/null)" && "${FORCE_RESMOOTH:-0}" != "1" ]]; then
    echo "[Skip Stage 2B] Reusing ${REF_RL_SMOOTH}"
else
    echo ">>> [Stage 2B/5] Zero-phase smoothing rl_dataset -> ${REF_RL_SMOOTH} ..."
    python -u scripts/sugar_rl/smooth_rl_dataset.py \
        --src_dir "${REF_RL_RAW}" \
        --dst_dir "${REF_RL_SMOOTH}" \
        --joint_win 17 \
        --vel_win 17 \
        --ang_win 19 \
        --whip_ang_win 29 \
        --whip_net_yaw_deg 15.0 \
        --overwrite
fi

# Stage 3B: Anti-Twitch Tracker Warm-Start Fine-Tune (ZERO Refiner BC)
TRK_LAST=$((TRK_FT_ITERS - 1))
if [[ -f "${SMOOTH_TRACKER_CKPT}" && "${FORCE_RETRAIN_TRK_FT:-0}" != "1" ]]; then
    echo "[Skip Stage 3B] Reusing ${SMOOTH_TRACKER_CKPT}"
else
    echo ">>> [Stage 3B/5] Anti-Twitch Tracker Fine-Tune (${TRK_FT_ITERS} iters, bc=0.0) ..."
    run_isaac_cmd "${TRK_FT_LOG}/model_${TRK_LAST}.pt" \
        python -u scripts/supermimic/train.py \
            --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
            --num_envs "${TRK_ENVS}" \
            --horizon 32 \
            --wm_updates 8 \
            --wm_warmup_iters 3 \
            --teacher_ckpt "${REFINER_CKPT}" \
            --no_init_wm_from_teacher \
            --motion_folder "${REF_RL_SMOOTH}" \
            --teacher_motion_folder "${STEERED_DIR}" \
            --resume_ckpt "${BASE_TRACKER_CKPT}" \
            --finetune_reset_iter \
            --max_iterations "${TRK_FT_ITERS}" \
            --save_interval "${TRK_FT_SAVE}" \
            --wm_hidden "${WM_HIDDEN}" \
            --policy_arch "${POLICY_ARCH}" \
            --policy_hidden "${POLICY_HIDDEN}" \
            --optimizer "${OPTIMIZER}" \
            --policy_ema_decay "${POLICY_EMA_DECAY}" \
            --policy_lr 1e-4 \
            --wm_lr 3e-4 \
            --explore_std_scale 0.35 \
            --bc_coef 0.0 \
            --bc_min_coef 0.0 \
            --bc_anneal_iters 0 \
            --residual_rate_weight 0.16 \
            --residual_jerk_weight 0.18 \
            --torso_sway_weight 0.08 \
            --palm_slip_weight 0.5 \
            --obj_level_weight 1.2 \
            --soft_place_weight 1.0 \
            --cmd_noise_scale 1.5 \
            --action_delay_prob 0.0 --action_delay2_prob 0.0 \
            --cam_delay2_prob 0.0 --cam_delay3_prob 0.0 \
            --cam_zoh_period 1 --cam_occlusion_prob 0.0 \
            --compile --compile_mode default \
            --log_dir "${TRK_FT_LOG}" \
            --auto_resume --headless
    cp -f "${TRK_FT_LOG}/model_${TRK_LAST}.pt" "${SMOOTH_TRACKER_CKPT}"
fi

# Stage 4B: Smooth Tracker Rollout + Upright-Gated HER -> il_dataset_her_86d_v2_1
if [[ -f "${HER_DATASET_DIR}/.zgroup" && "${FORCE_REPACK_HER:-0}" != "1" ]]; then
    echo "[Skip Stage 4B] Reusing ${HER_DATASET_DIR}"
else
    echo ">>> [Stage 4B/5] Smooth Tracker Rollout + HER -> ${HER_DATASET_DIR} ..."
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

# Stage 5B: High-Precision 86-D Proprioceptive Generator (use_proprio=True, 45x4 terminal upsample)
LAST_EPOCH=$((IL_EPOCHS - 1))
if [[ -f "${PREC_GEN_CKPT}" && "${FORCE_RETRAIN_GEN:-0}" != "1" ]]; then
    echo "[Skip Stage 5B] Reusing ${PREC_GEN_CKPT}"
else
    RESUME_FLAG="False"
    [[ -f "${GEN_LOG}/checkpoints/latest.ckpt" ]] && RESUME_FLAG="True"
    echo ">>> [Stage 5B/5] Training 86-D Precision Generator (ep=${IL_EPOCHS}, bs=${GEN_BATCH_SIZE}, lr=${GEN_LR}, resume=${RESUME_FLAG}) ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_il/train.py \
        --config-name train_generator_workspace.yaml \
        "task=${TASK_NAME}" \
        "use_target=True" \
        "supports_stand_start=True" \
        "use_proprio=True" \
        "training.use_ema=True" \
        "policy.last_action_drop_prob=0.25" \
        "policy.last_action_noise_std=0.02" \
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
    BEST_CKPT="$(ls -1 "${GEN_LOG}"/checkpoints/epoch=*-val_loss=*.ckpt 2>/dev/null | sort -t= -k3 -n | head -n 1 || true)"
    LATEST_EP="${GEN_LOG}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
    [[ -f "${LATEST_EP}" ]] || LATEST_EP="$(ls -t "${GEN_LOG}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
    # Prefer lowest val_loss EMA checkpoint when available, else final epoch
    if [[ -n "${BEST_CKPT}" && -f "${BEST_CKPT}" ]]; then
        echo "[Stage 5B] Exporting lowest val_loss checkpoint: ${BEST_CKPT}"
        cp -f "${BEST_CKPT}" "${PREC_GEN_CKPT}"
    else
        cp -f "${LATEST_EP}" "${PREC_GEN_CKPT}"
    fi
fi

echo "================================================================"
echo "[v2.1 POLISH DONE] Exported anti-twitch + high-precision weights:"
echo "  Smooth Tracker  : ${SMOOTH_TRACKER_CKPT}"
echo "  86-D Generator  : ${PREC_GEN_CKPT}"
echo "================================================================"
