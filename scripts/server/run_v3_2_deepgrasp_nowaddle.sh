#!/usr/bin/env bash
# =============================================================================
# v3.2 Deep CoM Grasp + Zero-Waddle + Soft Touchdown + Full-Convergence Pipeline
# (~15.5h total on 1x RTX 4090, isolated from v2/v3/v3.1):
#   1. Stage 0 Physics-Clean Deep-Grasp Reference (`CarryBoxUnified_Steered_v32` via --v32_deepgrasp):
#      - True 4-finger inner rubber-pad pivot `(0.1645, +-0.0435, 0.005)` in wrist_yaw frame -> <1 cm slip squat->carry
#      - Deep CoM side grasp `X_box = -3.5 cm` (13.5 cm inside rear edge vs 2.9 cm in v3.1), `-4.8 mm` uniform preload
#      - Closer chest carry (`carry_standoff_x=0.335 m`, `carry_h=0.71-0.74 m`, `foot_standoff_x=0.395 m`):
#        cuts wrist_yaw saturation (~100% -> ~50%), cuts waist_pitch preload, natural bent-elbow (~0.40 rad) hug
#      - 104f (2.08s) C3 asymmetric soft-touchdown put-down (`|vz| <= 0.14 m/s` over final 6 cm)
#      - Wider empty-walk `relaxed_arms` (`shoulder_roll=+-0.23`) -> zero hand/hip self-contact
#   2. Stage 1 & 3 BPTT Shaping (`--deep_grasp_pad --roll_angle_weight 10.0`):
#      - Syncs palm contact & box-center offsets to v3.2 deep CoM grasp
#      - Direct pelvis + torso roll/pitch angle lock (`roll_angle_weight=10.0`, 1.5x roll) crushes 1 Hz +-8 deg carry waddle
#      - Near-floor touchdown cushion in `soft_place_weight=0.65` + all v3.1 anti-twitch barriers
#   3. Stage 2B Zero-Phase SG Smoothing before Stage 3 Tracker (1001 iters)
#   4. Stage 5 54-D Goal-Delta Generator (`use_goal_delta=True`, `n_obs_steps=1`, `bs=1024`, `ep=130`, ~7.2h)
#      for full convergence on cold stand-start & large-turn scenarios (B1/B2/B4/A3 -> 3-5 cm).
#
# Launch via trainreg inside tmux on xiaoji-server:
#   # Full ~15.5h pipeline:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_2_deepgrasp sugar_v32 -- \
#       bash scripts/server/run_v3_2_deepgrasp_nowaddle.sh
#   # Or Stage 1 Refiner only (~3.5h) for video inspection first:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_2_refiner sugar_v32 -- \
#       env STOP_AFTER_STAGE1=1 bash scripts/server/run_v3_2_deepgrasp_nowaddle.sh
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
EXP_NAME="${EXP_NAME:-sm_v3_2_deepgrasp}"
RAW_UNIFIED_DIR="${RAW_UNIFIED_DIR:-data/CarryBoxUnified_Raw}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered_v32}"

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
ROLLOUT_ROOT="${OUT_DIR}/rollout_datasets"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${CKPT_DIR}/tracker.pt"
GENERATOR_CKPT="${CKPT_DIR}/generator_54d_v3_2_goaldelta.ckpt"

REF_LOG="${LOG_ROOT}/refiner"
TRK_LOG="${LOG_ROOT}/tracker"
GEN_LOG="${LOG_ROOT}/generator_54d_v3_2_goaldelta"

REF_ROOT="${ROLLOUT_ROOT}/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"
REF_RL_SMOOTH="${REF_ROOT}/rl_dataset_smooth"
TRK_ROOT="${ROLLOUT_ROOT}/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"
HER_ZARR_NAME="il_dataset_her_54d_v3_2"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"

# Full ~15.5h pipeline schedule on 1x RTX 4090
REF_ENVS="${REF_ENVS:-2048}"
REF_ITERS="${REF_ITERS:-1001}"
TRK_ENVS="${TRK_ENVS:-4096}"
TRK_ITERS="${TRK_ITERS:-1001}"
WM_HIDDEN="${WM_HIDDEN:-1024,1024,1024}"
POLICY_ARCH="${POLICY_ARCH:-enc_dec}"
POLICY_HIDDEN="${POLICY_HIDDEN:-2048,1024,512,256}"
OPTIMIZER="${OPTIMIZER:-muon}"
POLICY_EMA_DECAY="${POLICY_EMA_DECAY:-0.995}"
BC_ANNEAL_ITERS="${BC_ANNEAL_ITERS:-150}"

# v3.2 Deep-Grasp + Anti-Waddle + Soft-Landing BPTT weights
PALM_SLIP_WEIGHT="${PALM_SLIP_WEIGHT:-0.35}"
GRIP_LOCK_WEIGHT="${GRIP_LOCK_WEIGHT:-0.45}"
ARM_VEL_LIMIT_WEIGHT="${ARM_VEL_LIMIT_WEIGHT:-0.50}"
ROLL_ANGLE_WEIGHT="${ROLL_ANGLE_WEIGHT:-10.0}"
OBJ_LEVEL_WEIGHT="${OBJ_LEVEL_WEIGHT:-0.80}"
SOFT_PLACE_WEIGHT="${SOFT_PLACE_WEIGHT:-0.65}"
RESIDUAL_RATE_WEIGHT="${RESIDUAL_RATE_WEIGHT:-0.12}"
RESIDUAL_JERK_WEIGHT="${RESIDUAL_JERK_WEIGHT:-0.12}"
TORSO_SWAY_WEIGHT="${TORSO_SWAY_WEIGHT:-0.12}"
FLAT_FEET_WEIGHT="${FLAT_FEET_WEIGHT:-0.15}"

# Stage 4 & 5: Full 2048-env HER + Fully-Converged 54-D Goal-Delta (n_obs=1, bs=1024, ep=130 -> ~7.2h)
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_EPOCHS="${IL_EPOCHS:-130}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-1024}"
GEN_LR="${GEN_LR:-1e-3}"
GEN_WARMUP="${GEN_WARMUP:-500}"
IL_WORKERS="${IL_WORKERS:-8}"

mkdir -p "${CKPT_DIR}" "${REF_LOG}" "${TRK_LOG}" "${GEN_LOG}" "${REF_ROOT}" "${TRK_ROOT}"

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
echo "[v3.2 Deep-Grasp + Zero-Waddle + Precision Pipeline] OUT_DIR=${OUT_DIR}"
echo "  DATASET    : ${STEERED_DIR} (--v32_deepgrasp: X_box=-3.5cm, so=0.335m, h=0.71-0.74m, 104f C3 place)"
echo "  SHAPING    : deep_grasp_pad=True roll_ang=${ROLL_ANGLE_WEIGHT} grip_lock=${GRIP_LOCK_WEIGHT} arm_vel_lim=${ARM_VEL_LIMIT_WEIGHT} soft_place=${SOFT_PLACE_WEIGHT}"
echo "  STAGE 1/3  : Refiner=${REF_ITERS} iters | Tracker=${TRK_ITERS} iters (on rl_dataset_smooth)"
echo "  STAGE 4/5  : ROLLOUT_ENVS=${ROLLOUT_ENVS} | Gen 54-D use_goal_delta=True n_obs=1 bs=${GEN_BATCH_SIZE} ep=${IL_EPOCHS}"
echo "================================================================"

# Stage 0: Generate 340-clip v3.2 deep-grasp steered dataset (~18 min on 8 workers)
if [[ -f "${STEERED_DIR}/manifest.json" && -f "${STEERED_DIR}/box_spec.json" && "${FORCE_REGEN_DATA:-0}" != "1" ]]; then
    echo "[Skip Stage 0] Reusing existing ${STEERED_DIR}"
else
    echo ">>> [Stage 0/5] Generating 340-clip CarryBoxUnified_Steered_v32 (--v32_deepgrasp) -> ${STEERED_DIR} ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/augment_carrybox_steered.py \
        --base_src "${RAW_UNIFIED_DIR}" \
        --train_dir "${STEERED_DIR}" \
        --val_dir "${STEERED_DIR}_val" \
        --test_dir "${STEERED_DIR}_test" \
        --workers 8 \
        --v32_deepgrasp
fi

# Stage 1: Deep-Grasp Zero-Waddle PartyMimic Refiner (~3.5h)
REF_LAST=$((REF_ITERS - 1))
if [[ -f "${REFINER_CKPT}" && "${FORCE_RETRAIN_REFINER:-0}" != "1" ]]; then
    echo "[Skip Stage 1] Reusing ${REFINER_CKPT}"
else
    echo ">>> [Stage 1/5] Training v3.2 Deep-Grasp Zero-Waddle Refiner (${REF_ITERS} iters) ..."
    run_isaac_cmd "${REF_LOG}/model_${REF_LAST}.pt" \
        python -u scripts/supermimic/train.py \
            --task "Sugar-G129dof-${TASK_NAME}-Refiner" \
            --num_envs "${REF_ENVS}" \
            --motion_folder "${STEERED_DIR}" \
            --log_dir "${REF_LOG}" \
            --max_iterations "${REF_ITERS}" \
            --wm_hidden "${WM_HIDDEN}" \
            --policy_arch "${POLICY_ARCH}" \
            --policy_hidden "${POLICY_HIDDEN}" \
            --optimizer "${OPTIMIZER}" \
            --policy_ema_decay "${POLICY_EMA_DECAY}" \
            --deep_grasp_pad \
            --roll_angle_weight "${ROLL_ANGLE_WEIGHT}" \
            --palm_slip_weight "${PALM_SLIP_WEIGHT}" \
            --grip_lock_weight "${GRIP_LOCK_WEIGHT}" \
            --arm_vel_limit_weight "${ARM_VEL_LIMIT_WEIGHT}" \
            --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
            --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
            --residual_rate_weight "${RESIDUAL_RATE_WEIGHT}" \
            --residual_jerk_weight "${RESIDUAL_JERK_WEIGHT}" \
            --torso_sway_weight "${TORSO_SWAY_WEIGHT}" \
            --flat_feet_weight "${FLAT_FEET_WEIGHT}" \
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${REF_LOG}/model_${REF_LAST}.pt" "${REFINER_CKPT}"
fi

if [[ "${STOP_AFTER_STAGE1:-0}" == "1" ]]; then
    echo "[STOP_AFTER_STAGE1=1] Stage 1 Refiner finished -> ${REFINER_CKPT}. Exiting cleanly for video review."
    exit 0
fi

# Stage 2: Refiner Rollout + Zero-Phase SG Smoothing (~35 min)
if [[ -f "${REF_RL_SMOOTH}/.smooth_done" && "${FORCE_REROLL_REF:-0}" != "1" ]]; then
    echo "[Skip Stage 2] Reusing ${REF_RL_SMOOTH}"
else
    if [[ -z "$(find "${REF_RL}" -maxdepth 1 -type d -name 'data_*' -print -quit 2>/dev/null)" || "${FORCE_REROLL_REF:-0}" == "1" ]]; then
        echo ">>> [Stage 2/5] Refiner Rollout -> ${REF_RL} ..."
        rm -rf "${REF_RAW}"
        mkdir -p "${REF_RAW}"
        run_isaac_cmd "${REF_RAW}" \
            python -u scripts/supermimic/play.py \
                --task "Sugar-G129dof-${TASK_NAME}-Refiner-Rollout" \
                --checkpoint "${REFINER_CKPT}" \
                --num_envs "${ROLLOUT_ENVS}" \
                --rollout_dir "${REF_RAW}" \
                --motion_folder "${STEERED_DIR}" \
                --headless
        python -u scripts/sugar_rl/process_refiner_rollout.py \
            --data_dir "${REF_ROOT}" \
            --task_name "${TASK_NAME}" \
            --ref_dir "${STEERED_DIR}"
    fi
    echo ">>> [Stage 2B/5] Zero-Phase SG Smoothing -> ${REF_RL_SMOOTH} ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/smooth_rl_dataset.py \
        --src_dir "${REF_RL}" \
        --dst_dir "${REF_RL_SMOOTH}" \
        --workers 8 \
        --overwrite
fi

# Stage 3: Deep-Grasp Zero-Waddle PartyMimic Tracker on Smoothed Refiner Dataset (~3.2h)
TRK_LAST=$((TRK_ITERS - 1))
if [[ -f "${TRACKER_CKPT}" && "${FORCE_RETRAIN_TRACKER:-0}" != "1" ]]; then
    echo "[Skip Stage 3] Reusing ${TRACKER_CKPT}"
else
    echo ">>> [Stage 3/5] Training v3.2 Deep-Grasp Zero-Waddle Tracker (${TRK_ITERS} iters on rl_dataset_smooth) ..."
    run_isaac_cmd "${TRK_LOG}/model_${TRK_LAST}.pt" \
        python -u scripts/supermimic/train.py \
            --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
            --num_envs "${TRK_ENVS}" \
            --teacher_ckpt "${REFINER_CKPT}" \
            --motion_folder "${REF_RL_SMOOTH}" \
            --teacher_motion_folder "${STEERED_DIR}" \
            --log_dir "${TRK_LOG}" \
            --max_iterations "${TRK_ITERS}" \
            --wm_hidden "${WM_HIDDEN}" \
            --policy_arch "${POLICY_ARCH}" \
            --policy_hidden "${POLICY_HIDDEN}" \
            --optimizer "${OPTIMIZER}" \
            --policy_ema_decay "${POLICY_EMA_DECAY}" \
            --bc_anneal_iters "${BC_ANNEAL_ITERS}" \
            --deep_grasp_pad \
            --roll_angle_weight "${ROLL_ANGLE_WEIGHT}" \
            --palm_slip_weight "${PALM_SLIP_WEIGHT}" \
            --grip_lock_weight "${GRIP_LOCK_WEIGHT}" \
            --arm_vel_limit_weight "${ARM_VEL_LIMIT_WEIGHT}" \
            --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
            --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
            --residual_rate_weight "${RESIDUAL_RATE_WEIGHT}" \
            --residual_jerk_weight "${RESIDUAL_JERK_WEIGHT}" \
            --torso_sway_weight "${TORSO_SWAY_WEIGHT}" \
            --flat_feet_weight "${FLAT_FEET_WEIGHT}" \
            --action_delay_prob 0.0 --action_delay2_prob 0.0 \
            --cam_delay2_prob 0.0 --cam_delay3_prob 0.0 \
            --cam_zoh_period 1 --cam_occlusion_prob 0.0 \
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${TRK_LOG}/model_${TRK_LAST}.pt" "${TRACKER_CKPT}"
fi

# Stage 4: Full 2048-env Tracker Rollout + Upright-Gated HER (~45 min)
if [[ -f "${HER_DATASET_DIR}/.zgroup" && "${FORCE_REPACK_HER:-0}" != "1" ]]; then
    echo "[Skip Stage 4] Reusing ${HER_DATASET_DIR}"
else
    echo ">>> [Stage 4/5] Full Tracker Rollout (envs=${ROLLOUT_ENVS}) + HER -> ${HER_DATASET_DIR} ..."
    rm -rf "${TRK_RAW}"
    mkdir -p "${TRK_RAW}"
    run_isaac_cmd "${TRK_RAW}" \
        python -u scripts/supermimic/play.py \
            --task "Sugar-G129dof-${TASK_NAME}-Tracker-Rollout" \
            --checkpoint "${TRACKER_CKPT}" \
            --num_envs "${ROLLOUT_ENVS}" \
            --rollout_dir "${TRK_RAW}" \
            --motion_folder "${REF_RL_SMOOTH}" \
            --teacher_motion_folder "${STEERED_DIR}" \
            --teacher_ckpt "${REFINER_CKPT}" \
            --headless
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --rl_dataset_dir "${REF_RL_SMOOTH}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start \
        --normalizer_quantile 0.999
fi

# Stage 5: Fully-Converged 54-D Goal-Delta Generator (n_obs=1, bs=1024, ep=130 -> ~7.2h)
LAST_EPOCH=$((IL_EPOCHS - 1))
if [[ -f "${GENERATOR_CKPT}" && "${FORCE_RETRAIN_GEN:-0}" != "1" ]]; then
    echo "[Skip Stage 5] Reusing ${GENERATOR_CKPT}"
else
    RESUME_FLAG="False"
    [[ -f "${GEN_LOG}/checkpoints/latest.ckpt" ]] && RESUME_FLAG="True"
    echo ">>> [Stage 5/5] Training 54-D Goal-Delta Generator (n_obs=1, ep=${IL_EPOCHS}, bs=${GEN_BATCH_SIZE}, lr=${GEN_LR}, resume=${RESUME_FLAG}) ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_il/train.py \
        --config-name train_generator_workspace.yaml \
        "task=${TASK_NAME}" \
        "n_obs_steps=1" \
        "use_target=True" \
        "use_goal_delta=True" \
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
    BEST_CKPT="$(python -c '
import glob, re
cands = glob.glob("'"${GEN_LOG}"'/checkpoints/epoch=*-val_loss=*.ckpt")
def key(p):
    m = re.search(r"val_loss=([0-9.]+)\.ckpt$", p)
    return float(m.group(1)) if m else 999.0
cands.sort(key=key)
print(cands[0] if cands else "")
')"
    LATEST_EP="${GEN_LOG}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
    [[ -f "${LATEST_EP}" ]] || LATEST_EP="$(ls -t "${GEN_LOG}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
    if [[ -n "${BEST_CKPT}" && -f "${BEST_CKPT}" ]]; then
        echo "[Stage 5] Exporting lowest val_loss checkpoint: ${BEST_CKPT}"
        cp -f "${BEST_CKPT}" "${GENERATOR_CKPT}"
    else
        cp -f "${LATEST_EP}" "${GENERATOR_CKPT}"
    fi
fi

echo "================================================================"
echo "[v3.2 DEEP-GRASP + ZERO-WADDLE DONE] Exported checkpoints:"
echo "  Refiner  : ${REFINER_CKPT}"
echo "  Tracker  : ${TRACKER_CKPT}"
echo "  Generator: ${GENERATOR_CKPT}"
echo "================================================================"
