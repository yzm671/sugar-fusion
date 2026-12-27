#!/usr/bin/env bash
# =============================================================================
# v3.5c Sim2Real Delay-DR Tracker Fine-Tune (Warm-Start from v3.5 Omni Tracker)
#
# Purpose:
#   - Strictly preserves all v3.5 Omni Tracker skills (full-360 C2 pickup,
#     empty-hand far-field decoupling, turn-relaxed hip yaw, bilateral grip
#     force band, zero-snap, soft-place) by warm-starting from
#     `outputs/CarryBox_sm_v3_5_omni/ckpts/tracker.pt` with conservative FT LR.
#   - Enables realistic Unitree G1 EDU PC2 closed-loop latency DR that was
#     disabled in v3.5 (`action_delay_prob=0.0`):
#       * Action delay : 25% 0ms | 50% 20ms (1-step) | 25% 40ms (2-step)
#       * Camera delay : 55% 0ms | 30% 40ms (2-step) | 15% 60ms (3-step)
#       * Camera ZOH   : 25 Hz (`cam_zoh_period=2`), 5% near-chest occlusion
#   - Directly targets real-robot 12..30 ms closed-loop latency robustness
#     (eliminates >=30 ms ankle/pitch self-oscillation & straight-approach
#     braking toe-graze) with ZERO Generator retraining required (drop-in
#     510-D -> 29-D `tracker.onnx` hot-swap!).
#
# Launch on GPU server (via trainreg inside tmux):
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_5c_delay_dr sugar_v35c -- \
#       bash scripts/server/run_v3_5c_delay_dr_tracker.sh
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
BASE_EXP_NAME="${BASE_EXP_NAME:-sm_v3_5_omni}"
BASE_OUT_DIR="outputs/${TASK_NAME}_${BASE_EXP_NAME}"
BASE_CKPT_DIR="${BASE_OUT_DIR}/ckpts"

REFINER_CKPT="${REFINER_CKPT:-${BASE_CKPT_DIR}/refiner.pt}"
START_TRK_CKPT="${START_TRK_CKPT:-${BASE_CKPT_DIR}/tracker.pt}"
REF_RL_SMOOTH="${REF_RL_SMOOTH:-${BASE_OUT_DIR}/rollout_datasets/refiner/rl_dataset_smooth}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered_v35}"

FT_LOG_DIR="${FT_LOG_DIR:-${BASE_OUT_DIR}/logs/tracker_v35c_delay_dr}"
FT_OUT_CKPT="${FT_OUT_CKPT:-${BASE_CKPT_DIR}/tracker_v35c_delay_dr.pt}"
FT_ONNX_DIR="${FT_ONNX_DIR:-${BASE_OUT_DIR}/onnx_v35c_delay_dr}"

# Architecture (MUST match v3_5_omni Tracker identically for warm-start!)
WM_HIDDEN="${WM_HIDDEN:-1024,1024,1024}"
POLICY_ARCH="${POLICY_ARCH:-enc_dec}"
POLICY_HIDDEN="${POLICY_HIDDEN:-2048,1024,512,256}"
OPTIMIZER="${OPTIMIZER:-muon}"
POLICY_EMA_DECAY="${POLICY_EMA_DECAY:-0.995}"

# Conservative fine-tune schedule (~1.8-2.2h for 601 iters on RTX 4090 / A100)
TRK_ENVS="${TRK_ENVS:-4096}"
TRK_FT_ITERS="${TRK_FT_ITERS:-601}"
TRK_FT_SAVE_INTERVAL="${TRK_FT_SAVE_INTERVAL:-100}"
POLICY_LR="${POLICY_LR:-8e-5}"
EXPLORE_STD_SCALE="${EXPLORE_STD_SCALE:-0.35}"
BC_COEF="${BC_COEF:-0.25}"
BC_ANNEAL_ITERS="${BC_ANNEAL_ITERS:-250}"
DELAY_WARMUP_ITERS="${DELAY_WARMUP_ITERS:-120}"

# Target Sim2Real Delay DR envelope (0..40 ms action lag + 0..60 ms camera lag @ 25 Hz ZOH)
ACTION_DELAY_PROB="${ACTION_DELAY_PROB:-0.50}"
ACTION_DELAY2_PROB="${ACTION_DELAY2_PROB:-0.25}"
CAM_DELAY2_PROB="${CAM_DELAY2_PROB:-0.30}"
CAM_DELAY3_PROB="${CAM_DELAY3_PROB:-0.15}"
CAM_ZOH_PERIOD="${CAM_ZOH_PERIOD:-2}"
CAM_OCCLUSION_PROB="${CAM_OCCLUSION_PROB:-0.05}"

# Preserved v3.5 Omni Tracker reward weights (identical to run_v3_5_omni.sh)
BILATERAL_FORCE_WEIGHT="${BILATERAL_FORCE_WEIGHT:-1.35}"
ACTION_SNAP_WEIGHT="${ACTION_SNAP_WEIGHT:-1.50}"
ANKLE_SPRING_WEIGHT="${ANKLE_SPRING_WEIGHT:-0.80}"
HIP_YAW_WEIGHT="${HIP_YAW_WEIGHT:-12.0}"
STAND_STILL_WEIGHT="${STAND_STILL_WEIGHT:-0.35}"
PALM_SLIP_WEIGHT="${PALM_SLIP_WEIGHT:-0.45}"
GRIP_LOCK_WEIGHT="${GRIP_LOCK_WEIGHT:-0.60}"
ARM_VEL_LIMIT_WEIGHT="${ARM_VEL_LIMIT_WEIGHT:-0.55}"
ROLL_ANGLE_WEIGHT="${ROLL_ANGLE_WEIGHT:-18.0}"
OBJ_LEVEL_WEIGHT="${OBJ_LEVEL_WEIGHT:-1.00}"
SOFT_PLACE_WEIGHT="${SOFT_PLACE_WEIGHT:-0.65}"
RESIDUAL_RATE_WEIGHT="${RESIDUAL_RATE_WEIGHT:-0.80}"
RESIDUAL_JERK_WEIGHT="${RESIDUAL_JERK_WEIGHT:-1.20}"
TORSO_SWAY_WEIGHT="${TORSO_SWAY_WEIGHT:-0.20}"
FLAT_FEET_WEIGHT="${FLAT_FEET_WEIGHT:-0.30}"
TRACKER_PUSH_SCALE="${TRACKER_PUSH_SCALE:-1.00}"
EMPTY_OBJ_RAND_PROB="${EMPTY_OBJ_RAND_PROB:-0.30}"

LAST_ITER=$((TRK_FT_ITERS - 1))
FINAL_CKPT="${FT_LOG_DIR}/model_${LAST_ITER}.pt"

mkdir -p "${FT_LOG_DIR}" "${BASE_CKPT_DIR}"

for req in "${REFINER_CKPT}" "${START_TRK_CKPT}" "${REF_RL_SMOOTH}" "${STEERED_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Missing prerequisite for v3.5c delay-DR FT: ${req}" >&2
        exit 1
    fi
done

echo "================================================================"
echo "[v3.5c Sim2Real Delay-DR Tracker Fine-Tune]"
echo "  START_CKPT : ${START_TRK_CKPT}"
echo "  OUT_CKPT   : ${FT_OUT_CKPT}"
echo "  LOG_DIR    : ${FT_LOG_DIR}"
echo "  ENVS/ITERS : ${TRK_ENVS} / ${TRK_FT_ITERS} (save_every=${TRK_FT_SAVE_INTERVAL}, lr=${POLICY_LR})"
echo "  ACTION DR  : p_20ms=${ACTION_DELAY_PROB}, p_40ms=${ACTION_DELAY2_PROB} (warmup=${DELAY_WARMUP_ITERS})"
echo "  CAMERA DR  : p_40ms=${CAM_DELAY2_PROB}, p_60ms=${CAM_DELAY3_PROB}, zoh=${CAM_ZOH_PERIOD}, occ=${CAM_OCCLUSION_PROB}"
echo "================================================================"

set +e
python -u scripts/supermimic/train.py \
    --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
    --num_envs "${TRK_ENVS}" \
    --teacher_ckpt "${REFINER_CKPT}" \
    --motion_folder "${REF_RL_SMOOTH}" \
    --teacher_motion_folder "${STEERED_DIR}" \
    --resume_ckpt "${START_TRK_CKPT}" \
    --finetune_reset_iter \
    --log_dir "${FT_LOG_DIR}" \
    --max_iterations "${TRK_FT_ITERS}" \
    --save_interval "${TRK_FT_SAVE_INTERVAL}" \
    --wm_hidden "${WM_HIDDEN}" \
    --policy_arch "${POLICY_ARCH}" \
    --policy_hidden "${POLICY_HIDDEN}" \
    --optimizer "${OPTIMIZER}" \
    --policy_ema_decay "${POLICY_EMA_DECAY}" \
    --policy_lr "${POLICY_LR}" \
    --explore_std_scale "${EXPLORE_STD_SCALE}" \
    --bc_coef "${BC_COEF}" \
    --bc_anneal_iters "${BC_ANNEAL_ITERS}" \
    --deep_grasp_pad \
    --push_scale "${TRACKER_PUSH_SCALE}" \
    --bilateral_force_weight "${BILATERAL_FORCE_WEIGHT}" \
    --action_snap_weight "${ACTION_SNAP_WEIGHT}" \
    --ankle_spring_weight "${ANKLE_SPRING_WEIGHT}" \
    --hip_yaw_weight "${HIP_YAW_WEIGHT}" \
    --turn_relax_hip_yaw \
    --empty_obj_mask \
    --c2_canonicalize_obj \
    --empty_obj_rand_prob "${EMPTY_OBJ_RAND_PROB}" \
    --stand_still_weight "${STAND_STILL_WEIGHT}" \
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
    --action_delay_prob "${ACTION_DELAY_PROB}" \
    --action_delay2_prob "${ACTION_DELAY2_PROB}" \
    --delay_warmup_iters "${DELAY_WARMUP_ITERS}" \
    --cam_delay2_prob "${CAM_DELAY2_PROB}" \
    --cam_delay3_prob "${CAM_DELAY3_PROB}" \
    --cam_zoh_period "${CAM_ZOH_PERIOD}" \
    --cam_occlusion_prob "${CAM_OCCLUSION_PROB}" \
    --compile --compile_mode default \
    --auto_resume --headless
rc=$?
set -e

if [[ ${rc} -ne 0 ]]; then
    if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -f "${FINAL_CKPT}" ]]; then
        echo "[WARN] Isaac Sim teardown exit ${rc}, final checkpoint intact: ${FINAL_CKPT}"
        rc=0
    fi
fi

if [[ ${rc} -ne 0 || ! -f "${FINAL_CKPT}" ]]; then
    echo "[v3.5c DELAY-DR FT FAIL] rc=${rc} (expected ${FINAL_CKPT})" >&2
    exit 1
fi

cp -f "${FINAL_CKPT}" "${FT_OUT_CKPT}"
echo "================================================================"
echo "[v3.5c DELAY-DR FT DONE] Saved checkpoint -> ${FT_OUT_CKPT}"
ls -lh "${FT_OUT_CKPT}"

if [[ "${EXPORT_ONNX:-1}" == "1" ]]; then
    echo ">>> Exporting drop-in TRT 8.5.2-safe tracker.onnx -> ${FT_ONNX_DIR} ..."
    python -u scripts/sim2real/export_onboard_onnx.py \
        --tracker_ckpt "${FT_OUT_CKPT}" \
        --out_dir "${FT_ONNX_DIR}" \
        --tracker_only
    echo "[v3.5c ONNX OK] Copy ${FT_ONNX_DIR}/tracker.onnx & tracker_meta.json into sim2real/models/v35b_onnx/ after A/B MuJoCo verification!"
fi
echo "================================================================"
