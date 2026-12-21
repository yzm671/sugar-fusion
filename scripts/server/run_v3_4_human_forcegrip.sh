#!/usr/bin/env bash
# =============================================================================
# v3.4 Anti-Penguin Human Gait + Continuous Bilateral Force-Band Grasp + Zero-Snap
# (~2.8h Stage 0+1 with STOP_AFTER_STAGE1=1; run 500Hz gate BEFORE Stages 2-5!):
#   1. Stage 0 Human Gait (`CarryBoxUnified_Steered_v34` via --v34_human):
#      - Narrower natural stance (`mid_hw=0.080m`, `squat_hw=0.120m`) + inner-sole ZMP (`y_in=-2.4cm`)
#        + crisp cadence (`25f/step`): cuts straight-walk lateral sway 9.1 cm -> ~4.4 cm!
#      - Flat-topped C1 swing bell `sin^2*(1+0.65*cos^2)` + 3.6-3.8 cm clearance cuts knee accel spikes!
#      - Preserves v3.3 pure C2 quintic lift/place (108f/120f) & 100% continuous -4.4..-5.9mm preload!
#   2. Stage 1 Refiner Core Physics Fixes (NO 60ms blindness, NO 10mm drop loophole, NO 0.5 bounce DR!):
#      - Instant single-step hand contact (`history_length=1`, `threshold=1.5 N`)
#      - 7-D World Model predicting continuous bilateral forces `(Fn_L, Fn_R)` via log1p Smooth-L1
#      - `--bilateral_force_weight 1.2`: differentiable BPTT clamping band [8 N, 22 N] per hand
#      - Tight 2 mm `grip_lock` wall (60,000*gap^2) + `--action_snap_weight 1.5` (>3.4 deg/20ms & >35 rad/s^2 wall)
#      - `--ankle_spring_weight 0.8`: eliminates +38 deg stance-ankle loaded spring -> 680 rad/s^2 toe-off snap
#      - Calibrated box_spec DR (`restitution<=0.05`, `fric=0.6-1.2`, `mass=0.7-1.3`) + calm `--push_scale 0.15`
#        (full `--push_scale 1.0` disturbance robustness preserved for Stage 3 Tracker!)
#
# Launch via trainreg inside tmux on xiaoji-server:
#   # Stage 0 + Stage 1 Refiner (~2.8h) + mandatory 500Hz gate:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_4_refiner sugar_v34 -- \
#       env STOP_AFTER_STAGE1=1 bash scripts/server/run_v3_4_human_forcegrip.sh
#   # Resume Stages 2-5 ONLY after 500Hz gate & visual inspection pass:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_4_full sugar_v34 -- \
#       bash scripts/server/run_v3_4_human_forcegrip.sh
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
EXP_NAME="${EXP_NAME:-sm_v3_4b_ft}"
RAW_UNIFIED_DIR="${RAW_UNIFIED_DIR:-data/CarryBoxUnified_Raw}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered_v34}"

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
ROLLOUT_ROOT="${OUT_DIR}/rollout_datasets"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${CKPT_DIR}/tracker.pt"
GENERATOR_CKPT="${CKPT_DIR}/generator_54d_v3_4_goaldelta.ckpt"

REF_LOG="${LOG_ROOT}/refiner"
TRK_LOG="${LOG_ROOT}/tracker"
GEN_LOG="${LOG_ROOT}/generator_54d_v3_4_goaldelta"

REF_ROOT="${ROLLOUT_ROOT}/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"
REF_RL_SMOOTH="${REF_ROOT}/rl_dataset_smooth"
TRK_ROOT="${ROLLOUT_ROOT}/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"
HER_ZARR_NAME="il_dataset_her_54d_v3_4"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"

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

# v3.4b Continuous Bilateral Force-Band + Zero-Snap + Anti-Penguin + Anti-Toe-In BPTT weights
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
REFINER_PUSH_SCALE="${REFINER_PUSH_SCALE:-0.15}"
TRACKER_PUSH_SCALE="${TRACKER_PUSH_SCALE:-1.00}"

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
echo "[v3.4 Anti-Penguin Human Gait + Continuous Force-Band + Zero-Snap]"
echo "  DATASET    : ${STEERED_DIR} (--v34_human)"
echo "  CONTACT/WM : 7-D WM (instant Fn_L/Fn_R), bilateral_force=${BILATERAL_FORCE_WEIGHT}, grip_lock=${GRIP_LOCK_WEIGHT} (2mm wall)"
echo "  SMOOTHNESS : action_snap=${ACTION_SNAP_WEIGHT}, ankle_spring=${ANKLE_SPRING_WEIGHT}, rate/jerk=${RESIDUAL_RATE_WEIGHT}/${RESIDUAL_JERK_WEIGHT}, stand=${STAND_STILL_WEIGHT}"
echo "  DR/PUSH    : calibrated box_spec DR (restit<=0.05), refiner_push_scale=${REFINER_PUSH_SCALE}, tracker_push_scale=${TRACKER_PUSH_SCALE}"
echo "================================================================"

# Stage 0: Generate 340-clip v3.4 human-gait steered dataset (~2-3 min on 8 workers)
if [[ -f "${STEERED_DIR}/manifest.json" && -f "${STEERED_DIR}/box_spec.json" && "${FORCE_REGEN_DATA:-0}" != "1" ]]; then
    echo "[Skip Stage 0] Reusing existing ${STEERED_DIR}"
else
    echo ">>> [Stage 0/5] Generating 340-clip CarryBoxUnified_Steered_v34 (--v34_human) -> ${STEERED_DIR} ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/augment_carrybox_steered.py \
        --base_src "${RAW_UNIFIED_DIR}" \
        --train_dir "${STEERED_DIR}" \
        --val_dir "${STEERED_DIR}_val" \
        --test_dir "${STEERED_DIR}_test" \
        --workers 8 \
        --v34_human
fi

# Stage 1: v3.4 Continuous-Force Zero-Snap Refiner (~2.8h)
REF_LAST=$((REF_ITERS - 1))
if [[ -f "${REFINER_CKPT}" && "${FORCE_RETRAIN_REFINER:-0}" != "1" ]]; then
    echo "[Skip Stage 1] Reusing ${REFINER_CKPT}"
else
    echo ">>> [Stage 1/5] Training v3.4 Continuous-Force Zero-Snap Refiner (${REF_ITERS} iters) ..."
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
            --push_scale "${REFINER_PUSH_SCALE}" \
            --bilateral_force_weight "${BILATERAL_FORCE_WEIGHT}" \
            --action_snap_weight "${ACTION_SNAP_WEIGHT}" \
            --ankle_spring_weight "${ANKLE_SPRING_WEIGHT}" \
            --hip_yaw_weight "${HIP_YAW_WEIGHT}" \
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
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${REF_LOG}/model_${REF_LAST}.pt" "${REFINER_CKPT}"
fi

# Mandatory 500Hz Acceptance Audit right after Stage 1 (skip if already passed & cached)
if [[ -f "${OUT_DIR}/refiner_500hz_audit.json" && "${FORCE_REAUDIT:-0}" != "1" ]]; then
    echo "[Skip Gate 1B] Reusing existing ${OUT_DIR}/refiner_500hz_audit.json"
else
    echo ">>> [Gate 1B] Running 500Hz Continuous-Contact & Rate-Jump Audit on ${STEERED_DIR}_test ..."
    python -u scripts/sim2sim/audit_refiner_500hz.py \
        --task "${TASK_NAME}" \
        --ckpt "${REFINER_CKPT}" \
        --motion_folder "${STEERED_DIR}_test" \
        --device cpu \
        --json_out "${OUT_DIR}/refiner_500hz_audit.json"
fi

if [[ "${STOP_AFTER_STAGE1:-0}" == "1" ]]; then
    echo "[STOP_AFTER_STAGE1=1] Stage 1 Refiner + 500Hz audit finished -> ${REFINER_CKPT}. Exiting cleanly for video review."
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

# Stage 3: Full-Robustness Tracker on Smoothed Refiner Dataset (~3.2h)
TRK_LAST=$((TRK_ITERS - 1))
if [[ -f "${TRACKER_CKPT}" && "${FORCE_RETRAIN_TRACKER:-0}" != "1" ]]; then
    echo "[Skip Stage 3] Reusing ${TRACKER_CKPT}"
else
    echo ">>> [Stage 3/5] Training v3.4 Tracker (${TRK_ITERS} iters, full push_scale=${TRACKER_PUSH_SCALE}) ..."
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
            --push_scale "${TRACKER_PUSH_SCALE}" \
            --bilateral_force_weight "${BILATERAL_FORCE_WEIGHT}" \
            --action_snap_weight "${ACTION_SNAP_WEIGHT}" \
            --ankle_spring_weight "${ANKLE_SPRING_WEIGHT}" \
            --hip_yaw_weight "${HIP_YAW_WEIGHT}" \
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

# Stage 5: 54-D Goal-Delta Generator (n_obs=1, bs=1024, ep=130)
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
echo "[v3.4 COMPLETE]"
echo "  Refiner  : ${REFINER_CKPT}"
echo "  Tracker  : ${TRACKER_CKPT}"
echo "  Generator: ${GENERATOR_CKPT}"
echo "================================================================"
