#!/usr/bin/env bash
# =============================================================================
# v2 Upgraded Pipeline (Items 1 + 2 + 4; NO Item-3 extra DR / NO onboard camera):
#   - Item 1: Generate 340-clip `CarryBoxUnified_Steered` (256 train / 52 val / 32 test)
#             with LIPM CoM, zero-slip V-cradle palms, +-55..180 deg turn-in-place,
#             and 4 static zero-vel standing holds per clip.
#   - Item 2: PartyMimic core upgrades (0.625 4-substep trapezoidal WM + EncDec
#             dual-stream Actor + Muon optimizer + Polyak EMA + sparse done_taus
#             BPTT speedup + optional 2-GPU `--pipeline`).
#   - Item 4: Upright stand-up completion hard gates (pelvis_z >= 0.58m,
#             proj_grav_z <= -0.90) + terminal micro-sway zero-decay + 0.999
#             quantile normalizer + vectorized Generator dataloader & fused EMA.
#
# Launch via trainreg inside tmux on xiaoji-server:
#   # Single GPU (e.g. GPU 3):
#   bash scripts/server/launch_trainreg_stage.sh 3 v2_partymimic_steered sugar_v2_pm -- \
#       bash scripts/server/run_v2_partymimic_steered.sh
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
RAW_UNIFIED_DIR="${RAW_UNIFIED_DIR:-data/CarryBoxUnified_Raw}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered}"

REF_ENVS="${REF_ENVS:-2048}"
TRK_ENVS="${TRK_ENVS:-2048}"
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
REF_ITERS="${REF_ITERS:-1001}"
TRK_ITERS="${TRK_ITERS:-1501}"
IL_EPOCHS="${IL_EPOCHS:-151}"
IL_WORKERS="${IL_WORKERS:-8}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-1024}"
GEN_LR="${GEN_LR:-1e-3}"
GEN_WARMUP="${GEN_WARMUP:-500}"

WM_HIDDEN="${WM_HIDDEN:-1024,1024,1024}"
POLICY_ARCH="${POLICY_ARCH:-enc_dec}"
POLICY_HIDDEN="${POLICY_HIDDEN:-2048,1024,512,256}"
OPTIMIZER="${OPTIMIZER:-muon}"
POLICY_EMA_DECAY="${POLICY_EMA_DECAY:-0.995}"
PALM_SLIP_WEIGHT="${PALM_SLIP_WEIGHT:-0.35}"
OBJ_LEVEL_WEIGHT="${OBJ_LEVEL_WEIGHT:-0.6}"
SOFT_PLACE_WEIGHT="${SOFT_PLACE_WEIGHT:-0.6}"
BC_ANNEAL_ITERS="${BC_ANNEAL_ITERS:-$(( (TRK_ITERS * 65) / 100 ))}"

OUT_DIR="${REPO_DIR}/outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
mkdir -p "${CKPT_DIR}" "${LOG_ROOT}"

REF_LOG="${LOG_ROOT}/refiner"
TRK_LOG="${LOG_ROOT}/tracker"
GEN_LOG="${LOG_ROOT}/generator_54d_v2"
REF_ROOT="${OUT_DIR}/rollout_datasets/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"
TRK_ROOT="${OUT_DIR}/rollout_datasets/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"
HER_ZARR_NAME="il_dataset_her_54d_v2"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${CKPT_DIR}/tracker.pt"
GENERATOR_CKPT="${CKPT_DIR}/generator_54d_v2.ckpt"

run_isaac_cmd() {
    local check_path="$1"
    shift
    set +e
    "$@"
    local rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -e "${check_path}" ]]; then
            echo "[WARN] Isaac Sim teardown exit ${rc}, output '${check_path}' intact -> continuing."
        else
            echo "[ERROR] Stage failed (rc=${rc}, expected '${check_path}')" >&2
            exit "${rc}"
        fi
    fi
}

echo "================================================================"
echo "[v2 PartyMimic + Steered Pipeline] TASK=${TASK_NAME} | EXP=${EXP_NAME}"
echo "  ARCH=${POLICY_ARCH} (${POLICY_HIDDEN}), WM=${WM_HIDDEN}, OPT=${OPTIMIZER}, EMA=${POLICY_EMA_DECAY}"
echo "  REF_ITERS=${REF_ITERS} | TRK_ITERS=${TRK_ITERS} | IL_EPOCHS=${IL_EPOCHS}"
echo "  Item-3 Action/Camera Delay DR = DISABLED (0.0)"
echo "================================================================"

# Stage 0: Generate 340-clip CarryBoxUnified_Steered (256 train / 52 val / 32 test) if absent
if [[ -f "${STEERED_DIR}/manifest.json" && -f "${STEERED_DIR}/box_spec.json" ]]; then
    echo "[Skip Stage 0] Reusing existing ${STEERED_DIR}"
else
    echo ">>> [Stage 0/5] Generating 340-clip CarryBoxUnified_Steered -> ${STEERED_DIR} ..."
    python -u scripts/sugar_rl/augment_carrybox_steered.py \
        --base_src "${RAW_UNIFIED_DIR}" \
        --train_dir "${STEERED_DIR}" \
        --val_dir "${STEERED_DIR}_val" \
        --test_dir "${STEERED_DIR}_test"
fi

# Stage 1: PartyMimic Refiner (890-D EncDec + Muon + 0.625 WM + EMA)
REF_LAST=$((REF_ITERS - 1))
if [[ -f "${REFINER_CKPT}" && "${FORCE_RETRAIN_REFINER:-0}" != "1" ]]; then
    echo "[Skip Stage 1] Reusing ${REFINER_CKPT}"
else
    echo ">>> [Stage 1/5] Training PartyMimic Refiner (iters=${REF_ITERS}, envs=${REF_ENVS}) ..."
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
            --palm_slip_weight "${PALM_SLIP_WEIGHT}" \
            --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
            --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${REF_LOG}/model_${REF_LAST}.pt" "${REFINER_CKPT}"
fi

# Stage 2: Refiner Rollout + Upright Completion Gate + Terminal Zero-Decay
if [[ -d "${REF_RL}" ]] && find "${REF_RL}" -maxdepth 2 -name "robot_50hz.npz" -print -quit | grep -q .; then
    echo "[Skip Stage 2] Reusing ${REF_RL}"
else
    echo ">>> [Stage 2/5] Refiner Rollout + Upright Gate Cleaning -> ${REF_RL} ..."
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

# Stage 3: PartyMimic Tracker (510-D EncDec + Muon + Stage-1 WM warm-start, NO action/camera delay DR)
TRK_LAST=$((TRK_ITERS - 1))
if [[ -f "${TRACKER_CKPT}" && "${FORCE_RETRAIN_TRACKER:-0}" != "1" ]]; then
    echo "[Skip Stage 3] Reusing ${TRACKER_CKPT}"
else
    echo ">>> [Stage 3/5] Training PartyMimic Tracker (iters=${TRK_ITERS}, envs=${TRK_ENVS}) ..."
    run_isaac_cmd "${TRK_LOG}/model_${TRK_LAST}.pt" \
        python -u scripts/supermimic/train.py \
            --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
            --num_envs "${TRK_ENVS}" \
            --teacher_ckpt "${REFINER_CKPT}" \
            --motion_folder "${REF_RL}" \
            --teacher_motion_folder "${STEERED_DIR}" \
            --log_dir "${TRK_LOG}" \
            --max_iterations "${TRK_ITERS}" \
            --wm_hidden "${WM_HIDDEN}" \
            --policy_arch "${POLICY_ARCH}" \
            --policy_hidden "${POLICY_HIDDEN}" \
            --optimizer "${OPTIMIZER}" \
            --policy_ema_decay "${POLICY_EMA_DECAY}" \
            --bc_anneal_iters "${BC_ANNEAL_ITERS}" \
            --palm_slip_weight "${PALM_SLIP_WEIGHT}" \
            --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
            --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
            --action_delay_prob 0.0 --action_delay2_prob 0.0 \
            --cam_delay2_prob 0.0 --cam_delay3_prob 0.0 \
            --cam_zoh_period 1 --cam_occlusion_prob 0.0 \
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${TRK_LOG}/model_${TRK_LAST}.pt" "${TRACKER_CKPT}"
fi

# Stage 4: Tracker Rollout + Upright Gate + HER + 0.999 Quantile Normalizer
if [[ -f "${HER_DATASET_DIR}/.zgroup" ]]; then
    echo "[Skip Stage 4] Reusing ${HER_DATASET_DIR}"
else
    echo ">>> [Stage 4/5] Tracker Rollout + HER + Upright Gate -> ${HER_DATASET_DIR} ..."
    mkdir -p "${TRK_RAW}"
    run_isaac_cmd "${TRK_RAW}" \
        python -u scripts/supermimic/play.py \
            --task "Sugar-G129dof-${TASK_NAME}-Tracker-Rollout" \
            --checkpoint "${TRACKER_CKPT}" \
            --num_envs "${ROLLOUT_ENVS}" \
            --rollout_dir "${TRK_RAW}" \
            --motion_folder "${REF_RL}" \
            --teacher_motion_folder "${STEERED_DIR}" \
            --teacher_ckpt "${REFINER_CKPT}" \
            --headless
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --rl_dataset_dir "${REF_RL}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start \
        --normalizer_quantile 0.999
fi

# Stage 5: Fast 54D + EMA Diffusion Generator (vectorized get_batch + fused _foreach_lerp_ EMA + TF32)
LAST_EPOCH=$((IL_EPOCHS - 1))
if [[ -f "${GENERATOR_CKPT}" && "${FORCE_RETRAIN_GEN:-0}" != "1" ]]; then
    echo "[Skip Stage 5] Reusing ${GENERATOR_CKPT}"
else
    RESUME_FLAG="False"
    [[ -f "${GEN_LOG}/checkpoints/latest.ckpt" ]] && RESUME_FLAG="True"
    echo ">>> [Stage 5/5] Training 54D+EMA Generator (epochs=${IL_EPOCHS}, bs=${GEN_BATCH_SIZE}, lr=${GEN_LR}, resume=${RESUME_FLAG}) ..."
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
    cp -f "${LATEST_EP}" "${GENERATOR_CKPT}"
fi

echo "================================================================"
echo "[ALL 5 STAGES DONE] Exported v2 PartyMimic+Steered checkpoints:"
echo "  Refiner  : ${REFINER_CKPT}"
echo "  Tracker  : ${TRACKER_CKPT}"
echo "  Generator: ${GENERATOR_CKPT}"
echo "================================================================"
