#!/usr/bin/env bash
# =============================================================================
# v3 Clean Physics + Precision Pipeline:
#   1. Bilateral Anti-Release Grip Lock (`--grip_lock_weight 1.0`) in Stage 1 Refiner
#      and Stage 3 Tracker:
#      - Rotation-invariant unilateral outward-opening penalty (stops pickup FL=0N
#        lift-off & pre-putdown 27N -> 3.4N -> 27N panic re-clamp at the root!)
#      - Normal-axis palm-box chatter damping (`v_normal^2`) + smoother rate/jerk (0.10/0.10)
#   2. Multi-Scale Precision Goal-Delta + 2-Step History 54-D Generator:
#      - `use_proprio=False` (54-D decoupled — zero closed-loop joint jitter)
#      - `use_goal_delta=True` (20x precision magnification in 0..15 cm landing zone)
#      - `n_obs_steps=2` (0.10s approach velocity & braking observability)
#      - Full 2048-env Stage 4 HER (~18,000+ clean grip-locked episodes)
#      - `terminal_upsample=45x4`, `bs=512`, `100 epochs` (auto-exports lowest val_loss)
#   - Writes cleanly to sibling `outputs/CarryBox_sm_v3_griplock/` (preserves all v2/v2.2 ckpts).
#
# Launch via trainreg inside tmux on xiaoji-server:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_griplock sugar_v3 -- \
#       bash scripts/server/run_v3_griplock_goaldelta.sh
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
EXP_NAME="${EXP_NAME:-sm_v3_griplock}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered}"

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
ROLLOUT_ROOT="${OUT_DIR}/rollout_datasets"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${CKPT_DIR}/tracker.pt"
GENERATOR_CKPT="${CKPT_DIR}/generator_54d_v3_goaldelta.ckpt"

REF_LOG="${LOG_ROOT}/refiner"
TRK_LOG="${LOG_ROOT}/tracker"
GEN_LOG="${LOG_ROOT}/generator_54d_v3_goaldelta"

REF_ROOT="${ROLLOUT_ROOT}/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"
TRK_ROOT="${ROLLOUT_ROOT}/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"
HER_ZARR_NAME="il_dataset_her_54d_v3"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"

# Stage 1 & 3 PartyMimic + Grip-Lock hyperparams (~2.8h + ~4.5h on 1x RTX 4090)
REF_ENVS="${REF_ENVS:-2048}"
REF_ITERS="${REF_ITERS:-1001}"
TRK_ENVS="${TRK_ENVS:-4096}"
TRK_ITERS="${TRK_ITERS:-1501}"
WM_HIDDEN="${WM_HIDDEN:-1024,1024,1024}"
POLICY_ARCH="${POLICY_ARCH:-enc_dec}"
POLICY_HIDDEN="${POLICY_HIDDEN:-2048,1024,512,256}"
OPTIMIZER="${OPTIMIZER:-muon}"
POLICY_EMA_DECAY="${POLICY_EMA_DECAY:-0.995}"
BC_ANNEAL_ITERS="${BC_ANNEAL_ITERS:-150}"

PALM_SLIP_WEIGHT="${PALM_SLIP_WEIGHT:-0.5}"
GRIP_LOCK_WEIGHT="${GRIP_LOCK_WEIGHT:-1.0}"
OBJ_LEVEL_WEIGHT="${OBJ_LEVEL_WEIGHT:-1.2}"
SOFT_PLACE_WEIGHT="${SOFT_PLACE_WEIGHT:-1.0}"
RESIDUAL_RATE_WEIGHT="${RESIDUAL_RATE_WEIGHT:-0.10}"
RESIDUAL_JERK_WEIGHT="${RESIDUAL_JERK_WEIGHT:-0.10}"
TORSO_SWAY_WEIGHT="${TORSO_SWAY_WEIGHT:-0.05}"

# Stage 4 & 5 Full 2048-env HER + Precision 54-D Goal-Delta Generator (~15m + ~11h)
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_EPOCHS="${IL_EPOCHS:-100}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-512}"
GEN_LR="${GEN_LR:-7e-4}"
GEN_WARMUP="${GEN_WARMUP:-1000}"
IL_WORKERS="${IL_WORKERS:-8}"

mkdir -p "${CKPT_DIR}" "${REF_LOG}" "${TRK_LOG}" "${GEN_LOG}" "${REF_ROOT}" "${TRK_ROOT}"

if [[ ! -d "${STEERED_DIR}" ]]; then
    echo "[ERROR] Missing Stage 0 dataset: ${STEERED_DIR}" >&2
    exit 1
fi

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
echo "[v3 Grip-Lock + Goal-Delta] Full Clean Retrain on ${STEERED_DIR}"
echo "  OUT_DIR    : ${OUT_DIR}"
echo "  GRIP LOCK  : grip_lock=${GRIP_LOCK_WEIGHT} palm_slip=${PALM_SLIP_WEIGHT} rate=${RESIDUAL_RATE_WEIGHT} jerk=${RESIDUAL_JERK_WEIGHT}"
echo "  STAGE 1/3  : Refiner=${REF_ITERS} iters | Tracker=${TRK_ITERS} iters"
echo "  STAGE 4/5  : ROLLOUT_ENVS=${ROLLOUT_ENVS} | Gen 54-D use_goal_delta=True n_obs_steps=2 ep=${IL_EPOCHS}"
echo "================================================================"

# Stage 1: Clean Grip-Locked PartyMimic Refiner (~2.8h)
REF_LAST=$((REF_ITERS - 1))
if [[ -f "${REFINER_CKPT}" && "${FORCE_RETRAIN_REFINER:-0}" != "1" ]]; then
    echo "[Skip Stage 1] Reusing ${REFINER_CKPT}"
else
    echo ">>> [Stage 1/5] Training Grip-Locked PartyMimic Refiner (${REF_ITERS} iters, grip_lock=${GRIP_LOCK_WEIGHT}) ..."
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
            --grip_lock_weight "${GRIP_LOCK_WEIGHT}" \
            --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
            --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
            --residual_rate_weight "${RESIDUAL_RATE_WEIGHT}" \
            --residual_jerk_weight "${RESIDUAL_JERK_WEIGHT}" \
            --torso_sway_weight "${TORSO_SWAY_WEIGHT}" \
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${REF_LOG}/model_${REF_LAST}.pt" "${REFINER_CKPT}"
fi

# Stage 2: Refiner Rollout -> rl_dataset (~15 min)
if [[ -n "$(find "${REF_RL}" -maxdepth 1 -type d -name 'data_*' -print -quit 2>/dev/null)" && "${FORCE_REROLL_REF:-0}" != "1" ]]; then
    echo "[Skip Stage 2] Reusing ${REF_RL}"
else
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

# Stage 3: Clean Grip-Locked PartyMimic Tracker (~4.5h)
TRK_LAST=$((TRK_ITERS - 1))
if [[ -f "${TRACKER_CKPT}" && "${FORCE_RETRAIN_TRACKER:-0}" != "1" ]]; then
    echo "[Skip Stage 3] Reusing ${TRACKER_CKPT}"
else
    echo ">>> [Stage 3/5] Training Grip-Locked PartyMimic Tracker (${TRK_ITERS} iters, grip_lock=${GRIP_LOCK_WEIGHT}) ..."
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
            --grip_lock_weight "${GRIP_LOCK_WEIGHT}" \
            --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
            --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
            --residual_rate_weight "${RESIDUAL_RATE_WEIGHT}" \
            --residual_jerk_weight "${RESIDUAL_JERK_WEIGHT}" \
            --torso_sway_weight "${TORSO_SWAY_WEIGHT}" \
            --action_delay_prob 0.0 --action_delay2_prob 0.0 \
            --cam_delay2_prob 0.0 --cam_delay3_prob 0.0 \
            --cam_zoh_period 1 --cam_occlusion_prob 0.0 \
            --compile --compile_mode default \
            --auto_resume --headless
    cp -f "${TRK_LOG}/model_${TRK_LAST}.pt" "${TRACKER_CKPT}"
fi

# Stage 4: Full 2048-env Tracker Rollout + Upright-Gated HER (~15 min)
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

# Stage 5: 54-D Goal-Delta + 2-Step History Precision Generator (~11h)
LAST_EPOCH=$((IL_EPOCHS - 1))
if [[ -f "${GENERATOR_CKPT}" && "${FORCE_RETRAIN_GEN:-0}" != "1" ]]; then
    echo "[Skip Stage 5] Reusing ${GENERATOR_CKPT}"
else
    RESUME_FLAG="False"
    [[ -f "${GEN_LOG}/checkpoints/latest.ckpt" ]] && RESUME_FLAG="True"
    echo ">>> [Stage 5/5] Training 54-D Goal-Delta + n_obs=2 Generator (ep=${IL_EPOCHS}, bs=${GEN_BATCH_SIZE}, lr=${GEN_LR}, resume=${RESUME_FLAG}) ..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u scripts/sugar_il/train.py \
        --config-name train_generator_workspace.yaml \
        "task=${TASK_NAME}" \
        "n_obs_steps=2" \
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
echo "[v3 GRIP-LOCK + GOAL-DELTA DONE] Exported checkpoints:"
echo "  Refiner  : ${REFINER_CKPT}"
echo "  Tracker  : ${TRACKER_CKPT}"
echo "  Generator: ${GENERATOR_CKPT}"
echo "================================================================"
