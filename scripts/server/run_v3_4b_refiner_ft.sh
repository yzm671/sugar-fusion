#!/usr/bin/env bash
# =============================================================================
# v3.4b Warm-Start Stage 1 Refiner Fine-Tune (~45 min, 301 iters):
#   Resumes from proven zero-drop v3.4 Refiner (`CarryBox_sm_v3_4_human/ckpts/refiner.pt`)
#   and fixes the ONLY 2 remaining visual flaws:
#     1. Carry-walk pigeon-toe (内八 +8.15 deg L / +3.66 deg R) + asymmetric -7 deg hip lean:
#        - `--hip_yaw_weight 12.0` (2.5x unilateral anti-toe-in wall)
#        - `--roll_angle_weight 18.0` (up from 8.0 -> levels pelvis roll p2p < 4-5 deg)
#     2. Lift-onset brief right-hand lag wobble (`t=420..432`):
#        - `--bilateral_force_weight 1.35` with 3.25x stronger `pen_asym=0.65` symmetry lock!
#   Writes to isolated `outputs/CarryBox_sm_v3_4b_ft` (never overwrites v3.4) and runs
#   the upgraded 500Hz + toe-in acceptance audit automatically upon completion.
#
# Launch via trainreg inside tmux on xiaoji-server:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_ID> v3_4b_refiner_ft sugar_v34b -- \
#       bash scripts/server/run_v3_4b_refiner_ft.sh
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
BASE_REFINER_CKPT="${BASE_REFINER_CKPT:-outputs/CarryBox_sm_v3_4_human/ckpts/refiner.pt}"
STEERED_DIR="${STEERED_DIR:-data/CarryBoxUnified_Steered_v34}"
OUT_DIR="${OUT_DIR:-outputs/CarryBox_sm_v3_4b_ft}"
CKPT_DIR="${OUT_DIR}/ckpts"
REF_LOG="${OUT_DIR}/logs/refiner"
REFINER_CKPT="${CKPT_DIR}/refiner.pt"

REF_ENVS="${REF_ENVS:-2048}"
REF_ITERS="${REF_ITERS:-301}"
REF_LAST=$((REF_ITERS - 1))

mkdir -p "${CKPT_DIR}" "${REF_LOG}"

if [[ ! -f "${BASE_REFINER_CKPT}" ]]; then
    echo "[ERROR] Missing base v3.4 Refiner checkpoint: ${BASE_REFINER_CKPT}" >&2
    exit 2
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
echo "[v3.4b Warm-Start Refiner Fine-Tune] (${REF_ITERS} iters, ~45 min)"
echo "  RESUME FROM : ${BASE_REFINER_CKPT}"
echo "  OUTPUT CKPT : ${REFINER_CKPT}"
echo "  FIXES       : hip_yaw_weight=12.0 (anti-toe-in), roll_angle_weight=18.0, bilateral_force=1.35 (asym=0.65)"
echo "================================================================"

run_isaac_cmd "${REF_LOG}/model_${REF_LAST}.pt" \
    python -u scripts/supermimic/train.py \
        --task "Sugar-G129dof-${TASK_NAME}-Refiner" \
        --num_envs "${REF_ENVS}" \
        --motion_folder "${STEERED_DIR}" \
        --log_dir "${REF_LOG}" \
        --resume_ckpt "${BASE_REFINER_CKPT}" \
        --finetune_reset_iter \
        --explore_std_scale 0.45 \
        --wm_warmup_iters 8 \
        --max_iterations "${REF_ITERS}" \
        --save_interval 150 \
        --wm_hidden "1024,1024,1024" \
        --policy_arch "enc_dec" \
        --policy_hidden "2048,1024,512,256" \
        --optimizer "muon" \
        --policy_lr 1.5e-4 \
        --policy_ema_decay 0.995 \
        --deep_grasp_pad \
        --push_scale 0.15 \
        --hip_yaw_weight 12.0 \
        --roll_angle_weight 18.0 \
        --bilateral_force_weight 1.35 \
        --action_snap_weight 1.50 \
        --ankle_spring_weight 0.80 \
        --stand_still_weight 0.35 \
        --palm_slip_weight 0.45 \
        --grip_lock_weight 0.60 \
        --arm_vel_limit_weight 0.55 \
        --obj_level_weight 1.00 \
        --soft_place_weight 0.65 \
        --residual_rate_weight 0.80 \
        --residual_jerk_weight 1.20 \
        --torso_sway_weight 0.20 \
        --flat_feet_weight 0.30 \
        --compile --compile_mode default \
        --auto_resume --headless

cp -f "${REF_LOG}/model_${REF_LAST}.pt" "${REFINER_CKPT}"

echo ">>> [Gate v3.4b] Running 500Hz Continuous-Contact + Anti-Toe-In Audit on ${STEERED_DIR}_test ..."
python -u scripts/sim2sim/audit_refiner_500hz.py \
    --task "${TASK_NAME}" \
    --ckpt "${REFINER_CKPT}" \
    --motion_folder "${STEERED_DIR}_test" \
    --device cpu \
    --json_out "${OUT_DIR}/refiner_500hz_audit.json"

echo "[v3.4b DONE] -> ${REFINER_CKPT}"
