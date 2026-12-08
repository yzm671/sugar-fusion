#!/usr/bin/env bash
# =============================================================================
# Stage 8D: Warm-start Tracker Anti-Sway + Static-Stance Anti-Tiptoe Fine-Tune
#   - Resumes from outputs/.../ckpts/tracker.pt (--finetune_reset_iter)
#   - 601 iters (saves every 100 iters -> ~1.5-2h on RTX 4090)
#   - Injects 18% synthetic zero-vel standing clips + stand_still_weight=0.80
#   - Adds torso_sway_weight=0.08 + 2nd-order jerk smoothing + cmd_noise_scale=2.5
#   - Outputs outputs/.../ckpts/tracker_stand_ft.pt (prerequisite for Stage 8B!)
#
# Launch via trainreg inside tmux:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_IDX> stage8d_tracker_ft sugar-fusion-stage8d -- bash scripts/server/run_stage8d_tracker_ft.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
MOTION_DIR="${MOTION_DIR:-data/OmniCarryBox}"
TRK_FT_ITERS="${TRK_FT_ITERS:-601}"
TRK_FT_SAVE_INTERVAL="${TRK_FT_SAVE_INTERVAL:-100}"
NUM_ENVS="${NUM_ENVS:-4096}"
WM_BATCH="${WM_BATCH:-2048}"
POLICY_BATCH="${POLICY_BATCH:-2048}"
LAST_ITER=$((TRK_FT_ITERS - 1))

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_DIR="${OUT_DIR}/logs/tracker_stand_ft"
REFINER_CKPT="${CKPT_DIR}/refiner.pt"
START_TRK_CKPT="${START_TRK_CKPT:-${CKPT_DIR}/tracker.pt}"
RL_DATASET="${OUT_DIR}/rollout_datasets/refiner/rl_dataset"
mkdir -p "${LOG_DIR}" "${CKPT_DIR}"

for req in "${REFINER_CKPT}" "${START_TRK_CKPT}" "${RL_DATASET}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Missing prerequisite: ${req}" >&2
        exit 1
    fi
done

echo "================================================================"
echo "[Stage 8D Tracker FT] START=${START_TRK_CKPT}"
echo "                      ENVS=${NUM_ENVS} | ITERS=${TRK_FT_ITERS} | SAVE_EVERY=${TRK_FT_SAVE_INTERVAL}"
echo "                      LOG_DIR=${LOG_DIR}"
echo "================================================================"

set +e
python -u scripts/supermimic/train.py \
    --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
    --num_envs "${NUM_ENVS}" \
    --horizon 32 \
    --wm_updates 8 \
    --wm_warmup_iters 3 \
    --wm_batch_size "${WM_BATCH}" \
    --policy_batch_size "${POLICY_BATCH}" \
    --teacher_ckpt "${REFINER_CKPT}" \
    --motion_folder "${RL_DATASET}" \
    --teacher_motion_folder "${MOTION_DIR}" \
    --resume_ckpt "${START_TRK_CKPT}" \
    --finetune_reset_iter \
    --max_iterations "${TRK_FT_ITERS}" \
    --save_interval "${TRK_FT_SAVE_INTERVAL}" \
    --policy_lr 1e-4 \
    --explore_std_scale 0.40 \
    --residual_rate_weight 0.30 \
    --residual_jerk_weight 0.35 \
    --torso_sway_weight 0.08 \
    --stand_still_ratio 0.18 \
    --stand_still_weight 0.80 \
    --cmd_noise_scale 2.5 \
    --bc_coef 0.25 \
    --bc_anneal_iters 350 \
    --compile \
    --compile_mode default \
    --log_dir "${LOG_DIR}" \
    --auto_resume \
    --headless
rc=$?
set -e

FINAL_CKPT="${LOG_DIR}/model_${LAST_ITER}.pt"
if [[ ${rc} -ne 0 ]]; then
    if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -f "${FINAL_CKPT}" ]]; then
        echo "[WARN] Isaac Sim teardown exit ${rc}, final checkpoint intact."
        rc=0
    fi
fi

if [[ ${rc} -eq 0 && -f "${FINAL_CKPT}" ]]; then
    cp "${FINAL_CKPT}" "${CKPT_DIR}/tracker_stand_ft.pt"
    echo "================================================================"
    echo "[STAGE 8D DONE] Saved -> ${CKPT_DIR}/tracker_stand_ft.pt"
    ls -lh "${CKPT_DIR}/tracker_stand_ft.pt"
    echo "================================================================"
else
    echo "[STAGE 8D FAIL] rc=${rc} (expected ${FINAL_CKPT})" >&2
    if [[ ${rc} -ne 0 ]]; then exit "${rc}"; else exit 1; fi
fi
