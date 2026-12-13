#!/usr/bin/env bash
# =============================================================================
# Stage 8E: Warm-start Tracker Level-Box + Soft-Place Fine-Tune
#   - Resumes from outputs/.../ckpts/tracker_stand_ft.pt (--finetune_reset_iter)
#   - Targets the two measured contact defects:
#       1. Lift pitch nose-dive (+18 deg) -> --obj_level_weight 1.2
#          (sharp std=6.9 deg box ori + 3.5 cm palm lock + up-axis tilt penalty)
#       2. Pre-touchdown palm slip (-1.35 m/s corner slam) -> --soft_place_weight 1.0
#          (sharp vertical speed tracking + quadratic anti-drop-slam penalty)
#   - Relaxes arm-sluggishness smoothness slightly (rate 0.20 / jerk 0.22)
#     while preserving full Stage 8D anti-sway + anti-tiptoe standing skills.
#   - 801 iters (~2.5-3h on RTX 4090) -> exports ckpts/tracker_softplace_ft.pt
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_unified_v1}"
MOTION_DIR="${MOTION_DIR:-data/CarryBoxUnified_Fusion_Train}"
TRK_FT_ITERS="${TRK_FT_ITERS:-801}"
TRK_FT_SAVE_INTERVAL="${TRK_FT_SAVE_INTERVAL:-200}"
NUM_ENVS="${NUM_ENVS:-4096}"
WM_BATCH="${WM_BATCH:-2048}"
POLICY_BATCH="${POLICY_BATCH:-2048}"
OBJ_LEVEL_WEIGHT="${OBJ_LEVEL_WEIGHT:-1.2}"
SOFT_PLACE_WEIGHT="${SOFT_PLACE_WEIGHT:-1.0}"
LAST_ITER=$((TRK_FT_ITERS - 1))

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_DIR="${OUT_DIR}/logs/tracker_softplace_ft"
REFINER_CKPT="${CKPT_DIR}/refiner.pt"
START_TRK_CKPT="${START_TRK_CKPT:-${CKPT_DIR}/tracker_stand_ft.pt}"
RL_DATASET="${OUT_DIR}/rollout_datasets/refiner/rl_dataset"
mkdir -p "${LOG_DIR}" "${CKPT_DIR}"

for req in "${REFINER_CKPT}" "${START_TRK_CKPT}" "${RL_DATASET}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] Missing prerequisite: ${req}" >&2
        exit 1
    fi
done

echo "================================================================"
echo "[Stage 8E Soft-Place Tracker FT] START=${START_TRK_CKPT}"
echo "  ENVS=${NUM_ENVS} | ITERS=${TRK_FT_ITERS} | SAVE_EVERY=${TRK_FT_SAVE_INTERVAL}"
echo "  OBJ_LEVEL_WEIGHT=${OBJ_LEVEL_WEIGHT} | SOFT_PLACE_WEIGHT=${SOFT_PLACE_WEIGHT}"
echo "  LOG_DIR=${LOG_DIR}"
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
    --policy_lr 8e-5 \
    --explore_std_scale 0.35 \
    --residual_rate_weight 0.20 \
    --residual_jerk_weight 0.22 \
    --torso_sway_weight 0.08 \
    --stand_still_ratio 0.18 \
    --stand_still_weight 0.80 \
    --obj_level_weight "${OBJ_LEVEL_WEIGHT}" \
    --soft_place_weight "${SOFT_PLACE_WEIGHT}" \
    --cmd_noise_scale 2.5 \
    --bc_coef 0.15 \
    --bc_anneal_iters 400 \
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
    cp "${FINAL_CKPT}" "${CKPT_DIR}/tracker_softplace_ft.pt"
    echo "================================================================"
    echo "[STAGE 8E DONE] Saved -> ${CKPT_DIR}/tracker_softplace_ft.pt"
    ls -lh "${CKPT_DIR}/tracker_softplace_ft.pt"
    echo "================================================================"
else
    echo "[STAGE 8E FAIL] rc=${rc} (expected ${FINAL_CKPT})" >&2
    if [[ ${rc} -ne 0 ]]; then exit "${rc}"; else exit 1; fi
fi
