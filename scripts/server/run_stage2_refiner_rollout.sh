#!/usr/bin/env bash
# =============================================================================
# Stage 2: SuperMimic Refiner Rollout & Physical Dataset Filtering -> rl_dataset
# Runs ~1-2 min on RTX 4090 (2048 envs) using ckpts/refiner.pt.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
MOTION_DIR="${MOTION_DIR:-data/OmniCarryBox}"
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
CLEAN_RAW="${CLEAN_RAW:-0}"

OUT_DIR="outputs/${TASK_NAME}_${EXP_NAME}"
REFINER_CKPT="${REFINER_CKPT:-${OUT_DIR}/ckpts/refiner.pt}"
REF_ROOT="${OUT_DIR}/rollout_datasets/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"

if [[ ! -f "${REFINER_CKPT}" ]]; then
    echo "[ERROR] Missing refiner checkpoint: ${REFINER_CKPT}" >&2
    exit 1
fi

rm -rf "${REF_ROOT}"
mkdir -p "${REF_RAW}"

echo "================================================================"
echo "[Stage 2 Refiner Rollout] CKPT=${REFINER_CKPT} | ENVS=${ROLLOUT_ENVS}"
echo "================================================================"

set +e
python -u scripts/supermimic/play.py \
    --task "Sugar-G129dof-${TASK_NAME}-Refiner-Rollout" \
    --num_envs "${ROLLOUT_ENVS}" \
    --checkpoint "${REFINER_CKPT}" \
    --rollout_dir "${REF_RAW}" \
    --motion_folder "${MOTION_DIR}" \
    --headless
rc=$?
set -e

if [[ ${rc} -ne 0 ]]; then
    if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -d "${REF_RAW}" ]] && find "${REF_RAW}" -name "*.npz" -print -quit | grep -q .; then
        echo "[WARN] Isaac Sim teardown exit ${rc}, raw_npz present -> continuing"
        rc=0
    else
        echo "[ERROR] Refiner rollout failed (rc=${rc})" >&2
        exit "${rc}"
    fi
fi

echo ">>> Processing refiner rollout -> rl_dataset ..."
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/sugar_rl/process_refiner_rollout.py \
    --data_dir "${REF_ROOT}" \
    --task_name "${TASK_NAME}" \
    --ref_dir "${MOTION_DIR}"

if [[ "${CLEAN_RAW}" == "1" ]]; then
    rm -rf "${REF_RAW}"
fi

cnt=$(find "${REF_RL}" -maxdepth 1 -type d -name 'data_*' 2>/dev/null | wc -l)
echo "================================================================"
echo "[STAGE 2 DONE] rl_dataset clips=${cnt} -> ${REF_RL}"
du -sh "${REF_ROOT}"
echo "================================================================"
