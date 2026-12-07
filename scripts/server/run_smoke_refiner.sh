#!/usr/bin/env bash
# =============================================================================
# 20-iteration Isaac Sim 5.1.0 Refiner smoke test (verify PhysX + 123D WM-BPTT
# + OmniCarryBox + 18-slice alignment on 4090 before starting full training).
#
# Launch via trainreg inside tmux (do NOT bare-run without trainreg):
#   bash scripts/server/launch_trainreg_stage.sh <GPU_IDX> smoke_refiner sugar-fusion-smoke -- bash scripts/server/run_smoke_refiner.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

NUM_ENVS="${NUM_ENVS:-256}"
MAX_ITERS="${MAX_ITERS:-20}"
OUT_DIR="outputs/smoke_test_refiner"
rm -rf "${OUT_DIR}"

echo "[Smoke] Starting ${MAX_ITERS}-iter Isaac Sim Refiner smoke test (num_envs=${NUM_ENVS})..."
set +e
python -u scripts/supermimic/train.py \
    --task Sugar-G129dof-CarryBox-Refiner \
    --num_envs "${NUM_ENVS}" \
    --log_dir "${OUT_DIR}" \
    --max_iterations "${MAX_ITERS}" \
    --motion_folder data/OmniCarryBox \
    --headless
rc=$?
set -e

if [[ ${rc} -ne 0 ]]; then
    if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -f "${OUT_DIR}/model_$((MAX_ITERS - 1)).pt" ]]; then
        echo "[WARN] Isaac Sim teardown exit ${rc}, checkpoint intact -> PASS"
        rc=0
    fi
fi

if [[ ${rc} -eq 0 && -f "${OUT_DIR}/model_$((MAX_ITERS - 1)).pt" ]]; then
    echo "[SMOKE PASS] Checkpoint verified: ${OUT_DIR}/model_$((MAX_ITERS - 1)).pt"
else
    echo "[SMOKE FAIL] rc=${rc} (checkpoint missing: ${OUT_DIR}/model_$((MAX_ITERS - 1)).pt)"
    if [[ ${rc} -ne 0 ]]; then exit "${rc}"; else exit 1; fi
fi
