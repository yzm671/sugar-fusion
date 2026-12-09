#!/usr/bin/env bash
# =============================================================================
# Convert uploaded CarryBoxUnified (SUGAR-main) -> fusion SuperMimic format:
#   - data/CarryBoxUnified_Fusion_Train  (train + val: 140 clips)
#   - data/CarryBoxUnified_Fusion_Test   (test held-out: 14 clips)
# Pure CPU, ~5 seconds total.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
SUGAR_ROOT="${SUGAR_ROOT:-$(cd -- "${REPO_DIR}/.." && pwd -P)}"
cd "${REPO_DIR}"

source "${SUGAR_ROOT}/env.sh"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

SRC_DIR="${SRC_DIR:-data/CarryBoxUnified_Raw}"
if [[ ! -d "${SRC_DIR}" ]]; then
    echo "[ERROR] Source folder not found: ${SRC_DIR}" >&2
    exit 1
fi

python -u scripts/sugar_rl/convert_carrybox_unified_to_fusion.py \
    --src_dir "${SRC_DIR}" \
    --out_dir "data/CarryBoxUnified_Fusion_Train" \
    --splits train val \
    --dataset_tag "carrybox_unified_v4_train"

python -u scripts/sugar_rl/convert_carrybox_unified_to_fusion.py \
    --src_dir "${SRC_DIR}" \
    --out_dir "data/CarryBoxUnified_Fusion_Test" \
    --splits test \
    --dataset_tag "carrybox_unified_v4_test"
