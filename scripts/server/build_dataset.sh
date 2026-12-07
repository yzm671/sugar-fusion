#!/usr/bin/env bash
# =============================================================================
# Build clean DiPLO SBTO + LAFAN1 CarryBox dataset (data/OmniCarryBox) on CPU.
# Uses HF_ENDPOINT=https://hf-mirror.com and removes temporary raw downloads
# after verification to keep /home disk usage low.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
SUGAR_ROOT="${SUGAR_ROOT:-$(cd -- "${REPO_DIR}/.." && pwd -P)}"
KEEP_RAW="${KEEP_RAW:-0}"

source "${SUGAR_ROOT}/env.sh"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="/tmp/sugar_hf_home_${USER:-xiaoji}_$$"
export HF_HUB_CACHE="${HF_HOME}/hub"
mkdir -p "${HF_HUB_CACHE}"

cleanup_hf() {
    rm -rf "${HF_HOME}" 2>/dev/null || true
}
trap cleanup_hf EXIT

if [[ -z "${HF_TOKEN:-}" && -t 0 ]]; then
    echo "================================================================"
    echo "Atarilab/diplo-dataset is a gated HuggingFace dataset."
    echo "1) First accept access at: https://huggingface.co/datasets/Atarilab/diplo-dataset"
    echo "2) Paste your read-only HF token below (input is hidden & never saved):"
    echo "================================================================"
    printf 'HF_TOKEN: ' >/dev/tty
    read -rs HF_TOKEN </dev/tty
    printf '\n' >/dev/tty
    HF_TOKEN="$(printf '%s' "${HF_TOKEN}" | tr -d '[:space:]')"
    export HF_TOKEN
    python -c "from huggingface_hub import HfApi; print('[HF Auth OK] logged in as:', HfApi().whoami()['name'])"
fi

cd "${REPO_DIR}"

if [[ ! -f "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf" ]]; then
    echo "[ERROR] Missing G1 URDF in ${REPO_DIR}/descriptions" >&2
    exit 1
fi

OUT_DIR="${REPO_DIR}/data/OmniCarryBox"
RAW_LAFAN="/tmp/sugar_lafan1_raw_${USER:-xiaoji}"
RAW_DIPLO="/tmp/sugar_diplo_raw_${USER:-xiaoji}"

if [[ -f "${OUT_DIR}/box_spec.json" && -f "${OUT_DIR}/obj_aligned.usda" && "${FORCE_REBUILD:-0}" != "1" ]]; then
    cnt=$(find "${OUT_DIR}" -maxdepth 1 -type d -name 'data_*' | wc -l)
    echo "[Skip] ${OUT_DIR} already exists with ${cnt} clips. Set FORCE_REBUILD=1 to rebuild."
    exit 0
fi

echo "================================================================"
echo "[1/2] Downloading LAFAN1 G1 walk CSVs via ${HF_ENDPOINT}..."
echo "================================================================"
python -u scripts/sugar_rl/download_lafan1_g1.py --out_dir "${RAW_LAFAN}"

echo "================================================================"
echo "[2/2] Downloading DiPLO SBTO + building ${OUT_DIR} (CPU MuJoCo gate)..."
echo "================================================================"
python -u scripts/sugar_rl/convert_diplo_to_sugar.py \
    --diplo_dir "${RAW_DIPLO}" \
    --lafan_dir "${RAW_LAFAN}" \
    --out_dir "${OUT_DIR}"

if [[ "${KEEP_RAW}" != "1" ]]; then
    rm -rf "${RAW_LAFAN}" "${RAW_DIPLO}" "${HF_HUB_CACHE}"
fi

cnt=$(find "${OUT_DIR}" -maxdepth 1 -type d -name 'data_*' | wc -l)
echo "================================================================"
echo "[OK] OmniCarryBox ready: ${cnt} clips in ${OUT_DIR}"
du -sh "${OUT_DIR}"
df -h "${SUGAR_ROOT}" /tmp
echo "================================================================"
