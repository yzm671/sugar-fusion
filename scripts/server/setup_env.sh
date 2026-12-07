#!/usr/bin/env bash
# =============================================================================
# One-shot isolated environment setup for SuperMimic x SUGAR (v2-speed-opt)
# on Ubuntu 22.04 + RTX 4090 (48GB) without Docker or sudo.
#
# Installs into:
#   $SUGAR_ROOT/runtime/env       (Python 3.11 conda prefix)
#   $SUGAR_ROOT/runtime/IsaacLab  (IsaacLab v2.3.0)
#   $SUGAR_ROOT/env.sh            (activation helper)
#
# Caches are kept in /tmp and purged after install to protect /home space.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
SUGAR_ROOT="${SUGAR_ROOT:-$(cd -- "${REPO_DIR}/.." && pwd -P)}"
RUNTIME_DIR="${SUGAR_ROOT}/runtime"
ENV_PATH="${RUNTIME_DIR}/env"
ISAACLAB_DIR="${RUNTIME_DIR}/IsaacLab"
CONSTRAINTS="${RUNTIME_DIR}/constraints.txt"
CONDA_SH="${CONDA_SH:-/home/xiaoji/miniconda3/etc/profile.d/conda.sh}"

export TMPDIR="/tmp"
export PYTHONNOUSERSITE=1
export UV_CACHE_DIR="/tmp/sugar_fusion_uv_cache_${USER:-xiaoji}"
export PIP_CACHE_DIR="/tmp/sugar_fusion_pip_cache_${USER:-xiaoji}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "${RUNTIME_DIR}" "${SUGAR_ROOT}/logs" "${SUGAR_ROOT}/commands" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}"

cleanup_caches() {
    rm -rf "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" 2>/dev/null || true
}
trap cleanup_caches EXIT

echo "================================================================"
echo "[Setup] REPO_DIR    = ${REPO_DIR}"
echo "[Setup] SUGAR_ROOT  = ${SUGAR_ROOT}"
echo "[Setup] ENV_PATH    = ${ENV_PATH}"
echo "[Setup] ISAACLAB    = ${ISAACLAB_DIR}"
echo "================================================================"

# 1. Symlink shared descriptions asset if present at $SUGAR_ROOT/descriptions
if [[ -d "${SUGAR_ROOT}/descriptions" && ! -e "${REPO_DIR}/descriptions" ]]; then
    ln -s "${SUGAR_ROOT}/descriptions" "${REPO_DIR}/descriptions"
    echo "[Setup] Linked ${REPO_DIR}/descriptions -> ${SUGAR_ROOT}/descriptions"
fi

# 2. Write strict dependency constraints to prevent accidental torch/cu13/numpy2 upgrades
cat > "${CONSTRAINTS}" <<'EOF'
torch==2.7.0+cu128
torchvision==0.22.0+cu128
numpy==1.26.0
protobuf<6.0
EOF

# 3. Create isolated Python 3.11 Conda prefix (conda-forge avoids Anaconda ToS)
source "${CONDA_SH}"
if [[ ! -x "${ENV_PATH}/bin/python" ]]; then
    echo "[1/6] Creating Python 3.11 conda prefix at ${ENV_PATH}..."
    conda create -y --prefix "${ENV_PATH}" -c conda-forge --override-channels python=3.11 pip
else
    echo "[1/6] Reusing existing conda prefix at ${ENV_PATH}"
fi
PY_BIN="${ENV_PATH}/bin/python"
"${PY_BIN}" --version

UV_BIN="$(command -v uv || true)"
if [[ -z "${UV_BIN}" ]]; then
    "${PY_BIN}" -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple uv
    UV_BIN="${ENV_PATH}/bin/uv"
fi
echo "[Setup] Using uv: ${UV_BIN}"

# 4. Install PyTorch 2.7.0+cu128 (NJU EDU mirror -> fallback to official cu128)
if ! "${PY_BIN}" -c "import torch; assert torch.__version__.startswith('2.7.0')" 2>/dev/null; then
    echo "[2/6] Installing torch==2.7.0+cu128 & torchvision==0.22.0+cu128..."
    "${UV_BIN}" pip install --python "${PY_BIN}" \
        "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
        --index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
        || "${UV_BIN}" pip install --python "${PY_BIN}" \
            "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
            --index-url https://download.pytorch.org/whl/cu128
else
    echo "[2/6] torch 2.7.0 already installed"
fi

# 5. Install Isaac Sim 5.1.0 + build helpers
# Note: use pip (cached in /tmp and purged on EXIT) to avoid uv's range-request mmap bug on pypi.nvidia.cn
# First remove any conda-forge packaging/setuptools/wheel dist-info lacking a pip RECORD file.
if ! "${PY_BIN}" -c "import isaacsim" 2>/dev/null; then
    echo "[3/6] Installing isaacsim[all,extscache]==5.1.0 (via pip, /tmp cache)..."
    rm -rf "${ENV_PATH}/lib/python3.11/site-packages/packaging" \
           "${ENV_PATH}/lib/python3.11/site-packages"/packaging-*.dist-info
    "${PY_BIN}" -m pip install \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --extra-index-url https://pypi.nvidia.com \
        --extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
        -c "${CONSTRAINTS}" \
        "isaacsim[all,extscache]==5.1.0"
else
    echo "[3/6] isaacsim already installed"
fi

echo "[4/6] Installing setuptools<75, wheel, flatdict==4.0.1 & IsaacLab v2.3.0..."
export UV_LINK_MODE=copy
export UV_INDEX_STRATEGY=unsafe-best-match
"${UV_BIN}" pip install --python "${PY_BIN}" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
    -c "${CONSTRAINTS}" \
    "setuptools<75" wheel
"${UV_BIN}" pip install --python "${PY_BIN}" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
    -c "${CONSTRAINTS}" \
    --no-build-isolation "flatdict==4.0.1"

if [[ ! -d "${ISAACLAB_DIR}/.git" ]]; then
    git -c http.version=HTTP/1.1 clone --branch v2.3.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
fi

# Patch IsaacLab's hardcoded /tmp/IsaacLab so multi-user servers respect TMPDIR
"${PY_BIN}" -c "
from pathlib import Path
p = Path('${ISAACLAB_DIR}/source/isaaclab/isaaclab/sim/converters/asset_converter_base.py')
s = p.read_text(encoding='utf-8')
old = 'self._usd_dir = f\"/tmp/IsaacLab/usd_{time_tag}_{random.randrange(10000)}\"'
new = 'self._usd_dir = os.path.join(os.environ.get(\"TMPDIR\", \"/tmp\"), \"IsaacLab\", f\"usd_{time_tag}_{random.randrange(10000)}\")'
if old in s:
    p.write_text(s.replace(old, new, 1), encoding='utf-8')
    print('[Patch] IsaacLab AssetConverterBase now respects TMPDIR')
"

if ! "${PY_BIN}" -c "import isaaclab, rsl_rl" 2>/dev/null; then
    for pkg in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic; do
        if [[ -d "${ISAACLAB_DIR}/source/${pkg}" ]]; then
            "${UV_BIN}" pip install --python "${PY_BIN}" \
                -i https://pypi.tuna.tsinghua.edu.cn/simple \
                --extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
                -c "${CONSTRAINTS}" \
                --no-build-isolation \
                -e "${ISAACLAB_DIR}/source/${pkg}"
        fi
    done
    "${UV_BIN}" pip install --python "${PY_BIN}" \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
        -c "${CONSTRAINTS}" \
        "rsl-rl-lib==3.0.1"
else
    echo "[4/6] isaaclab & rsl_rl already installed"
fi

# 6. Install fusion / sugar_il / sim2sim dependencies + editable packages (--no-deps avoids xformers conflict)
echo "[5/6] Installing fusion runtime dependencies (constrained to torch 2.7.0+cu128 & numpy 1.26.0)..."
"${UV_BIN}" pip install --python "${PY_BIN}" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128 \
    -c "${CONSTRAINTS}" \
    "tensordict>=0.7,<0.9" tensorboard packaging accelerate diffusers \
    "zarr>=2.16,<3.0" "numcodecs<0.16" hydra-core omegaconf \
    einops dill scipy timm matplotlib tqdm huggingface_hub \
    argcomplete prettytable psutil mujoco "imageio[ffmpeg]" trimesh numba

"${UV_BIN}" pip install --python "${PY_BIN}" --no-deps --no-build-isolation \
    -e "${REPO_DIR}/source/sugar_rl" \
    -e "${REPO_DIR}/source/sugar_il"

# 7. Write activation helper $SUGAR_ROOT/env.sh
cat > "${SUGAR_ROOT}/env.sh" <<EOF
#!/usr/bin/env bash
# Usage: source ${SUGAR_ROOT}/env.sh [PHYSICAL_GPU_INDEX]
source "${CONDA_SH}"
conda activate "${ENV_PATH}"
export SUGAR_ROOT="${SUGAR_ROOT}"
export REPO_DIR="${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/source/sugar_rl:${REPO_DIR}/source/sugar_il\${PYTHONPATH:+:\${PYTHONPATH}}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export MUJOCO_GL=egl
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y
export HF_ENDPOINT="https://hf-mirror.com"
export TMPDIR="/tmp/sugar_fusion_tmp_\${USER:-xiaoji}"
mkdir -p "\$TMPDIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -n "\${1:-}" ]]; then
    _gpu_uuid=\$(nvidia-smi -i "\$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null || true)
    if [[ "\$_gpu_uuid" == GPU-* ]]; then
        export CUDA_VISIBLE_DEVICES="\$_gpu_uuid"
        echo "[env.sh] Bound physical GPU \$1 -> \$_gpu_uuid"
    else
        export CUDA_VISIBLE_DEVICES="\$1"
        echo "[env.sh] Bound CUDA_VISIBLE_DEVICES=\$1"
    fi
fi
EOF
chmod +x "${SUGAR_ROOT}/env.sh"

# 8. Final import verification (CPU-safe, no GPU/Kit bootstrap)
echo "[6/6] Verifying core imports..."
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y \
CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="${REPO_DIR}:${REPO_DIR}/source/sugar_rl:${REPO_DIR}/source/sugar_il" \
"${PY_BIN}" -c "
import importlib.metadata as m
import torch, torchvision, numpy, isaaclab, rsl_rl
import sugar_rl.supermimic as sm, sugar_il
import mujoco, zarr, diffusers, accelerate, numba, trimesh, huggingface_hub
print('[OK] torch:', torch.__version__, '| numpy:', numpy.__version__, '| mujoco:', mujoco.__version__)
print('[OK] isaacsim:', m.version('isaacsim'), '| isaaclab:', m.version('isaaclab'), '| rsl-rl-lib:', m.version('rsl-rl-lib'))
print('[OK] zarr:', zarr.__version__, '| diffusers:', diffusers.__version__, '| accelerate:', accelerate.__version__)
print('[OK] supermimic:', sm.__file__)
print('[OK] sugar_il:', sugar_il.__file__)
"

"${PY_BIN}" -m pip freeze > "${SUGAR_ROOT}/logs/env_freeze.txt"
echo "================================================================"
echo "[DONE] Environment ready! Freeze saved to ${SUGAR_ROOT}/logs/env_freeze.txt"
df -h "${SUGAR_ROOT}" /tmp
echo "================================================================"
