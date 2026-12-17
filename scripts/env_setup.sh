#!/usr/bin/env bash
# Pinned environment for libero-vla-bench — single RTX 4090 (24GB), Linux / WSL2.
# Usage: bash scripts/env_setup.sh
# Re-runnable: every step is skipped when already satisfied.
set -euo pipefail

CONDA_ENV_NAME="${CONDA_ENV_NAME:-libero}"
LEROBOT_TAG="${LEROBOT_TAG:-v0.7.0}"   # pin the stable tag; record the resolved commit hash in README
LEROBOT_DIR="${LEROBOT_DIR:-$HOME/lerobot}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[error] conda not found. Install Miniconda/Anaconda first." >&2
  exit 1
fi

if ! conda env list | grep -qE "^${CONDA_ENV_NAME}[[:space:]]"; then
  conda create -n "${CONDA_ENV_NAME}" python=3.12 -y
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME}"

# PyTorch wheels for CUDA 12.8 (Ada / RTX 4090). Skip if torch already importable.
if ! python -c "import torch" >/dev/null 2>&1; then
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi

if [ ! -d "${LEROBOT_DIR}" ]; then
  git clone https://github.com/huggingface/lerobot.git "${LEROBOT_DIR}"
fi
git -C "${LEROBOT_DIR}" fetch --tags --quiet
git -C "${LEROBOT_DIR}" checkout "${LEROBOT_TAG}"
pip install -e "${LEROBOT_DIR}[libero,smolvla]"

# Headless MuJoCo rendering must be set before libero is imported.
mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
cat > "${CONDA_PREFIX}/etc/conda/activate.d/env_vars.sh" <<'EOF'
export MUJOCO_GL=egl
EOF
export MUJOCO_GL=egl

echo
echo "== env ready =="
echo "conda env : ${CONDA_ENV_NAME}"
echo "lerobot   : $(git -C "${LEROBOT_DIR}" describe --tags --always) ($(git -C "${LEROBOT_DIR}" rev-parse --short HEAD))"
python -c "import torch; print('torch    :', torch.__version__, '| cuda:', torch.version.cuda, '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')"
echo "sanity: run  lerobot-train --help  and  lerobot-eval --help , then check docs/PLAN.md Phase 0."
