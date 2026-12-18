#!/usr/bin/env bash
# Pinned environment for libero-vla-bench — single RTX 4090 (24GB), Linux / WSL2.
# Usage: bash scripts/env_setup.sh
# Re-runnable: every step is skipped when already satisfied.
set -euo pipefail

CONDA_ENV_NAME="${CONDA_ENV_NAME:-libero}"
# Optional prefix env (recommended when the home/system disk is small):
#   CONDA_ENV_PREFIX=/data/envs/libero bash scripts/env_setup.sh
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
LEROBOT_TAG="${LEROBOT_TAG:-v0.7.0}"   # pin the stable tag; record the resolved commit hash in README
LEROBOT_DIR="${LEROBOT_DIR:-$HOME/lerobot}"
# source: clone the GitHub tag (editable install) | wheel: pip install lerobot[libero,smolvla,diffusion]==LEROBOT_VERSION
# Use wheel on servers where github.com is slow/unreachable but the PyPI mirror works.
LEROBOT_INSTALL="${LEROBOT_INSTALL:-source}"
LEROBOT_VERSION="${LEROBOT_VERSION:-0.7.0}"

# PyTorch is pinned against LeRobot v0.7.0's constraints: torch>=2.7,<2.16.0, torchvision>=0.22,<0.30.0.
# Do NOT install the current latest torch 2.16.x (excluded by LeRobot's <2.16.0 pin).
# Default: torch 2.13.0 + torchvision 0.28.0 on cu130 -> requires NVIDIA driver >= 580.
# Overrides:
#   driver 570-579 : PYTORCH_VERSION=2.11.0 TORCHVISION_VERSION=0.26.0 CUDA_INDEX=cu128
#   driver >= 560  : CUDA_INDEX=cu126 (torch 2.13.0 has cu126 wheels)
PYTORCH_VERSION="${PYTORCH_VERSION:-2.13.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.28.0}"
CUDA_INDEX="${CUDA_INDEX:-cu130}"
# Optional PyTorch wheel index mirror (mainland China servers often time out on download.pytorch.org):
#   TORCH_INDEX_URL=https://mirrors.nju.edu.cn/pytorch/whl/cu130 bash scripts/env_setup.sh
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/${CUDA_INDEX}}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[error] conda not found. Install Miniconda/Anaconda first." >&2
  exit 1
fi

if [ -n "${CONDA_ENV_PREFIX}" ]; then
  ENV_REF="${CONDA_ENV_PREFIX}"
  if [ ! -x "${CONDA_ENV_PREFIX}/bin/python" ]; then
    conda create -p "${CONDA_ENV_PREFIX}" python=3.12 -y
  fi
else
  ENV_REF="${CONDA_ENV_NAME}"
  if ! conda env list | grep -qE "^${CONDA_ENV_NAME}[[:space:]]"; then
    conda create -n "${CONDA_ENV_NAME}" python=3.12 -y
  fi
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_REF}"

# PyTorch wheels are pinned; skip only if the exact pinned versions are already importable.
if ! python -c "import torch, torchvision; assert torch.__version__.split('+')[0] == '${PYTORCH_VERSION}' and torchvision.__version__.split('+')[0] == '${TORCHVISION_VERSION}'" >/dev/null 2>&1; then
  pip install "torch==${PYTORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    --index-url "${TORCH_INDEX_URL}"
fi

clone_lerobot() {
  local attempt
  for attempt in 1 2 3; do
    rm -rf "${LEROBOT_DIR}"
    # HTTP/1.1 + shallow tag clone: avoids HTTP/2 stream resets and saves time/disk.
    if git -c http.version=HTTP/1.1 clone --depth 1 --branch "${LEROBOT_TAG}" \
      https://github.com/huggingface/lerobot.git "${LEROBOT_DIR}"; then
      return 0
    fi
    echo "[warn] git clone failed (attempt ${attempt}/3), retrying..." >&2
    sleep 3
  done
  return 1
}
if [ "${LEROBOT_INSTALL}" = "wheel" ]; then
  pip install "lerobot[libero,smolvla,diffusion]==${LEROBOT_VERSION}"
else
  if [ ! -d "${LEROBOT_DIR}/.git" ]; then
    clone_lerobot
  fi
  # Make sure the pinned tag is available even when LEROBOT_DIR already existed.
  if ! git -C "${LEROBOT_DIR}" rev-parse -q --verify "refs/tags/${LEROBOT_TAG}" >/dev/null 2>&1; then
    git -C "${LEROBOT_DIR}" fetch --tags --quiet || true
  fi
  git -C "${LEROBOT_DIR}" checkout "${LEROBOT_TAG}"
  pip install -e "${LEROBOT_DIR}[libero,smolvla,diffusion]"
fi

# Headless MuJoCo rendering must be set before libero is imported.
mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
cat > "${CONDA_PREFIX}/etc/conda/activate.d/env_vars.sh" <<'EOF'
export MUJOCO_GL=egl
EOF
export MUJOCO_GL=egl

# Prefer the pip-installed NVIDIA cuDNN/CUDA libs over older system copies in
# /usr/lib/x86_64-linux-gnu. System cuDNN 9.1 lacks `cudnnGetLibConfig`, so a
# torch cu130 build aborts on the first conv with:
#   Could not load symbol cudnnGetLibConfig. Error: /usr/lib/x86_64-linux-gnu/libcudnn_graph.so.9
cat > "${CONDA_PREFIX}/etc/conda/activate.d/01_nvidia_libs.sh" <<'EOF'
for _d in "$CONDA_PREFIX"/lib/python3.*/site-packages/nvidia/*/lib; do
  [ -d "$_d" ] || continue
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$_d:"*) ;;
    *) LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
done
export LD_LIBRARY_PATH
unset _d
EOF
for _d in "${CONDA_PREFIX}"/lib/python3.*/site-packages/nvidia/*/lib; do
  [ -d "${_d}" ] || continue
  case ":${LD_LIBRARY_PATH:-}:" in
    *":${_d}:"*) ;;
    *) LD_LIBRARY_PATH="${_d}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
  esac
done
export LD_LIBRARY_PATH
unset _d

echo
echo "== env ready =="
echo "conda env : ${ENV_REF} ($(python -c 'import sys; print(sys.prefix)'))"
if [ "${LEROBOT_INSTALL}" = "wheel" ]; then
  echo "lerobot   : pip lerobot[libero,smolvla,diffusion]==${LEROBOT_VERSION} (wheel from configured index)"
else
  echo "lerobot   : $(git -C "${LEROBOT_DIR}" describe --tags --always) ($(git -C "${LEROBOT_DIR}" rev-parse --short HEAD))"
fi
python -c "import torch, torchvision; print('torch    :', torch.__version__, '| torchvision:', torchvision.__version__, '| cuda:', torch.version.cuda, '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')"
# cuDNN sanity (a conv fwd+bwd on CUDA): fails if an older system libcudnn_graph.so.9 shadows the pip one.
python - <<'PY' || echo "[warn] cuDNN conv check failed — see docs/PLAN.md pitfall #12 (LD_LIBRARY_PATH order)"
import torch, torch.nn as nn
x = torch.randn(2, 3, 32, 32, device="cuda")
y = nn.Conv2d(3, 8, 3, padding=1).cuda()(x)
y.sum().backward()
print("cudnn    :", torch.backends.cudnn.version(), "| conv ok:", tuple(y.shape))
PY
echo "sanity: run  lerobot-train --help  and  lerobot-eval --help , then check docs/PLAN.md Phase 0."
