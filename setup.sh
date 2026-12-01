#!/usr/bin/env bash
# Set up Unlimited-SVG locally: venv, deps, model weights, `svgify` on PATH.
# Safe to re-run; it skips steps that are already done.
#
#   ./setup.sh            # AMD GPU via ROCm (default; also works on CPU)
#   BACKEND=cuda ./setup.sh   # NVIDIA
#   BACKEND=cpu  ./setup.sh   # CPU-only torch (smaller download)
#
# Needs: uv (https://docs.astral.sh/uv/), ~20 GB free disk.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

BACKEND="${BACKEND:-rocm}"
MODEL_REPO="baidu/Unlimited-SVG"
MODEL_REV="b75458ab68df9088cbb3ad64db7ea59ac6d062d6"   # revision this setup was tested with
TORCH="torch==2.6.0 torchvision==0.21.0"

case "$BACKEND" in
  rocm) TORCH_INDEX="https://download.pytorch.org/whl/rocm6.2.4" ;;
  cuda) TORCH_INDEX="https://download.pytorch.org/whl/cu124" ;;
  cpu)  TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
  *) echo "Unknown BACKEND=$BACKEND (rocm|cuda|cpu)"; exit 1 ;;
esac

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

echo "==> Python venv"
[ -x .venv/bin/python ] || uv venv -p 3.12 .venv

echo "==> torch ($BACKEND)"
# shellcheck disable=SC2086
uv pip install -p .venv/bin/python $TORCH --index-url "$TORCH_INDEX"

echo "==> other dependencies"
grep -vE '^(#|torch|torchvision|pytorch-triton)' requirements.txt > .venv/reqs-notorch.txt
uv pip install -p .venv/bin/python -r .venv/reqs-notorch.txt

echo "==> model weights (~6.7 GB)"
# Skip if present: fix_weights.py modifies the file, so hf would re-download it.
if ls model/model*.safetensors >/dev/null 2>&1 && [ -f model/config.json ]; then
  echo "already present (delete model/ to re-download)"
else
  .venv/bin/hf download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir model
fi

echo "==> fix safetensors metadata"
.venv/bin/python fix_weights.py model

echo "==> svgify on PATH"
mkdir -p ~/.local/bin
ln -sf "$PWD/svgify" ~/.local/bin/svgify

if [ "$BACKEND" = rocm ] && [ -e /dev/kfd ] && ! id -nG "$USER" | grep -qw render; then
  echo
  echo "!! To use the AMD GPU, add yourself to the render group, then log out and back in:"
  echo "     sudo usermod -aG render $USER"
fi
echo
echo "Done. Try: svgify some-image.png"
