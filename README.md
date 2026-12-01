# unlimited-svg

Local setup for [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG): a 3B MoE
vision-language model (DeepSeek-OCR based) that turns raster images into editable SVG.

Tested on a Ryzen 7 7840U / Radeon 780M iGPU (Debian 13), via ROCm or on CPU.

## Setup

```sh
./setup.sh                  # AMD GPU via ROCm (default)
BACKEND=cuda ./setup.sh     # NVIDIA
BACKEND=cpu  ./setup.sh     # CPU only
```

It creates `.venv/` (Python 3.12, pinned deps), downloads the model to `model/` (~6.7 GB, pinned
revision), patches the weights' metadata (`fix_weights.py`) and symlinks `svgify` into `~/.local/bin`.

The only step that needs sudo is for AMD GPUs: `sudo usermod -aG render $USER`, then log out and back in.

## Usage

```sh
svgify image.png                # writes image.svg + image.raw.txt (raw model output)
svgify photo.jpg -t 0.6         # temperature: 0 for icons/diagrams/CAD, 0.5–0.8 for photos
svgify image.png -o out.svg -q  # custom output, don't stream tokens
svgify image.png --cpu          # force CPU
```

RAM peaks at about 8 GB. On CPU it generates a few tokens per second, so a detailed SVG
(thousands of tokens) takes minutes.

## Changes from the model card's `infer_hf.py`

- **ROCm on the 780M (gfx1103):** the `svgify` wrapper sets `HSA_OVERRIDE_GFX_VERSION=11.0.0`. ROCm
  doesn't officially support this chip.
- **CPU fallback:** the model code hardcodes `.cuda()`, so CPU mode monkeypatches it to a no-op.
- **Weights metadata:** the upstream safetensors file has no metadata, and transformers 4.46 crashes
  on it. The card's workaround (loading the state_dict eagerly) peaks at ~20 GB RAM.
  `fix_weights.py` re-saves the file with `format: pt` so loading is lazy (~8 GB). Because the file
  is modified, `setup.sh` skips the download when `model/` already exists.
- CLI options for the output path, temperature, max tokens, and token streaming.
