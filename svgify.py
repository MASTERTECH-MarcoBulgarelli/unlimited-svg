"""Convert a raster image to SVG with baidu/Unlimited-SVG (local, ROCm iGPU or CPU).

Usage: svgify INPUT_IMAGE [-o OUTPUT.svg] [-t TEMPERATURE] [--cpu]
Based on the reference infer_hf.py from the model card.
"""
import argparse
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, TextStreamer

MODEL_DIR = Path(__file__).resolve().parent / "model"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("image")
p.add_argument("-o", "--output", help="output .svg (default: <image>.svg)")
p.add_argument("-t", "--temperature", type=float, default=0.0,
               help="0 = greedy (default; best for CAD/diagrams/charts/icons), 0.5-0.8 for photos")
p.add_argument("--max-tokens", type=int, default=30000)
p.add_argument("--cpu", action="store_true", help="force CPU (slow)")
p.add_argument("-q", "--quiet", action="store_true", help="don't stream SVG text while generating")
args = p.parse_args()

image_path = Path(args.image)
out_svg = Path(args.output) if args.output else image_path.with_suffix(".svg")
out_raw = out_svg.with_suffix(".raw.txt")

use_gpu = torch.cuda.is_available() and not args.cpu
if not use_gpu:
    # The model code hardcodes .cuda(); make it a no-op on CPU.
    torch.Tensor.cuda = lambda self, *a, **k: self
    print("Running on CPU (expect this to be slow).", file=sys.stderr)
else:
    print(f"Running on GPU: {torch.cuda.get_device_name(0)}", file=sys.stderr)


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
options = {"low_cpu_mem_usage": True}
weights = list(MODEL_DIR.glob("model*.safetensors"))
if len(weights) == 1:
    # The checkpoint has no safetensors metadata, which transformers 4.46 chokes on.
    with safe_open(weights[0], framework="pt", device="cpu") as shard:
        if shard.metadata() is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
model = AutoModel.from_pretrained(
    MODEL_DIR, trust_remote_code=True, use_safetensors=True,
    torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
).eval()
if use_gpu:
    model = model.cuda()
print(f"Model loaded in {time.time() - t0:.0f}s", file=sys.stderr)

original_generate = model.generate


def generate(*a, **kw):
    kw.pop("temperature", None)
    kw.update(max_new_tokens=args.max_tokens, no_repeat_ngram_size=0, repetition_penalty=1)
    if args.temperature > 0:
        kw.update(do_sample=True, temperature=args.temperature)
    else:
        kw.update(do_sample=False)
    if not args.quiet:
        kw["streamer"] = TextStreamer(tokenizer, skip_prompt=True)
    return original_generate(*a, **kw)


model.generate = generate

t0 = time.time()
with TemporaryDirectory() as d:
    prepared = Path(d) / "input.png"
    with Image.open(image_path) as im:
        ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(im)), (2048, 2048),
                     method=Image.Resampling.BICUBIC, color=(127, 127, 127)).save(prepared)
    with torch.inference_mode():
        raw = model.infer(tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                          output_path=d, base_size=2048, image_size=2048,
                          crop_mode=False, eval_mode=True)

out_raw.write_text(raw, encoding="utf-8")
print(f"\nGenerated in {time.time() - t0:.0f}s", file=sys.stderr)
m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
if m is None:
    sys.exit(f"Incomplete SVG (try a larger --max-tokens). Raw output: {out_raw}")
ElementTree.fromstring(m.group())
out_svg.write_text(m.group(), encoding="utf-8")
print(f"Wrote {out_svg}", file=sys.stderr)
