"""Add the missing `format: pt` metadata to the Unlimited-SVG safetensors file.

The upstream checkpoint ships without safetensors metadata. transformers 4.46
crashes on that, and the model card's workaround (load the whole state_dict
eagerly) peaks at ~20 GB RAM. Re-saving with metadata lets transformers load
lazily (~8 GB peak). Tensors are unchanged. Idempotent.

Usage: python fix_weights.py MODEL_DIR
"""
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

model_dir = Path(sys.argv[1])
for f in sorted(model_dir.glob("model*.safetensors")):
    with safe_open(f, framework="pt", device="cpu") as shard:
        if (shard.metadata() or {}).get("format") == "pt":
            print(f"{f.name}: already OK")
            continue
    print(f"{f.name}: adding metadata (rewrites the file, needs ~7 GB RAM)...")
    tmp = f.with_suffix(".safetensors.tmp")
    save_file(load_file(f), tmp, metadata={"format": "pt"})
    tmp.replace(f)
    print(f"{f.name}: done")
