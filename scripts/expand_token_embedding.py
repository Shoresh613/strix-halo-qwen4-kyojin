#!/usr/bin/env python3
"""Decode the trellis-coded token embedding of turboderp/Qwen4-35B-A3B-exl3 to a plain safetensors file.

The Kyojin revisions used here have no reader for that format; their ordinary embedding loader picks up the decoded tensor.
Run inside Kyojin's Python environment, from anywhere:  expand_token_embedding.py MODEL_DIR [--device cuda] [--out FILE]
Needs patches/01-load.patch applied (128/256-wide rows). Adds one 2.03 GB file, leaves the original files alone.
"""
import argparse, json, os
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook

KEY = "model.language_model.embed_tokens"
ap = argparse.ArgumentParser()
ap.add_argument("model_dir", type=Path)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", type=Path)
a = ap.parse_args()
out = a.out or a.model_dir / "token-embedding-expanded-f32.safetensors"
if out.exists():
    raise SystemExit(f"{out} already exists")
shard = json.loads((a.model_dir / "model.safetensors.index.json").read_text())["weight_map"][KEY + ".trellis"]
with safe_open(str(a.model_dir / shard), framework="pt") as f:
    trellis, signs = f.get_tensor(KEY + ".trellis"), f.get_tensor(KEY + ".signs")
G, D = signs.shape
K = (trellis.shape[1] // G - 1) * 16 // D
assert (G, D, K) == (8, 256, 6), "not the pack this was written for"


def hadamard(x):
    shape, h = x.shape, 1
    x = x.reshape(-1, D)
    while h < D:
        x = x.view(-1, D // (2 * h), 2, h)
        x = torch.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), dim=2)
        h *= 2
    return x.reshape(shape) * D ** -0.5


codebook, signs = mul1_codebook(a.device), signs.to(a.device).float()
table = torch.empty((len(trellis), G * D), dtype=torch.float32)
with torch.inference_mode():
    for i in range(0, len(table), 1024):
        raw = trellis[i:i + 1024].to(a.device)
        n = len(raw)
        rows = hadamard(dequant_rows(raw.reshape(n * G, -1), K, codebook)).reshape(n, G, D) * signs
        table[i:i + n] = rows.reshape(n, G * D).cpu()
tmp = out.with_name(out.name + ".incomplete")
save_file({KEY + ".weight": table}, str(tmp))
os.replace(tmp, out)
print("wrote", out, tuple(table.shape))
