"""Merge a PEFT LoRA adapter into the base checkpoint, keeping the base's own file layout.

W' = W + scale * (B @ A), scale = lora_alpha / r (or / sqrt(r) with rsLoRA).
Writes every non-weight file of the base snapshot unchanged, so llama.cpp's
converter sees the same layout as the original Qwen3.5-0.8B checkpoint.

Usage: python pt/merge_lora.py ADAPTER_DIR OUT_DIR [BASE_REPO]
"""
import json
import math
import os
import shutil
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

adapter_dir = sys.argv[1]
out_dir = sys.argv[2]
base_repo = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3.5-0.8B"

config = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
r = config["r"]
alpha = config["lora_alpha"]
if config.get("use_rslora"):
    scale = alpha / math.sqrt(r)
else:
    scale = alpha / r
print(f"rank {r}, alpha {alpha}, scale {scale}")

adapter = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
base_path = snapshot_download(base_repo)
print("base snapshot:", base_path)

# Collect the base weight files and their tensors.
weight_files = []
for name in sorted(os.listdir(base_path)):
    if name.endswith(".safetensors"):
        weight_files.append(name)
base = {}
key_to_file = {}
for name in weight_files:
    tensors = load_file(os.path.join(base_path, name))
    for key in tensors:
        base[key] = tensors[key]
        key_to_file[key] = name


def find_base_key(module_path):
    """Map an adapter module path to the one base language-model weight it modifies."""
    marker = "layers."
    suffix = module_path[module_path.rindex(marker):] + ".weight"
    matches = []
    for key in base:
        if not key.endswith(suffix):
            continue
        if key.startswith("mtp.") or ".visual." in key or key.startswith("visual."):
            continue
        matches.append(key)
    assert len(matches) == 1, f"{module_path}: expected 1 base weight, found {matches}"
    return matches[0]


merged = 0
max_delta = 0.0
for key in adapter:
    if not key.endswith(".lora_A.weight"):
        continue
    module_path = key[: -len(".lora_A.weight")]
    a = adapter[key].float()
    b = adapter[module_path + ".lora_B.weight"].float()
    base_key = find_base_key(module_path)
    w = base[base_key]
    delta = scale * (b @ a)
    assert delta.shape == w.shape, f"{base_key}: delta {tuple(delta.shape)} vs weight {tuple(w.shape)}"
    base[base_key] = (w.float() + delta).to(w.dtype)
    max_delta = max(max_delta, delta.abs().max().item())
    merged += 1
print(f"merged {merged} LoRA modules, max |delta| {max_delta:.4f}")

os.makedirs(out_dir, exist_ok=True)
for name in weight_files:
    part = {}
    for key in base:
        if key_to_file[key] == name:
            part[key] = base[key].contiguous()
    save_file(part, os.path.join(out_dir, name), metadata={"format": "pt"})
for name in os.listdir(base_path):
    src = os.path.join(base_path, name)
    if name.endswith(".safetensors") or not os.path.isfile(src):
        continue
    shutil.copy(src, os.path.join(out_dir, name))
print("wrote", out_dir)