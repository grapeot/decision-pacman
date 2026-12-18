"""Cosine similarity between the weight updates (delta W = scale * B @ A) of several LoRA adapters.

All modules of an adapter are treated as one long vector, so the similarity says how close
two training runs ended up in weight space.

Usage: python repro/scripts/compare_adapters.py NAME=ADAPTER_DIR [NAME=ADAPTER_DIR ...]
"""
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file


def module_key(tensor_name):
    """'...layers.3.self_attn.q_proj.lora_A.weight' -> 'layers.3.self_attn.q_proj', or None to skip."""
    if "mtp." in tensor_name or "visual" in tensor_name:
        return None
    start = tensor_name.find("layers.")
    if start < 0:
        return None
    rest = tensor_name[start:]
    for tail in [".lora_A.weight", ".lora_B.weight"]:
        if rest.endswith(tail):
            return rest[:-len(tail)]
    return None


def load_adapter(path):
    """Returns (scale, {module key: (A, B)})."""
    config = json.load(open(os.path.join(path, "adapter_config.json")))
    r = config["r"]
    alpha = config["lora_alpha"]
    if config.get("use_rslora"):
        scale = alpha / math.sqrt(r)
    else:
        scale = alpha / r
    tensors = load_file(os.path.join(path, "adapter_model.safetensors"))
    parts = {}
    for name, value in tensors.items():
        key = module_key(name)
        if key is None:
            continue
        if key not in parts:
            parts[key] = {}
        if ".lora_A." in name:
            parts[key]["A"] = value.float()
        else:
            parts[key]["B"] = value.float()
    modules = {}
    for key, ab in parts.items():
        modules[key] = (ab["A"], ab["B"])
    return scale, modules


def main():
    names = []
    adapters = []
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        names.append(name)
        adapters.append(load_adapter(path))
        print(f"{name}: {len(adapters[-1][1])} modules, scale {adapters[-1][0]}")

    keys = sorted(adapters[0][1])
    for scale, modules in adapters:
        assert sorted(modules) == keys, "adapters have different module sets"

    n = len(adapters)
    gram = []
    for i in range(n):
        gram.append([0.0] * n)
    for key in keys:
        deltas = []
        for scale, modules in adapters:
            a, b = modules[key]
            deltas.append((scale * (b @ a)).flatten())
        for i in range(n):
            for j in range(i, n):
                gram[i][j] += float(torch.dot(deltas[i], deltas[j]))

    print()
    header = " " * 12
    for name in names:
        header += f"{name:>12s}"
    print(header)
    for i in range(n):
        line = f"{names[i]:12s}"
        for j in range(n):
            lo = min(i, j)
            hi = max(i, j)
            cosine = gram[lo][hi] / math.sqrt(gram[lo][lo] * gram[hi][hi])
            line += f"{cosine:12.3f}"
        print(line)
    print()
    line = "norm        "
    for i in range(n):
        line += f"{math.sqrt(gram[i][i]):12.3f}"
    print(line)


if __name__ == "__main__":
    main()