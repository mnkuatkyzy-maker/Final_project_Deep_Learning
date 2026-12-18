"""Adapter map: which layers and matrices LoRA changed the most.

For every layer and module (q/k/v/o) we compute ||ΔW||_F = (alpha/r)·||B·A||_F,
the norm of the update LoRA adds to the frozen W₀. Only the adapter folder is needed, not the model.
  python src/adapter_map.py runs/lora_r8_s1 [runs/qlora_r8_s1]
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(__file__))
from plots import plt, save  # noqa: E402

MODS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def delta_norms(path):
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    w = load_file(os.path.join(path, "adapter_model.safetensors"))
    found = {}
    for k, A in w.items():
        m = re.search(r"layers\.(\d+)\..*?(q_proj|k_proj|v_proj|o_proj)\.lora_A", k)
        if not m:
            continue
        B = w[k.replace("lora_A", "lora_B")]
        found[(int(m.group(1)), m.group(2))] = scale * torch.linalg.matrix_norm(B.float() @ A.float()).item()
    n_layers = max(l for l, _ in found) + 1
    grid = np.zeros((n_layers, len(MODS)))
    for (l, mod), v in found.items():
        grid[l, MODS.index(mod)] = v
    return grid, cfg


p = argparse.ArgumentParser()
p.add_argument("adapters", nargs="+")
p.add_argument("--out", default="experiments/figures/adapter_map.png")
a = p.parse_args()

grids = [delta_norms(x) for x in a.adapters]
vmax = max(g.max() for g, _ in grids)
fig, axes = plt.subplots(1, len(grids), figsize=(2.6 * len(grids) + 0.8, 4.6), squeeze=False)
for ax, path, (g, cfg) in zip(axes[0], a.adapters, grids):
    im = ax.imshow(g, aspect="auto", cmap="Blues", vmin=0, vmax=vmax, origin="lower")
    ax.set_xticks(range(len(MODS)), [m[0] for m in MODS])
    if ax is axes[0][0]:
        ax.set_ylabel("layer")
    ax.set_title(f"{os.path.basename(path.rstrip('/'))}", fontsize=10, loc="left")
    top = np.unravel_index(np.argsort(g, axis=None)[::-1][:3], g.shape)
    print(f"{path}: r={cfg['r']} alpha={cfg['lora_alpha']}; mean per module",
          {m: round(float(v), 3) for m, v in zip(MODS, g.mean(0))}, "| strongest:",
          [f"layer {l} {MODS[m]}" for l, m in zip(*top)])
    half = g.shape[0] // 2
    print(f"   lower half of layers: {g[:half].mean():.3f}, upper half: {g[half:].mean():.3f}")
fig.colorbar(im, ax=axes[0].tolist(), label="||ΔW||  (α/r · ||BA||)", shrink=0.8)
fig.suptitle("Norm of the LoRA update by layer and matrix", x=0.02, ha="left", fontsize=11)
fig.savefig(a.out, dpi=200, bbox_inches="tight")
print("saved", a.out)
