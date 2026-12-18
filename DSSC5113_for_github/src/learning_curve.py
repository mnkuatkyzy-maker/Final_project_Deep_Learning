"""Кривая обучения: сколько синтетических примеров нужно LoRA, чтобы обогнать few-shot.

  python src/learning_curve.py --gold synthetic/val.jsonl --rank 8
Берёт predictions/val_lora_lora_r{R}_n{N}_s{S}_s{S}.jsonl (точки кривой), полный train
predictions/val_lora_lora_r{R}_s{S}_s{S}.jsonl (последняя точка) и few-shot predictions/val_fewshot_s*.jsonl.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import score, summary  # noqa: E402
from plots import COLORS, plt, save, style  # noqa: E402
from schema import load_gold, load_jsonl  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--gold", default="synthetic/val.jsonl")
p.add_argument("--rank", type=int, default=8)
p.add_argument("--n_full", type=int, default=None, help="размер полного train (по умолчанию считается)")
p.add_argument("--pred_dir", default="predictions")
p.add_argument("--out", default="experiments/learning_curve.json")
a = p.parse_args()

gold = load_gold(a.gold)
split = os.path.splitext(os.path.basename(a.gold))[0]
acc = lambda path: summary(score(gold, path))["field_acc"]  # noqa: E731

points = {}
for path in glob.glob(f"{a.pred_dir}/{split}_lora_lora_r{a.rank}_n*_s*_s*.jsonl"):
    n = int(re.search(r"_n(\d+)_s", path).group(1))
    points.setdefault(n, []).append(acc(path))
n_full = a.n_full or len(load_jsonl("synthetic/train.jsonl"))
full = [acc(x) for x in glob.glob(f"{a.pred_dir}/{split}_lora_lora_r{a.rank}_s*_s*.jsonl")]
if full:
    points.setdefault(n_full, []).extend(full)
few = [acc(x) for x in glob.glob(f"{a.pred_dir}/{split}_fewshot_s*.jsonl")]
if not points or not few:
    raise SystemExit("нет предсказаний: сначала запустите ячейки кривой обучения и few-shot в ноутбуке")

ns = sorted(points)
mean = np.array([np.mean(points[n]) for n in ns])
std = np.array([np.std(points[n], ddof=1) if len(points[n]) > 1 else 0 for n in ns])
few_m = float(np.mean(few))
cross = next((n for n, m in zip(ns, mean) if m > few_m), None)
res = {"split": split, "rank": a.rank, "few_shot_mean": round(few_m, 4),
       "points": {n: {"seeds": [round(x, 4) for x in points[n]], "mean": round(float(m), 4)} for n, m in zip(ns, mean)},
       "first_n_above_fewshot": cross}
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))

fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.axhline(few_m, color=COLORS["fewshot"], linewidth=2, linestyle="--")
ax.annotate(f"few-shot (4 примера) = {few_m:.2f}", (ns[0], few_m), textcoords="offset points", xytext=(0, 6),
            color="#1f1f1f", fontsize=9)
ax.fill_between(ns, mean - std, mean + std, color=COLORS["lora"], alpha=0.15, linewidth=0)
ax.plot(ns, mean, color=COLORS["lora"], linewidth=2, marker="o", markersize=6, label=f"LoRA r={a.rank}")
for n, m in zip(ns, mean):
    ax.annotate(f"{m:.2f}", (n, m), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)
ax.set_xscale("log")
ax.set_xticks(ns, [str(n) for n in ns])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=9, loc="lower right")
style(ax, f"Точность на {split} от числа обучающих примеров", "обучающих примеров (лог. шкала)",
      "field_acc")
if cross:
    ax.axvline(cross, color="#c8c8c8", linewidth=1)
save(fig, "experiments/figures/learning_curve.png")
