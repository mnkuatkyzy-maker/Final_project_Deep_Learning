"""Сколько стоит обработать жалобы каждым подходом, в тенге.

Цифры времени и памяти берутся из experiments/log.csv (их пишут train_lora.py и predict.py).
Цены — параметры: укажите в отчёте, откуда вы их взяли и на какую дату.
  python src/cost.py --data test_labeled --gpu_usd_hour 0.35 --usd_kzt 520 --acc fewshot=0.61 lora=0.82 qlora=0.80

Модель затрат: итог(N жалоб) = разовые затраты (обучение на GPU + время человека на данные)
                              + N × (время ответа на 1 жалобу × цена GPU в секунду).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from plots import COLORS, plt, save, style  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--log", default="experiments/log.csv")
p.add_argument("--data", default="test_labeled", help="по каким predict-запускам считать время ответа")
p.add_argument("--rank", type=int, default=8)
p.add_argument("--gpu_usd_hour", type=float, default=0.35, help="аренда одной T4 в облаке, $/час")
p.add_argument("--usd_kzt", type=float, default=520.0, help="курс доллара в тенге")
p.add_argument("--human_kzt_hour", type=float, default=2500.0, help="стоимость часа работы человека, ₸")
p.add_argument("--prep_hours", nargs="*", default=["fewshot=0.5", "lora=4", "qlora=4"],
               help="часы человека на подготовку данных: подбор примеров / генератор синтетики")
p.add_argument("--acc", nargs="*", default=[], help="field_acc на test, напр. fewshot=0.61 lora=0.82")
p.add_argument("--out", default="experiments/cost.json")
a = p.parse_args()

kv = lambda xs: {k: float(v) for k, v in (x.split("=") for x in xs)}  # noqa: E731
prep, acc = kv(a.prep_hours), kv(a.acc)
rows = [r for r in csv.DictReader(open(a.log, encoding="utf-8")) if r.get("status", "ok") in ("ok", "")]
gpu_kzt_s = a.gpu_usd_hour * a.usd_kzt / 3600


def num(xs):
    xs = [float(x) for x in xs if x not in ("", None)]
    return float(np.mean(xs)) if xs else 0.0


res = {}
for setup in ("fewshot", "lora", "qlora"):
    pr = [r for r in rows if r["kind"] == "predict" and r["setup"] == setup and a.data in r["data"]]
    tr = [r for r in rows if r["kind"] == "train" and r["setup"] == setup and r["rank"] == str(a.rank)
          and "_n" not in os.path.basename(r["out"]) and r["note"] != "smoke"]
    if not pr:
        print(f"[{setup}] нет predict-запусков на {a.data} в {a.log}, пропускаю")
        continue
    lat = num(r["latency_s"] for r in pr)
    train_s = num(r["train_time_s"] for r in tr)
    fixed = train_s * gpu_kzt_s + prep.get(setup, 0) * a.human_kzt_hour
    res[setup] = {"latency_s": round(lat, 3), "train_time_s": round(train_s, 1),
                  "peak_mem_gb_train": round(max([float(r["peak_mem_gb"] or 0) for r in tr] or [0]), 2),
                  "peak_mem_gb_infer": round(max(float(r["peak_mem_gb"] or 0) for r in pr), 2),
                  "fixed_kzt": round(fixed), "kzt_per_1000": round(lat * 1000 * gpu_kzt_s, 1),
                  "complaints_per_gpu_hour": round(3600 / lat) if lat else None}
    if setup in acc:
        res[setup]["field_acc"] = acc[setup]

few = res.get("fewshot")
for s in ("lora", "qlora"):
    if few and s in res and few["kzt_per_1000"] > res[s]["kzt_per_1000"]:
        diff = (few["kzt_per_1000"] - res[s]["kzt_per_1000"]) / 1000
        res[s]["breakeven_vs_fewshot"] = round((res[s]["fixed_kzt"] - few["fixed_kzt"]) / diff)
json.dump({"params": vars(a), "setups": res}, open(a.out, "w"), ensure_ascii=False, indent=1)

print(f"\nцена GPU: {a.gpu_usd_hour}$/ч × {a.usd_kzt} = {a.gpu_usd_hour * a.usd_kzt:.0f} ₸/ч")
print(f"{'сетап':8s} {'ответ,с':>8s} {'обуч.,с':>8s} {'разово ₸':>9s} {'₸/1000':>8s} {'жалоб/ч':>8s} {'память':>7s} {'acc':>5s}")
for s, r in res.items():
    print(f"{s:8s} {r['latency_s']:8.2f} {r['train_time_s']:8.0f} {r['fixed_kzt']:9.0f} {r['kzt_per_1000']:8.1f} "
          f"{r['complaints_per_gpu_hour'] or 0:8d} {max(r['peak_mem_gb_train'], r['peak_mem_gb_infer']):6.2f}G "
          f"{r.get('field_acc', float('nan')):5.2f}")
    if "breakeven_vs_fewshot" in r:
        print(f"   {s} становится дешевле few-shot после {r['breakeven_vs_fewshot']:,} жалоб")

if res:
    N = np.linspace(0, 200_000, 200)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ends = {}
    for s, r in res.items():
        y = r["fixed_kzt"] + N / 1000 * r["kzt_per_1000"]
        ax.plot(N / 1000, y / 1000, color=COLORS[s], linewidth=2)
        ends[s] = y[-1] / 1000
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)  # подписи на концах линий не налезают
    prev = None
    for s, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y = y if prev is None else max(y, prev + gap)
        ax.text(N[-1] / 1000, y, f" {s}", color="#1f1f1f", fontsize=9, va="center")
        prev = y
    style(ax, "Полная стоимость от числа жалоб", "жалоб, тыс.", "тыс. ₸")
    ax.set_xlim(0, N[-1] / 1000 * 1.12)
    save(fig, "experiments/figures/cost.png")
