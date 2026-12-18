"""Generate answers and save predictions (one file behind every number in the report).

Few-shot:  python src/predict.py --fewshot 4 --seed 1 --data synthetic/val.jsonl
LoRA:      python src/predict.py --adapter runs/lora_r8_s1 --data synthetic/val.jsonl
QLoRA:     python src/predict.py --adapter runs/qlora_r8_s1 --qlora --data synthetic/val.jsonl
Test:      the same command with --data data/test_labeled.csv (only once, at the very end!)
Greedy decoding (do_sample=False): the output is deterministic.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import device, load_model, log_run, peak_gb, reset_peak  # noqa: E402
from prompt import messages, pick_fewshot  # noqa: E402
from schema import load_gold, load_jsonl  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--qlora", action="store_true")
p.add_argument("--fewshot", type=int, default=0, help="number of examples in the prompt (3-5) for the baseline")
p.add_argument("--train", default="synthetic/train.jsonl", help="where to take few-shot examples from")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--data", default="synthetic/val.jsonl")
p.add_argument("--max_new_tokens", type=int, default=200)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--out", default=None)
p.add_argument("--note", default="")
a = p.parse_args()

from transformers import set_seed  # noqa: E402

set_seed(a.seed)
setup = "fewshot" if a.fewshot else ("qlora" if a.qlora else ("lora" if a.adapter else "zeroshot"))
split = os.path.splitext(os.path.basename(a.data))[0]
out = a.out or f"predictions/{split}_{setup}{('_' + os.path.basename(a.adapter)) if a.adapter else ''}_s{a.seed}.jsonl"
rows = load_gold(a.data) if a.data.endswith(".csv") else load_jsonl(a.data)
if a.limit:
    rows = rows[:a.limit]
shots = pick_fewshot(load_jsonl(a.train), a.fewshot, a.seed) if a.fewshot else []

model, tok = load_model(a.model, qlora=a.qlora, adapter=a.adapter)
model.eval()
dev = device()
reset_peak()
os.makedirs(os.path.dirname(out), exist_ok=True)
lat = []
with open(out, "w", encoding="utf-8") as f:
    for ex in rows:
        prompt = tok.apply_chat_template(messages(ex["text"], shots), tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(dev)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        lat.append(dt)
        raw = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        f.write(json.dumps({"id": ex["id"], "raw": raw, "latency_s": round(dt, 3)}, ensure_ascii=False) + "\n")
        print(ex["id"], round(dt, 2), raw[:80].replace("\n", " | "))

log_run(kind="predict", setup=setup, model=a.model, seed=a.seed, data=a.data, n=len(rows),
        peak_mem_gb=peak_gb(), latency_s=round(sum(lat) / max(len(lat), 1), 3), out=out, status="ok",
        note=(f"fewshot_ids={[s['id'] for s in shots]} " if shots else "") + f"adapter={a.adapter} {a.note}")
print("saved", out)
