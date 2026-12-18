"""One-command demo on a new complaint:
  python src/demo.py --adapter runs/lora_r8_s1 "Домбыра сынып келді, ақшамды қайтарыңыздар"
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import device, load_model  # noqa: E402
from prompt import messages  # noqa: E402
from schema import FIELDS, normalize, parse_output  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("text")
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--qlora", action="store_true")
a = p.parse_args()

model, tok = load_model(a.model, qlora=a.qlora, adapter=a.adapter)
prompt = tok.apply_chat_template(messages(a.text), tokenize=False, add_generation_prompt=True)
enc = tok(prompt, return_tensors="pt").to(device())
with torch.no_grad():
    gen = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
raw = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
obj, reply = parse_output(raw)
print("RAW:\n" + raw)
if obj is None:
    print("\nInvalid JSON")
else:
    print("\nNormalized:", {k: normalize(k, obj.get(k)) for k in FIELDS})
    print("Reply to the customer:", reply)
