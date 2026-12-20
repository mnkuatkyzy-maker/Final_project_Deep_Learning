"""Trivial baseline: the same label for every complaint (the most frequent class of each field).

  python src/baseline.py --gold data/test_labeled.csv --out predictions/test_labeled_majority.jsonl
  python src/evaluate.py --gold data/test_labeled.csv --compare predictions/test_labeled_lora_*.jsonl \
      --against predictions/test_labeled_majority.jsonl

The classes are counted on the gold file itself, so this is an optimistic ("oracle") baseline:
a real system would not know the test distribution. It writes no reply, so its hallucination
score is meaningless; only field accuracy is used.
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from schema import FIELDS, load_gold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gold", default="data/test_labeled.csv")
ap.add_argument("--out", default="predictions/test_labeled_majority.jsonl")
a = ap.parse_args()

gold = load_gold(a.gold)
label = {k: Counter(g[k] for g in gold).most_common(1)[0][0] for k in FIELDS}
print("majority labels:", label)
with open(a.out, "w", encoding="utf-8") as f:
    for g in gold:
        f.write(json.dumps({"id": g["id"], "raw": json.dumps(label), "latency_s": 0.0}, ensure_ascii=False) + "\n")
print("saved", a.out)
