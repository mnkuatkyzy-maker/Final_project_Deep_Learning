"""Metrics from saved predictions. No model needed.

One run:
  python src/evaluate.py --gold synthetic/val.jsonl --pred predictions/val_fewshot_s1.jsonl
Mean and spread over seeds:
  python src/evaluate.py --gold G --pred P_s1 P_s2 P_s3
Main comparison (paired bootstrap over the same complaints):
  python src/evaluate.py --gold G --compare A_s1 A_s2 A_s3 --against B_s1 B_s2 B_s3

Rule: invalid JSON = 0 on all four fields.
Hallucination (automatic part of the rubric, see README):
  the reply is empty, OR the reply contains a number that is not in the complaint,
  OR the reply language does not match the complaint language.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from schema import FIELDS, load_gold, load_jsonl, normalize, parse_output  # noqa: E402

KK = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")


def reply_lang(reply):
    return "kk" if KK.search(reply) else "ru"


def hallucinated(reply, complaint, gold_lang):
    if not reply.strip():
        return True
    if set(re.findall(r"\d+", reply)) - set(re.findall(r"\d+", complaint)):
        return True
    return gold_lang != "mixed" and reply_lang(reply) != gold_lang


def score(gold, pred_path, fields=FIELDS):
    preds = {p["id"]: p for p in load_jsonl(pred_path)}
    rows = []
    for g in gold:
        p = preds.get(g["id"])
        raw = p["raw"] if p else ""
        obj, reply = parse_output(raw)
        valid = obj is not None
        r = {"id": g["id"], "lang": g["language"], "text": g["text"], "raw": raw, "valid_json": int(valid)}
        for k in FIELDS:
            pv = normalize(k, obj.get(k)) if valid else "__invalid__"
            r[f"pred_{k}"] = pv
            r[f"gold_{k}"] = g[k]
            r[k] = int(valid and pv == g[k])
        r["score"] = sum(r[k] for k in fields) / len(fields)
        r["hallucination"] = int(hallucinated(reply, g["text"], g["language"]))
        r["latency_s"] = p.get("latency_s", "") if p else ""
        r["missing_pred"] = int(p is None)
        rows.append(r)
    return rows


def summary(rows):
    s = {"n": len(rows), "field_acc": np.mean([r["score"] for r in rows]),
         "valid_json": np.mean([r["valid_json"] for r in rows]),
         "hallucination": np.mean([r["hallucination"] for r in rows])}
    for k in FIELDS:
        s[f"acc_{k}"] = np.mean([r[k] for r in rows])
    for lang in ("kk", "ru", "mixed"):
        sub = [r["score"] for r in rows if r["lang"] == lang]
        s[f"field_acc_{lang}"] = np.mean(sub) if sub else float("nan")
        s[f"n_{lang}"] = len(sub)
    lat = [r["latency_s"] for r in rows if r["latency_s"] != ""]
    s["latency_s"] = np.mean(lat) if lat else float("nan")
    return {k: round(float(v), 4) for k, v in s.items()}


def mean_over_seeds(gold, paths, fields=FIELDS):
    """Per complaint: mean score over seeds, so the bootstrap uses all seeds."""
    per = [[r["score"] for r in score(gold, p, fields)] for p in paths]
    return np.mean(per, axis=0), [summary(score(gold, p, fields))["field_acc"] for p in paths]


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", nargs="*")
    ap.add_argument("--compare", nargs="*", help="predictions of method A (one file per seed)")
    ap.add_argument("--against", nargs="*", help="predictions of baseline B (one file per seed)")
    ap.add_argument("--errors", default=None, help="save per-row errors to a CSV")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--fields", nargs="*", default=list(FIELDS),
                    help="fields averaged into field_acc (default: all 4), e.g. --fields product problem_type language")
    a = ap.parse_args()
    gold = load_gold(a.gold)

    if a.pred:
        accs = []
        for path in a.pred:
            rows = score(gold, path, a.fields)
            s = summary(rows)
            accs.append(s["field_acc"])
            print(os.path.basename(path), json.dumps(s, ensure_ascii=False))
            if a.errors and len(a.pred) == 1:
                with open(a.errors, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows([r for r in rows if r["score"] < 1])
        if len(accs) > 1:
            print(f"field_acc over {len(accs)} seeds: mean={np.mean(accs):.4f} std={np.std(accs, ddof=1):.4f}")

    if a.compare and a.against:
        A, a_seeds = mean_over_seeds(gold, a.compare, a.fields)
        B, b_seeds = mean_over_seeds(gold, a.against, a.fields)
        d, lo, hi = paired_bootstrap(A, B, a.n_boot)
        print(f"A per seed: {np.round(a_seeds, 4).tolist()}  B per seed: {np.round(b_seeds, 4).tolist()}")
        print(f"A - B = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (paired bootstrap, n={len(A)}, {a.n_boot} resamples)")
