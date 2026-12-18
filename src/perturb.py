"""Robustness test: "damage" the test set the way people really write on Kaspi and Google Play.

  python src/perturb.py --src data/test_labeled.csv --out data/test_noisy.csv
Gold labels do not change: a Kazakh complaint without the letters ә/қ/ө is still Kazakh.
The perturbation is deterministic (no randomness), so it can be repeated and checked.
"""
import argparse
import csv
import re

TRANSLIT = str.maketrans("әғқңөұүһіӘҒҚҢӨҰҮҺІ", "агкноуухиАГКНОУУХИ")

def perturb(text):
    t = text.translate(TRANSLIT)          # 1) phone without a Kazakh keyboard
    t = t.lower()                         # 2) all lowercase
    t = re.sub(r"(?<!\d)[.,]|[.,](?!\d)|[!?;:«»\"()]", "", t)  # 3) no punctuation (numbers like 8.01.26 are kept)
    return re.sub(r"\s+", " ", t).strip()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/test_labeled.csv")
    p.add_argument("--out", default="data/test_noisy.csv")
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.src, encoding="utf-8-sig")))
    changed = 0
    for r in rows:
        new = perturb(r["text"])
        changed += new != r["text"]
        r["text"] = new
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{a.out}: {len(rows)} complaints, {changed} changed")
