"""Тест на устойчивость: «портим» test так, как реально пишут в Kaspi и Google Play.

  python src/perturb.py --src data/test_labeled.csv --out data/test_noisy.csv
Разметка (gold) не меняется: казахская жалоба без букв ә/қ/ө всё равно казахская.
Порча детерминированная (без случайности), поэтому её можно повторить и проверить.
"""
import argparse
import csv
import re

TRANSLIT = str.maketrans("әғқңөұүһіӘҒҚҢӨҰҮҺІ", "агкноуухиАГКНОУУХИ")

def perturb(text):
    t = text.translate(TRANSLIT)          # 1) телефон без казахской раскладки
    t = t.lower()                         # 2) всё строчными
    t = re.sub(r"(?<!\d)[.,]|[.,](?!\d)|[!?;:«»\"()]", "", t)  # 3) без пунктуации (числа вида 8.01.26 не трогаем)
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
    print(f"{a.out}: {len(rows)} жалоб, изменено {changed}")
