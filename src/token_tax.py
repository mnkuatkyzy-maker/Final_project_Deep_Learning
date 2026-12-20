"""Kazakh token tax: how many Qwen tokens one word takes in kk vs. ru.

More tokens = longer input = slower and more expensive, and max_len of 512 tokens fits less text.
Only the tokenizer is needed (a few MB), no GPU:
  python src/token_tax.py
"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from plots import COLORS, plt, save, style  # noqa: E402

KK = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")
WORD = re.compile(r"\w+", re.U)

# Parallel pairs: the same meaning in both languages (translated by the project author).
PAIRS = [
    ("Домбыра сынып келді, ақшамды қайтарыңыздар.", "Домбра пришла сломанной, верните мои деньги."),
    ("Тапсырыс үш күн кешікті.", "Заказ опоздал на три дня."),
    ("Маған басқа тауар келді, ауыстырып беріңіздер.", "Мне пришёл другой товар, замените, пожалуйста."),
    ("Қорапта бір бөлшек жоқ болып шықты.", "В коробке не оказалось одной детали."),
    ("Сапасы өте нашар, бір аптада жыртылып қалды.", "Качество очень плохое, порвалось за неделю."),
    ("Көрпенің тігісі сөгіліп кетті.", "Шов на одеяле разошёлся."),
    ("Қазанның түбі майысып келді.", "Дно казана пришло погнутым."),
    ("Кітаптың беттері жыртық екен.", "Страницы книги оказались порваны."),
    ("Курьер келмеді, ешкім хабарласпады.", "Курьер не приехал, никто не позвонил."),
    ("Өтемақы төлеуіңізді сұраймын.", "Прошу выплатить компенсацию."),
    ("Гирлянда бір күннен кейін жанбай қалды.", "Гирлянда перестала гореть через день."),
    ("Сатушы жауап бермейді, көмектесіңіздер.", "Продавец не отвечает, помогите."),
]


def stats(tok, texts):
    t = sum(len(tok(x, add_special_tokens=False)["input_ids"]) for x in texts)
    w = sum(len(WORD.findall(x)) for x in texts)
    c = sum(len(x) for x in texts)
    return {"n": len(texts), "tokens": t, "tok_per_word": round(t / w, 3), "tok_per_char": round(t / c, 3),
            "tok_per_text": round(t / len(texts), 1)}


p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--test", default="complaints_data/raw_complaints.csv")
p.add_argument("--out", default="experiments/token_tax.json")
a = p.parse_args()

os.environ.setdefault("USE_TF", "0")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
texts = [r["text"] for r in csv.DictReader(open(a.test, encoding="utf-8-sig"))]
kk = [x for x in texts if KK.search(x)]
ru = [x for x in texts if not KK.search(x)]
res = {"model": a.model,
       "parallel_kk": stats(tok, [k for k, _ in PAIRS]), "parallel_ru": stats(tok, [r for _, r in PAIRS]),
       "real_kk": stats(tok, kk), "real_ru": stats(tok, ru)}
res["parallel_ratio_kk_to_ru"] = round(res["parallel_kk"]["tokens"] / res["parallel_ru"]["tokens"], 3)
res["real_ratio_tok_per_word"] = round(res["real_kk"]["tok_per_word"] / res["real_ru"]["tok_per_word"], 3)
ex_kk, ex_ru = PAIRS[0]
res["example"] = {"kk": tok.tokenize(ex_kk), "ru": tok.tokenize(ex_ru)}
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
for k in ("parallel_kk", "parallel_ru", "real_kk", "real_ru"):
    print(f"{k:12s}", res[k])
print("same meaning: kk / ru tokens =", res["parallel_ratio_kk_to_ru"])
print("real complaints: tokens per word kk / ru =", res["real_ratio_tok_per_word"])

fig, ax = plt.subplots(figsize=(5.2, 3.2))
labels = ["Same meaning\n(12 pairs)", "Real complaints\n(test)"]
kv = [res["parallel_kk"]["tok_per_word"], res["real_kk"]["tok_per_word"]]
rv = [res["parallel_ru"]["tok_per_word"], res["real_ru"]["tok_per_word"]]
x = range(len(labels))
b1 = ax.bar([i - 0.19 for i in x], kv, 0.36, color=COLORS["kk"], label="Kazakh")
b2 = ax.bar([i + 0.19 for i in x], rv, 0.36, color=COLORS["ru"], label="Russian")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}", ha="center",
                fontsize=9, color="#1f1f1f")
ax.set_xticks(list(x), labels)
ax.legend(frameon=False, fontsize=9)
style(ax, "Qwen2.5 tokens per word", ylabel="tokens / word")
save(fig, "experiments/figures/token_tax.png")
