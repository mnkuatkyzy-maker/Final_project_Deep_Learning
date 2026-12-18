"""Допустимые значения полей, нормализация и разбор ответа модели.

Эти правила фиксируются ДО обучения и одинаково применяются ко всем
сетапам (few-shot, LoRA, QLoRA). См. labeling_rules.md.
"""
import csv
import json
import re

FIELDS = ["product", "problem_type", "customer_request", "language"]

ALLOWED = {
    "product": ["groceries", "home_textile", "kitchenware", "musical_instrument", "clothing_shoes",
                "electronics", "cosmetics", "kids_goods", "books", "other_goods", "unspecified"],
    "problem_type": ["damaged", "poor_quality", "wrong_item", "missing_item", "late", "other"],
    "customer_request": ["refund", "replacement", "redelivery", "compensation", "none"],
    "language": ["kk", "ru", "mixed"],
}

# Синонимы, которые модель может выдать вместо канонического значения.
SYNONYMS = {
    "product": {"food": "groceries", "grocery": "groceries", "textile": "home_textile", "bedding": "home_textile",
                "dishes": "kitchenware", "instrument": "musical_instrument", "music": "musical_instrument",
                "clothes": "clothing_shoes", "clothing": "clothing_shoes", "shoes": "clothing_shoes",
                "electronic": "electronics", "beauty": "cosmetics", "kids": "kids_goods", "toys": "kids_goods", "book": "books",
                "unknown": "unspecified", "none": "unspecified", "other": "other_goods", "decor": "other_goods", "parcel": "unspecified"},
    "problem_type": {"broken": "damaged", "defect": "damaged", "quality": "poor_quality", "bad_quality": "poor_quality",
                     "wrong": "wrong_item", "missing": "missing_item", "lost": "missing_item", "delay": "late",
                     "delayed": "late"},
    "customer_request": {"return": "refund", "money_back": "refund", "exchange": "replacement", "replace": "replacement",
                         "delivery": "redelivery", "deliver": "redelivery", "discount": "compensation",
                         "bonus": "compensation", "no_request": "none", "null": "none", "": "none"},
    "language": {"kz": "kk", "kaz": "kk", "kazakh": "kk", "russian": "ru", "rus": "ru", "mix": "mixed",
                 "kk_ru": "mixed", "ru_kk": "mixed"},
}

INVALID = "__invalid__"


def normalize(field, value):
    """Нижний регистр, пробелы и дефисы в '_', синонимы; всё вне списка -> INVALID."""
    if value is None:
        value = "null"
    v = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    v = SYNONYMS.get(field, {}).get(v, v)
    return v if v in ALLOWED[field] else INVALID


def parse_output(text):
    """Ищет первый JSON-объект в ответе модели.

    Возвращает (dict | None, reply): dict = None, если валидного JSON-объекта нет
    (такой ответ получает 0 по всем четырём полям). reply = текст после JSON.
    """
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, end = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            reply = obj.get("reply") if isinstance(obj.get("reply"), str) else text[end:].strip()
            return obj, reply
    return None, ""


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold(path):
    """Эталон: .jsonl (синтетика) или .csv (размеченный вручную test)."""
    if str(path).endswith(".csv"):
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = load_jsonl(path)
    for r in rows:
        for k in FIELDS:
            if not r.get(k):
                raise ValueError(f"{path}: у {r.get('id')} не размечено поле {k}")
            if r[k] not in ALLOWED[k]:
                raise ValueError(f"{path}: у {r.get('id')} недопустимое {k}={r[k]!r}")
    return rows
