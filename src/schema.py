"""Allowed field values, normalization and parsing of the model output.

These rules are fixed BEFORE training and applied the same way to all
setups (few-shot, LoRA, QLoRA). See labeling_rules.md.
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

# Synonyms the model may output instead of the canonical value.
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
    """Lowercase, spaces and hyphens to '_', synonyms; anything outside the list -> INVALID."""
    if value is None:
        value = "null"
    v = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    v = SYNONYMS.get(field, {}).get(v, v)
    return v if v in ALLOWED[field] else INVALID


def parse_output(text):
    """Finds the first JSON object in the model output.

    Returns (dict | None, reply): dict is None if there is no valid JSON object
    (such an answer scores 0 on all four fields). reply = the text after the JSON.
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
    """Gold labels: .jsonl (synthetic) or .csv (hand-labeled test)."""
    if str(path).endswith(".csv"):
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = load_jsonl(path)
    for r in rows:
        for k in FIELDS:
            if not r.get(k):
                raise ValueError(f"{path}: id {r.get('id')} has no label for field {k}")
            if r[k] not in ALLOWED[k]:
                raise ValueError(f"{path}: id {r.get('id')} has an invalid {k}={r[k]!r}")
    return rows
