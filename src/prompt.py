"""Prompt and answer format. The same for all setups."""
import json
import random

from schema import ALLOWED, FIELDS

SYSTEM = (
    "You analyse customer complaints written in Kazakh, Russian or a mix of both.\n"
    "Answer in exactly this format:\n"
    "line 1: a JSON object with keys product, problem_type, customer_request, language;\n"
    "line 2: a short polite reply to the customer in the language of the complaint.\n"
    f"product: one of {', '.join(ALLOWED['product'])}.\n"
    f"problem_type: one of {', '.join(ALLOWED['problem_type'])}.\n"
    f"customer_request: one of {', '.join(ALLOWED['customer_request'])} (none = no explicit request).\n"
    f"language: one of {', '.join(ALLOWED['language'])}.\n"
    "Do not invent order numbers, dates, amounts or promises that are not in the complaint."
)


def user_msg(text):
    return f"Complaint:\n{text}"


def target(ex):
    """Target answer: one-line JSON, then the polite reply."""
    labels = {k: ex[k] for k in FIELDS}
    return json.dumps(labels, ensure_ascii=False) + "\n" + ex["reply"]


def pick_fewshot(train, k, seed):
    """k examples from train; different seeds = different example sets (3 few-shot seeds).
    Prefers different problem_types and different languages."""
    r = random.Random(seed)
    pool = train[:]
    r.shuffle(pool)
    chosen, used = [], set()
    for ex in pool:
        key = (ex["problem_type"], ex["language"])
        if ex["problem_type"] in {c["problem_type"] for c in chosen} or key in used:
            continue
        chosen.append(ex)
        used.add(key)
        if len(chosen) == k:
            break
    return chosen


def messages(text, fewshot=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot:
        msgs.append({"role": "user", "content": user_msg(ex["text"])})
        msgs.append({"role": "assistant", "content": target(ex)})
    msgs.append({"role": "user", "content": user_msg(text)})
    return msgs
