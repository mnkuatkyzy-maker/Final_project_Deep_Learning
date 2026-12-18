"""Демо на Streamlit: жалоба → JSON + вежливый ответ, few-shot и LoRA рядом.

Локально (на защите):   streamlit run streamlit_app.py
Адаптер: папка runs/lora_r8_s1 или id на Hugging Face Hub (поле в боковой панели или переменная ADAPTER).
Проверка интерфейса без модели:   DEMO_FAKE=1 streamlit run streamlit_app.py
"""
import contextlib
import glob
import json
import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from prompt import messages, pick_fewshot  # noqa: E402
from schema import FIELDS, load_jsonl, normalize, parse_output  # noqa: E402

FAKE = os.environ.get("DEMO_FAKE") == "1"
EXAMPLES = {
    "kk: сынған домбыра": "Домбыра сынып келді, ақшамды қайтарыңыздар",
    "ru: опоздание": "Заказ опоздал на три дня, курьер даже не позвонил",
    "mixed: телефонное письмо": "тапсырыс келмеди уже неделю жду верните деньги",
    "kk: не тот товар": "Маған басқа түсті көрпе келді, ауыстырып беріңіздерші",
}
LABELS = {"product": "Товар", "problem_type": "Проблема", "customer_request": "Требование", "language": "Язык"}

st.set_page_config(page_title="Жалобы kk/ru: few-shot vs LoRA", page_icon="📦", layout="wide")

with st.sidebar:
    st.header("Модель")
    base = st.text_input("Базовая модель", os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    default_ad = os.environ.get("ADAPTER") or next(iter(sorted(glob.glob("runs/lora_r*_s1"))), "")
    adapter = st.text_input("Адаптер LoRA (папка или id на Hub)", default_ad)
    shots_k = st.slider("Примеров в few-shot", 0, 6, 4)
    seed = st.number_input("Сид few-shot", 1, 3, 1)
    max_new = st.slider("max_new_tokens", 50, 300, 200, 10)
    st.caption("Декодирование greedy (do_sample=False), как в экспериментах.")
    if FAKE:
        st.warning("DEMO_FAKE=1: модель не загружается, ответы ненастоящие")


@st.cache_resource(show_spinner="Загружаю модель…")
def get_model(base, adapter):
    from common import load_model
    return load_model(base, adapter=adapter or None)


@st.cache_resource
def get_train():
    return load_jsonl("synthetic/train.jsonl")


def generate(text, mode):
    """mode: 'lora' — с адаптером, 'fewshot' — тот же model с выключенным адаптером + примеры в промпте."""
    shots = pick_fewshot(get_train(), shots_k, seed) if mode == "fewshot" and shots_k else []
    if FAKE:
        time.sleep(0.4)
        lang = "kk" if any(c in text for c in "әғқңөұүһі") else "ru"
        raw = json.dumps({"product": "musical_instrument" if "домб" in text.lower() else "unspecified",
                          "problem_type": "damaged" if mode == "lora" else "poor_quality",
                          "customer_request": "refund", "language": lang}, ensure_ascii=False)
        raw += "\n" + ("Кешіріңіз! Тапсырысыңызды тексеріп, ақшаңызды қайтарамыз." if lang == "kk"
                       else "Приносим извинения! Проверим заказ и вернём деньги.")
        return raw, 0.4, len(text) // 2, len(shots)
    import torch
    from common import device
    model, tok = get_model(base, adapter)
    prompt = tok.apply_chat_template(messages(text, shots), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(device())
    ctx = model.disable_adapter() if mode == "fewshot" and hasattr(model, "disable_adapter") else contextlib.nullcontext()
    t0 = time.time()
    with torch.no_grad(), ctx:
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    raw = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return raw, time.time() - t0, enc["input_ids"].shape[1], len(shots)


def show(col, title, text, mode):
    with col:
        st.subheader(title)
        with st.spinner("Генерирую…"):
            raw, sec, n_in, n_shots = generate(text, mode)
        obj, reply = parse_output(raw)
        if obj is None:
            st.error("Невалидный JSON → в реальной системе жалоба ушла бы оператору")
        else:
            lines = []
            for k in FIELDS:
                v = normalize(k, obj.get(k))
                lines.append(f"| {LABELS[k]} | `{v}` |" if v != "__invalid__" else f"| {LABELS[k]} | ⚠ `{obj.get(k)}` (нет в схеме) |")
            st.markdown("| Поле | Значение |\n|---|---|\n" + "\n".join(lines))
            st.markdown("**Ответ клиенту**")
            st.info(reply or "(пусто)")
        st.caption(f"{sec:.1f} с · {n_in} токенов на входе · примеров в промпте: {n_shots}")
        with st.expander("Сырой вывод модели"):
            st.code(raw, language="json")


tab_demo, tab_res = st.tabs(["Демо", "Результаты экспериментов"])

with tab_demo:
    st.title("Жалобы на казахском и русском")
    st.write("Модель ≤1.5B определяет **товар, проблему, требование и язык** и пишет вежливый ответ. "
             "Слева — few-shot (без обучения), справа — та же модель с LoRA-адаптером.")
    pick = st.radio("Пример", list(EXAMPLES), horizontal=True)
    text = st.text_area("Жалоба", EXAMPLES[pick], height=110)
    modes = st.multiselect("Что сравнить", ["few-shot", "LoRA"], default=["few-shot", "LoRA"] if adapter or FAKE else ["few-shot"])
    if st.button("Разобрать жалобу", type="primary") and text.strip():
        cols = st.columns(len(modes) or 1)
        for col, m in zip(cols, modes):
            show(col, m, text, "fewshot" if m == "few-shot" else "lora")

with tab_res:
    figs = sorted(glob.glob("experiments/figures/*.png"))
    if not figs:
        st.write("Графиков пока нет: они появятся в `experiments/figures/` после запусков в Kaggle.")
    names = {"token_tax": "Налог на казахский", "learning_curve": "Кривая обучения", "cost": "Цена в тенге",
             "adapter_map": "Карта адаптера"}
    for i in range(0, len(figs), 2):
        cs = st.columns(2)
        for c, f in zip(cs, figs[i:i + 2]):
            key = os.path.splitext(os.path.basename(f))[0]
            c.markdown(f"**{names.get(key, key)}**")
            c.image(f, use_container_width=True)
    for j in sorted(glob.glob("experiments/*.json")):
        with st.expander(os.path.basename(j)):
            st.json(json.load(open(j)))
