"""Streamlit demo: complaint → JSON + polite reply, few-shot and LoRA side by side.

Locally (at the defense):   streamlit run streamlit_app.py
Adapter: the runs/lora_r32_s1 folder (main setup) or a Hugging Face Hub id (sidebar field or the ADAPTER variable).
Check the UI without a model:   DEMO_FAKE=1 streamlit run streamlit_app.py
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
    "kk: broken dombra": "Домбыра сынып келді, ақшамды қайтарыңыздар",
    "ru: late delivery": "Заказ опоздал на три дня, курьер даже не позвонил",
    "mixed: phone-style typing": "тапсырыс келмеди уже неделю жду верните деньги",
    "kk: wrong item": "Маған басқа түсті көрпе келді, ауыстырып беріңіздерші",
}
LABELS = {"product": "Product", "problem_type": "Problem", "customer_request": "Request", "language": "Language"}

st.set_page_config(page_title="kk/ru complaints: few-shot vs LoRA", page_icon="📦", layout="wide")

with st.sidebar:
    st.header("Model")
    base = st.text_input("Base model", os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    # the main adapter (full train, r=32); learning-curve adapters (runs/lora_r32_n*_s1) are not used here
    found = [p for p in ("runs/lora_r32_s1", "runs/lora_r8_s1") if os.path.isdir(p)]
    default_ad = os.environ.get("ADAPTER") or (found[0] if found else "")
    adapter = st.text_input("LoRA adapter (folder or Hub id)", default_ad)
    shots_k = st.slider("Few-shot examples", 0, 6, 4)
    seed = st.number_input("Few-shot seed", 1, 3, 1)
    max_new = st.slider("max_new_tokens", 50, 300, 200, 10)
    st.caption("Greedy decoding (do_sample=False), as in the experiments.")
    if FAKE:
        st.warning("DEMO_FAKE=1: no model is loaded, the answers are fake")


@st.cache_resource(show_spinner="Loading the model…")
def get_model(base, adapter):
    from common import load_model
    return load_model(base, adapter=adapter or None)


@st.cache_resource
def get_train():
    return load_jsonl("synthetic/train.jsonl")


def generate(text, mode):
    """mode: 'lora' = with the adapter, 'fewshot' = the same model with the adapter disabled + examples in the prompt."""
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
        with st.spinner("Generating…"):
            raw, sec, n_in, n_shots = generate(text, mode)
        obj, reply = parse_output(raw)
        if obj is None:
            st.error("Invalid JSON → in a real system this complaint would go to a human operator")
        else:
            lines = []
            for k in FIELDS:
                v = normalize(k, obj.get(k))
                lines.append(f"| {LABELS[k]} | `{v}` |" if v != "__invalid__" else f"| {LABELS[k]} | ⚠ `{obj.get(k)}` (not in the schema) |")
            st.markdown("| Field | Value |\n|---|---|\n" + "\n".join(lines))
            st.markdown("**Reply to the customer**")
            st.info(reply or "(empty)")
        st.caption(f"{sec:.1f} s · {n_in} input tokens · examples in prompt: {n_shots}")
        with st.expander("Raw model output"):
            st.code(raw, language="json")


tab_demo, tab_res = st.tabs(["Demo", "Experiment results"])

with tab_demo:
    st.title("Complaints in Kazakh and Russian")
    st.write("A ≤1.5B model identifies the **product, problem, request and language** and writes a polite reply. "
             "Left: few-shot (no training); right: the same model with a LoRA adapter.")
    pick = st.radio("Example", list(EXAMPLES), horizontal=True)
    text = st.text_area("Complaint", EXAMPLES[pick], height=110)
    modes = st.multiselect("Compare", ["few-shot", "LoRA"], default=["few-shot", "LoRA"] if adapter or FAKE else ["few-shot"])
    if st.button("Analyze complaint", type="primary") and text.strip():
        cols = st.columns(len(modes) or 1)
        for col, m in zip(cols, modes):
            show(col, m, text, "fewshot" if m == "few-shot" else "lora")

with tab_res:
    figs = sorted(glob.glob("experiments/figures/*.png"))
    if not figs:
        st.write("No figures yet: they will appear in `experiments/figures/` after the Kaggle/Colab runs.")
    names = {"token_tax": "Kazakh token tax", "learning_curve": "Learning curve", "cost": "Cost in tenge",
             "adapter_map": "Adapter map"}
    for i in range(0, len(figs), 2):
        cs = st.columns(2)
        for c, f in zip(cs, figs[i:i + 2]):
            key = os.path.splitext(os.path.basename(f))[0]
            c.markdown(f"**{names.get(key, key)}**")
            c.image(f, width="stretch")
    for j in sorted(glob.glob("experiments/*.json")):
        with st.expander(os.path.basename(j)):
            st.json(json.load(open(j)))
