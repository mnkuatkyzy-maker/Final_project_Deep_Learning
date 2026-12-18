"""Живое демо для Hugging Face Spaces (Gradio): жалоба → JSON + вежливый ответ.

В Space лежат: app.py, requirements.txt, prompt.py, schema.py (копия из src/).
Переменные Space (Settings → Variables): BASE_MODEL, ADAPTER (id адаптера на Hub).
"""
import json
import os
import time

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompt import messages
from schema import FIELDS, normalize, parse_output

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "")

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
if ADAPTER:
    model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()  # W = W0 + (α/r)·BA, один раз
model.eval()


def run(text):
    if not text.strip():
        return "", "", ""
    prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
    raw = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    obj, reply = parse_output(raw)
    info = f"{time.time() - t0:.1f} с · {enc['input_ids'].shape[1]} токенов на входе"
    if obj is None:
        return "Невалидный JSON → в реальной системе жалоба ушла бы оператору", raw, info
    labels = {k: normalize(k, obj.get(k)) for k in FIELDS}
    return json.dumps(labels, ensure_ascii=False, indent=1), reply, info


demo = gr.Interface(
    fn=run,
    inputs=gr.Textbox(lines=4, label="Жалоба (казахский, русский или смесь)"),
    outputs=[gr.Code(label="JSON", language="json"), gr.Textbox(label="Ответ клиенту"), gr.Markdown()],
    examples=[["Домбыра сынып келді, ақшамды қайтарыңыздар"],
              ["Заказ опоздал на три дня, курьер не звонил"],
              ["тапсырыс келмеди уже неделю жду, верните деньги"]],
    title="Жалобы маркетплейса: Qwen2.5 + LoRA",
    description=f"Модель: {BASE} {'+ ' + ADAPTER if ADAPTER else '(без адаптера)'}. Greedy decoding.",
)
demo.launch()
