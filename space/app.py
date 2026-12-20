"""Live demo for Hugging Face Spaces (Gradio): complaint → JSON + polite reply.

The Space contains: app.py, requirements.txt, prompt.py, schema.py (copied from src/).
Space variables (Settings → Variables): BASE_MODEL, ADAPTER (adapter repo id on the Hub), ADAPTER_SUBFOLDER (e.g. lora_r32_s1).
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
SUBFOLDER = os.environ.get("ADAPTER_SUBFOLDER") or None  # e.g. lora_r32_s1 inside the Hub repo

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
if ADAPTER:
    model = PeftModel.from_pretrained(model, ADAPTER, subfolder=SUBFOLDER).merge_and_unload()  # W = W0 + (α/r)·BA, merged once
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
    info = f"{time.time() - t0:.1f} s · {enc['input_ids'].shape[1]} input tokens"
    if obj is None:
        return "Invalid JSON → in a real system this complaint would go to a human operator", raw, info
    labels = {k: normalize(k, obj.get(k)) for k in FIELDS}
    return json.dumps(labels, ensure_ascii=False, indent=1), reply, info


demo = gr.Interface(
    fn=run,
    inputs=gr.Textbox(lines=4, label="Complaint (Kazakh, Russian or mixed)"),
    outputs=[gr.Code(label="JSON", language="json"), gr.Textbox(label="Reply to the customer"), gr.Markdown()],
    examples=[["Домбыра сынып келді, ақшамды қайтарыңыздар"],
              ["Заказ опоздал на три дня, курьер не звонил"],
              ["тапсырыс келмеди уже неделю жду, верните деньги"]],
    title="Marketplace complaints: Qwen2.5 + LoRA",
    description=f"Model: {BASE} {'+ ' + ADAPTER if ADAPTER else '(no adapter)'}. Greedy decoding.",
)
demo.launch()
