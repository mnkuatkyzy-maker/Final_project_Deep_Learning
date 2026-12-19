"""LoRA / QLoRA training.

Example:
  python src/train_lora.py --rank 8 --seed 1
  python src/train_lora.py --rank 8 --seed 1 --qlora
Loss: next-token cross-entropy on the answer tokens only
(prompt tokens get label -100 and are excluded from the loss).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import device, load_model, log_run, peak_gb, reset_peak  # noqa: E402
from prompt import messages, target  # noqa: E402
from schema import load_jsonl  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--train", default="synthetic/train.jsonl")
p.add_argument("--rank", type=int, default=8)
p.add_argument("--alpha", type=int, default=None, help="defaults to 2*rank")
p.add_argument("--qlora", action="store_true")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--bs", type=int, default=4)
p.add_argument("--grad_accum", type=int, default=4)
p.add_argument("--max_len", type=int, default=512)
p.add_argument("--max_steps", type=int, default=-1, help="for a smoke test")
p.add_argument("--limit", type=int, default=0, help="use only the first N examples (smoke test)")
p.add_argument("--n_train", type=int, default=0, help="learning curve: N random examples from train (the sample depends on the seed)")
p.add_argument("--out", default=None)
p.add_argument("--note", default="")
a = p.parse_args()

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import Trainer, TrainingArguments, set_seed  # noqa: E402

set_seed(a.seed)
setup = "qlora" if a.qlora else "lora"
out = a.out or f"runs/{setup}_r{a.rank}{f'_n{a.n_train}' if a.n_train else ''}_s{a.seed}"
model, tok = load_model(a.model, qlora=a.qlora, for_training=True)
if a.qlora:
    # Gradient checkpointing saves memory; the non-reentrant version works when the frozen 4-bit inputs need no grad.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()  # make embedding outputs require grad so the checkpointed graph reaches LoRA
cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=0.05, bias="none",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

rows = load_jsonl(a.train)
if a.limit:
    rows = rows[:a.limit]
if a.n_train:
    import random
    rows = random.Random(a.seed).sample(rows, a.n_train)


def encode(ex):
    prompt = tok.apply_chat_template(messages(ex["text"]), tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target(ex) + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + t_ids)[:a.max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:a.max_len]
    return {"input_ids": ids, "labels": labels}


data = [encode(ex) for ex in rows]


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
    }


args = TrainingArguments(output_dir=out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
                         num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr,
                         lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5, save_strategy="no",
                         fp16=device() == "cuda", seed=a.seed, report_to=[], remove_unused_columns=False)
reset_peak()
t0 = time.time()
status = "ok"
try:
    Trainer(model=model, args=args, train_dataset=data, data_collator=collate).train()
except Exception as e:  # failed runs are logged too
    status = f"failed: {type(e).__name__}: {e}"[:200]
    raise
finally:
    log_run(kind="train", setup=setup, model=a.model, rank=a.rank, seed=a.seed, data=a.train, n=len(data),
            train_time_s=round(time.time() - t0, 1), peak_mem_gb=peak_gb(), out=out, status=status,
            note=f"trainable={trainable} {a.note}".strip())
model.save_pretrained(out)
tok.save_pretrained(out)
print("saved", out)
