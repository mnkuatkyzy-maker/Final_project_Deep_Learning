"""Model loading, device selection, memory measurement, experiment log."""
import csv
import datetime
import os
import platform

# Colab/Kaggle preinstall TensorFlow and JAX; we only use PyTorch, so stop transformers importing them.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
# One GPU only: on Kaggle "T4 x2" the Trainer would otherwise wrap the model in DataParallel,
# which doubles the effective batch (different training setup) and crashes the 4-bit QLoRA model.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch  # noqa: E402

LOG = os.path.join(os.path.dirname(__file__), "..", "experiments", "log.csv")
LOG_COLS = ["time", "kind", "setup", "model", "rank", "seed", "data", "n", "train_time_s", "peak_mem_gb",
            "latency_s", "out", "status", "note", "torch", "transformers", "peft", "device"]


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    return ""  # peak GPU memory is not measured on MPS/CPU


def load_model(name, qlora=False, adapter=None, for_training=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left" if not for_training else "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = device()
    if qlora:
        from transformers import BitsAndBytesConfig
        if dev != "cuda":
            raise SystemExit("QLoRA (bitsandbytes 4-bit) only works on an NVIDIA GPU: run it on Kaggle/Colab.")
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map={"": 0})
    else:
        dtype = torch.float16 if dev in ("cuda", "mps") else torch.float32  # fp16 on Apple GPU: 3 GB instead of 6
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(dev)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model, tok


def log_run(**row):
    import transformers
    try:
        import peft
        peft_v = peft.__version__
    except ImportError:
        peft_v = ""
    row.update(time=datetime.datetime.now().isoformat(timespec="seconds"), torch=torch.__version__,
               transformers=transformers.__version__, peft=peft_v,
               device=f"{device()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()}")
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLS})
