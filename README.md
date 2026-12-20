# DSSC5113 Final Project, Option C: Customer Complaints in Kazakh and Russian

Repository: https://github.com/mnkuatkyzy-maker/Final_project_Deep_Learning

**Research question:** what is the cheapest way to adapt a small LLM (≤1.5B parameters, Qwen2.5-1.5B-Instruct) to customer complaints written in Kazakh, Russian, or a mix of both?

**Hypothesis.** LoRA fine-tuning on synthetic complaints will beat the few-shot baseline on the real test set by at least 10 points of field accuracy (the 95% CI of LoRA − few-shot will be above 0), because few-shot sees only 4 examples and does not learn the label rules. QLoRA will reach accuracy within 3 points of LoRA while using less peak GPU memory, but will be slower per request. All setups will score lower on Kazakh and mixed complaints than on Russian ones, and LoRA will over-predict explicit customer requests because they are much more frequent in the synthetic training data than in real complaints.

We compare three approaches:

| Setup | What changes | Seeds |
|---|---|---|
| Few-shot | nothing is trained; 4 labeled examples in the prompt | 3 (different example sets) |
| LoRA | low-rank adapters on q/k/v/o, rank chosen on val (8 vs 32) | 3 |
| QLoRA | same adapters on a 4-bit NF4 base model | 3 |

For each complaint the model outputs a JSON object with `product`, `problem_type`, `customer_request`, `language`, followed by a polite reply to the customer.

**Main metric:** exact-match accuracy averaged over the 4 fields. Invalid JSON scores 0 on all fields. Setups are compared with a **paired bootstrap 95% CI** (10,000 resamples) on the same test complaints.

## Results on the test set (161 real complaints, 3 seeds, R = 32)

Hardware: Kaggle, one Tesla T4 (16 GB) per run, Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.6, peft 0.21.2 (all versions: `requirements_frozen.txt`). Every number below can be recomputed from the files in `predictions/` and `experiments/log.csv` without a GPU (commands in [Reproduce every number](#reproduce-every-number)).

| Setup | field_acc (mean ± std) | valid JSON | auto hallucination | kk / ru / mixed | latency per complaint | peak memory, inference | training |
|---|---|---|---|---|---|---|---|
| Few-shot | 0.291 ± 0.015 | 0.998 | 0.30 | 0.10 / 0.45 / 0.08 | 4.5 s | 3.2 GB | none |
| LoRA r=32 | **0.505 ± 0.021** | 1.000 | 0.002 | 0.44 / 0.56 / 0.41 | 7.7 s | 3.0 GB | 226 s, 10.5 GB |
| QLoRA r=32 | 0.500 ± 0.004 | 1.000 | 0.002 | 0.44 / 0.57 / 0.29 | 10.7 s | 1.2 GB | 374 s, 5.4 GB |
| Majority class (same label for every complaint) | 0.559 | – | – | – | – | – | – |

LoRA per field: product 0.40, problem_type 0.44, customer_request 0.30, language 0.87.

Paired bootstrap (10,000 resamples, per-complaint scores averaged over the 3 seeds):

| Comparison | Difference | 95% CI |
|---|---|---|
| LoRA − few-shot | **+0.214** | [+0.177, +0.252] |
| QLoRA − few-shot | +0.209 | [+0.174, +0.244] |
| QLoRA − LoRA | −0.005 | [−0.030, +0.020] |
| LoRA − majority class | **−0.054** | [−0.100, −0.007] |
| QLoRA − majority class | −0.059 | [−0.104, −0.014] |

**Hypothesis check.**

| Part of the hypothesis | Result | Verdict |
|---|---|---|
| LoRA beats few-shot by ≥ 10 points, CI above 0 | +21.4 points, CI [+17.7, +25.2] | confirmed |
| QLoRA within 3 points of LoRA | −0.5 points, CI [−3.0, +2.0]; the lower bound is exactly at the threshold | confirmed, borderline |
| QLoRA uses less memory but is slower | training 5.4 vs 10.5 GB, inference 1.2 vs 3.0 GB; 10.7 vs 7.7 s per complaint | confirmed |
| Kazakh and mixed complaints score lower than Russian | true for all three setups (table above) | confirmed |
| LoRA over-predicts explicit requests | LoRA (seed 1) predicts a request in 123 of 161 complaints; only 6 complaints contain one | confirmed |

**Negative result: LoRA does not beat a trivial baseline.** Predicting `groceries / poor_quality / none / ru` for every complaint scores 0.559, which is significantly above LoRA (−5.4 points, CI [−10.0, −0.7]). The reason is `customer_request`: an explicit request appears in 65% of the synthetic training complaints but in only 4% of the real test complaints, so the trivial `none` gets 0.96 on that field while LoRA gets 0.30. The majority labels are counted on the test set itself, so this baseline is optimistic, but the gap shows that the synthetic label distribution, not the model size, limits the result. Without `customer_request` (3 fields) the order is LoRA 0.571 > QLoRA 0.541 > majority 0.424 > few-shot 0.350; LoRA − majority = +0.147, CI [+0.088, +0.209].

**Main error patterns** (from `experiments/errors_lora_s1.csv` and the saved predictions):
- Few-shot copies labels from its 4 prompt examples (seed 1): it predicts `language = ru` for 153 of 161 complaints, `electronics` (absent from the test set) for 101 and `wrong_item` for 83. Some replies are in the wrong language or are not text at all.
- LoRA falls back to `product = unspecified` (78–96 predictions per seed vs 36 in the labels) and writes template replies that promise a refund the customer did not ask for.
- On mixed complaints QLoRA is 12 points below LoRA (0.29 vs 0.41), but there are only 13 such complaints.
- **Manual error analysis** (30 LoRA seed-1 errors: kk 12, ru 12, mixed 6; `experiments/errors_review.csv`, column `category`):

  | Cause | kk | ru | mixed | all |
  |---|---|---|---|---|
  | `implicit_product`: product not named, has to be inferred from the shop or context | 5 | 5 | 2 | 12 |
  | `kk_language`: a Kazakh word or phrase not understood (домбыра, көрпе, матырас) | 5 | 0 | 2 | 7 |
  | `several_problems`: several complaints in one text, a secondary one chosen | 0 | 4 | 0 | 4 |
  | `ambiguous_label`: the gold label itself is debatable | 1 | 3 | 0 | 4 |
  | `not_in_synthetic`: a complaint type absent from the synthetic data (platform limits, extra fees) | 1 | 0 | 1 | 2 |
  | `other` | 0 | 0 | 1 | 1 |

  Kazakh errors come from vocabulary and short texts without context; Russian errors from long reviews with several problems. Across all 30, the model also tends to add a request the customer never made (refund, replacement, compensation) and to call quality problems `damaged`, the same shift as in the label counts above. 4 of 30 errors are on debatable gold labels; the test labels were not changed.
- **Manual hallucination check** (point 4 of the rubric; the same 30 random test complaints for every setup, seed 1; `experiments/hallucination_review.csv`). Rule: 1 if the reply states a fact not in the complaint, names the wrong problem, or promises an action the customer did not ask for; a conditional offer ("if you want a refund, tell us") or an on-topic offer is 0.

  | Setup | all | kk | ru | mixed |
  |---|---|---|---|---|
  | Few-shot | 19/30 | 8/8 | 10/18 | 1/4 |
  | LoRA | 18/30 | 4/8 | 12/18 | 2/4 |
  | QLoRA | 17/30 | 7/8 | 9/18 | 1/4 |

  The automatic check (0.30 vs 0.002) underestimates the problem for the fine-tuned models: their replies are fluent and in the right language, but more than half still name the wrong problem or promise a refund or replacement nobody asked for. They copy the synthetic reply templates, where a request is present in 65% of examples. Few-shot invents in a different way: made-up facts ("we checked your order", "you forgot two batteries") and broken Kazakh. With 30 replies per setup the differences between the three setups are within noise (95% CI for 18/30 is about ±0.18).

**Adapter weights:** https://huggingface.co/mnkuatkyzy/dssc5113-kk-ru-complaints-lora (LoRA and QLoRA, r=32, seeds 1–3, one subfolder each):

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "mnkuatkyzy/dssc5113-kk-ru-complaints-lora", subfolder="lora_r32_s1")
```

## Rank choice (on val)

LoRA r=8 vs r=32, seed 1, 120 synthetic val complaints: field accuracy 0.548 vs 0.613, paired bootstrap 95% CI of r32 − r8 = [+0.035, +0.094]. Training time and peak memory were almost the same (≈230 s, ≈10.5 GB on a T4), so **R = 32** is the main setup. The r=8 runs (3 seeds, LoRA and QLoRA) are kept as a rank ablation.

## Test set (frozen before training)

- `data/test_labeled.csv`: **161 real complaints, labeled by hand** by the author, with notes on ambiguous cases.
- The SHA-256 of the file is recorded in `data/TEST_FROZEN.md`. The file was pushed before any training and has not been changed since. Check with `shasum -a 256 data/test_labeled.csv`.
- Languages: ru 89, kk 59, mixed 13.
- Sources: Kaspi product and seller reviews 77, Arbuz (Google Play) 49, Jańa Post 13, Kazpost 10, Kaspi app 4, Post.kz 3, Wildberries 3, Ozon 2.
- Personal data (names, phones, e-mails, user handles, order numbers, seller names) was replaced with tags such as `[SELLER]` by `scripts/build.py`. Raw scraped files are **not** published because they contain seller names before cleaning.

Label distribution:

| Field | Counts |
|---|---|
| `problem_type` | poor_quality 67, late 27, other 24, missing_item 18, damaged 16, wrong_item 9 |
| `product` | groceries 49, unspecified 36, musical_instrument 33, home_textile 27, kitchenware 7, other_goods 4, books 3, clothing_shoes 2 |
| `customer_request` | none 155, refund 5, redelivery 1 |
| `language` | ru 89, kk 59, mixed 13 |

**Known limitations of the test set:**
- `customer_request` is almost always `none` (96%), so a model that always predicts `none` already scores 0.96 on that field. We therefore also report accuracy on the other three fields separately.
- Many Kazakh complaints are about dombra quality, so `poor_quality` dominates and `wrong_item` is rare.

## Labeling scheme

Full rules and ambiguous cases are in [`labeling_rules.md`](labeling_rules.md). The same rules are used for test and train.

- `product`: groceries / home_textile / kitchenware / musical_instrument / clothing_shoes / electronics / cosmetics / kids_goods / books / other_goods / unspecified
- `problem_type`: damaged / poor_quality / wrong_item / missing_item / late / other
- `customer_request`: refund / replacement / redelivery / compensation / none. Only an **explicit** request counts.
- `language`: kk / ru / mixed. `mixed` means at least one full phrase in each language. A single Russian word such as «заказ» inside Kazakh text is still `kk`.

Examples of ambiguous cases from the test set:

| id | Complaint (shortened) | Label | Why |
|---|---|---|---|
| 37 | «мне не доставили заказ… не предупредили» | late | not delivered, but nobody said it was lost |
| 142 | «Потеряли посылку» | missing_item | explicitly lost |
| 110 | «…бірақ детский болып шықты» | wrong_item | a kids' dombra came instead of an adult one |
| 116 | strings broke; «думаю дошлет новые струны» | damaged, none | the customer only guesses, no explicit request |
| 63 | «Не очень, не советую. Асты жабысып қала береді…» | mixed | a full phrase in each language |

## Train / val (synthetic)

- `synthetic/train.jsonl` (600) and `synthetic/val.jsonl` (120), marked `synthetic=1`, generated by `scripts/gen_synthetic.py` from templates.
- Balanced: 100 / 20 examples per `problem_type`. Languages: train kk 290, ru 200, mixed 110; val kk 55, ru 40, mixed 25.
- Noise to look like real reviews: Kazakh written without Kazakh letters, «заказ»/«товар» inside Kazakh text, lowercase, emoji, missing final punctuation.
- Val uses **held-out phrase variants**, so it never repeats train text verbatim. All decisions (rank, epochs) are made on val only.
- No train source overlaps with the test sources.
- Limitation: synthetic texts are shorter and cleaner than real ones. The synthetic → real gap is one of the findings we report.

## Code

| File | Purpose |
|---|---|
| `src/schema.py` | allowed values, normalization, parsing JSON from model output |
| `src/prompt.py` | system prompt, target format, seeded few-shot example selection |
| `src/train_lora.py` | LoRA / QLoRA (`--qlora`) training; loss only on answer tokens (prompt masked with -100) |
| `src/predict.py` | greedy generation; saves predictions and latency to `predictions/` |
| `src/evaluate.py` | metrics from saved predictions, mean±std over seeds, paired bootstrap, error export, `--fields` for a subset of fields |
| `src/baseline.py` | majority-class baseline (the same label for every complaint) |
| `src/demo.py` | one-command demo on a new complaint |
| `src/token_tax.py` | tokens per word, Kazakh vs Russian |
| `src/learning_curve.py` | LoRA accuracy vs number of training examples, against few-shot |
| `src/cost.py` | cost in tenge: one-off cost + cost per 1,000 complaints, break-even point |
| `src/perturb.py` | "phone-style" noisy copy of the test set for robustness |
| `src/adapter_map.py` | heatmap of ‖ΔW‖ per layer and per q/k/v/o matrix |
| `run_kaggle.ipynb` | the full run order for Kaggle / Colab (T4 GPU) |
| `experiments/log.csv` | log of every run, including failed ones (written automatically) |
| `predictions/` | raw output of every run on val and test; all reported numbers are computed from these files |
| `streamlit_app.py`, `space/` | demos (Streamlit locally, Gradio on Hugging Face Spaces) |
| `labeler.html` | offline page used for manual labeling |
| `scripts/build.py`, `scripts/gen_synthetic.py` | test set cleaning and synthetic data generation |

## How to run

Open `run_kaggle.ipynb` on Kaggle (GPU T4) and run the cells in order. All choices (rank, epochs) were made on val; the test set was evaluated **once**, in section 5. A full rerun from scratch takes about 11 GPU-hours (1.4 h training, 9.8 h generation, mostly because of 3 seeds and the learning curve).

## Reproduce every number

No GPU and no model are needed: every command reads the saved predictions and takes about a second.

```bash
pip install -r requirements.txt
G=data/test_labeled.csv

# Main table: mean ± std over seeds (field_acc, valid JSON, hallucination, per field, per language, latency)
python src/evaluate.py --gold $G --pred predictions/test_labeled_fewshot_s*.jsonl
python src/evaluate.py --gold $G --pred predictions/test_labeled_lora_*.jsonl
python src/evaluate.py --gold $G --pred predictions/test_labeled_qlora_*.jsonl

# Paired bootstrap
python src/evaluate.py --gold $G --compare predictions/test_labeled_lora_*.jsonl  --against predictions/test_labeled_fewshot_s*.jsonl
python src/evaluate.py --gold $G --compare predictions/test_labeled_qlora_*.jsonl --against predictions/test_labeled_fewshot_s*.jsonl
python src/evaluate.py --gold $G --compare predictions/test_labeled_qlora_*.jsonl --against predictions/test_labeled_lora_*.jsonl

# Majority-class baseline and the 3-field accuracy (without customer_request)
python src/baseline.py --gold $G --out predictions/test_labeled_majority.jsonl
python src/evaluate.py --gold $G --compare predictions/test_labeled_lora_*.jsonl --against predictions/test_labeled_majority.jsonl
python src/evaluate.py --gold $G --pred predictions/test_labeled_lora_*.jsonl --fields product problem_type language

# Robustness: rebuild the noisy test set (deterministic) and compare noisy vs clean
python src/perturb.py --src $G --out data/test_noisy.csv
python src/evaluate.py --gold data/test_noisy.csv --compare predictions/test_noisy_lora_*.jsonl --against predictions/test_labeled_lora_*.jsonl
python src/evaluate.py --gold data/test_noisy.csv --compare predictions/test_noisy_fewshot_s*.jsonl --against predictions/test_labeled_fewshot_s*.jsonl

# Rank choice on val (r32 vs r8, seed 1) and the learning curve
python src/evaluate.py --gold synthetic/val.jsonl --compare predictions/val_lora_lora_r32_s1_s1.jsonl --against predictions/val_lora_lora_r8_s1_s1.jsonl
python src/learning_curve.py --gold synthetic/val.jsonl --rank 32

# Cost (prices are assumptions, see below) and the per-error table
python src/cost.py --data test_labeled --rank 32 --gpu_usd_hour 0.35 --usd_kzt 520 --acc fewshot=0.291 lora=0.505 qlora=0.500
python src/evaluate.py --gold $G --pred predictions/test_labeled_lora_lora_r32_s1_s1.jsonl --errors experiments/errors_lora_s1.csv
```

The adapter map needs the adapter folders: download them from the Hugging Face link above into `runs/`, then run `python src/adapter_map.py runs/lora_r32_s1 runs/qlora_r32_s1`.

## Additional experiments

The main question is which adaptation is **cheapest** at sufficient quality. Each experiment looks at cost from a different side. Figures are in `experiments/figures/`.

1. **Kazakh token tax** (`token_tax.py`, `token_tax.png`):
   - The same meaning in Kazakh takes **1.81× more tokens** than in Russian (277 vs 153 tokens on 12 parallel sentences).
   - On real test complaints: 4.21 tokens per word in Kazakh vs 2.27 in Russian.
   - Consequences: Kazakh complaints are slower and more expensive, less text fits into the 512-token window, and a few-shot prompt with Kazakh examples is especially long.
2. **Learning curve** (`learning_curve.py`, `learning_curve.png`, val only): LoRA r=32 trained on random subsets of train, 2 seeds per point (the 600-example point is the full-train run, 1 seed).

   | Training examples | 50 | 100 | 200 | 400 | 600 |
   |---|---|---|---|---|---|
   | field_acc on val | 0.50 | 0.49 | 0.57 | 0.58 | 0.61 |
   | training time | 19 s | 40 s | 80 s | 159 s | 226 s |

   Few-shot scores 0.42 on val, so **50 synthetic examples and 19 s of training already beat it by 8 points**. The difference between 50 and 100 is within the seed spread (about ±0.02); the curve has not flattened at 600, so more data would probably still help. Val is synthetic and close to train, so the absolute numbers are higher than on the real test set (0.61 vs 0.505).
3. **Cost in tenge** (`cost.py`, `cost.png`). Assumed prices: T4 GPU $0.35/hour, 520 ₸/$ (≈182 ₸ per GPU-hour), 2,500 ₸ per human hour; 0.5 h of human work to write the few-shot prompt, 4 h to build the synthetic data for LoRA/QLoRA.

   | Setup | one-off cost | per 1,000 complaints | complaints per GPU-hour |
   |---|---|---|---|
   | Few-shot | 1,250 ₸ | 228 ₸ | 797 |
   | LoRA | 10,011 ₸ | 391 ₸ | 466 |
   | QLoRA | 10,019 ₸ | 541 ₸ | 336 |

   `cost.py` prints 11.07 GB as LoRA training memory: it takes the maximum over all r=32 LoRA runs in the log, including an early run that used both GPUs by mistake. The three single-GPU runs peak at ≈10.5 GB, the value in the main table.

   GPU training itself costs only about 11–19 ₸; the one-off cost is almost all human time. There is **no break-even point**: few-shot is cheaper for every complaint even though its prompt is about 5× longer (≈1,080 vs ≈210 input tokens). Likely reasons: the outputs have the same length in characters, but LoRA answers Kazakh complaints in Kazakh (≈1.8× more tokens, see the token tax) while few-shot answers almost everything in Russian; the unmerged adapter adds extra matrix products at every generated token; QLoRA also dequantizes the 4-bit weights at every step. LoRA is still the better choice per correct answer, since few-shot is 21 points less accurate.
4. **Robustness** (`perturb.py`): the same test set without Kazakh letters, in lowercase and without punctuation, the way people type on a phone. Run once, after the main test evaluation.

   | Setup | clean | noisy | noisy − clean, 95% CI |
   |---|---|---|---|
   | Few-shot | 0.291 | 0.272 | −1.9 points [−3.4, −0.4] |
   | LoRA | 0.505 | 0.447 | **−5.8 points** [−8.5, −3.2] |

   LoRA loses more, mostly on `product` (0.40 → 0.30) and on mixed complaints (0.41 → 0.21), although part of the synthetic train data was already written without Kazakh letters. It is still 16 points above clean few-shot.
5. **Adapter map** (`adapter_map.py`, `adapter_map.png`): ‖ΔW‖ = (α/r)·‖BA‖ for every layer and matrix. The largest updates are in `o_proj` (mean 0.70) and `q_proj` (0.61); `k_proj` and `v_proj` change less (0.24 and 0.26). Most of this gap is a size effect: with grouped-query attention the k/v matrices are 6× smaller. Per element (‖ΔW‖ / √(number of entries), seed 1) the four matrices are close: o 0.46, v 0.42, q 0.40, k 0.38 (×10⁻³), so only `o_proj`, which writes the attention output back into the residual stream, stands out slightly. Upper layers change more than lower ones (0.50 vs 0.40), most of all layers 21–26. LoRA and QLoRA maps are almost identical, so 4-bit quantization of the base model does not change where the adapter learns.
6. **Demo** (`streamlit_app.py`): runs on a laptop and shows few-shot and LoRA answers side by side from one model, switching with `disable_adapter()`. The second tab shows all figures. On an 8 GB Apple M2 the model loads in fp16 on the GPU (MPS) in about a minute and answers in 6–13 s. Outputs on a Mac can differ slightly from the T4 runs; all reported numbers come from Kaggle.

       pip install -r requirements_demo.txt
       streamlit run streamlit_app.py
       DEMO_FAKE=1 streamlit run streamlit_app.py   # UI check without loading the model

## Hallucination rubric

A reply counts as a hallucination if at least one of these holds:
1. it contains a number (order id, date, amount, deadline) that is not in the complaint;
2. it is not in the language of the complaint (for `mixed`, either language is fine);
3. it is empty or the JSON is invalid;
4. (manual check) it promises a specific action or fact that is not in the complaint («the money will be back tomorrow», «the courier is on the way»), or names the wrong problem.

Points 1–3 are computed by `evaluate.py`. Point 4 is checked by hand on a random sample of 30 replies per setup.

## Status

- [x] Test set collected, labeled by hand and frozen (161 complaints)
- [x] Synthetic train / val
- [x] Code for training, prediction, evaluation and extra experiments
- [x] Val runs on Kaggle (few-shot, LoRA, QLoRA × 3 seeds; rank chosen)
- [x] Test runs (once, at the end), robustness, cost, learning curve, adapter map
- [x] Adapter weights on Hugging Face Hub
- [x] Manual error analysis and manual hallucination check
- [x] Report: [`report/report.pdf`](report/report.pdf) (built by `python report/build_report.py`, which also fills in the manual-check numbers once the review tables are complete); slides: 5-slide deck presented at the defense
