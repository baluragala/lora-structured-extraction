"""
build_notebook.py: builds LoRA_Structured_Extraction_LW4_S1.ipynb

    python3 build_notebook.py

The dataset generator (generate_dataset.py) is embedded in a notebook cell, so the notebook is self-contained
in Colab. Every Python cell is compiled here to catch syntax errors before class.
Cells tagged "colab-only" (nvidia-smi, pip install) are skipped by smoke_test.py.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
NB_NAME = "LoRA_Structured_Extraction_LW4_S1.ipynb"

with open(os.path.join(HERE, "generate_dataset.py"), encoding="utf-8") as f:
    DATAGEN = f.read()
DATAGEN = DATAGEN.replace('if __name__ == "__main__":\n    main()',
                          'main()  # writes data/*.jsonl now')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text, tags=None):
    meta = {"tags": tags} if tags else {}
    cells.append({"cell_type": "code", "metadata": meta, "source": text.strip("\n"),
                  "outputs": [], "execution_count": None})


# ════════════════════════════════════════════════════════════════════════════
md(r"""
# 🧩 LoRA Fine-Tuning for Structured Information Extraction

**LW4 · Session 1 · Hands-on engineering lab (120 min)**

<a href="https://colab.research.google.com/github/baluragala/lora-structured-extraction/blob/main/LoRA_Structured_Extraction_LW4_S1.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
&nbsp; [▶ Slides](https://baluragala.github.io/lora-structured-extraction/slides/) · [📂 GitHub repo](https://github.com/baluragala/lora-structured-extraction) · [🎙 Instructor script](https://github.com/baluragala/lora-structured-extraction/blob/main/teaching-script.md)

> **Opened from the badge?** Choose **File ▸ Save a copy in Drive** first, so your changes and outputs are kept.

We will take a small open model that is *bad* at turning messy text into JSON, and teach it two separate
skills with two separate **LoRA adapters** that share **one frozen base model**:

| | Adapter A: `payment` | Adapter B: `address` |
|---|---|---|
| **Input** | bank SMS, receipts, customer chat about a payment | delivery instructions, "ship to …" messages |
| **Output** | `{amount, currency, payment_method, transaction_id, payee, date, status}` | `{name, street, city, state, postal_code, country}` |

| | |
|---|---|
| **Base model** | `Qwen/Qwen2.5-0.5B-Instruct` (open, no token needed) |
| **Method** | QLoRA: 4-bit frozen base + small trainable LoRA adapters, trained with `trl`'s `SFTTrainer` and **response-only loss** |
| **Hardware** | Free Google Colab **T4 GPU**. Each adapter trains in ~2 min; the whole notebook runs in ~12 min. |
| **Libraries** | `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`, `accelerate`, `evaluate` (plus `pydantic` for schemas) |

### Session map

| § | Section | Time | You will see |
|---|---|---|---|
| 1 | Baseline model behaviour | 10 min | The untrained model failing in four distinct ways |
| 2 | Preparing the SFT dataset | 20 min | Chat templates, tokens, **loss masking**, good vs bad samples |
| 3 | Training Adapter A: payment | 30 min | 4-bit loading, LoRA knobs, trainable vs frozen params, the loss curve |
| 4 | Training Adapter B: address | 20 min | Same base, a second independent adapter |
| 5 | Adapter switching | 10 min | One model, three behaviours: base / payment / address |
| 6 | Evaluating performance | 15 min | JSON validity, field accuracy, completeness, **silent failures** |
| 7 | Alignment with DPO (concept) | 10 min | Chosen vs rejected answers, a real DPO loss computed on our model |
| 8 | Production patterns | 5 min | Schema validation, logging, drift detection |
| 9 | Consolidation | 5 min | The whole workflow, with *your run's* numbers |

> **How to run (Colab):** Runtime ▸ Change runtime type ▸ **T4 GPU** → **Runtime ▸ Run all**. The install cell
> installs the pinned versions and then **stops on purpose** with a "restart" message → **Runtime ▸ Restart session and
> run all**. The second time the install cell sees the right versions and skips itself.
>
> **Colab asks "Grant access to HF_TOKEN?"** You'll only see this if you saved a Hugging Face token in Colab's 🔑 Secrets.
> The model is public, so **Cancel** is fine. The run pauses until you answer.

Throughout the notebook:
**🤔 Predict first** = say your guess *before* running the cell · **👀 What you should see** = the expected output ·
**🎙 Instructor** = talking point.
""")

# ── 0 · setup ───────────────────────────────────────────────────────────────
md(r"""
## 0 · Setup

### 0a · GPU check and pinned install
The Hugging Face training APIs change between minor versions (the `SFTTrainer` constructor alone has changed
several times), so we **pin exact versions** that were verified together.
""")
code("!nvidia-smi", tags=["colab-only"])
code(r"""
# Installs the pinned, verified-together stack. Safe to re-run: if the right versions are already
# installed it does nothing, so "Run all" works after the restart.
import importlib.metadata as md, subprocess, sys
PINS = {"transformers": "4.45.2", "peft": "0.13.2", "trl": "0.11.4", "datasets": "3.0.1",
        "accelerate": "1.0.1", "bitsandbytes": "0.49.2", "evaluate": "0.4.3"}

def installed(pkg):
    try: return md.version(pkg)
    except md.PackageNotFoundError: return None

missing = {p: v for p, v in PINS.items() if installed(p) != v}
if not missing:
    print("✅ Pinned versions already installed: continuing.")
else:
    print("Installing:", ", ".join(f"{p}=={v}" for p, v in missing.items()))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rich",
                           *[f"{p}=={v}" for p, v in PINS.items()]])
    # Colab already imported its own transformers; a restart is needed to load the new files.
    raise SystemExit("✅ Install done. Now: Runtime ▸ Restart session, then Runtime ▸ Run all again "
                     "(this cell will skip itself).")
""", tags=["colab-only"])
md(r"""
> ⚠️ **If the cell above said "Install done": restart the runtime now** (Runtime ▸ Restart session), then Run all again.
> Colab has already imported its own `transformers`; without a restart you'd be running a mix of old and new files.
> If 4-bit loading later fails with `CUDA VERSION MISMATCH`, run `!pip install -U bitsandbytes` and restart.

### 0b · Imports, versions, device
""")
code(r"""
import os, re, json, time, gc, random, hashlib, math, uuid, datetime, warnings
from collections import Counter
warnings.filterwarnings("ignore", category=FutureWarning)   # bitsandbytes/torch deprecation noise
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

try:
    import transformers, peft, trl, datasets, accelerate
except ImportError as e:
    raise SystemExit(f"Import failed: {e}\nFIX: Runtime ▸ Restart session, then run from this cell down.")

for lib in (transformers, peft, trl, datasets, accelerate):
    print(f"{lib.__name__:<13}{lib.__version__}")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# SMOKE mode = tiny CPU dry-run used to test this notebook end-to-end without a GPU. Leave it off in class.
SMOKE = os.environ.get("LAB_SMOKE") == "1"
HAS_GPU = torch.cuda.is_available()
USE_4BIT = HAS_GPU                      # QLoRA needs a CUDA GPU (bitsandbytes kernels)
# bf16 only on Ampere+ (compute capability >= 8). Note: torch.cuda.is_bf16_supported() returns True on a T4
# in recent PyTorch (emulated, slow), so we check the hardware generation instead.
BF16 = HAS_GPU and torch.cuda.get_device_capability(0)[0] >= 8   # T4 (7.5) -> fp16 · A100/L4 -> bf16
COMPUTE_DTYPE = torch.bfloat16 if BF16 else (torch.float16 if HAS_GPU else torch.float32)

if HAS_GPU:
    import bitsandbytes
    print(f"{'bitsandbytes':<13}{bitsandbytes.__version__}")
    print("\nGPU :", torch.cuda.get_device_name(0),
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)  compute dtype:", COMPUTE_DTYPE)
else:
    print("\n⚠️ No GPU: Runtime ▸ Change runtime type ▸ T4 GPU." if not SMOKE else "\nSMOKE mode on CPU")

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = "outputs"
ADAPTER_DIR = {"payment": f"{OUT_DIR}/adapters/payment", "address": f"{OUT_DIR}/adapters/address"}
os.makedirs(OUT_DIR, exist_ok=True)
""")

md(r"""
### 0c · Generate the datasets
Synthetic but realistic: bank-SMS styles, receipts, chatty customer messages, Indian/US/UK addresses. Two
details matter for the lab:

* **Fields that are not in the text are labelled `null`.** The model must learn *not to invent* values.
* **The test set has three kinds of rows:**
  * `standard`: the same styles as training
  * `edge`: patterns written to cause specific failures, which the training data also covers: a distracting second
    amount (`Avl Bal`), a convenience fee, a phone number that looks like a postcode, a landmark inside the street,
    and messages with almost no fields
  * `challenge` (14 per task): **phrasings the model never saw in training**: Indian lakh amounts (`1,20,000`),
    `Rs. 2,500/-`, "yesterday", "500 rupees on GPay", `UPI/ref/payee/…` strings, an *old* address next to the *new*
    one, unseen cities, `c/o`, all-lowercase text. These measure **generalisation**, not memorised templates.

The generator also checks every label against its text ("label hygiene"). We come back to why in §2.
""")
code(DATAGEN)

# ── 1 · baseline ────────────────────────────────────────────────────────────
md(r"""
---
## 1 · Understanding baseline model behaviour  ⏱ 10 min

**Goal:** see exactly *how* an instruction-tuned model fails at strict extraction **before** we fine-tune, so the
improvement later is measurable rather than a feeling.

The task contract is the **system prompt** plus the **schema**. The same prompts are used for the base model and
the fine-tuned adapters, so the comparison is fair.
""")
code(r"""
PAYMENT_KEYS = ["amount", "currency", "payment_method", "transaction_id", "payee", "date", "status"]
ADDRESS_KEYS = ["name", "street", "city", "state", "postal_code", "country"]
KEYS = {"payment": PAYMENT_KEYS, "address": ADDRESS_KEYS}

SYSTEM = {
    "payment": (
        "Extract the payment details from the message. Reply with ONLY a JSON object with exactly these keys: "
        "amount (number), currency (INR|USD|EUR|GBP), "
        "payment_method (UPI|credit_card|debit_card|net_banking|wallet|bank_transfer), "
        "transaction_id, payee, date (YYYY-MM-DD), status (success|failed|pending|refunded). "
        "Use null for anything the message does not state."),
    "address": (
        "Extract the delivery address from the message. Reply with ONLY a JSON object with exactly these keys: "
        "name, street, city, state, postal_code, country (India|USA|UK). "
        "Use null for anything the message does not state."),
}

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

DATA = {t: {s: load_jsonl(f"data/{t}_{s}.jsonl") for s in ("train", "val", "test")} for t in KEYS}
if SMOKE:   # tiny subsets for the CPU dry-run
    one_per_tag = lambda rows: list({r["tag"]: r for r in rows}.values())
    DATA = {t: {"train": d["train"][:24], "val": d["val"][:6], "test": one_per_tag(d["test"])}
            for t, d in DATA.items()}
for t, d in DATA.items():
    print(t, {s: len(v) for s, v in d.items()})
""")

md(r"""
### 1a · Load the base model (4-bit) and the tokenizer
We load the model in **4-bit** right away, because that is the exact model we'll fine-tune. §3 explains the
quantisation settings.
""")
code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "right"          # right for training; generation flips to left (see below)

BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,                    # store base weights in 4 bits
    bnb_4bit_quant_type="nf4",            # NormalFloat4: suited to normally distributed weights
    bnb_4bit_use_double_quant=True,       # also quantise the quantisation constants (~0.4 bit/param saved)
    bnb_4bit_compute_dtype=COMPUTE_DTYPE, # de-quantise to fp16/bf16 for the actual matmuls
) if USE_4BIT else None

def load_base():
    # Load a FRESH copy of the frozen base model (4-bit on GPU; fp32 in the CPU smoke test).
    if USE_4BIT:
        m = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=BNB_CONFIG,
                                                 device_map="auto", torch_dtype=COMPUTE_DTYPE)
    else:
        m = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    m.config.use_cache = False
    return m

base_model = load_base()
print(f"Loaded {MODEL_ID}: {base_model.get_memory_footprint()/1e6:,.0f} MB in memory")
""")

md(r"""
### 1b · An inference helper (batched, greedy)
* **Greedy decoding** (`do_sample=False`) makes outputs deterministic, so before/after comparisons are fair.
* **Left padding** for generation: in a batch, every prompt must *end* at the same position so the new tokens
  line up. (Training uses right padding.)
""")
code(r"""
def build_prompt(task, text):
    msgs = [{"role": "system", "content": SYSTEM[task]}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def extract_batch(model, task, texts, batch_size=16, max_new_tokens=140):
    # Run `model` on many texts; return the raw generated strings (nothing parsed yet).
    model.eval()
    prev_cache, prev_side = model.config.use_cache, tokenizer.padding_side
    model.config.use_cache, tokenizer.padding_side = True, "left"
    outs = []
    for i in range(0, len(texts), batch_size):
        prompts = [build_prompt(task, t) for t in texts[i:i + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,   # silence sampling-only defaults
                             pad_token_id=tokenizer.pad_token_id)
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    model.config.use_cache, tokenizer.padding_side = prev_cache, prev_side
    return [o.strip() for o in outs]
""")

md(r"""
### 1c · 🤔 Predict first
Here are four inputs. **Before running the next cell**, write down the JSON *you* expect for each one, and guess
which ones the base model gets wrong.

Watch especially for: the **`Avl Bal`** amount (a distractor), a missing transaction id (should be `null`),
and the phone number in the address message.
""")
code(r"""
def pick(task, tag, split="test"):
    return next(r for r in DATA[task][split] if r["tag"] == tag)

DEMO = {
    "payment": [pick("payment", "plain"), pick("payment", "balance_distractor")],
    "address": [pick("address", "plain"), pick("address", "phone_distractor")],
}
for task, rows in DEMO.items():
    for r in rows:
        print(f"[{task} · {r['tag']}]\n  {r['text']}\n")
""")
code(r"""
from IPython.display import display, HTML

def show_cases(rows, preds, title):
    # Render input / model output / expected as a table.
    html = [f"<h4>{title}</h4><table style='font-size:12px;border-collapse:collapse'>"
            "<tr><th style='text-align:left'>input</th><th style='text-align:left'>model output</th>"
            "<th style='text-align:left'>expected</th></tr>"]
    for r, p in zip(rows, preds):
        cell = "style='vertical-align:top;text-align:left;border-top:1px solid #ddd;padding:4px;max-width:330px'"
        esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
        html.append(f"<tr><td {cell}>{esc(r['text'])}</td><td {cell}><pre style='white-space:pre-wrap'>{esc(p)}</pre></td>"
                    f"<td {cell}><pre style='white-space:pre-wrap'>{esc(json.dumps(r['target'], ensure_ascii=False, indent=1))}</pre></td></tr>")
    display(HTML("".join(html) + "</table>"))

BASELINE_DEMO = {t: extract_batch(base_model, t, [r["text"] for r in rows]) for t, rows in DEMO.items()}
for t in DEMO:
    show_cases(DEMO[t], BASELINE_DEMO[t], f"BASE model · {t}")
""")
md(r"""
**👀 What you should see.** Typical base-model failures (yours will include several of these):

| Failure | Example | Why it hurts |
|---|---|---|
| **Extra text outside the JSON** | "Here is the extracted information: …", ```` ```json ```` fences | `json.loads()` on the raw reply crashes |
| **Invalid or wrong structure** | renamed keys (`Amount`, `transactionId`), nested objects, missing keys | downstream code breaks on `KeyError` |
| **Incorrectly extracted values** | the **balance** taken as the amount, a phone number as the postcode, wrong `payment_method` label | wrong but *looks* fine |
| **Missing / invented fields** | a `transaction_id` that is not in the text, or the date left out | hallucination, incomplete records |

> **🎙 Instructor:** "We *told* it the exact keys and 'ONLY JSON'. A prompt is a request, not a guarantee. The
> model has seen a million chatty answers and only our few lines of instructions. Fine-tuning changes the
> *default behaviour*, so the format stops depending on how persuasive the prompt is."

### 1d · Quick numbers: how often is the raw reply directly parseable?
""")
code(r"""
def strict_json(s):
    # Parse the WHOLE reply as JSON (what production code would do). Returns dict or None.
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except Exception:
        return None

quick = {}
for t in KEYS:
    rows = DATA[t]["test"][:16]
    preds = extract_batch(base_model, t, [r["text"] for r in rows])
    ok = [strict_json(p) is not None for p in preds]
    keys_ok = [strict_json(p) is not None and set(strict_json(p)) == set(KEYS[t]) for p in preds]
    quick[t] = (sum(ok) / len(ok), sum(keys_ok) / len(keys_ok))
    print(f"BASE {t:<8} parseable as-is: {quick[t][0]:.0%}   exact key set: {quick[t][1]:.0%}   (n={len(rows)})")
""")
md(r"""
This is our **baseline**. Surprised the base model's JSON is mostly parseable? So were we. In the verified T4 run
it was 88–100% parseable, yet §6 shows **57–60% of its records contain an invented value** and **0%** are fully correct.
*Parseable ≠ correct* is the theme of the whole session.
""")

# ── 2 · dataset ─────────────────────────────────────────────────────────────
md(r"""
---
## 2 · Preparing the dataset for supervised fine-tuning  ⏱ 20 min

**Supervised fine-tuning (SFT)** = show the model thousands of *(input → ideal output)* pairs and nudge its
weights so the ideal output becomes more likely. The model learns **from the data, not from our intentions**:
whatever is consistent in the labels gets learned, *including mistakes*.

Pipeline: `raw record → instruction/response messages → chat template → tokens → labels with prompt masked`
""")
md(r"""
### 2a · Raw record → instruction–response (chat messages)
The *response* is `json.dumps(target)`: compact, keys in a fixed order, `null` for missing. **One canonical
form** for every example.
""")
code(r"""
def to_messages(rec):
    return [
        {"role": "system", "content": SYSTEM[rec["task"]]},
        {"role": "user", "content": rec["text"]},
        {"role": "assistant", "content": json.dumps(rec["target"], ensure_ascii=False)},
    ]

ex = DATA["payment"]["train"][0]
print(json.dumps(to_messages(ex), indent=1, ensure_ascii=False))
""")
md(r"""
### 2b · Apply the chat template
Every chat model was trained with its own special tokens that mark *who is speaking*. Qwen uses
`<|im_start|>role … <|im_end|>`. If we format our data differently from how the model was trained, quality drops.
`apply_chat_template` uses the model's own template, so we never hand-write these tokens.
""")
code(r"""
def to_text(rec):
    return {"text": tokenizer.apply_chat_template(to_messages(rec), tokenize=False)}

print(to_text(ex)["text"])
""")
md(r"""
### 2c · Tokenisation: what the model actually sees
Text becomes integer token ids. Notice: special tokens are single ids, numbers often split into several tokens,
and JSON punctuation costs tokens too. (This is one reason **compact JSON** helps.)
""")
code(r"""
ids = tokenizer(to_text(ex)["text"])["input_ids"]
print("total tokens:", len(ids))
print([tokenizer.decode([i]) for i in ids[-40:]])     # the tail = the assistant's JSON answer

lens = [len(tokenizer(to_text(r)["text"])["input_ids"]) for t in KEYS for r in DATA[t]["train"]]
print(f"\ntraining sequence length: mean {np.mean(lens):.0f}, max {max(lens)} tokens")
MAX_SEQ_LEN = 384   # comfortably above the max, so nothing gets truncated
""")
md(r"""
### 2d · Response-only loss masking
A training example is ~70% prompt (system + message) and ~30% answer. By default the loss is computed on
**every** token, so the model spends most of its effort learning to *re-predict our fixed system prompt*.

**Response-only masking** sets the label of every prompt token to **`-100`**, which PyTorch's cross-entropy
ignores. The loss (and therefore the learning) comes only from the JSON answer, which is the behaviour we want to change.

`trl`'s `DataCollatorForCompletionOnlyLM` does this: it finds the **response template**
(`<|im_start|>assistant\n`) in each sequence and masks everything before it.
""")
code(r"""
from trl import DataCollatorForCompletionOnlyLM

RESPONSE_TEMPLATE = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
print("response template ids:", RESPONSE_TEMPLATE)
collator = DataCollatorForCompletionOnlyLM(response_template=RESPONSE_TEMPLATE, tokenizer=tokenizer)

batch = collator([tokenizer(to_text(ex)["text"])])
labels = batch["labels"][0]
trained = (labels != -100).sum().item()
print(f"tokens in example: {len(labels)}   tokens that contribute to the loss: {trained} "
      f"({trained/len(labels):.0%})")

# Visualise: grey = masked (-100), green = trained on
toks = [tokenizer.decode([i]) for i in batch["input_ids"][0]]
spans = "".join(
    f"<span style='background:{'#c8f7c5' if l != -100 else '#eee'}'>{t.replace('<','&lt;').replace(chr(10),'⏎')}</span>"
    for t, l in zip(toks, labels.tolist()))
display(HTML(f"<div style='font-family:monospace;font-size:11px;line-height:1.7'>{spans}</div>"))
""")
md(r"""
**👀 What you should see:** only the JSON answer and the closing `<|im_end|>` are green. The closing token matters:
training on it teaches the model to **stop** right after the JSON, so no "Hope this helps!" follows it.
""")
md(r"""
### 2e · Well-structured vs poorly structured training samples
The model copies whatever pattern is in the labels. Here are realistic annotation mistakes and what each one
teaches the model:
""")
code(r"""
gold = DATA["payment"]["train"][1]
BAD_SAMPLES = [
    ("✅ good", gold["text"], json.dumps(gold["target"])),
    ("inconsistent keys", gold["text"],
     json.dumps({("Amount" if k == "amount" else "txnId" if k == "transaction_id" else k): v
                 for k, v in gold["target"].items()})),
    ("value as raw text", gold["text"], json.dumps({**gold["target"], "amount": "Rs. 1,250.00", "date": "yesterday"})),
    ("prose around JSON", gold["text"], "Here is the JSON you asked for:\n" + json.dumps(gold["target"])),
    ("missing keys", gold["text"], json.dumps({k: v for k, v in gold["target"].items() if v is not None})),
    ("invented value", "Sent Rs 500 using UPI. Done.",
     json.dumps({"amount": 500, "currency": "INR", "payment_method": "UPI", "transaction_id": "TXN12345",
                 "payee": "Amazon", "date": "2026-01-01", "status": "success"})),
]

def lint_sample(task, text, response):
    # Data-quality checks to run on EVERY training example before training.
    issues = []
    obj = strict_json(response)
    if obj is None:
        return ["not pure JSON"]
    if list(obj) != KEYS[task]:
        issues.append(f"keys differ: {sorted(set(obj) ^ set(KEYS[task]))}" if set(obj) != set(KEYS[task])
                      else "key order differs")
    if task == "payment" and "amount" in obj and not isinstance(obj["amount"], (int, float)):
        issues.append("amount is not a number")
    if obj.get("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(obj["date"])):
        issues.append("date not ISO")
    for k in ("transaction_id", "payee", "name", "street", "postal_code"):
        if obj.get(k) and str(obj[k]).lower() not in text.lower():
            issues.append(f"'{k}' not found in text (invented?)")
    return issues

pd.set_option("display.max_colwidth", 90)
display(pd.DataFrame([{"sample": n, "response": r[:80] + ("…" if len(r) > 80 else ""),
                       "lint": "; ".join(lint_sample("payment", t, r)) or "OK"} for n, t, r in BAD_SAMPLES]))
""")
code(r"""
# Run the same linter over the REAL training data. We want zero issues before we spend GPU time.
for t in KEYS:
    probs = [(r["id"], lint_sample(t, r["text"], json.dumps(r["target"]))) for r in DATA[t]["train"]]
    probs = [p for p in probs if p[1]]
    print(f"{t:<8} {len(DATA[t]['train'])} examples, {len(probs)} with issues", probs[:3])
""")
md(r"""
**Discussion:** what does each bad sample *teach*?
* **Inconsistent keys:** the model learns that *both* spellings are acceptable, so it emits a mix of the two.
* **Raw-text values:** the model learns to copy, not normalise, so `"Rs. 1,250.00"` breaks numeric code downstream.
* **Prose around JSON:** we would be *training in* the exact failure we saw in §1.
* **Missing keys:** the model learns that dropping keys is fine, and the schema becomes optional.
* **Invented values:** the most dangerous one. It teaches the model to **hallucinate confidently**. (Our generator
  only labels a field if its value literally appears in the text, for this reason.)

Also: **representative coverage**. ~25% of our training rows are the edge patterns (balance distractor, fee,
phone number, landmark, missing fields). A model can't learn to ignore `Avl Bal` if it never saw it.
""")
md(r"""
### 2f · Build the 🤗 `datasets` objects
""")
code(r"""
from datasets import Dataset

def to_hf(task, split):
    return Dataset.from_list([to_text(r) for r in DATA[task][split]])

HF = {t: {"train": to_hf(t, "train"), "val": to_hf(t, "val")} for t in KEYS}
print(HF["payment"]["train"])
""")

# ── 3 · adapter A ───────────────────────────────────────────────────────────
md(r"""
---
## 3 · Training LoRA Adapter A: payment extraction  ⏱ 30 min

**Target schema (Adapter A):**

| key | type | rule |
|---|---|---|
| `amount` | number | the amount **paid**, not the balance or a fee |
| `currency` | `INR` \| `USD` \| `EUR` \| `GBP` | normalised from ₹ / Rs / $ / € / £ |
| `payment_method` | `UPI` \| `credit_card` \| `debit_card` \| `net_banking` \| `wallet` \| `bank_transfer` | normalised (NEFT/IMPS → bank_transfer) |
| `transaction_id` | string \| null | copied exactly, never invented |
| `payee` | string \| null | |
| `date` | `YYYY-MM-DD` \| null | normalised from any written format |
| `status` | `success` \| `failed` \| `pending` \| `refunded` | |

### 3a · Quantisation: why the base is in 4-bit (the "Q" in QLoRA)
| Precision | Bytes / param | 0.5B model | 7B model |
|---|---|---|---|
| fp32 | 4 | ~2 GB | ~28 GB |
| fp16 / bf16 | 2 | ~1 GB | ~14 GB |
| **4-bit NF4** | ~0.5 | **~0.35 GB** | **~4 GB** |

* **Weights** are stored in 4-bit NF4 and de-quantised on the fly to fp16/bf16 for each matmul (`compute_dtype`).
* **Training** still needs gradients and optimizer state, but **only for the small LoRA matrices**, which stay in
  higher precision. That is QLoRA: a frozen 4-bit base plus trainable full-precision adapters.
* Trade-off: a small quality cost from quantisation, which the adapter largely compensates for in exchange for a
  much smaller memory footprint.
""")
code(r"""
from peft import prepare_model_for_kbit_training

def base_fingerprint(model, n=12):
    # Hash of the first n frozen base projection weights (lora_* excluded). Used to PROVE they never change.
    h = hashlib.sha256()
    names = [nm for nm, _ in model.named_parameters() if "proj" in nm and "lora_" not in nm][:n]
    params = dict(model.named_parameters())
    for nm in names:
        h.update(params[nm].detach().float().cpu().numpy().tobytes() if params[nm].dtype != torch.uint8
                 else params[nm].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]

print(f"Base model in memory: {base_model.get_memory_footprint()/1e6:,.0f} MB "
      f"({'4-bit NF4' if USE_4BIT else 'fp32, CPU smoke test'})")
FP_BEFORE = base_fingerprint(base_model)
print("Base-weight fingerprint before training:", FP_BEFORE)

if USE_4BIT:
    # Casts norms to fp32 and enables input grads, so a 4-bit model can be trained through adapters.
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
""")
md(r"""
### 3b · LoRA configuration
LoRA freezes each big weight matrix **W** and learns a low-rank update beside it:
`W·x + (α/r)·B·A·x`, with `A: r×d` and `B: d×r`. `B` starts at **zero**, so before training the adapter changes
nothing.

| Knob | Our value | Meaning | Rule of thumb |
|---|---|---|---|
| `r` (rank) | **16** | capacity of the update | 8–16 for a narrow format task; 32–64 for broad skills |
| `lora_alpha` | **32** | scale = α / r = 2 | α ≈ 2·r is a common start |
| `target_modules` | q,k,v,o + gate,up,down | which matrices get adapters | attention + MLP beats attention-only |
| `lora_dropout` | **0.05** | regularisation on the adapter input | 0–0.1, more for tiny datasets |

🤔 **Predict first:** what percentage of the model's parameters will be trainable? 50%? 10%? 1%?
""")
code(r"""
from peft import LoraConfig, get_peft_model

LORA_CONFIG = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

pay_model = get_peft_model(base_model, LORA_CONFIG, adapter_name="payment")
pay_model.print_trainable_parameters()

def param_table(model):
    rows = Counter()
    for nm, p in model.named_parameters():
        n = p.numel() * (2 if p.dtype == torch.uint8 else 1)   # 4-bit packs 2 params per byte
        rows["trainable (LoRA A/B)" if p.requires_grad else "frozen (base)"] += n
    total = sum(rows.values())
    return pd.DataFrame([{"group": k, "params": f"{v:,}", "share": f"{v/total:.2%}"} for k, v in rows.items()])

display(param_table(pay_model))
# One adapted layer up close:
print(pay_model.base_model.model.model.layers[0].self_attn.q_proj)
""")
md(r"""
**👀 What you should see:** about **8.8M trainable parameters, ~1.7% of the model**. The `q_proj` printout shows
the original layer (`base_layer`) with `lora_A` (896→16) and `lora_B` (16→896) beside it.

> **🎙 Instructor:** "Frozen means `requires_grad=False`: the optimizer never sees those weights. We'll prove
> it with the fingerprint after training."

### 3c · Training configuration and `SFTTrainer`
""")
code(r"""
from trl import SFTConfig, SFTTrainer

def make_config(task):
    return SFTConfig(
        output_dir=f"{OUT_DIR}/runs/{task}",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,          # effective batch 16
        learning_rate=2e-4,                     # LoRA tolerates higher LR than full fine-tuning
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",                     # we save the adapter ourselves
        fp16=HAS_GPU and not BF16, bf16=BF16,
        gradient_checkpointing=USE_4BIT,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        packing=False,                          # required for response-only masking
        report_to="none",
        seed=SEED,
        max_steps=3 if SMOKE else -1,
    )

pay_trainer = SFTTrainer(
    model=pay_model,
    args=make_config("payment"),
    train_dataset=HF["payment"]["train"],
    eval_dataset=HF["payment"]["val"],
    tokenizer=tokenizer,                        # newer trl: processing_class=tokenizer
    data_collator=collator,                     # response-only loss (§2d)
)
""")
md(r"""
### 3d · Train
🤔 **Predict first:** how many of the 60 steps will it take before the loss is close to zero?

**👀 What you should see** (T4, ~2 min, 60 steps; verified run): the first logged loss (step 5) is about **0.15**, and it is
below **0.01 by step 15**. `eval_loss` is ~0.004 after epoch 1 and keeps falling slightly. Response-only loss starts
low because only the JSON tokens are scored, and our synthetic data is very regular. **A near-zero loss on easy data is
exactly when people over-trust a model**, so keep that in mind for §6.
""")
code(r"""
t0 = time.time()
pay_result = pay_trainer.train()
print(f"\n✅ Adapter A trained in {time.time()-t0:.0f}s · final train loss {pay_result.training_loss:.4f}")
""")
code(r"""
def plot_loss(trainer, title):
    hist = trainer.state.log_history
    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    plt.figure(figsize=(6, 3))
    if tr: plt.plot(*zip(*tr), marker=".", label="train loss")
    if ev: plt.plot(*zip(*ev), marker="o", label="eval loss (val set)")
    plt.xlabel("step"); plt.ylabel("loss"); plt.title(title); plt.grid(alpha=.3); plt.legend(); plt.show()

plot_loss(pay_trainer, "Adapter A · payment")
print("Base-weight fingerprint after training :", base_fingerprint(pay_model), "(before:", FP_BEFORE + ")")
""")
md(r"""
**Reading the curve:**
* **Healthy:** both curves fall and then flatten together.
* **Overfitting:** train keeps falling while eval rises. Use fewer epochs, more data or more dropout.
* **Not learning:** flat from the start. Check the learning rate, that the labels are not all `-100`, and the template.
* **Loss is not accuracy.** A low loss says the model predicts *our training labels* well. It does **not** say the
  model is right on new inputs. That is §6's job.

The **fingerprint is identical** before and after: the base weights did not change. Everything learned lives in
the LoRA matrices.

### 3e · Inference after training: base vs Adapter A on the same inputs
`disable_adapter()` temporarily switches the LoRA path off, which gives us the *original* base model inside
the same object.
""")
code(r"""
rows = DEMO["payment"] + [pick("payment", "fee_distractor"), pick("payment", "no_optional_fields")]
texts = [r["text"] for r in rows]
after = extract_batch(pay_model, "payment", texts)
with pay_model.disable_adapter():
    before = extract_batch(pay_model, "payment", texts)

def compact(s, n=160):
    return s if len(s) <= n else s[:n] + "…"

display(pd.DataFrame({"input": [compact(t, 90) for t in texts],
                      "BASE": [compact(b) for b in before],
                      "ADAPTER A": [compact(a) for a in after],
                      "expected": [json.dumps(r["target"]) for r in rows]}))
""")
md(r"""
**Discuss the remaining errors.** Look for: the right *shape* but a wrong value (often the date or the
payment-method label), or an occasional `transaction_id` copied incompletely. Format is learned quickly; exact
*values* are harder. That gap is why §6 measures field by field.

### 3f · Save Adapter A
Only the adapter is saved: a few MB instead of the whole model.
""")
code(r"""
def save_adapter(peft_model, task):
    peft_model.save_pretrained(ADAPTER_DIR[task].rsplit("/", 1)[0], selected_adapters=[task])
    files = os.listdir(ADAPTER_DIR[task])
    size = sum(os.path.getsize(os.path.join(ADAPTER_DIR[task], f)) for f in files) / 1e6
    print(f"Saved adapter '{task}' -> {ADAPTER_DIR[task]}  {files}  {size:.1f} MB")

save_adapter(pay_model, "payment")
# Note: PEFT saves non-default adapters in a sub-folder named after the adapter, which is why we save to
# outputs/adapters and the files land in outputs/adapters/payment.
""")

# ── 4 · adapter B ───────────────────────────────────────────────────────────
md(r"""
---
## 4 · Training LoRA Adapter B: address extraction  ⏱ 20 min

**Target schema (Adapter B):** `name`, `street`, `city`, `state`, `postal_code`, `country` (`India|USA|UK`), with
`null` for anything not stated. Hard cases: a **phone number** next to the PIN/ZIP, **landmarks** ("near the
Metro station") that must *not* end up in `street`, and messages with **only a city**.

We now load a **fresh copy of the same base model** and attach a **new, independent** LoRA adapter. Adapter A
stays on disk, untouched. You have seen every step in §3, so here they are packaged into one function.
""")
code(r"""
# Free Adapter A's training objects before starting B (T4 memory is limited).
for _v in ("pay_trainer", "pay_model", "base_model"):
    globals().pop(_v, None)
gc.collect(); torch.cuda.empty_cache() if HAS_GPU else None

def train_adapter(task):
    base = load_base()
    fp = base_fingerprint(base)
    if USE_4BIT:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = get_peft_model(base, LORA_CONFIG, adapter_name=task)   # same LoRA recipe, new adapter
    model.print_trainable_parameters()
    trainer = SFTTrainer(model=model, args=make_config(task), train_dataset=HF[task]["train"],
                         eval_dataset=HF[task]["val"], tokenizer=tokenizer, data_collator=collator)
    t0 = time.time()
    res = trainer.train()
    print(f"✅ '{task}' adapter trained in {time.time()-t0:.0f}s · final train loss {res.training_loss:.4f}")
    print("base fingerprint unchanged:", fp == base_fingerprint(model))
    return model, trainer

addr_model, addr_trainer = train_adapter("address")
plot_loss(addr_trainer, "Adapter B · address")
""")
code(r"""
rows = DEMO["address"] + [pick("address", "landmark"), pick("address", "city_only")]
texts = [r["text"] for r in rows]
after = extract_batch(addr_model, "address", texts)
with addr_model.disable_adapter():
    before = extract_batch(addr_model, "address", texts)
display(pd.DataFrame({"input": [compact(t, 90) for t in texts], "BASE": [compact(b) for b in before],
                      "ADAPTER B": [compact(a) for a in after],
                      "expected": [json.dumps(r["target"]) for r in rows]}))
save_adapter(addr_model, "address")
""")
md(r"""
**Check:** is the phone number kept out of `postal_code`? Is the landmark kept out of `street`? Is the city-only
message mostly `null`s, or did the model invent a street?

> **🎙 Instructor:** "Two adapters, ~35 MB each, one shared 0.5B base. With full fine-tuning we'd now have two
> separate 1 GB models, and with a 7B base two 14 GB models. That difference is the reason adapters exist."
""")

# ── 5 · switching ───────────────────────────────────────────────────────────
md(r"""
---
## 5 · Demonstrating adapter switching  ⏱ 10 min

Production-style setup: **load the base once**, attach **both** adapters by name, and choose one per request.

> **Resuming after a disconnect?** Run 0b → 2f (data and model are cached), then restore the adapters from your
> backup zip with the optional cell below, and continue from here. §5–§9 need only the two adapter folders.
""")
code(r"""
# OPTIONAL fallback: restore pre-trained adapters instead of re-training (instructor backup).
# from google.colab import files; files.upload()        # choose adapters.zip
# !mkdir -p outputs && unzip -o adapters.zip -d outputs  # -> outputs/adapters/{payment,address}
# Make the backup after §4 with:  !cd outputs && zip -r ../adapters.zip adapters
print({t: os.path.exists(d) for t, d in ADAPTER_DIR.items()})
""")
code(r"""
from peft import PeftModel

for _v in ("addr_trainer", "addr_model", "base_model"):
    globals().pop(_v, None)
gc.collect(); torch.cuda.empty_cache() if HAS_GPU else None

serving_base = load_base()
FP_SERVING = base_fingerprint(serving_base)
model = PeftModel.from_pretrained(serving_base, ADAPTER_DIR["payment"], adapter_name="payment")
model.load_adapter(ADAPTER_DIR["address"], adapter_name="address")
model.eval()

print("adapters loaded:", list(model.peft_config))
print("active adapter :", model.active_adapter)
print("base fingerprint identical to a fresh base:", FP_SERVING == base_fingerprint(model))
""")
code(r"""
pay_text = pick("payment", "plain")["text"]
addr_text = pick("address", "plain")["text"]

def run(adapter, task, text):
    t0 = time.time()
    if adapter is None:
        with model.disable_adapter():
            out = extract_batch(model, task, [text])[0]
    else:
        model.set_adapter(adapter)                  # switching = flipping which LoRA weights are used
        out = extract_batch(model, task, [text])[0]
    return {"active": adapter or "(none: base)", "task prompt": task, "output": compact(out, 150),
            "secs incl. generation": round(time.time() - t0, 2)}

display(pd.DataFrame([
    run("payment", "payment", pay_text),
    run("address", "address", addr_text),
    run(None, "payment", pay_text),
    run("payment", "payment", pay_text),          # and back again: switching is instant and repeatable
]))
""")
md(r"""
**👀 What you should see:** with the adapter active, clean JSON; with no adapter, the base model's §1 behaviour.
`set_adapter` itself takes microseconds: no weights are reloaded, it only changes *which* small matrices are added in.
(The seconds column is almost all token generation, which is slowish for a 4-bit model on a T4.)

### 5b · Switching selects behaviour; it does not guarantee correctness
🤔 **Predict first:** what happens if the router sends a **payment** message to the **address** adapter?
""")
code(r"""
display(pd.DataFrame([
    run("address", "address", pay_text),     # wrong adapter for this input
    run("payment", "payment", addr_text),    # and vice versa
]))
""")
md(r"""
The address adapter dutifully produces an address-shaped JSON, often with invented or `null` fields, from a
bank SMS. It is **valid JSON**, so a naive pipeline would accept it. The adapter does what it was trained to do,
whatever the input. **Routing** (which adapter for which request) is a separate component that must be
built and evaluated in its own right: a classifier, rules, or an upstream field.

**Where multi-adapter systems are used:** one adapter per document type (invoices, IDs, contracts), per customer
or tenant, or per language, all served from one GPU. Serving stacks such as vLLM and TGI (via LoRAX) can batch
requests for *different* adapters together.
""")

# ── 6 · evaluation ──────────────────────────────────────────────────────────
md(r"""
---
## 6 · Evaluating model performance  ⏱ 15 min

The training loss told us the model fits *its training labels*. Now we score **unseen test inputs**, half of
them deliberately hard, and use **several complementary metrics**, because each one misses something:

| Metric | Question | Misses |
|---|---|---|
| **JSON validity** (strict) | Does `json.loads(reply)` work on the raw reply? | whether the content is right |
| **Schema validity** | right keys, types and enums (pydantic)? | whether the *values* are right |
| **Completeness** | share of schema keys present | correctness |
| **Field accuracy** | share of fields equal to the gold value | which errors matter most |
| **Exact match (all fields)** | is the whole record right? | partial credit |
| **Silent failure** | schema-valid **but** at least one wrong value | nothing: this is the dangerous bucket |
| **Ungrounded value** | a copied field whose value is not in the input text | |
""")
code(r"""
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Optional, Literal, Annotated

class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    amount: Annotated[float, Field(gt=0)]
    currency: Literal["INR", "USD", "EUR", "GBP"]
    payment_method: Literal["UPI", "credit_card", "debit_card", "net_banking", "wallet", "bank_transfer"]
    transaction_id: Optional[str]
    payee: Optional[str]
    date: Optional[Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]]
    status: Literal["success", "failed", "pending", "refunded"]

class Address(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Optional[str]
    street: Optional[str]
    city: str
    state: Optional[str]
    postal_code: Optional[str]
    country: Optional[Literal["India", "USA", "UK"]]

SCHEMA = {"payment": Payment, "address": Address}
GROUNDED = {"payment": ["transaction_id", "payee"], "address": ["name", "street", "city", "postal_code"]}

def norm(k, v):
    if v is None: return None
    if k == "amount":
        try: return round(float(str(v).replace(",", "")), 2)
        except ValueError: return str(v)
    return re.sub(r"\s+", " ", str(v)).strip().lower()

def score(task, reply, rec):
    gold, keys = rec["target"], KEYS[task]
    obj = strict_json(reply)
    m = re.search(r"\{.*\}", reply, re.S)
    lenient = obj or (strict_json(m.group(0)) if m else None)   # JSON hidden inside extra text
    r = {"id": rec["id"], "kind": rec["kind"], "tag": rec["tag"], "json_valid": obj is not None,
         "json_extractable": lenient is not None}
    o = lenient or {}
    try:
        SCHEMA[task].model_validate(obj); r["schema_valid"] = True; r["schema_error"] = ""
    except (ValidationError, TypeError) as e:
        r["schema_valid"] = False
        r["schema_error"] = (str(e.errors()[0]["loc"]) + " " + e.errors()[0]["type"]) if isinstance(e, ValidationError) else "not JSON"
    r["completeness"] = sum(k in o for k in keys) / len(keys)
    for k in keys:
        r[f"ok_{k}"] = norm(k, o.get(k)) == norm(k, gold[k])
    r["field_acc"] = np.mean([r[f"ok_{k}"] for k in keys])
    r["exact_match"] = all(r[f"ok_{k}"] for k in keys)
    r["silent_failure"] = r["schema_valid"] and not r["exact_match"]
    r["hallucinated"] = any(o.get(k) is not None and gold[k] is None for k in keys)
    r["ungrounded"] = any(o.get(k) and str(o[k]).lower() not in rec["text"].lower() for k in GROUNDED[task])
    return r
""")
code(r"""
def evaluate_variant(adapter, task):
    rows = DATA[task]["test"]
    texts = [r["text"] for r in rows]
    if adapter is None:
        with model.disable_adapter():
            preds = extract_batch(model, task, texts)
    else:
        model.set_adapter(adapter)
        preds = extract_batch(model, task, texts)
    df = pd.DataFrame([score(task, p, r) for p, r in zip(preds, rows)])
    df["reply"] = preds
    return df

t0 = time.time()
RESULTS = {}
for task in KEYS:
    RESULTS[("base", task)] = evaluate_variant(None, task)
    RESULTS[("adapter", task)] = evaluate_variant(task, task)
print(f"Scored {sum(len(v) for v in RESULTS.values())} generations in {time.time()-t0:.0f}s")

METRICS = ["json_valid", "schema_valid", "completeness", "field_acc", "exact_match",
           "silent_failure", "hallucinated", "ungrounded"]
def styled(df):
    return (df.style.format("{:.0%}").background_gradient(cmap="RdYlGn", subset=METRICS[:5], vmin=0, vmax=1)
            .background_gradient(cmap="RdYlGn_r", subset=METRICS[5:], vmin=0, vmax=1))

# Split every variant into in-distribution rows (standard + edge) and the held-out challenge rows.
summary = pd.DataFrame({f"{v} · {t} · {'challenge' if ch else 'in-dist'}": df[(df.kind == "challenge") == ch][METRICS].mean()
                        for (v, t), df in RESULTS.items() for ch in (False, True)}).T
display(styled(summary))
""")
md(r"""
**👀 What you should see** (verified T4 run; yours will be close):

| | JSON valid | schema valid | field acc | exact match | silent failure | hallucinated |
|---|---|---|---|---|---|---|
| base · payment · in-dist | 90% | 38% | 59% | **0%** | 38% | 60% |
| adapter · payment · in-dist | 100% | 100% | 100% | **100%** | 0% | 0% |
| adapter · payment · **challenge** | 100% | 86% | 91% | **36%** | **50%** | 0% |
| base · address · in-dist | 100% | 72% | 58% | **0%** | 72% | 60% |
| adapter · address · in-dist | 100% | 100% | 100% | **100%** | 0% | 0% |
| adapter · address · **challenge** | 100% | 100% | 93% | **71%** | **29%** | 0% |

**Read it in this order:**
1. **The base model's JSON is mostly parseable**, yet *not one* record is fully correct, and most records contain
   an invented value. A pipeline that only checks `json.loads()` would accept all of it.
2. **On in-distribution rows the adapters are perfect.** That is the trap: these rows share templates with
   the training data. **A perfect score on familiar data says little about new data.**
3. **Now look at the `challenge` rows.** This is where the real generalisation gap, partial answers and silent
   failures appear, and why a held-out set with *new* phrasings belongs in every evaluation.

> For the base model, *silent_failure* is capped by how often it passes the schema at all. A metric always needs
> its denominator.
""")
code(r"""
# Optional: the same field-level exact match computed with 🤗 evaluate (the library from the prerequisites).
try:
    import evaluate
    em = evaluate.load("exact_match")
    for task in KEYS:
        df = RESULTS[("adapter", task)]
        preds, refs = [], []
        for reply, rec in zip(df["reply"], DATA[task]["test"]):
            o = strict_json(reply) or {}
            for k in KEYS[task]:
                preds.append(str(norm(k, o.get(k)))); refs.append(str(norm(k, rec["target"][k])))
        print(f"evaluate.exact_match (adapter · {task}, per field): {em.compute(predictions=preds, references=refs)['exact_match']:.1%}")
except Exception as e:
    print("evaluate unavailable (offline?), field_acc above is the same measure:", repr(e)[:120])
""")
md(r"""
### 6b · Field-level view: *where* are the errors?
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for ax, task in zip(axes, KEYS):
    b = [RESULTS[("base", task)][f"ok_{k}"].mean() for k in KEYS[task]]
    a = [RESULTS[("adapter", task)][f"ok_{k}"].mean() for k in KEYS[task]]
    x = np.arange(len(KEYS[task]))
    c = [RESULTS[("adapter", task)].query("kind == 'challenge'")[f"ok_{k}"].mean() for k in KEYS[task]]
    ax.bar(x - .27, b, .27, label="base (all rows)", color="#bbb")
    ax.bar(x, a, .27, label="adapter (all rows)", color="#2a9d8f")
    ax.bar(x + .27, c, .27, label="adapter (challenge only)", color="#e9c46a")
    ax.set_xticks(x, KEYS[task], rotation=30, ha="right"); ax.set_ylim(0, 1.3); ax.set_title(f"field accuracy · {task}")
    ax.grid(axis="y", alpha=.3); ax.legend(loc="upper left", ncol=3, fontsize=8)
plt.tight_layout(); plt.show()

# Per input pattern: standard, edge cases the model trained on, and never-seen challenge phrasings.
display(pd.concat({t: RESULTS[("adapter", t)].groupby(["kind", "tag"])[["field_acc", "exact_match"]].mean()
                   for t in KEYS}).style.format("{:.0%}").background_gradient(cmap="RdYlGn", vmin=0, vmax=1))
""")
md(r"""
### 6c · Partially correct outputs and silent failures
These replies are **valid JSON that passes the schema**, so every automated format check is green, but at
least one value is wrong. In production these flow straight into the database. In the verified run they were all
on **challenge** rows, for example:
* the **old** address ("22 MG Road, Pune") extracted instead of the new one
* the `c/o` person ("C/o James Rao") put in `street`
* "GPay" mapped to `bank_transfer` instead of `UPI`
* a `UTR 6083…` reference returned as `"URT_6083…"`: a mangled id, which the **grounding check** flags as `ungrounded`
""")
code(r"""
def show_silent(task, n=6):
    df = RESULTS[("adapter", task)]
    bad = df[df["silent_failure"]].head(n)
    out = []
    for _, r in bad.iterrows():
        rec = next(x for x in DATA[task]["test"] if x["id"] == r["id"])
        o = strict_json(r["reply"])
        wrong = "; ".join(f"{k}: {json.dumps((o or {}).get(k), ensure_ascii=False)} ≠ {json.dumps(rec['target'][k], ensure_ascii=False)}"
                          for k in KEYS[task] if not r[f"ok_{k}"])
        out.append({"tag": r["tag"], "input": compact(rec["text"], 110), "wrong fields (pred ≠ gold)": wrong})
    if out:
        display(pd.DataFrame(out))
    else:
        print(f"{task}: no silent failures on this test set 🎉 (try the drift batch in §8)")

for task in KEYS:
    show_silent(task)
""")
md(r"""
**Discuss:**
* **Partially correct:** the amount is right but the `date` or `payment_method` is wrong. Field accuracy gives
  partial credit; exact match gives none. *Which one your business needs depends on the field.* A wrong amount
  is critical; a wrong payee spelling may be tolerable.
* **Silent failures** are invisible to JSON/schema checks. They are only caught by **labelled test sets**, by
  **grounding checks** (is the value actually in the input?) and by **business rules** (amount > balance? date in the future?).
* **Edge cases** to keep in your test set: missing fields (expect `null`, not a guess), ambiguous values (two
  amounts), unexpected formats (`US$`, `12-May-2026`), and values *not present* in the input.
* **Test sets must be representative and fixed.** If you change the test set between runs, the numbers are no
  longer comparable. Don't trust a loss curve or three good-looking demos.
""")

# ── 7 · DPO ─────────────────────────────────────────────────────────────────
md(r"""
---
## 7 · Understanding alignment using DPO  ⏱ 10 min (conceptual)

SFT teaches *"here is the right answer"*. But many outputs are not simply right or wrong. Two replies can
both be valid JSON while one is **better**: no preamble, no invented id, the amount paid instead of the balance.
**Preference data** captures this as `(prompt, chosen, rejected)` triples.

**Direct Preference Optimisation (DPO)** trains directly on those triples. It increases the probability of
*chosen* relative to *rejected*, measured **relative to a frozen reference model** (usually the SFT model), so
the policy cannot drift arbitrarily far from it. It needs no separate reward model and no RL loop.
""")
code(r"""
PAIRS = load_jsonl("data/dpo_pairs.jsonl")[: 6 if SMOKE else 24]
display(pd.DataFrame([{"why rejected": p["why_rejected"], "prompt": compact(p["prompt"], 70),
                       "chosen": compact(p["chosen"], 70), "rejected": compact(p["rejected"], 70)}
                      for p in PAIRS[:5]]))
""")
md(r"""
### 7b · One DPO step, computed on *our* model
For each pair we need four log-probabilities: the *policy* (here: Adapter A) and the *reference* (here:
the base, via `disable_adapter`), each scoring *chosen* and *rejected*.

$$\text{reward}(y) = \beta\,[\log \pi_\theta(y|x) - \log \pi_{\text{ref}}(y|x)] \qquad
\mathcal{L}_{DPO} = -\log \sigma\big(\text{reward}(y_{chosen}) - \text{reward}(y_{rejected})\big)$$

If the policy already prefers *chosen* more than the reference does, the margin is positive and the loss is
small. Training would push the margins further apart.
""")
code(r"""
@torch.no_grad()
def seq_logprob(task, prompt_text, response):
    # Sum of log P(response tokens | prompt) under the CURRENT active model state.
    prompt = build_prompt(task, prompt_text)
    full = prompt + response + "<|im_end|>"
    enc = tokenizer(full, return_tensors="pt").to(model.device)
    n_prompt = len(tokenizer(prompt)["input_ids"])
    logits = model(**enc).logits[0, :-1].float()
    targets = enc["input_ids"][0, 1:]
    lp = torch.log_softmax(logits, -1).gather(1, targets[:, None])[:, 0]
    return lp[n_prompt - 1:].sum().item()

BETA = 0.1
model.set_adapter("payment")
rows = []
for p in PAIRS:
    pol_c, pol_r = seq_logprob("payment", p["prompt"], p["chosen"]), seq_logprob("payment", p["prompt"], p["rejected"])
    with model.disable_adapter():
        ref_c, ref_r = seq_logprob("payment", p["prompt"], p["chosen"]), seq_logprob("payment", p["prompt"], p["rejected"])
    margin = BETA * ((pol_c - ref_c) - (pol_r - ref_r))
    rows.append({"why rejected": p["why_rejected"], "reward chosen": BETA * (pol_c - ref_c),
                 "reward rejected": BETA * (pol_r - ref_r), "margin": margin,
                 "DPO loss": -torch.nn.functional.logsigmoid(torch.tensor(margin)).item()})
dpo = pd.DataFrame(rows)
display(dpo.groupby("why rejected")[["reward chosen", "reward rejected", "margin", "DPO loss"]].mean().round(2))
print(f"preference accuracy (margin > 0): {(dpo['margin'] > 0).mean():.0%}   mean DPO loss: {dpo['DPO loss'].mean():.3f}"
      f"   (a coin-flip model would have loss ln 2 = 0.693)")
""")
md(r"""
**Reading it:** SFT already moved the adapter towards *chosen* relative to the base, so most margins are positive.
Look for the corruption types with the **smallest** margins (in the verified run: `missing_field`, margin ≈ 0.6 vs
≈ 1.5–3 for the others): the SFT model barely distinguishes them, and those are what preference data would target.

**What a DPO run would look like** (not run here; the session keeps DPO conceptual):
```python
from trl import DPOConfig, DPOTrainer
# dataset rows: {"prompt": <chat-formatted prompt>, "chosen": <good reply>, "rejected": <worse reply>}
trainer = DPOTrainer(
    model=sft_model_with_adapter,      # start from the SFT adapter
    ref_model=None,                    # with PEFT, the frozen base (adapter disabled) acts as the reference
    args=DPOConfig(output_dir="outputs/dpo", beta=0.1, learning_rate=5e-6, num_train_epochs=1),
    train_dataset=pref_dataset, tokenizer=tokenizer)
trainer.train()
```
**Key points:**
* DPO **complements** SFT. It refines preferences *after* the model can do the task, and it does not replace correct
  training data.
* `beta` controls how far the policy may move from the reference: small means bolder updates.
* Preference data is often **cheaper** to collect than gold answers. Reviewers only pick the better of two outputs, and
  production logs supply the candidates.
* You still need §6-style **objective evaluation**: a preference-tuned model can be *more fluent and still wrong*.
""")

# ── 8 · production ──────────────────────────────────────────────────────────
md(r"""
---
## 8 · Introducing production patterns  ⏱ 5 min

A deployed extractor never trusts the model blindly. Every request goes through
`generate → parse → schema-validate → grounding check → log → accept / retry / human review`.

### 8a · Schema validation catches what the model gets wrong
""")
code(r"""
BROKEN = {
    "prose + JSON": 'Sure! {"amount": 500}',
    "missing fields": '{"amount": 500, "currency": "INR"}',
    "wrong types": '{"amount": "500", "currency": "INR", "payment_method": "UPI", "transaction_id": null, '
                   '"payee": null, "date": "05/12/2026", "status": "success"}',
    "bad enum + extra key": '{"amount": 500, "currency": "Rupees", "payment_method": "GPay", "transaction_id": null, '
                            '"payee": null, "date": null, "status": "done", "note": "paid"}',
}
for name, s in BROKEN.items():
    obj = strict_json(s)
    if obj is None:
        print(f"✗ {name:<22} not parseable JSON"); continue
    try:
        Payment.model_validate(obj); print(f"✓ {name}")
    except ValidationError as e:
        print(f"✗ {name:<22}", "; ".join(f"{'.'.join(map(str, er['loc']))}: {er['type']}" for er in e.errors()))
""")
md(r"""
### 8b · A guarded extractor with structured logging
Every call writes one JSON line: request id, timestamp, adapter, a **hash** of the input (not the raw text,
which may contain personal data), latency, raw output, and validation outcome. These logs feed debugging, audits,
new training data and drift detection.
""")
code(r"""
LOG_PATH = f"{OUT_DIR}/extraction_log.jsonl"
open(LOG_PATH, "w").close()

def guarded_extract(task, texts, adapter_version="v1"):
    model.set_adapter(task)
    t0 = time.time()
    replies = extract_batch(model, task, texts)
    latency = (time.time() - t0) / len(texts)
    results = []
    with open(LOG_PATH, "a") as log:
        for text, reply in zip(texts, replies):
            obj, errors = strict_json(reply), []
            if obj is None:
                errors.append("invalid_json")
            else:
                try: SCHEMA[task].model_validate(obj)
                except ValidationError as e: errors += [f"schema:{'.'.join(map(str, er['loc']))}" for er in e.errors()]
                errors += [f"ungrounded:{k}" for k in GROUNDED[task] if obj.get(k) and str(obj[k]).lower() not in text.lower()]
            decision = "accept" if not errors else "human_review"
            entry = {"request_id": str(uuid.uuid4())[:8], "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     "adapter": f"{task}@{adapter_version}", "input_sha": hashlib.sha256(text.encode()).hexdigest()[:12],
                     "input_chars": len(text), "latency_s": round(latency, 3), "output": reply,
                     "errors": errors, "decision": decision}
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
            results.append(entry)
    return results

res = guarded_extract("payment", [r["text"] for r in DATA["payment"]["test"][:6]])
print(open(LOG_PATH).read().splitlines()[0])
print("\ndecisions:", Counter(r["decision"] for r in res))
""")
md(r"""
### 8c · Drift detection
A model is only as good as the match between its **training distribution** and **today's traffic**. Below,
"next week's" inputs arrive with new patterns: longer forwarded email threads, Hinglish messages, and a new
payment method (BNPL) that is not in the schema. We compare simple, cheap signals against the training baseline:

* **Input drift:** message length (with **PSI**, the Population Stability Index), and the share of unseen vocabulary.
* **Output drift:** validation failure rate and `null`-rate per field.
""")
code(r"""
def psi(expected, actual, bins=5):
    # Population Stability Index. Rule of thumb: <0.1 stable, 0.1-0.25 watch, >0.25 drifted.
    # With small batches (~40 rows) keep bins few (5): more bins makes PSI noisy and raises false alarms.
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-4
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-4
    return float(np.sum((a - e) * np.log(a / e)))

train_texts = [r["text"] for r in DATA["payment"]["train"]]
drift_rows = load_jsonl("data/drift_batch.jsonl")[: 8 if SMOKE else 40]
ref_rows = DATA["payment"]["val"]   # reference = same distribution as training
vocab = {w.lower() for t in train_texts for w in re.findall(r"[A-Za-z]+", t)}

def batch_stats(rows):
    texts = [r["text"] for r in rows]
    words = [w.lower() for t in texts for w in re.findall(r"[A-Za-z]+", t)]
    res = guarded_extract("payment", texts)
    outs = [strict_json(r["output"]) or {} for r in res]
    return {"mean chars": np.mean([len(t) for t in texts]),
            "length PSI vs train": psi(np.array([len(t) for t in train_texts]), np.array([len(t) for t in texts])),
            "unseen-word share": np.mean([w not in vocab for w in words]),
            "routed to human review": np.mean([r["decision"] != "accept" for r in res]),
            "null transaction_id rate": np.mean([o.get("transaction_id") is None for o in outs]),
            "field accuracy": np.mean([score("payment", r["output"], row)["field_acc"] for r, row in zip(res, rows)])}

drift_report = pd.DataFrame({"validation set (training distribution)": batch_stats(ref_rows),
                             "next week (drift batch)": batch_stats(drift_rows)})
display(drift_report.style.format("{:.2f}"))
""")
md(r"""
**👀 What you should see** (verified T4 run): the validation set is stable (length PSI ≈ **0.08**, 2% unseen words), while
next week's batch has length PSI ≈ **0.77** and **43%** unseen words. Field accuracy only dips (1.00 → 0.96) and review
routing barely moves. **That is the point:** input-drift signals fire *before* accuracy visibly drops, and here nobody
changed the model. (Also notice BNPL: the schema has no value for it, so the model silently maps it to an existing one.)

Set alert thresholds on these signals (for example PSI > 0.25 or review rate doubling) and respond by sampling and labelling
the new traffic, adding it to the training data, retraining the adapter, re-running the **same** §6 test suite,
and only then promoting `payment@v2`. Adapters make that loop cheap: retrain minutes, swap one ~35 MB file.
""")

# ── 9 · recap ───────────────────────────────────────────────────────────────
md(r"""
---
## 9 · Consolidating learning  ⏱ 5 min
""")
code(r"""
recap = []
for task in KEYS:
    b, a = RESULTS[("base", task)], RESULTS[("adapter", task)]
    ch = a[a.kind == "challenge"]
    for m in ["json_valid", "schema_valid", "field_acc", "exact_match", "silent_failure"]:
        recap.append({"task": task, "metric": m, "base": f"{b[m].mean():.0%}", "fine-tuned adapter": f"{a[m].mean():.0%}",
                      "adapter on never-seen phrasings": f"{ch[m].mean():.0%}"})
display(pd.DataFrame(recap).set_index(["task", "metric"]))
sizes = {t: sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6 for t, d in ADAPTER_DIR.items()}
print("adapter sizes (MB):", {k: round(v, 1) for k, v in sizes.items()}, "· shared base: one copy")
""")
md(r"""
### The workflow we built
```
data (gold JSON, nulls, edge cases, linted)
  → chat template → tokens → response-only labels
  → 4-bit frozen base + LoRA (r=16)  → SFTTrainer → adapter A (payment), adapter B (address)
  → one base, many adapters, set_adapter() per request
  → evaluate: JSON validity · schema · field accuracy · completeness · silent failures
  → (optional) DPO on preference pairs
  → production: validate · ground · log · monitor drift · retrain
```

### Key takeaways
1. **Prompts request a format; fine-tuning makes it the default.** The base model knew the task but not our
   contract.
2. **The data is the specification.** Inconsistent keys, prose, or invented values in the labels get learned
   exactly as written.
3. **Response-only loss** concentrates learning on the answer, including when to *stop*.
4. **LoRA trains ~2% of the parameters; the base never changes** (we proved it with a fingerprint). That is what makes
   one-base/many-adapters possible.
5. **Valid JSON ≠ correct JSON.** Evaluate structure *and* semantics, with special attention to silent failures.
6. **Switching adapters selects a behaviour; it doesn't make the output right.** Routing and validation are separate
   components with their own failure modes.
7. **Production is a loop**, not a launch: validate, log, watch for drift, retrain, re-evaluate on a fixed test set.

### Try it yourself
* **Hard mode:** remove all `balance_distractor` rows from the payment training set, retrain, and compare the
  `balance_distractor` row in §6b. *Data coverage, measured.*
* **Label noise:** corrupt 20% of the training labels (e.g. swap `payee` with a random merchant) and see which
  metric reveals it first.
* **Capacity:** retrain with `r=4` and with `r=64`. Does exact match change? Does training time?
* **New adapter:** add a third task (e.g. invoice line-items) with the `train_adapter()` function from §4 and
  load it into the same serving model.
""")

# ── appendix ────────────────────────────────────────────────────────────────
md(r"""
---
## Appendix · Troubleshooting
| Symptom | Fix |
|---|---|
| `cannot import name …` / `NameError` in 0b | You skipped the restart after `pip install`. Restart, then run from 0b down. |
| `CUDA VERSION MISMATCH` when loading 4-bit | `!pip install -U bitsandbytes`, restart. |
| `CUDA out of memory` | `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`; lower `MAX_SEQ_LEN`. |
| Warning *"Could not find response key … in the following instance"* | The response template didn't match; check `RESPONSE_TEMPLATE` against the printed chat template in §2b. |
| `TypeError: unexpected keyword 'tokenizer'` | Newer `trl`: use `processing_class=tokenizer`. Better: keep the pinned versions. |
| Loss stuck at 0.0 or `nan` | fp16 overflow: on Ampere+ make sure `bf16=True` (auto-detected in 0b). |
| Output identical before/after | The adapter isn't active: check `model.active_adapter` and that you didn't run inside `disable_adapter()`. |
""")

# ════════════════════════════════════════════════════════════════════════════
nb = {
    "cells": [],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(cells):
    src = c["source"]
    if c["cell_type"] == "code":
        if not any(l.lstrip().startswith("!") for l in src.splitlines()):   # skip shell cells
            compile(src, f"<cell {i}>", "exec")
    c = dict(c, id=f"c{i:03d}", source=[l + "\n" for l in src.split("\n")[:-1]] + [src.split("\n")[-1]])
    nb["cells"].append(c)

with open(os.path.join(HERE, NB_NAME), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"wrote {NB_NAME}: {len(cells)} cells "
      f"({sum(c['cell_type'] == 'code' for c in cells)} code), all code cells compile")
