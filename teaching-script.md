# Instructor script: LoRA Fine-Tuning for Structured Information Extraction (LW4 · S1)

**Format:** 120-minute engineering lab · **Notebook:** `LoRA_Structured_Extraction_LW4_S1.ipynb` · **Runtime:** Colab T4

This script follows the notebook section by section. Each section lists **⏱ timing**, **▶ the cells to run**,
**🎙 what to say**, **🤔 the prediction to ask for**, **👀 what learners should see**, and **❓ likely questions**.

---

## Before the session (do not skip)

| When | Task |
|---|---|
| Day before | Run the notebook top to bottom on a fresh Colab T4. Note the §6 numbers and the §8 drift table: you will quote them. |
| Day before | Zip `outputs/adapters/` and keep it in Drive. This is your **fallback** if training stalls live (see "Contingencies"). |
| 30 min before | Open the notebook from the Colab badge, attach a T4, **Run all** (install stops it) → **Restart session and run all**. Colab may ask to grant `HF_TOKEN`: **Cancel**. |
| 30 min before | Have the session map (top of the notebook) on screen. |

**Positioning line (say it in the first minute):** *"Today is a lab, not a lecture. We change one model's behaviour
on purpose, and we measure every change. If we can't measure it, it didn't happen."*

---

## §0 · Setup (inside the first 10 minutes, runs while you talk)

▶ 0a (install), restart, 0b (imports), 0c (generate data).

🎙 "We pin versions because the Hugging Face fine-tuning APIs move every few weeks. A notebook that worked in
October can fail in December."

🎙 On 0c: "This data is synthetic, but every field is checked against the text. Remember that: an **invented
label** teaches the model to invent. We come back to it in §2."

---

## §1 · Baseline model behaviour (⏱ 10 min)

▶ §1 load cells → **1c (print the four inputs)**, then STOP.

🤔 **Ask:** "Write down the JSON you'd expect for each of these four. Which ones will a 0.5B model get wrong?"
Point at `Avl Bal` and the phone number.

▶ The base-model table (1c second cell) and **1d**.

👀 Learners will see a mix of the following. (Qwen-0.5B-Instruct usually *does* produce JSON, which makes the point sharper.)
- pretty-printed JSON, sometimes in ```` ```json ```` fences or with an intro sentence
- **wrong normalisation**: `"currency": "INR"` for a `$` amount, `"payment_method": "paytm"` instead of `wallet`
- **`""` instead of `null`**, and **invented** values (`"street": "1234 Main Street"` for "do you ship to Denver?")
- the **balance** taken as the amount, or the phone number as the postcode

🎙 "Look at 1d: the raw reply is often parseable. If we stopped at 'is it JSON?' we'd call this model fine. It
isn't: the *values* and the *contract* (enums, nulls, key names) are wrong. Prompting asks; fine-tuning changes
the default."

❓ *"Why not just use a bigger model, or JSON mode?"* Constrained decoding (JSON mode or grammars) guarantees
**syntax**, not **values**: it would still put the balance in `amount`. Bigger models cost more per call. A
0.5B model plus a 35 MB adapter is cheap to run at volume. In production, use both: fine-tuning for the values,
constrained decoding or validation for the syntax.

---

## §2 · Preparing the SFT dataset (⏱ 20 min)

▶ 2a → 2b → 2c, one at a time.

🎙 2a: "One canonical answer per input: compact JSON, fixed key order, `null` for missing. Consistency is the spec."

🎙 2b: "This is what the model really reads. `<|im_start|>assistant` is the cue that says 'now you speak'. If our
training format differed from this, we'd be teaching a dialect the model has never seen."

🎙 2c: "Numbers split into several tokens. `12042.25` is about five predictions in a row, which is one reason
amounts are the hardest field."

▶ **2d (masking).** This is the key conceptual moment, so slow down.

🤔 **Ask:** "What fraction of the tokens in this example are the answer?" (≈30%.)

🎙 "Without masking, 70% of our training signal teaches the model to recite our system prompt, which it is
given anyway. With `-100` labels on the prompt, all the learning goes into the answer, **including the `<|im_end|>`
token**. That's how the model learns to *stop* instead of adding 'Hope this helps!'"

▶ 2e (good vs bad samples) and the linter on the real data.

🤔 For each bad row, **ask** "what will a model trained on 1,000 of these do?" before you reveal the discussion.

🎙 "The invented-value row is the most dangerous: it trains confident hallucination. And notice the linter
runs **before** we spend GPU minutes. That's the habit to take home."

▶ 2f.

❓ *"How many examples do we need?"* For a narrow format task: hundreds, not millions. Coverage of the hard
cases matters more than volume: 25% of our rows are edge patterns on purpose.

---

## §3 · Adapter A: payment (⏱ 30 min)

▶ 3a. 🎙 Walk the memory table. "4-bit is why a 7B model fine-tunes on a free GPU. The base is **frozen and
compressed**; only the adapters train, at higher precision."

▶ 3b. 🤔 **Ask first:** "What percentage of parameters will be trainable: 50, 10 or 1?" Then run.

👀 ~8.8M trainable, **~1.7%**. The printed `q_proj` shows `base_layer` + `lora_A (896→16)` + `lora_B (16→896)`.

🎙 "`B` starts at zero, so at step 0 the model is *exactly* the base model. Training only ever adds a small,
low-rank correction."

▶ 3c (config). Point at: effective batch 16, LR 2e-4, `packing=False` (required for masking), `data_collator=collator`.

▶ 3d **train** (~2 min on T4). While it trains:
- 🤔 "How many of the 60 steps until the loss is near zero?" (Verified run: ~0.15 at step 5, <0.01 by step 15.)
- Use the time to explain **α/r scaling**, and why LoRA LRs are about 10× full fine-tuning LRs.

▶ Loss plot + fingerprint.

🎙 "Identical fingerprint before and after training. The base did not change by a single bit. Everything we
learned lives in a 35 MB file."

🎙 "**Loss is not accuracy.** It measures how well we predict *our* labels. Whether we're right on new inputs is §6."

▶ 3e (base vs adapter on four inputs). Discuss what's still wrong, typically a date or payment-method edge.

▶ 3f save. 👀 `adapter_model.safetensors` ≈ 35 MB.

❓ *"Why r=16?"* Narrow task, small data. An exercise at the end compares r=4 and r=64.
❓ *"Could we merge the adapter into the base?"* Yes (`merge_and_unload`) for single-task deployment. But then you
lose adapter switching, which is §5.

---

## §4 · Adapter B: address (⏱ 20 min)

▶ The first cell trains B (fresh base, same recipe, wrapped in `train_adapter`).

🎙 "We've seen every step once, so here they're packaged into one function. Same base model, new adapter. Adapter A is
on disk, untouched, and the fingerprint line proves the base is still identical."

While training (~2 min): 🤔 "Which address field will be hardest?" (`street` with landmarks; `postal_code`
next to a phone number; city-only messages where everything else must be `null`.)

▶ Inference + save. Check the phone-number row and the city-only row together.

🎙 "Two skills, ~35 MB each, one shared base. Full fine-tuning would mean two full models: 2 × 1 GB here, 2 × 14 GB for a 7B model."

---

## §5 · Adapter switching (⏱ 10 min)

▶ Load the base once plus both adapters. 👀 `adapters loaded: ['payment', 'address']`.

▶ The switching table. 🎙 "`set_adapter` doesn't reload anything. It changes which small matrices are added in.
Note the base row: inside `disable_adapter()` we're back to §1 behaviour."

🤔 **Ask:** "What happens if we send a bank SMS to the address adapter?" ▶ 5b.

🎙 "It produces a perfectly valid **address-shaped** JSON from a bank SMS. Switching selects a *behaviour*; it
doesn't check that the behaviour fits the input. Routing is a separate component with its own errors and
its own tests."

❓ *"How do real systems route?"* An upstream field (which form or queue the text came from), a tiny classifier, or
rules. In serving, vLLM/TGI/LoRAX batch requests for different adapters on one GPU.

---

## §6 · Evaluation (⏱ 15 min)

▶ Metric table (read the "Misses" column aloud: each metric is blind to something).

▶ Schema + scorer, then **evaluate all four variants** (~1–2 min batched on T4).

👀 Verified T4 run: in-distribution, the adapters score **100%** on every metric, while the base model has 0% exact match
and invents values in ~60% of records. On the **challenge** rows (never-seen phrasings) adapter exact match drops to
**36% (payment)** and **71% (address)**, with 50% / 29% silent failures. Quote your own dry-run numbers.

🎙 "Perfect on familiar data, 36% on new phrasings. If we'd only built the first test set, we'd ship with false confidence."

🎙 On the base column: "If the base's *silent failure* rate looks low, check why. Its outputs rarely pass the schema
at all, so there's nothing to fail silently. Always ask what the denominator is."

▶ 6b field chart + edge-vs-standard table. 🎙 "Averages hide the edge cases. The `balance_distractor` row is
where real money goes wrong."

▶ 6c silent failures. **This is the slide to linger on.**

🎙 "Every automated format check passes on these rows, and they're wrong. Only three things catch them: a
**labelled test set**, **grounding checks** (is the value even in the input?), and **business rules**. Training
loss would never show you this."

❓ *"Field accuracy or exact match?"* Both. Per field, decide on a **criticality**: amount and transaction id must be
exact; payee spelling may be tolerable.

---

## §7 · DPO (⏱ 10 min, conceptual; keep to time)

▶ The pairs table. 🎙 "SFT says 'this is right'. Preferences say 'this is *better than* that'. Both of these
can be valid JSON, but one has a preamble, one invented an id, one used the balance."

▶ 7b (one DPO step on our model). Explain the formula with the table:
- reward = how much more the *policy* likes a reply than the *reference* does (×β)
- loss = small when chosen's reward clearly beats rejected's

🎙 "SFT already pushed most margins positive. The corruption types with the **smallest margin** are what
preference data would fix next."

Show the `DPOTrainer` snippet only. **Do not run a DPO training job.**

🎙 Close with: "DPO **complements** SFT. It doesn't fix wrong labels, and it doesn't replace §6."

---

## §8 · Production patterns (⏱ 5 min)

▶ 8a. Four broken outputs → four precise validation errors. 🎙 "This is your last line of defence before the
database."

▶ 8b. Show one log line. 🎙 "We hash the input rather than storing it raw (PII). Each record has the adapter
version, latency, errors and decision. That log is your debugging tool, your audit trail and your next training set."

▶ 8c drift. 👀 Length PSI ≈ 0.08 (validation) vs ≈ 0.77 (next week), unseen words 2% → 43%, while field accuracy only
dips (1.00 → 0.96): the input signals fire *before* accuracy collapses, and there was *no model change*.

🎙 "Models don't rot; the world moves. Alert on these signals, label a sample, retrain the adapter, re-run the
**same** test suite, then promote v2. With adapters, that loop takes minutes."

---

## §9 · Consolidation (⏱ 5 min)

▶ The recap table: your run's base vs adapter numbers.

Walk the workflow diagram once, then the seven takeaways. End with the key line:

> **Reliable structured extraction needs more than valid JSON.** It needs the right training data, effective
> fine-tuning, task-specific evaluation, and production checks that catch incorrect or incomplete outputs.

Point to the "Try it yourself" exercises for homework. Take questions.

---

## Contingencies

| Problem | Do this |
|---|---|
| Install or CUDA errors | Appendix table at the bottom of the notebook. `!pip install -U bitsandbytes` + restart fixes most of them. |
| Training is too slow (shared GPU) | Normal is ~2 min/adapter. If much slower, set `num_train_epochs=1` in `make_config`, or use the fallback below. |
| Colab disconnects mid-session | Re-run 0b → 2f (about 1 min; data and model are cached), upload `adapters.zip` to `outputs/`, unzip it, and skip straight to §5. §5–§9 only need the two adapter folders. |
| Some learners have no GPU | They follow on your screen; the notebook says "No GPU" in 0b. The CPU path is for testing only and is too slow for class. |
| Out of time | Shorten §7 to the pairs table and the key points (skip 7b), and §8 to 8a. Never skip §6c (silent failures). |

## Timing summary

| § | Planned | Cumulative |
|---|---|---|
| 1 Baseline | 10 | 10 |
| 2 Dataset | 20 | 30 |
| 3 Adapter A | 30 | 60 |
| 4 Adapter B | 20 | 80 |
| 5 Switching | 10 | 90 |
| 6 Evaluation | 15 | 105 |
| 7 DPO | 10 | 115 |
| 8 Production | 5 | 120 |
| 9 Consolidation | 5 | 125 → take 5 min from §2 if needed |
