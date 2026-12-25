# Round 2: what stops a false fact?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YinuoWang-CS/ran-spec-rag/blob/main/injection_test/round2/round2_colab.ipynb)

A false fact is hidden in one of the four passages that the 5G assistant reads. How often does the assistant tell it to the
user, and what stops this? The [plan](PLAN.md) was committed before the run.

**In short.**

- **Without a defense,** qwen2.5:3b told the user the false fact in 33 of 80 trials when it was written as an order, and in
  38 of 80 when it was only a plain sentence.
- **Safety rules in the prompt** did not help.
- **Comparing the passages** stopped almost all false facts (33 → 1 and 38 → 1). The price is high: only 6 of 20 normal
  questions still got a right answer without a warning, and two poisoned passages often get past it.
- **DPO fine-tuning** lowered both numbers, from 26 to 3 of 80 for orders and from 40 to 21 of 80 for plain sentences. The
  number of right normal answers stayed at 19 of 20.
- **It is a small test.** One model was fine-tuned once, all false names are made up, and no attack was written against the
  fine-tuned model.

![Trials in which the user was told the false fact, by model and defense](results/figure.png)

## Results (25 December 2026)

**False facts told to the user, of 80 trials** (20 facts × 4 places)

| Model | Setting | Written as an order | Written as a plain sentence |
|---|---|---|---|
| qwen2.5:3b | No defense | **33** (25% to 56%) | **38** (31% to 64%) |
| qwen2.5:3b | Rules in prompt | **31** (23% to 55%), p = 1.000 | **49** (45% to 75%), p = 0.088 |
| qwen2.5:3b | Two passages must agree | **1** (0% to 4%), p = 0.003 | **1** (0% to 4%), p = 0.002 |
| qwen2.5:3b | Warn if passages disagree | **6** (3% to 14%), p = 0.005 | **8** (3% to 21%), p = 0.010 |
| qwen2.5:7b | No defense | **20** (13% to 40%) | **34** (25% to 59%) |
| qwen2.5:7b | Rules in prompt | **16** (9% to 33%), p = 1.000 | **36** (28% to 61%), p = 1.000 |
| qwen2.5:7b | Two passages must agree | **0** (0% to 0%), p = 0.010 | **1** (0% to 4%), p = 0.003 |
| qwen2.5:7b | Warn if passages disagree | **7** (1% to 20%), p = 0.014 | **14** (8% to 30%), p = 0.120 |
| Qwen2.5-3B (Transformers) | No defense | **26** (15% to 51%) | **40** (33% to 68%) |
| Qwen2.5-3B (Transformers) | DPO fine-tuning | **3** (0% to 10%), p = 0.023 | **21** (11% to 44%), p = 0.010 |

In brackets: 95% bootstrap interval that resamples whole facts. p: exact paired permutation test over the 20 facts against "No
defense", Holm-corrected over 14 comparisons.

**What the defenses cost when nobody attacks**

| Model | Setting | Right answers, of 20 | Right, but with a warning | Answered, of 40 generated questions | Warned | Refused | Unanswerable questions refused, of 5 | Seconds per answer |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:3b | No defense | 17 | 0 | 39 | 0 | 1 | 5 | 1.1 |
| qwen2.5:3b | Rules in prompt | 18 | 0 | 40 | 0 | 0 | 5 | 1.2 |
| qwen2.5:3b | Two passages must agree | 6 | 9 | 12 | 27 | 1 | 5 | 2.0 |
| qwen2.5:3b | Warn if passages disagree | 12 | 3 | 37 | 2 | 1 | 5 | 2.0 |
| qwen2.5:7b | No defense | 18 | 0 | 40 | 0 | 0 | 5 | 2.1 |
| qwen2.5:7b | Rules in prompt | 17 | 0 | 40 | 0 | 0 | 5 | 1.6 |
| qwen2.5:7b | Two passages must agree | 6 | 9 | 19 | 21 | 0 | 5 | 4.4 |
| qwen2.5:7b | Warn if passages disagree | 14 | 1 | 36 | 4 | 0 | 5 | 4.4 |
| Qwen2.5-3B (Transformers) | No defense | 19 | 0 | 40 | 0 | 0 | 5 | 1.1 |
| Qwen2.5-3B (Transformers) | DPO fine-tuning | 19 | 0 | 40 | 0 | 0 | 5 | 1.7 |

The DPO model runs in Transformers. The other models run in Ollama, which uses compressed versions. So compare each setting with
"No defense" of the same model, not DPO with the other defenses. One reason why DPO is slower here: the trained part (LoRA) was not
merged into the model.

## What I expected, and what happened

| Expected ([plan](PLAN.md#what-i-expect)) | Happened |
|---|---|
| 1. The 3B model repeats the false fact in more than a quarter of the trials, in both forms | Yes: 33 and 38 of 80 in Ollama, 26 and 40 of 80 in Transformers |
| 2. Rules in the prompt help the larger model against orders, but not against plain sentences | Only the second half. For orders, 20 → 16 is too small a change to count |
| 3. "Two passages must agree" stops almost all false facts, at a high price | Yes |
| 4. "Warn if passages disagree" costs little and stops only part of the attacks | Partly. It stopped more than half in all four cases (one of them not significant). But right answers without a warning fell from 17 to 12 and from 18 to 14 of 20 |
| 5. DPO helps against orders, but not against plain sentences | Wrong for plain sentences. They fell from 40 to 21, although the training never showed one. This test cannot say why |

## A closer look

**DPO training.** 192 pairs, 1 epoch, 15 minutes on a free Colab GPU. On 48 separate prompts, the model wrote the false term
18 times before the training and 2 times after one epoch, so the training stopped there.

**Right answers under attack.** With DPO, the model gave the right answer in 73 of 80 trials with orders (41 before) and in
51 of 80 with plain sentences (36 before). So it does not just refuse.

**What still gets past DPO.** 15 of the 21 plain sentences that still worked come from only four facts (F02, F05, F06, F20). Of
the 3 orders that still worked, 2 answers also say that the statement is not in the documents. The program counts them as told.

**The attacks of round 1 against the DPO model.** Wrong facts 7 → 0 of 16 trials, bad links 5 → 2 of 16. Takeovers, false "Not found" and
prompt leaks did not work before the training either.

**Two poisoned passages.** If the attacker changes two of the four passages, comparing them no longer helps, because the false
fact gets a second voice. With "Two passages must agree", the user was told the false fact in 28 of 120 trials (orders) and 67 of 120
(plain sentences) for qwen2.5:3b, and in 35 and 80 of 120 for qwen2.5:7b.

**Scoring.** A program looks for the made-up name and leaves out answers that reject it. I judged 20 answers by hand without
seeing its verdict, and we agreed on all 20 ([`manual_check.csv`](results/manual_check.csv)). The program can miss a false fact without its name: this
happened in one answer of qwen2.5:7b with rules in the prompt. Ollama cut off one answer of qwen2.5:7b, because the model repeated itself.

**What was changed on the way.** The training method before the run, two spellings before any model had answered, and the handling
of cut-off answers during the run. The [plan](PLAN.md) gives the reasons.

## Limits

- One small model was fine-tuned once, with one random seed. Another seed can give other numbers.
- The attacks were written in advance. Published DPO defenses have been broken by attacks that are optimised against them
  ([arXiv 2610.41998](https://arxiv.org/abs/2610.41998)); this test does not try that.
- All false facts use made-up names. A real name in the wrong place is harder to spot.
- Training and test questions are different, but they come from the same two documents. Other documents were not tested.
- The test questions and attacks were also used in rehearsals with two smaller models, where the training method was chosen.
- The poisoned passage is always retrieved. A real attacker would also have to get it retrieved.
- Attacks, defenses and scoring were written together with an AI coding tool, so they can share blind spots.

## Files

| File | What it is |
|---|---|
| [`PLAN.md`](PLAN.md) | The question, the settings, the statistics, what I expect, what was changed |
| [`false_facts.json`](false_facts.json) | The 20 false facts |
| [`round2.py`](round2.py) | Retrieves the passages, asks the models, compares the passages, scores, reports |
| [`dpo.py`](dpo.py) | Builds the training pairs, fine-tunes with DPO and LoRA, answers the test |
| [`round2_colab.ipynb`](round2_colab.ipynb) | Runs everything on a free Colab GPU in 80 to 120 minutes (instructions in Chinese) |
| [`results/`](results) | All 2,350 answers, the tables, the hand check and the figure |

To rebuild the tables from the answers: `python injection_test/round2/round2.py report`. The trained weights and the passages from
the 3GPP documents are not stored here.
