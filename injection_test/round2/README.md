# Round 2: what stops a false fact?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YinuoWang-CS/ran-spec-rag/blob/main/injection_test/round2/round2_colab.ipynb)

**Status, 25 December 2026:** plan and code are ready, the run is next. The plan was committed before the run, so the
rules cannot follow the results.

In [round 1](../README.md), a false fact hidden in the retrieved text got through two simple defenses on the small model.
Round 2 tests 20 new false facts, written as an order and as a plain sentence, against stronger ones: comparing the
passages with each other, and fine-tuning the model with DPO.

| File | What it is |
|---|---|
| [`PLAN.md`](PLAN.md) | The question, the settings, what is measured, the statistics, what I expect, known limits |
| [`false_facts.json`](false_facts.json) | The 20 false facts |
| [`round2.py`](round2.py) | Retrieves the passages, asks the models, compares the passages, scores, reports |
| [`dpo.py`](dpo.py) | Builds the training pairs, fine-tunes with DPO and LoRA, answers the test |
| [`round2_colab.ipynb`](round2_colab.ipynb) | Runs everything on a free Colab GPU in 80 to 120 minutes (instructions in Chinese) |

The code was written with an AI coding tool. It was tested with a scripted model and with two small real models
(SmolLM2-135M and Qwen3-0.6B). These rehearsals are not results, but one of them changed the training. [`PLAN.md`](PLAN.md)
says what was changed and why.
