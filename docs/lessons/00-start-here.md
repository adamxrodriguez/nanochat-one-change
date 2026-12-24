# 00 · Start here

This repo is a small, real research project, written so you can learn from it. It trains GPT
style language models with Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat) and
[autoresearch](https://github.com/karpathy/autoresearch), changes one thing (the tokenizer's
vocabulary size), and measures what happens.

You do not need a GPU to follow the lessons. Every number that can be computed without training
is computed by a script you can run on a laptop.

## The lessons, in order

| # | Lesson | You will be able to explain |
|---|---|---|
| 01 | [Tokens](01-tokens.md) | what a tokenizer does, how BPE builds a vocabulary, what vocab size trades off |
| 02 | [The model](02-the-model.md) | the parts of a GPT and exactly where vocab size shows up |
| 03 | [Pretraining](03-pretraining.md) | next-token prediction, batches, the Muon and AdamW optimizers, learning rate schedules |
| 04 | [Bits per byte](04-bits-per-byte.md) | why loss per token cannot compare tokenizers, and what can |
| 05 | [A fixed time budget](05-fixed-time-budget.md) | how autoresearch makes very different models comparable |
| 06 | [Running an experiment](06-running-an-experiment.md) | hypotheses, seeds, noise, decision rules, and why negative results count |
| 07 | [Agents as researchers](07-agents-as-researchers.md) | the autoresearch loop, and when to use an agent versus a for-loop |
| 08 | [The GPT-2 speedrun](08-the-gpt2-speedrun.md) | the full nanochat pipeline, the CORE score, and what $48 buys |

## Try it now (no GPU)

```bash
python3 scripts/param_table.py          # what the dial does to the model, in numbers
python3 -m unittest discover -s tests   # the checks this repo runs on itself
open dashboard/index.html               # the dashboard and the tokenizer playground
```

## Words used in every lesson

| Word | Meaning here |
|---|---|
| token | one piece of text the model reads, as a number |
| vocabulary (vocab) size | how many different tokens exist |
| parameter | one number the model learns; models are counted in millions (M) |
| FLOPs | floating point operations: a count of arithmetic, used to measure compute |
| loss | how wrong the model's next-token guesses are, in nats; lower is better |
| val_bpb | validation bits per byte: the loss measured on held-out text, per byte of text |
| depth | number of transformer layers; nanochat's single size dial |
| arm | one setting being compared (one vocab size) |
| seed | the starting point for random numbers; different seeds give slightly different runs |
| H100 | the NVIDIA data center GPU these scripts are written for |
