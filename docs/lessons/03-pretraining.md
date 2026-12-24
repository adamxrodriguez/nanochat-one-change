# 03 · Pretraining

Pretraining teaches the model to predict the next token on a very large amount of ordinary text.
Everything a base model knows comes from this one task.

## One training step (autoresearch `train.py`)

1. **Take a batch.** Rows of 2,048 tokens from the training shards. Every row starts with a
   beginning-of-document token, and documents are packed tightly so nothing is wasted on padding
   (`make_dataloader` in `prepare.py`).
2. **Predict.** For every position, the model scores all V possible next tokens.
3. **Score the guess.** Cross-entropy loss: how surprised the model was by the token that actually
   came next. Lower is better.
4. **Learn.** Backpropagation computes how each parameter should move to lower the loss, and the
   optimizer moves it.

The **optimizer batch** is 2^19 = 524,288 tokens. A GPU cannot hold all of that at once, so
`train.py` splits it into micro-batches (128 rows x 2,048 tokens = 262,144 tokens) and adds up the
results before updating: this is **gradient accumulation**. If a big vocabulary needs a smaller
micro-batch to fit in memory, accumulation adds steps and the math stays identical; only speed
changes. That is how `scripts/phase1_sweep.sh` handles out-of-memory errors.

## Two optimizers at once

autoresearch uses `MuonAdamW`:

- **Muon** for the 2D weight matrices inside the transformer blocks. It orthogonalizes each update
  (a few cheap matrix multiplications, "polar express" in the code), so no single direction
  dominates.
- **AdamW** for everything else: the embedding tables, `lm_head`, and per-layer scalars. Each
  group gets its own learning rate. The embeddings use a high one (0.6), `lm_head` a low one
  (0.004).

## Schedules

Settings change over a run, based on the fraction of the time budget used:

- **Learning rate:** constant for the first half, then a straight line down to zero
  (`WARMDOWN_RATIO = 0.5`).
- **Muon momentum:** ramps from 0.85 to 0.95 over the first 300 steps.
- **Weight decay:** starts at 0.2 and falls to zero.

## Why vocab size touches all of this

A bigger vocab means bigger embedding tables (AdamW, high learning rate, updated only for tokens
that appear in a batch), a bigger `lm_head` (more compute every step), and bigger score tensors
(more memory, maybe a smaller micro-batch). None of the settings above were tuned for vocabularies
other than 8,192. Phase 1 deliberately leaves them alone: changing them too would be a second
change.

## Check yourself

1. Why does gradient accumulation give the same update as one big batch?
2. An embedding row for a rare token is updated only when that token appears. What does that mean
   for a 32,768-token vocabulary trained for 5 minutes?
3. Why would retuning learning rates for each vocab size make the experiment harder to read?

Next: [04 · Bits per byte](04-bits-per-byte.md)
