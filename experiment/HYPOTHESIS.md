# Hypothesis (written 2026-12-24, before any run)

This file is the pre-registration. It is committed before Phase 1 starts so the prediction and the
decision rule cannot be adjusted to fit the results. If anything here changes after a run, the change
goes in a dated note at the bottom, not into the text above it.

Revised once on 2026-12-24, still before any run: the depth 12 sweep became part of Phase 1, and
the Phase 3 rule below replaced "run the speedrun with whatever wins". A review of the GPU spend
pointed out that a winner at depth 8 says little on its own about depth 24.

## Question

What tokenizer vocabulary size trains the best small GPT in a fixed five minutes on one H100?

Karpathy's two training repos disagree. nanochat trains its tokenizer with 32,768 tokens
(`scripts/tok_train.py`, default `--vocab-size`). autoresearch uses 8,192 (`prepare.py`,
`VOCAB_SIZE`). nanochat's experiment log (`dev/LOG.md` at commit `92d63d4`) records many
architecture experiments but no vocab size sweep.

## Why it is not obvious

A bigger vocabulary has two opposite effects in this model:

- **Each token carries more text.** The model reads more bytes per training step, and each
  prediction covers more of the text.
- **The model gets bigger and slower.** The token embedding table, the value embedding tables
  (4 of 8 layers at depth 8) and the output layer all grow in proportion to the vocab. At depth 8,
  going from 8,192 to 32,768 takes the model from 50.3M to 125.8M parameters and raises training
  compute per token by 32% (`scripts/param_table.py`). The output scores for a batch also take
  4 times the memory, which forces a smaller micro-batch.
- Less obvious: with more tokens, each one appears less often in training, so rare tokens get
  fewer updates.

## Setup

| | |
|---|---|
| Harness | karpathy/autoresearch @ `228791f`, `train.py` and `prepare.py` with the knobs patch only |
| Model | depth 8 (Phase 1) and depth 12 (Phase 1b), everything else at autoresearch defaults |
| Training | fixed 300 seconds of training time (autoresearch `TIME_BUDGET`), compilation excluded |
| Data | ClimbMix shards 0 to 9 for training, pinned shard 6542 for validation |
| Arms | vocab 4,096, 8,192 (baseline), 16,384, 32,768. Each gets its own BPE tokenizer trained by `prepare.py` on the same text |
| Seeds | 1, 2, 3 for every arm at each depth (12 runs per depth, 24 in all). The seed changes weight initialization; data order is the same |
| Order | seed-major, vocab order rotated each seed |
| Micro-batch | start at 128; on out-of-memory, halve and retry. The optimizer batch stays 2^19 tokens through gradient accumulation |
| Metric | `val_bpb` from autoresearch's unmodified `evaluate_bpb` |
| Hardware | one NVIDIA H100 80 GB, whichever provider Adam rents |

## Prediction

A U shape over vocab size, with these specific calls:

1. 4,096 is worse than 8,192 (too little text per token).
2. 32,768 is worse than 8,192 at depth 8 (32% more compute per token plus a smaller micro-batch).
3. 16,384 versus 8,192: no prediction. This is the open question.

## Decision rule

An arm differs from the 8,192 baseline only if its mean `val_bpb` over seeds is lower (better) or
higher (worse) by more than `max(2 x pooled standard deviation of the two arms, 0.002)`. Otherwise
the call is "no clear difference". `scripts/summarize.py` computes this; it is not judged by eye.

The calls against 8,192 at each depth are the Phase 1 result. They are published whatever they show.

What happens next (Phase 3, the GPT-2 speedrun):

- **It runs as a pair on one 8xH100 node:** nanochat's default 32,768 and the winner, on the same
  machine, so the comparison is fair. Never the winner alone: one run per side cannot separate a
  vocab effect from run-to-run noise, and without 32,768 on the same node there is nothing to
  compare against.
- **It is triggered only if** the same vocab size below 32,768 has the lowest mean at depth 8 and
  at depth 12, and beats 32,768 by the margin above at both depths. `scripts/summarize.py` reports
  this as `speedrun_trigger`; it is not judged by eye.
- **If the winner changes between depth 8 and depth 12,** or does not clear the margin, the pair is
  not run on this evidence. The drift is published as the finding: it is the scale threat below,
  measured.
- **If the pair is run without the trigger,** for example as a demonstration someone asked for, the
  README says so and does not present it as evidence about vocab size.

## Known threats to the result

- **Scale.** Depth 8 for five minutes is not depth 24 for two hours. Larger models have been
  reported to prefer larger vocabularies (Tao et al. 2024, "Scaling Laws with Vocabulary: Larger
  Models Deserve Larger Vocabularies", arXiv 2407.13623). Phase 1 can only say what is best at
  this size. The depth 12 sweep (`DEPTH=12 PHASE=1b`) shows whether the best size moves, and
  Phase 3 only runs on the evidence if it does not.
- **Hardware.** A fixed time budget makes results depend on the GPU. Another H100 provider could
  give slightly different numbers. All arms run on the same machine in one session.
- **Micro-batch.** Large vocabularies may run with a smaller micro-batch. That changes speed, not
  the math, and the speed cost is part of what a large vocabulary costs on this GPU. It is recorded
  per run.
- **Three seeds.** Enough to see differences larger than the seed noise, not enough for small ones.
  The 0.002 floor stops a tiny but consistent difference from being called a win.
- **nanochat's horizon rule.** In Phase 3, nanochat sets the number of training tokens from
  `transformer_matrices + lm_head`. A smaller vocab shrinks `lm_head`, so it also trains on fewer
  tokens (5.2% fewer at 8,192 than at 32,768 for depth 24). We keep nanochat's rule unchanged,
  because changing it would be a second change, and report the effect.

## Notes added after runs

**2026-12-24, after Phase 1 and 1b.** Nothing above this section was changed after the runs.

- Ran on one H100 80GB, 16:29 to 18:50 UTC, 24 runs, all `ok`. Commit `1982ef4` (this file with
  the rule) was public at 16:17 UTC.
- Prediction 1 (4,096 worse than 8,192): right at depth 8 (+0.0153) and depth 12 (+0.0202).
- Prediction 2 (32,768 worse than 8,192 at depth 8): wrong. No clear difference (−0.0015 against a
  margin of 0.0030). The reasoning assumed 32,768 would need a smaller micro-batch; at depth 8
  every arm fit 128.
- Open question (16,384 versus 8,192): 16,384 better at depth 8 (−0.0122); at depth 12 ahead by
  0.0101 but inside that depth's margin (0.0122), so no clear difference.
- Phase 3 rule: not triggered. Depth 8's winner is 16,384, depth 12's lowest mean is 32,768
  (better than 8,192 by 0.0122, margin 0.0099). Per the rule above, the drift is the finding and the
  speedrun pair is not run on this evidence.
- Deviations from the setup: at depth 12 every arm ran out of memory at micro-batch 128 and ran at
  64 (gradient accumulation keeps the optimizer batch the same). The machine had 4 CPU cores; MFU
  held at 38% to 45%.
- A first attempt crashed in every run because the machine had no C compiler for `torch.compile`.
  Its 20 rows are kept in `results/parked-2026-12-24-no-c-compiler/` and are not counted. After
  installing gcc, the whole sweep was rerun from the start.
- `scripts/summarize.py` changed once after the runs: `--tsv` given with no paths now means "no
  runs" instead of "the default files". It only affected a test; the verdicts are identical.
