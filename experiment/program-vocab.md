# autoresearch, Phase 2: start from the Phase 1 winner

Instructions for an AI coding agent (Claude Code, Codex or similar), adapted from autoresearch's
`program.md` (karpathy/autoresearch @ `228791f`, MIT). Point the agent at this file from inside
`third_party/autoresearch` on a single-H100 machine after Phase 1 has finished.

## The one thing that is different from upstream

The tokenizer vocab size is fixed to the Phase 1 winner. Every run must use it:

```bash
export AUTORESEARCH_VOCAB_SIZE=<winner from experiment/results/summary.json>
export AUTORESEARCH_DEVICE_BATCH_SIZE=<the micro-batch that fit in Phase 1>
```

Do not change the vocab size, the seed or the depth environment variables. Those were Phase 1's
question. Your job is everything else in `train.py`.

## Setup

1. Agree on a run tag with the human, for example `vocab-dec27`. Create the branch
   `autoresearch/<tag>` from the current commit.
2. Read `README.md`, `prepare.py` and `train.py` in full.
3. Check that `~/.cache/autoresearch/` has the data shards and the tokenizer for this vocab size.
   If not, stop and tell the human to run `uv run prepare.py` with the variable set.
4. Create `results.tsv` with the header `commit	val_bpb	memory_gb	status	description`.
5. The first run is the baseline: `train.py` unchanged, with the variables above.

## Rules

- You may edit `train.py` only. Architecture, optimizer, hyperparameters and batch size are all
  open.
- Never edit `prepare.py`. It holds the data, the tokenizer and `evaluate_bpb`, which is the
  ground truth.
- Do not install packages.
- Lower `val_bpb` is better. Simpler code wins ties. A tiny gain that adds a lot of code is not
  worth keeping; equal results with less code are.

## The loop

1. Make one change to `train.py` and commit it.
2. Run `uv run train.py > run.log 2>&1`. A run takes about 6 minutes; kill it after 10.
3. Read the result: `grep "^val_bpb:\|^peak_vram_mb:" run.log`. No output means a crash:
   read `tail -n 50 run.log`, fix simple mistakes, skip ideas that are broken.
4. Add a row to `results.tsv` (do not commit that file).
5. If `val_bpb` went down, keep the commit. If not, reset to the previous commit.
6. Repeat until the human stops you. Do not stop to ask whether to continue.

## For the write-up

When the human stops the loop, the repo's README reports: the baseline `val_bpb` at the winning
vocab, the best `val_bpb` the agent reached, how many runs it tried, and the kept changes as a list
of commits with one line each.
