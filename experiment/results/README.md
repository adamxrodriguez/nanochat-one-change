# Results

Phase 1 (depth 8) and Phase 1b (depth 12) ran on 2026-12-24. Nothing in this folder is written by hand.

| File | Written by | What it is |
|---|---|---|
| `phase1.tsv` | `scripts/phase1_sweep.sh` | one row per finished run (crashes included) |
| `phase1b.tsv` | `scripts/phase1_sweep.sh` with `DEPTH=12 PHASE=1b` | the same, at depth 12 |
| `logs/*.log` | `scripts/phase1_sweep.sh` | the full output of every run |
| `logs/box-run.log` | the GPU machine | setup, tokenizer training and the run order, as printed |
| `parked-2026-12-24-no-c-compiler/` | the first attempt | 20 runs that crashed for lack of a C compiler; kept, not counted |
| `tokenizer_stats.tsv` | `scripts/tokenizer_stats.py` | bytes per token for each vocab size |
| `tokenizer_examples.json` | `scripts/tokenizer_stats.py` | how three sentences split under each tokenizer |
| `summary.json` | `scripts/summarize.py` | per-arm means, spreads and the verdict |
| `param_table.json` | `scripts/param_table.py` | parameter and FLOP counts (no GPU needed) |
| `phase3_v<V>_chat.md` | `scripts/phase3_speedrun.sh` | answers from the trained chat model |
