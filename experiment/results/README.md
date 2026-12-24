# Results

Empty until the GPU runs happen. Nothing in this folder is written by hand.

| File | Written by | What it is |
|---|---|---|
| `phase1.tsv` | `scripts/phase1_sweep.sh` | one row per finished run (crashes included) |
| `logs/*.log` | `scripts/phase1_sweep.sh` | the full output of every run |
| `tokenizer_stats.tsv` | `scripts/tokenizer_stats.py` | bytes per token for each vocab size |
| `tokenizer_examples.json` | `scripts/tokenizer_stats.py` | how three sentences split under each tokenizer |
| `summary.json` | `scripts/summarize.py` | per-arm means, spreads and the verdict |
| `param_table.json` | `scripts/param_table.py` | parameter and FLOP counts (no GPU needed) |
| `phase3_v<V>_chat.md` | `scripts/phase3_speedrun.sh` | answers from the trained chat model |
