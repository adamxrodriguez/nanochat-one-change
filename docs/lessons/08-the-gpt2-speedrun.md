# 08 · The GPT-2 speedrun

In 2019 OpenAI trained GPT-2 (the largest version, which nanochat counts as 1.6B parameters) on 32 TPU v3 chips for 168 hours, about $43,000
at the time. nanochat's `runs/speedrun.sh` trains a model that beats it in under two hours on one
8xH100 node. The nanochat README puts that at about $48, at $3 per GPU hour.

![nanochat pipeline](../diagrams/pipeline.svg)

## The pipeline

| Step | Script | What happens |
|---|---|---|
| 1. Data | `python -m nanochat.dataset -n 170` | downloads about 170 shards of ClimbMix web text |
| 2. Tokenizer | `python -m scripts.tok_train` | trains BPE on about 2 billion characters (32,768 tokens by default) |
| 3. Pretrain | `scripts.base_train --depth=24 --target-param-data-ratio=8 --fp8` | the expensive part, using all 8 GPUs |
| 4. Evaluate | `scripts.base_eval` | CORE score, bits per byte, sample text |
| 5. Finetune | `scripts.chat_sft` | teaches conversation format, tool use, multiple choice |
| 6. Chat | `scripts.chat_cli` | talk to it |

`scripts/phase3_speedrun.sh` copies `runs/speedrun.sh`, changes step 2's line to
`--vocab-size=$VOCAB`, prints the diff so you can see it is one line, and runs it.

## How "beats GPT-2" is measured: CORE

CORE is an average over 22 benchmark tasks from the DCLM paper (ARC, MMLU and others). GPT-2's
score is 0.256525. A run counts if its CORE is above that. The leaderboard reports training time
and also val_bpb, because CORE is noisy from run to run.

## One hidden interaction with vocab size

nanochat decides how long to train from the model size:

```python
# scripts/base_train.py at the pinned commit (simplified from lines 263 to 269)
scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
target_tokens = int(args.target_param_data_ratio * scaling_params)
```

`lm_head` grows with vocab, so a smaller vocab also means a shorter run:

```text
$ python3 scripts/param_table.py   (nanochat, depth 24)
| vocab  | lm_head | scaling params | training tokens vs 32768 |
| 8,192  | 12.6M   | 692.1M         | -5.2%                    |
| 16,384 | 25.2M   | 704.6M         | -3.4%                    |
| 32,768 | 50.3M   | 729.8M         | +0.0%                    |
```

And each of those tokens carries fewer bytes. We keep nanochat's rule as is (changing it would be
a second change) and report the effect next to the result.

## What a fair comparison needs

The leaderboard numbers come from older commits than the one this repo pins, so they are context,
not a baseline. A fair test of vocab size at full scale runs both the default (32,768) and the
variant on the same node with the same code: two runs, about $96. With one run, the honest claim
is "this model, with this vocab, beat (or missed) GPT-2's CORE in this many hours".

## Check yourself

1. Why does the leaderboard report val_bpb as well as CORE?
2. If Phase 1 says 16,384 wins at depth 8, why might it still lose at depth 24?
3. The speedrun trains a d24 model "slightly undertrained" (ratio 8 instead of the compute optimal
   10.5). Why would you undertrain on purpose in a race against the clock?

Back to [00 · Start here](00-start-here.md)
