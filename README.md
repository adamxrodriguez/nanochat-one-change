# nanochat, one change: tokenizer vocabulary size

**Train a GPT-2 class language model from scratch, change one thing, measure it, publish the result.**
Built on Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat) (a full LLM training
pipeline that beats GPT-2 for about $48) and [autoresearch](https://github.com/karpathy/autoresearch)
(a 5-minute experiment harness that an AI agent can drive overnight).

> **Status, 2026-12-24:** designed, built and tested locally. GPU runs not started yet.
> Every chart below that needs training data says "no runs yet" instead of showing a number.
> Results will land in [`experiment/results/`](experiment/results/) and this README will be
> updated from them.

![nanochat pipeline with the one change highlighted](docs/diagrams/pipeline.svg)

## The question

Karpathy's two repos disagree on one setting. nanochat trains its tokenizer with **32,768** tokens.
autoresearch uses **8,192**. His experiment log (`dev/LOG.md`) covers many architecture changes
(SwiGLU, mixture of experts, multi-token prediction, DyT, all negative) but has no vocab size sweep.

So: **which vocabulary size trains the best model in a fixed compute budget?** The metric,
validation bits per byte, was designed to make exactly this comparison fair
([lesson 04](docs/lessons/04-bits-per-byte.md)).

## What changed

On the nanochat side, one line of `runs/speedrun.sh`:

```diff
-python -m scripts.tok_train
+python -m scripts.tok_train --vocab-size=$VOCAB
```

On the autoresearch side, a [small patch](experiment/patches/autoresearch-knobs.patch) (11 lines
added, 6 removed) turns four
constants into environment variables (vocab size, seed, depth, micro-batch) and prints them in the
run summary. With the variables unset it behaves exactly like upstream, and the metric code is
untouched. Both facts are checked by tests.

## Before spending a dollar: what the dial does

Counted from the code by [`scripts/param_table.py`](scripts/param_table.py) (no GPU needed). The
script is checked against autoresearch's own sample output: 50.3M parameters and 39.8% GPU
utilization at depth 8, vocab 8,192.

| vocab | token tables | lm_head | transformer | total | FLOPs per token | vs 8,192 |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 10.5M | 2.1M | 25.2M | 37.7M | 226M | -5% |
| **8,192** | 21.0M | 4.2M | 25.2M | **50.3M** | 239M | baseline |
| 16,384 | 41.9M | 8.4M | 25.2M | 75.5M | 264M | +11% |
| 32,768 | 83.9M | 16.8M | 25.2M | 125.8M | 315M | +32% |

At 32,768, two thirds of the model is lookup tables, which cost almost no compute. Only the output
layer adds real work. Bigger vocab means more text per token, a much bigger model, and somewhat
more compute. Which effect wins is the experiment.

![Where vocab size lives in the model](docs/diagrams/model.svg)

## How the experiment works

![Experiment plan](docs/diagrams/experiment-design.svg)

1. **Phase 1, sweep (1xH100, about 3.5 hours, about $11).** Four vocab sizes x three seeds on
   autoresearch's harness, exactly 5 minutes of training each, scored on a pinned validation
   shard. Run at depth 8, then again at depth 12 to see whether the winner moves as the model
   grows. The prediction and the rules are in [`experiment/HYPOTHESIS.md`](experiment/HYPOTHESIS.md),
   committed before any run.
2. **Phase 2, optional (1xH100, overnight).** Hand the winning vocab to the autoresearch agent with
   [`experiment/program-vocab.md`](experiment/program-vocab.md) and let it search for more.
3. **Phase 3, the GPT-2 speedrun (8xH100, about 2 hours and $48 per run, run as a pair).** Full
   nanochat pipeline at the default 32,768 and at the Phase 1 winner on the same node, CORE score
   against GPT-2's 0.2565, and a chat transcript. It runs on the evidence only if depth 8 and
   depth 12 agree on the winner; `scripts/summarize.py` reports whether they do.

Costs are estimates at $3 per GPU hour, the figure in the nanochat README.

![The autoresearch loop](docs/diagrams/autoresearch-loop.svg)

## Results

**Not run yet.** The dashboard below shows the plan and the computed model sizes, and a pending
state where results will go. The prediction on record: a U shape, with 4,096 and 32,768 both worse
than 8,192 at this scale, and 16,384 as the open question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/experiment-dark.png">
  <img alt="Experiment dashboard: run plan, prediction, parameter and compute charts" src="docs/img/experiment-light.png">
</picture>

## The dashboard

[`dashboard/index.html`](dashboard/index.html) is a single file with no dependencies. Open it
straight from disk. It reads the results that `scripts/summarize.py` writes, so nothing on it is
typed by hand.

**Tokenizer playground.** A byte pair encoding tokenizer ([`dashboard/bpe.js`](dashboard/bpe.js))
trains in your browser on any text you paste. Drag the vocabulary size and watch words merge,
bytes per token climb, and late merges start memorizing the text.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/playground-dark.png">
  <img alt="Tokenizer playground: text split into tokens, bytes per token, merge list and growth curve" src="docs/img/playground-light.png">
</picture>

**Context.** nanochat's time-to-GPT-2 leaderboard, from the README at the pinned commit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/context-dark.png">
  <img alt="nanochat leaderboard: hours to beat GPT-2 fell from 3.04 to 1.65" src="docs/img/context-light.png">
</picture>

## Learn it: the lesson track

Written for someone who can code but has not trained a model. Each lesson points at the file in
this repo where the idea lives.

| # | Lesson | Covers |
|---|---|---|
| 00 | [Start here](docs/lessons/00-start-here.md) | map of the repo, glossary |
| 01 | [Tokens](docs/lessons/01-tokens.md) | BPE, vocabulary size and its trade-offs |
| 02 | [The model](docs/lessons/02-the-model.md) | GPT parts, value embeddings, where vocab lives |
| 03 | [Pretraining](docs/lessons/03-pretraining.md) | next-token loss, gradient accumulation, Muon and AdamW, schedules |
| 04 | [Bits per byte](docs/lessons/04-bits-per-byte.md) | why per-token loss cannot compare tokenizers |
| 05 | [A fixed time budget](docs/lessons/05-fixed-time-budget.md) | how autoresearch compares very different models |
| 06 | [Running an experiment](docs/lessons/06-running-an-experiment.md) | pre-registration, seeds, decision rules, negative results |
| 07 | [Agents as researchers](docs/lessons/07-agents-as-researchers.md) | the autoresearch loop, agent versus for-loop |
| 08 | [The GPT-2 speedrun](docs/lessons/08-the-gpt2-speedrun.md) | the full pipeline, CORE, a hidden interaction with vocab size |

## Run it

On any machine (no GPU):

```bash
python3 -m unittest discover -s tests -v   # 21 checks; 4 need the pinned upstream code
python3 scripts/param_table.py             # the table above
open dashboard/index.html                  # dashboard and playground
```

On a rented single-H100 machine (Phase 1):

```bash
bash scripts/fetch_upstream.sh    # pinned nanochat 92d63d4 and autoresearch 228791f, patch applied
bash scripts/phase1_sweep.sh      # 12 runs at depth 8, about 1.5 hours; writes experiment/results/phase1.tsv
DEPTH=12 PHASE=1b bash scripts/phase1_sweep.sh   # 12 runs at depth 12; writes phase1b.tsv
python3 scripts/summarize.py      # means, spread, verdict, dashboard data
bash scripts/screenshots.sh       # re-take the README images (needs Chrome)
```

On a rented 8xH100 node (Phase 3):

```bash
VOCAB=32768 bash scripts/phase3_speedrun.sh   # nanochat's default, the baseline
VOCAB=16384 bash scripts/phase3_speedrun.sh   # the Phase 1 winner (16384 is an example)
```

## Repo map

```text
experiment/
  HYPOTHESIS.md               pre-registered prediction and decision rule
  patches/autoresearch-knobs.patch
  program-vocab.md            Phase 2 instructions for the autoresearch agent
  results/                    every run, generated, never hand-edited
scripts/
  fetch_upstream.sh           download pinned upstream commits, apply the patch
  phase1_sweep.sh             the sweep (crash and out-of-memory safe)
  phase3_speedrun.sh          nanochat speedrun with one line changed
  parse_run_log.py            run.log -> one TSV row
  summarize.py                rows -> per-arm stats + verdict + dashboard data
  tokenizer_stats.py          bytes per token for each tokenizer
  param_table.py              parameter and FLOP counts from the code
  screenshots.sh              README images from the dashboard
dashboard/                    index.html, bpe.js, data/*.js
docs/lessons/                 the lesson track
docs/diagrams/                architecture diagrams (SVG, light and dark)
tests/                        stdlib unittest + a Node test for the tokenizer
```

## Design decisions

- **Why vocab size and not SwiGLU.** SwiGLU was the first idea. Karpathy's log already tested it
  at depth 12 and 24 (2026-02-05): worse on every measure. Repeating it would add nothing.
- **Why a sweep first.** Twenty-four 5-minute runs cost about $11. The speedrun pair costs about
  $96. Cheap evidence decides whether the expensive run is worth it.
- **Why two depths.** Larger models have been reported to prefer larger vocabularies (Tao et al.
  2024). A winner at depth 8 alone says little about depth 24, so the speedrun only runs on the
  evidence if depth 12 picks the same winner.
- **Why the speedrun runs as a pair.** One run per side cannot separate a vocab effect from
  run-to-run noise, and without 32,768 on the same node there is nothing to compare against.
- **Why a for-loop for Phase 1 and an agent only for Phase 2.** A sweep is a fixed list of runs.
  An agent is for open-ended search ([lesson 07](docs/lessons/07-agents-as-researchers.md)).
- **Why the micro-batch can differ by arm.** Large vocabularies may not fit 128 rows in memory.
  Halving the micro-batch with gradient accumulation keeps the optimizer math identical; the speed
  cost is part of what a large vocabulary costs on this GPU, and it is recorded per run.
- **Why nanochat's training-length rule is left alone.** It shortens training slightly for smaller
  vocabularies (5.2% fewer tokens at 8,192 than 32,768 for depth 24). Changing it would be a
  second change. It is reported instead.

## Credits

- [karpathy/nanochat](https://github.com/karpathy/nanochat) and
  [karpathy/autoresearch](https://github.com/karpathy/autoresearch) by Andrej Karpathy, MIT
  license. Nothing from them is vendored here; `scripts/fetch_upstream.sh` downloads the pinned
  commits, and the patch file contains a few of their lines as context.
- Leaderboard figures are copied from the nanochat README at commit `92d63d4`.
- Built with Claude Code as a pair programmer. Per nanochat's AI disclosure policy: scripts,
  tests, dashboard, diagrams and lessons were written with substantial LLM help and reviewed by me.

MIT license. See [LICENSE](LICENSE).
