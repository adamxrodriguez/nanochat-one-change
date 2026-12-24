# 01 · Tokens

A language model never sees letters. Before anything else, a **tokenizer** cuts text into pieces
and replaces each piece with a number. The model is trained to predict the next number.

```
"The cat sat"  ->  ["The", " cat", " sat"]  ->  [464, 3797, 3332]
```

## How the pieces are chosen: byte pair encoding (BPE)

nanochat and autoresearch both use BPE, trained on their own data:

1. Start with 256 tokens, one for each possible byte. Any text in any language can be written with
   these, so nothing is ever "unknown".
2. Count every pair of neighboring tokens in the training text.
3. Merge the most frequent pair into a new token. `t` + `h` becomes `th`.
4. Repeat until the vocabulary is the size you asked for.

Before counting, the text is split with a pattern (`SPLIT_PATTERN` in autoresearch's `prepare.py`)
so a merge never crosses from one word into the next, and numbers are grouped at most two digits
at a time.

**Try it:** open `dashboard/index.html`, tab "Tokenizer playground". It runs the same algorithm in
your browser (`dashboard/bpe.js`, about 150 lines). Drag the slider and watch common words collapse
into single tokens while rare words stay in pieces.

## What vocabulary size trades off

| Bigger vocabulary | Smaller vocabulary |
|---|---|
| more bytes per token: the same text is fewer tokens | fewer bytes per token: longer sequences |
| bigger embedding and output tables | smaller tables |
| each token is seen less often in training | each token is seen more often |
| more compute per token in the output layer | less |

The playground shows two of these on a toy scale. Bytes per token climbs fast for the first merges,
then more slowly. And late merges are "seen 1x": with a small text, a large vocabulary starts
memorizing instead of finding patterns.

## The disagreement this repo tests

- nanochat: `python -m scripts.tok_train` defaults to `--vocab-size=32768` (2^15).
- autoresearch: `VOCAB_SIZE = 8192` (2^13) in `prepare.py`.

autoresearch trains a much smaller model for 5 minutes, and its README suggests lowering the vocab
further on small machines. So the right size probably depends on model size and compute. Phase 1
measures it at two small sizes (depth 8 and depth 12); Phase 3 checks the full GPT-2 run if both
agree.

## Check yourself

1. Why does starting from 256 byte tokens mean the tokenizer can encode any text?
2. If a tokenizer averages 4 bytes per token, how many tokens is a 2,000 byte paragraph?
3. Why might a bigger vocabulary hurt a model that only trains for 5 minutes?

Next: [02 · The model](02-the-model.md)
