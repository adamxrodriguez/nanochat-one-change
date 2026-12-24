# 02 · The model

Both repos train the same kind of model: a GPT, a stack of transformer blocks that reads token
numbers and outputs a score for every possible next token.

![Where vocab size lives in the model](../diagrams/model.svg)

## The parts, top to bottom (autoresearch `train.py`)

1. **Token embedding (`wte`).** A table with one row of 512 numbers per token. Reading token 464
   means fetching row 464. This is a lookup, not arithmetic.
2. **Transformer blocks (8 of them at depth 8).** Each block has:
   - **Attention:** every position looks back at earlier positions and pulls in what is relevant.
     Uses rotary position embeddings, normalized queries and keys, and a sliding window
     (three short-window layers, then one full-context layer).
   - **MLP:** a small two-layer network applied to every position, 512 -> 2048 -> 512, with a
     ReLU squared activation.
   - A **residual stream**: each block adds its output to a running sum instead of replacing it.
3. **Value embeddings.** A second lookup table per layer, on 4 of the 8 layers, added into the
   attention values through a learned gate. Karpathy's log (2026-01-17) found that "the models
   *love* Value Embeddings": lots of capacity for almost no compute.
4. **Output layer (`lm_head`).** A matrix that turns the final 512 numbers into one score per
   vocabulary entry. Unlike the tables, this is a real matrix multiply for every token.
5. **Softcap.** Scores pass through `15 * tanh(x / 15)` so none can grow without limit.

## Where vocab size V shows up

Three places: `wte` (V x 512), the value embeddings (4 tables of V x 512), and `lm_head`
(512 x V). Nothing in the transformer blocks depends on V.

```text
$ python3 scripts/param_table.py
| vocab  | token tables | lm_head | transformer | total  | FLOPs/token | vs 8192 |
| 4,096  | 10.5M        | 2.1M    | 25.2M       | 37.7M  | 226M        | -5%     |
| 8,192  | 21.0M        | 4.2M    | 25.2M       | 50.3M  | 239M        | +0%     |
| 16,384 | 41.9M        | 8.4M    | 25.2M       | 75.5M  | 264M        | +11%    |
| 32,768 | 83.9M        | 16.8M   | 25.2M       | 125.8M | 315M        | +32%    |
```

Read that table twice. At 32,768 two thirds of the model is lookup tables, but compute per token
only rises 32%, all of it from `lm_head`. "Parameter count" and "compute" are different things,
and this dial moves them very differently.

How do we know the script is right? `tests/test_scripts.py` checks that it gives 50.3M parameters
at depth 8 and vocab 8,192, the number autoresearch's own sample output prints, and that its FLOPs
estimate reproduces the 39.8% GPU utilization in that same output.

## Check yourself

1. Why does doubling V double the token tables but add less than double the compute?
2. Which part of the model would you shrink to save memory without losing much speed?
3. nanochat's speedrun model is depth 24 (d = 1,536). Which parts get bigger, and which stay
   the same, if you change V there?

Next: [03 · Pretraining](03-pretraining.md)
