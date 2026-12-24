# 04 · Bits per byte

The training loss is measured **per token**. That makes it useless for comparing tokenizers.

## The problem, with made-up numbers

| | Tokenizer A | Tokenizer B |
|---|---|---|
| bytes per token | 3.0 | 4.0 |
| loss per token (nats) | 2.40 | 3.00 |

B looks worse: 3.00 is higher than 2.40. But B's tokens each cover a third more text, so each of
its guesses does more work. Per token is the wrong unit.

## The fix: divide by bytes, not tokens

```
val_bpb = total loss in nats  /  (ln 2  x  total bytes of text)
```

- Dividing by **bytes** makes the unit "per byte of text", which is the same for every tokenizer.
- Dividing by **ln 2** turns nats into bits.

For the example: A is 2.40 / (0.693 x 3.0) = 1.154 bits per byte. B is 3.00 / (0.693 x 4.0) =
1.082. **B is better**, the opposite of what the per-token loss said.

## How autoresearch computes it

`evaluate_bpb` in `prepare.py`:

1. Runs the model on 40 x 524,288 tokens of the pinned validation shard.
2. Adds up the loss for every predicted token, in nats.
3. Adds up the length in bytes of each of those target tokens (a lookup table, `token_bytes.pt`,
   built when the tokenizer is trained). Special tokens count as zero bytes and are left out.
4. Divides.

The function is marked "DO NOT CHANGE". Our patch does not touch it, and a test checks that the
function's text is identical before and after the patch (`test_metric_is_untouched`).

## One subtlety

Each arm evaluates a fixed number of **tokens**, not bytes. A bigger vocabulary therefore evaluates
on more text. That is fine for a mean (bits per byte is an average), but it is worth knowing when
you read the code.

## Check yourself

1. A model with a 256-token (pure byte) vocabulary has a loss of 0.9 nats per token. What is its
   val_bpb?
2. Why does the metric skip special tokens?
3. What would go wrong if each arm used its own validation text?

Next: [05 · A fixed time budget](05-fixed-time-budget.md)
