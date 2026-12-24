# 05 · A fixed time budget

How do you compare a 37.7M parameter model with a 125.8M parameter model fairly? autoresearch's
answer: give every run exactly **300 seconds of training** on the same GPU, then measure val_bpb.

## Why time, and not steps or tokens

- **Fixed steps** favors big, slow models: they get the same number of updates but use more compute.
- **Fixed tokens** favors big vocabularies: the same token count covers more text.
- **Fixed time** asks the question you actually care about: "on this GPU, with this much time,
  which setup ends with the best model?" Everything a change costs, including speed, counts.

`train.py` measures training time per step, skips the first 10 steps (where `torch.compile` is
still building kernels), and stops when 300 seconds of real training have passed. Evaluation and
startup are not counted.

## What it means for vocab size

Within those 300 seconds, a bigger vocab:

- processes **fewer tokens per second** (more compute in `lm_head`, maybe a smaller micro-batch),
- but each token carries **more bytes**.

The number that settles it is bytes per second, which the dashboard's throughput chart shows once
the runs exist: tokens per second from the run logs, times bytes per token from
`scripts/tokenizer_stats.py`. Faster reading only matters if it also leads to a lower val_bpb,
which is why that remains the headline metric.

## The cost of this design

Results depend on the hardware. A setting that wins on an H100 might lose on a smaller GPU, where
the same 5 minutes buys fewer steps. Karpathy's README says this directly: the method finds the
best model "for your platform", and the results do not compare across platforms. For us that
means all the runs must happen on one machine in one session, and the write-up must name the GPU.

## Check yourself

1. Why are the first 10 steps excluded from the time budget?
2. If arm X reads 20% more bytes per second than arm Y but ends with a worse val_bpb, what might
   explain it?
3. Why would it be a mistake to run seed 1 on one cloud provider and seed 2 on another?

Next: [06 · Running an experiment](06-running-an-experiment.md)
