# 06 · Running an experiment

Training a model is engineering. Knowing whether a change helped is the part people skip.

![Experiment design](../diagrams/experiment-design.svg)

## 1. Write the prediction down first

[`experiment/HYPOTHESIS.md`](../../experiment/HYPOTHESIS.md) was committed before any GPU was
rented. It states the question, the setup, a prediction, and the rule for calling a winner. If
you write the rule after seeing the numbers, you will (without meaning to) pick a rule that
agrees with them. This is called pre-registration.

Changing the plan before any run is allowed, as long as you say so. This one changed once: a review
of the GPU spend pointed out that a winner at depth 8 says little about depth 24, so a depth 12
sweep was added and the speedrun was made conditional on both depths agreeing. The file says this
at the top, with the date. What you must not do is change the rule after seeing results.

## 2. Change one thing

The patch adds environment variables for vocab size, seed, depth and micro-batch, and changes
nothing when they are unset (`test_defaults_are_upstream_values` checks this). Learning rates,
model width, data and the metric are identical across arms.

## 3. Run each arm more than once

The same code with a different seed gives a slightly different val_bpb. If 8,192 scores 0.9980
and 16,384 scores 0.9971, that 0.0009 gap could be luck. Three seeds per arm give a mean and a
spread. The rule in `scripts/summarize.py`:

```
an arm differs from the baseline only if
|mean(arm) - mean(baseline)|  >  max(2 x pooled standard deviation, 0.002)
```

The factor of 2 is a rough "outside the noise" bar for three seeds. The 0.002 floor stops a tiny,
consistent gap from being called a win, because it would not survive a change of scale.

## 4. Mix up the run order

GPUs can run slightly faster or slower as a session goes on (temperature, other tenants on a
cloud host). If every 32,768 run happened last, any slowdown would land on that arm alone. The
sweep runs seed by seed and rotates the vocab order each time, so every arm runs early, middle
and late.

## 5. Record everything, including failures

Every finished run is a row in `experiment/results/phase1.tsv` with its log file. Crashes and
out-of-memory retries are recorded, not hidden. The summary, the verdict and the dashboard are all
generated from that file, so no number in the write-up is typed by hand.

This happened here. The first attempt on the rented H100 crashed in every run within 20 seconds:
the machine had no C compiler, which `torch.compile` needs to build its GPU kernels. Those 20 rows
were moved to `experiment/results/parked-2026-12-24-no-c-compiler/`, not deleted, and the
pre-registration got a dated note saying so. Then the whole sweep ran again from the start.

## 6. Publish the result you got

If no vocab size beats 8,192, that is the finding, and it is useful: it means autoresearch's
default holds at this scale, and it saves the next person the same $11. Karpathy's own log is
mostly negative results (SwiGLU, mixture of experts, multi-token prediction, DyT), and it is one
of the most useful files in his repo.

## Check yourself

1. Why is "the seed changes initialization but not data order" worth stating?
2. With only one seed per arm, what could you honestly claim?
3. What would you do if 16,384 wins on two seeds and loses on the third?

Next: [07 · Agents as researchers](07-agents-as-researchers.md)
