# 07 · Agents as researchers

autoresearch hands the experiment loop to an AI coding agent. The agent edits the training code,
runs it for 5 minutes, keeps the change if val_bpb went down, throws it away if not, and repeats
all night.

![The autoresearch loop](../diagrams/autoresearch-loop.svg)

## Three files, three owners

| File | Who edits it | What it holds |
|---|---|---|
| `program.md` | the human | the agent's instructions: rules, the loop, how to log |
| `train.py` | the agent | model, optimizer, training loop: everything is fair game |
| `prepare.py` | nobody | data, tokenizer, and the metric |

Karpathy's framing: you stop editing Python and start editing `program.md`, the "research org
code". The metric is locked away in a file the agent may not touch, so it cannot win by changing
the scoring.

## It works on the real leaderboard

Two of nanochat's six leaderboard entries are autoresearch rounds (#5 and #6 in March 2026). They
took time-to-GPT-2 from 2.02 hours to 1.65 hours. The agent searched with small 5-minute runs on
one GPU; the changes it kept were then applied to the full 8xH100 speedrun.

## When to use an agent, and when a for-loop

This repo uses both on purpose.

- **Phase 1 is a sweep:** 4 vocab sizes x 3 seeds, decided in advance. There are no ideas to
  search, so a short shell script (`scripts/phase1_sweep.sh`, under 100 lines) runs it. It is cheaper, it cannot
  drift from the plan, and it records failures the same way every time.
- **Phase 2 is a search:** "starting from the winning vocab size, what else helps?" That is an
  open question with thousands of possible edits, which is what an agent is for.
  [`experiment/program-vocab.md`](../../experiment/program-vocab.md) is the instruction file: the
  same rules as upstream, with the vocab size locked so the agent cannot undo Phase 1.

A useful rule: if you can write the full list of runs before starting, you do not need an agent.

## Things to watch when an agent runs experiments

- **Noise.** The agent keeps any change that lowers val_bpb once, with one seed. Some kept changes
  will be luck. Re-run the final version with a few seeds before believing the total gain.
- **Simplicity.** `program.md` tells the agent that simpler code wins ties. Without that, the
  code grows a little with every kept change.
- **Permissions.** Karpathy's README suggests turning the agent's permission prompts off so it can
  work unattended. My advice: only do that on a rented GPU machine that holds nothing else, never
  on your own laptop.

## Check yourself

1. Why is `evaluate_bpb` in a file the agent cannot edit?
2. Name one way an agent could "improve" val_bpb without making a better model, if the rules
   allowed it.
3. Why lock the vocab size in Phase 2 instead of letting the agent explore it?

Next: [08 · The GPT-2 speedrun](08-the-gpt2-speedrun.md)
