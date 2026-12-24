# Test fixtures

These logs are test inputs, not results.

- `run_ok.log`: the summary block is the sample output printed in autoresearch's `program.md`
  (an H100 run at depth 8, vocab 8192), with the three lines our patch adds. The progress line
  above it was written by hand.
- `run_oom.log` and `run_crash.log`: written by hand to look like a CUDA out-of-memory error and a
  Python crash, so the parser's failure paths are tested.
