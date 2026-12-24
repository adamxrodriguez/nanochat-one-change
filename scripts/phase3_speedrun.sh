#!/usr/bin/env bash
# Phase 3: the full nanochat GPT-2 speedrun with one line changed (the tokenizer's vocab size).
# Hardware: one 8xH100 node, about 2 hours. Run from the repo root:
#
#   VOCAB=16384 bash scripts/phase3_speedrun.sh     # the variant chosen by Phase 1
#   VOCAB=32768 bash scripts/phase3_speedrun.sh     # nanochat's default, as a same-node baseline
#
# Note: nanochat sets the training length from (transformer matrices + lm_head) params, and
# lm_head grows with vocab. So a smaller vocab also trains on a few percent fewer tokens.
# scripts/param_table.py prints the exact effect. We keep nanochat's rule as is, because changing
# it would be a second change.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VOCAB=${VOCAB:?set VOCAB, for example VOCAB=16384}
NC="$ROOT/third_party/nanochat"
LOG="$ROOT/experiment/results/logs/phase3_v${VOCAB}.log"
mkdir -p "$(dirname "$LOG")"
[ -d "$NC" ] || bash "$ROOT/scripts/fetch_upstream.sh"
cd "$NC"

# The one change, made visible:
sed "s#^python -m scripts.tok_train\$#python -m scripts.tok_train --vocab-size=$VOCAB#" \
  runs/speedrun.sh > runs/speedrun_vocab.sh
diff -u runs/speedrun.sh runs/speedrun_vocab.sh || true
grep -q "^python -m scripts.tok_train --vocab-size=$VOCAB$" runs/speedrun_vocab.sh \
  || { echo "The tok_train line was not found. Upstream changed; check runs/speedrun.sh."; exit 1; }

bash runs/speedrun_vocab.sh 2>&1 | tee "$LOG"

# Talk to it, and keep the transcript for the README
for q in "Why is the sky blue?" "Write a short poem about tokens." "What is 12 times 7?"; do
  echo "### $q"
  .venv/bin/python -m scripts.chat_cli -p "$q"
  echo
done | tee "$ROOT/experiment/results/phase3_v${VOCAB}_chat.md"
