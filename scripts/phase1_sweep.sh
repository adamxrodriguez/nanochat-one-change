#!/usr/bin/env bash
# Phase 1: sweep tokenizer vocab size on autoresearch's fixed 5-minute harness.
# Hardware: one NVIDIA H100 (80 GB). Run from the repo root on the GPU box:
#
#   bash scripts/phase1_sweep.sh                      # 4 vocab sizes x 3 seeds at depth 8
#   DEPTH=12 PHASE=1b SEEDS="1 2" bash scripts/phase1_sweep.sh   # optional: same sweep, bigger model
#
# What it does, in order:
#   1. downloads data once and trains one BPE tokenizer per vocab size (data is shared)
#   2. measures bytes per token for each tokenizer on the validation shard
#   3. runs every (vocab, seed) pair, seed-major, rotating the vocab order each seed so no arm
#      always runs first or last (protects against the GPU warming up or slowing over the session)
#   4. on an out-of-memory crash, halves the micro-batch and retries; the optimizer batch stays
#      the same because train.py adds gradient accumulation steps to compensate
#   5. appends one row per finished run to experiment/results/phase<PHASE>.tsv
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AR="$ROOT/third_party/autoresearch"
VOCABS=(${VOCABS:-4096 8192 16384 32768})
SEEDS=(${SEEDS:-1 2 3})
DEPTH=${DEPTH:-8}
PHASE=${PHASE:-1}
NUM_SHARDS=${NUM_SHARDS:-10}
RUN_TIMEOUT=${RUN_TIMEOUT:-720}   # seconds; a healthy run is ~6 to 7 minutes
OUT="$ROOT/experiment/results/phase${PHASE}.tsv"
LOGDIR="$ROOT/experiment/results/logs"
mkdir -p "$LOGDIR"

command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "No NVIDIA GPU found"; exit 1; }
[ -d "$AR" ] || bash "$ROOT/scripts/fetch_upstream.sh"

cd "$AR"
uv sync

echo "== 1. data and tokenizers =="
for v in "${VOCABS[@]}"; do
  AUTORESEARCH_VOCAB_SIZE=$v uv run prepare.py --num-shards "$NUM_SHARDS"
done

echo "== 2. bytes per token =="
uv run python "$ROOT/scripts/tokenizer_stats.py" --vocabs "${VOCABS[@]}" \
  --out "$ROOT/experiment/results/tokenizer_stats.tsv" \
  --examples "$ROOT/experiment/results/tokenizer_examples.json"

echo "== 3. runs =="
declare -A BATCH   # remembers the micro-batch that fit, per vocab size
n=${#VOCABS[@]}
for si in "${!SEEDS[@]}"; do
  seed=${SEEDS[$si]}
  for k in $(seq 0 $((n - 1))); do
    v=${VOCABS[$(((k + si) % n))]}
    bs=${BATCH[$v]:-128}
    while :; do
      log="$LOGDIR/p${PHASE}_d${DEPTH}_v${v}_s${seed}_b${bs}.log"
      echo "-- depth $DEPTH vocab $v seed $seed micro-batch $bs ($(date +%H:%M:%S))"
      AUTORESEARCH_VOCAB_SIZE=$v AUTORESEARCH_SEED=$seed AUTORESEARCH_DEPTH=$DEPTH \
      AUTORESEARCH_DEVICE_BATCH_SIZE=$bs timeout "$RUN_TIMEOUT" uv run train.py > "$log" 2>&1
      status=$(python3 "$ROOT/scripts/parse_run_log.py" "$log" | python3 -c 'import sys,json; print(json.load(sys.stdin)["status"])')
      if [ "$status" = "oom" ] && [ "$bs" -gt 8 ]; then
        bs=$((bs / 2))
        echo "   out of memory, retrying with micro-batch $bs"
        continue
      fi
      BATCH[$v]=$bs
      python3 "$ROOT/scripts/parse_run_log.py" "$log" --append "$OUT" \
        --set phase="$PHASE" --set depth="$DEPTH" --set vocab_size="$v" --set seed="$seed" \
        --set device_batch="$bs" --set log="${log#"$ROOT"/}" > /dev/null
      grep -E "^val_bpb:" "$log" || echo "   status: $status (recorded)"
      break
    done
  done
done

echo "== 4. summary =="
python3 "$ROOT/scripts/summarize.py"
echo "Done. Raw rows: $OUT"
