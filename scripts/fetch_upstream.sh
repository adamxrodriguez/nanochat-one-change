#!/usr/bin/env bash
# Download the exact upstream commits this study was designed against, then apply our patch.
# Pinning matters: both repos change often, and a result is only reproducible against fixed code.
#
#   bash scripts/fetch_upstream.sh
#
# Result:
#   third_party/nanochat       karpathy/nanochat     @ 92d63d4 (2026-07-03), untouched
#   third_party/autoresearch   karpathy/autoresearch @ 228791f (2026-03-25), with our knobs patch
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NANOCHAT_SHA=92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
AUTORESEARCH_SHA=228791fb499afffb54b46200aca536f79142f117

mkdir -p "$ROOT/third_party"

fetch() {
  local name=$1 sha=$2 dest="$ROOT/third_party/$1"
  if [ -d "$dest" ]; then
    echo "$name: already present at $dest"
    return
  fi
  echo "$name: downloading $sha"
  curl -fsSL "https://github.com/karpathy/$name/archive/$sha.tar.gz" | tar -xz -C "$ROOT/third_party"
  mv "$ROOT/third_party/$name-$sha" "$dest"
}

fetch nanochat "$NANOCHAT_SHA"
fetch autoresearch "$AUTORESEARCH_SHA"

cd "$ROOT/third_party/autoresearch"
if grep -q AUTORESEARCH_VOCAB_SIZE prepare.py; then
  echo "autoresearch: knobs patch already applied"
else
  patch -p1 < "$ROOT/experiment/patches/autoresearch-knobs.patch"
  echo "autoresearch: knobs patch applied (unset env vars = upstream behavior)"
fi
