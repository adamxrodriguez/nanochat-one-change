#!/usr/bin/env bash
# Re-take the README screenshots of the dashboard with headless Chrome (no server needed).
# Run after scripts/summarize.py so the pictures show the current results.
#
#   bash scripts/screenshots.sh
#
# Writes docs/img/<tab>-<theme>.png at 2x. Override the browser with CHROME=/path/to/chrome.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
[ -x "$CHROME" ] || CHROME=$(command -v google-chrome || command -v chromium || true)
[ -n "$CHROME" ] || { echo "Chrome not found; set CHROME=/path/to/chrome"; exit 1; }

PROFILE=$(mktemp -d)
trap 'rm -rf "$PROFILE"' EXIT
mkdir -p "$ROOT/docs/img"

shoot() {  # tab, css height, theme, optional name and extra query
  local tab=$1 height=$2 theme=$3 name=${4:-$1} query=${5:-}
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size=1200,"$height" --virtual-time-budget=4000 --user-data-dir="$PROFILE" \
    --screenshot="$ROOT/docs/img/$name-$theme.png" \
    "file://$ROOT/dashboard/index.html?theme=$theme$query#$tab" 2>/dev/null
  echo "docs/img/$name-$theme.png"
}

for theme in light dark; do
  shoot experiment "${EXPERIMENT_HEIGHT:-1330}" "$theme"
  shoot experiment "${DEPTH12_HEIGHT:-900}" "$theme" experiment-depth12 "&depth=12"
  shoot playground "${PLAYGROUND_HEIGHT:-1600}" "$theme"
  shoot context "${CONTEXT_HEIGHT:-760}" "$theme"
done
