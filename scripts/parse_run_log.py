"""
Read one autoresearch run.log and pull out the summary block it prints at the end:

    ---
    val_bpb:          0.997900
    training_seconds: 300.1
    ...

A run that crashed has no summary block. Then we return status "crash" and the last error line,
so the sweep keeps going and the crash is still recorded (a crash is a result too).

Usage:
  python3 scripts/parse_run_log.py run.log
  python3 scripts/parse_run_log.py run.log --append results.tsv --set phase=1 --set log=logs/x.log
"""

import argparse
import csv
import json
import os
import re
import sys

COLUMNS = [
    "phase", "depth", "vocab_size", "seed", "device_batch", "status", "val_bpb",
    "training_seconds", "total_seconds", "total_tokens_M", "num_steps", "num_params_M",
    "peak_vram_mb", "mfu_percent", "error", "log",
]

NUMERIC = {
    "val_bpb": float, "training_seconds": float, "total_seconds": float, "peak_vram_mb": float,
    "mfu_percent": float, "total_tokens_M": float, "num_steps": int, "num_params_M": float,
    "depth": int, "vocab_size": int, "device_batch": int, "seed": int,
}

LINE = re.compile(r"^([a-z_A-Z]+):\s+(\S+)\s*$")


def parse_text(text):
    """Return a dict for one run. Never raises on a malformed log."""
    lines = text.splitlines()
    # The summary starts at the LAST line that is exactly '---'
    starts = [i for i, ln in enumerate(lines) if ln.strip() == "---"]
    out = {}
    if starts:
        for ln in lines[starts[-1] + 1:]:
            m = LINE.match(ln.strip())
            if not m:
                continue
            key, val = m.group(1), m.group(2)
            cast = NUMERIC.get(key)
            try:
                out[key] = cast(val) if cast else val
            except ValueError:
                out[key] = val
    if "val_bpb" in out:
        out["status"] = "ok"
        return out
    out["status"] = "oom" if re.search(r"out of memory|OutOfMemoryError", text, re.I) else "crash"
    errors = [ln.strip() for ln in lines if re.search(r"Error|FAIL|Traceback", ln)]
    out["error"] = errors[-1][:200] if errors else "no summary block"
    return out


def parse_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse_text(f.read())


def append_tsv(path, row):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--append", help="append one row to this TSV (header written if new)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra fields, e.g. phase=1 (overrides nothing parsed from the log)")
    args = ap.parse_args(argv)
    row = parse_file(args.log)
    for kv in args.set:
        k, _, v = kv.partition("=")
        row.setdefault(k, NUMERIC[k](v) if k in NUMERIC and v else v)
    if args.append:
        append_tsv(args.append, row)
    print(json.dumps(row))
    return 0 if row["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
