"""
Turn raw runs (experiment/results/*.tsv) into per-arm numbers and a verdict.

An "arm" is one setting of the dial (one vocab size at one depth). Each arm has several seeds.
We report the mean and the spread across seeds, because one run on its own cannot tell a real
difference from noise.

The verdict follows the rule written down BEFORE any run, in experiment/HYPOTHESIS.md:
  an arm beats the 8192 baseline only if its mean val_bpb is lower by more than
  max(2 x pooled seed standard deviation, 0.002).

The same rule decides whether the paired GPT-2 speedrun (Phase 3) is triggered: at depth 8 and
at depth 12, the same vocab size below 32768 must have the lowest mean and must beat 32768 by
that margin. If the winner changes with depth, the speedrun is not triggered and the drift is
the finding.

Outputs:
  experiment/results/summary.json   (for people and scripts)
  dashboard/data/results.js         (window.RESULTS = ..., so the dashboard opens from file://)

Usage:
  python3 scripts/summarize.py
  python3 scripts/summarize.py --tsv experiment/results/phase1.tsv --tok experiment/results/tokenizer_stats.tsv
"""

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASELINE_VOCAB = 8192
SPEEDRUN_DEFAULT_VOCAB = 32768   # what nanochat's speedrun uses
TRIGGER_DEPTHS = (8, 12)          # Phase 1 and Phase 1b
SWEEP_PHASES = ("1", "1b")
MIN_EFFECT = 0.002


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stats(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean": statistics.fmean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }


def load_tokenizer_stats(path):
    if not path or not os.path.exists(path):
        return {}
    return {int(r["vocab_size"]): float(r["bytes_per_token"]) for r in read_tsv(path)}


def summarize(rows, bytes_per_token=None):
    bytes_per_token = bytes_per_token or {}
    arms = {}
    for r in rows:
        key = (str(r.get("phase", "")), int(r["depth"]), int(r["vocab_size"]))
        arms.setdefault(key, []).append(r)

    out_arms = []
    for (phase, depth, vocab), runs in sorted(arms.items()):
        ok = [r for r in runs if r.get("status") == "ok"]
        tok_per_s = [num(r["total_tokens_M"]) * 1e6 / num(r["training_seconds"])
                     for r in ok if num(r.get("training_seconds"))]
        arm = {
            "phase": phase,
            "depth": depth,
            "vocab": vocab,
            "runs": len(runs),
            "ok": len(ok),
            "failed": len(runs) - len(ok),
            "val_bpb": stats([num(r["val_bpb"]) for r in ok]),
            "tokens_per_sec": stats(tok_per_s),
            "peak_vram_gb": stats([num(r["peak_vram_mb"]) / 1024 for r in ok if num(r.get("peak_vram_mb"))]),
            "num_params_M": num(ok[0]["num_params_M"]) if ok else None,
            "device_batch": sorted({int(r["device_batch"]) for r in ok if r.get("device_batch")}),
            "bytes_per_token": bytes_per_token.get(vocab),
            "seeds": [{"seed": int(r["seed"]) if r.get("seed") else None,
                       "val_bpb": num(r.get("val_bpb")), "status": r.get("status")} for r in runs],
        }
        if arm["bytes_per_token"] and arm["tokens_per_sec"]:
            arm["bytes_per_sec"] = arm["bytes_per_token"] * arm["tokens_per_sec"]["mean"]
        out_arms.append(arm)

    return {"arms": out_arms, "verdicts": verdicts(out_arms), "speedrun_trigger": speedrun_trigger(out_arms)}


def compare(a, base):
    """The pre-registered rule for one arm against another: (delta, threshold, call)."""
    n1, n2 = a["val_bpb"]["n"], base["val_bpb"]["n"]
    if n1 > 1 and n2 > 1:
        # pooled standard deviation of the two arms
        pooled = math.sqrt(((n1 - 1) * a["val_bpb"]["std"] ** 2 + (n2 - 1) * base["val_bpb"]["std"] ** 2)
                           / (n1 + n2 - 2))
        threshold = max(2 * pooled, MIN_EFFECT)
    else:
        threshold = None
    delta = a["val_bpb"]["mean"] - base["val_bpb"]["mean"]  # negative = better
    if threshold is None:
        call = "not enough seeds"
    elif delta < -threshold:
        call = "better"
    elif delta > threshold:
        call = "worse"
    else:
        call = "no clear difference"
    return delta, threshold, call


def verdicts(arms):
    """Apply the pre-registered decision rule, per (phase, depth) group."""
    result = []
    groups = {}
    for a in arms:
        groups.setdefault((a["phase"], a["depth"]), []).append(a)
    for (phase, depth), group in sorted(groups.items()):
        base = next((a for a in group if a["vocab"] == BASELINE_VOCAB and a["val_bpb"]), None)
        if not base:
            continue
        for a in group:
            if a is base or not a["val_bpb"]:
                continue
            delta, threshold, call = compare(a, base)
            result.append({
                "phase": phase, "depth": depth, "vocab": a["vocab"], "baseline": BASELINE_VOCAB,
                "delta_bpb": delta, "threshold": threshold, "call": call,
            })
    return result


def speedrun_trigger(arms):
    """Is the paired speedrun (32768 and the winner, one node) triggered by the sweep results?"""
    per_depth = {}
    for depth in TRIGGER_DEPTHS:
        group = [a for a in arms if a["depth"] == depth and a["phase"] in SWEEP_PHASES and a["val_bpb"]]
        default = next((a for a in group if a["vocab"] == SPEEDRUN_DEFAULT_VOCAB), None)
        if not group or not default:
            per_depth[depth] = None
            continue
        winner = min(group, key=lambda a: a["val_bpb"]["mean"])
        entry = {"winner": winner["vocab"]}
        if winner is not default:
            entry["delta_bpb"], entry["threshold"], entry["call"] = compare(winner, default)
        else:
            entry["call"] = "default is best"
        per_depth[depth] = entry

    missing = [d for d, e in per_depth.items() if e is None]
    if missing:
        return {"status": "pending", "vocab": None, "per_depth": per_depth,
                "reason": f"no results with {SPEEDRUN_DEFAULT_VOCAB:,} yet at depth "
                          + " and ".join(str(d) for d in missing)}
    winners = {e["winner"] for e in per_depth.values()}
    if len(winners) > 1:
        reason = "the winner changes with depth (" + ", ".join(
            f"depth {d}: {e['winner']:,}" for d, e in per_depth.items()) + "); the drift is the finding"
        return {"status": "not triggered", "vocab": None, "per_depth": per_depth, "reason": reason}
    (vocab,) = winners
    if vocab == SPEEDRUN_DEFAULT_VOCAB:
        return {"status": "not triggered", "vocab": None, "per_depth": per_depth,
                "reason": f"{SPEEDRUN_DEFAULT_VOCAB:,} is best at every depth"}
    if all(e["call"] == "better" for e in per_depth.values()):
        return {"status": "triggered", "vocab": vocab, "per_depth": per_depth,
                "reason": f"{vocab:,} beats {SPEEDRUN_DEFAULT_VOCAB:,} by more than the margin at depths "
                          + " and ".join(str(d) for d in TRIGGER_DEPTHS)}
    return {"status": "not triggered", "vocab": None, "per_depth": per_depth,
            "reason": f"{vocab:,} has the lowest mean at every depth but does not clear the margin "
                      f"against {SPEEDRUN_DEFAULT_VOCAB:,} at all of them"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", nargs="*", help="run TSVs (default: experiment/results/phase*.tsv)")
    ap.add_argument("--tok", default=os.path.join(ROOT, "experiment/results/tokenizer_stats.tsv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiment/results/summary.json"))
    ap.add_argument("--js", default=os.path.join(ROOT, "dashboard/data/results.js"))
    args = ap.parse_args(argv)

    # --tsv with no paths means "no runs"; leaving --tsv out means "the default files"
    paths = args.tsv if args.tsv is not None else sorted(glob.glob(os.path.join(ROOT, "experiment/results/phase*.tsv")))
    rows = [r for p in paths for r in read_tsv(p)]
    summary = summarize(rows, load_tokenizer_stats(args.tok))
    summary["source_files"] = [os.path.relpath(p, ROOT) for p in paths]
    summary["status"] = "has_results" if rows else "pending"

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    with open(args.js, "w") as f:
        f.write("// Generated by scripts/summarize.py from experiment/results/*.tsv. Do not edit.\n")
        f.write("window.RESULTS = " + json.dumps(summary, indent=1) + ";\n")

    if not rows:
        print("No runs found yet. Wrote a pending summary.")
    for a in summary["arms"]:
        v = a["val_bpb"]
        line = f"phase {a['phase']} d{a['depth']} vocab {a['vocab']:>6}: "
        line += f"val_bpb {v['mean']:.4f} +/- {v['std']:.4f} (n={v['n']})" if v else "no successful runs"
        print(line)
    for v in summary["verdicts"]:
        print(f"  d{v['depth']} {v['vocab']} vs {v['baseline']}: {v['call']} (delta {v['delta_bpb']:+.4f})")
    t = summary["speedrun_trigger"]
    print(f"Phase 3 speedrun: {t['status']}. {t['reason']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
