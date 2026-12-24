"""
What does the vocab size dial do to the model, before we spend a dollar?

Counts parameters and estimated training FLOPs per token for the two architectures used in
this repo, mirroring the code exactly (no torch needed):

  autoresearch  train.py   GPT + num_scaling_params() + estimate_flops()   (pinned 228791f)
  nanochat      gpt.py     GPT + num_scaling_params(), base_train.py horizon rule (pinned 92d63d4)

Check: autoresearch at depth 8, vocab 8192 gives 50.3M params, which is the num_params_M that
autoresearch's program.md shows in its sample output.

Usage:
  python3 scripts/param_table.py                 # markdown tables
  python3 scripts/param_table.py --json out.json # machine-readable, used by the dashboard
"""

import argparse
import json
import sys

ASPECT_RATIO = 64
HEAD_DIM = 128
SEQ_LEN = 2048
VOCABS = [4096, 8192, 16384, 32768]

ARCH = {
    # ve_gate_channels and extra scalar params differ between the two repos
    "autoresearch": {"ve_gate_channels": 32, "extra_scalars": 0, "short_window_divisor": 2},
    "nanochat": {"ve_gate_channels": 12, "extra_scalars": 24 + 1 + 1, "short_window_divisor": None},
}


def model_shape(depth):
    base_dim = depth * ASPECT_RATIO
    model_dim = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    n_head = model_dim // HEAD_DIM
    return model_dim, n_head


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2


def window_sizes(depth, arch, pattern="SSSL"):
    long_w = SEQ_LEN
    if ARCH[arch]["short_window_divisor"]:
        short_w = long_w // ARCH[arch]["short_window_divisor"]
    else:
        short_w = -(-long_w // 4 // 128) * 128  # nanochat: ceil to FA3 tile (2048 -> 768)
    sizes = [short_w if pattern[i % len(pattern)] == "S" else long_w for i in range(depth)]
    sizes[-1] = long_w
    return sizes


def count(depth, vocab, arch="autoresearch"):
    d, h = model_shape(depth)
    kv_dim = h * HEAD_DIM  # n_kv_head == n_head in both repos
    n_ve = sum(has_ve(i, depth) for i in range(depth))
    gate = ARCH[arch]["ve_gate_channels"] * h

    per_layer = 4 * d * d + 2 * d * (4 * d)  # q, k, v, proj + MLP up and down (4x)
    wte = vocab * d
    value_embeds = n_ve * vocab * kv_dim
    lm_head = d * vocab
    transformer_matrices = depth * per_layer + n_ve * gate
    scalars = 2 * depth + ARCH[arch]["extra_scalars"]
    total = wte + value_embeds + lm_head + transformer_matrices + scalars

    # autoresearch estimate_flops(): 6 * (params that do matmuls per token) + attention
    attn = sum(12 * h * HEAD_DIM * min(w, SEQ_LEN) for w in window_sizes(depth, arch))
    flops_per_token = 6 * (lm_head + transformer_matrices) + attn

    return {
        "arch": arch,
        "depth": depth,
        "vocab": vocab,
        "model_dim": d,
        "n_head": h,
        "wte": wte,
        "value_embeds": value_embeds,
        "lm_head": lm_head,
        "transformer_matrices": transformer_matrices,
        "scalars": scalars,
        "total": total,
        "flops_per_token": flops_per_token,
        # nanochat base_train.py: training tokens = ratio * (transformer_matrices + lm_head)
        "nanochat_scaling_params": transformer_matrices + lm_head,
    }


def build_tables():
    rows = []
    for depth in (8, 12):
        for v in VOCABS:
            rows.append(count(depth, v, "autoresearch"))
    for v in VOCABS:
        rows.append(count(24, v, "nanochat"))
    return rows


def fmt_m(n):
    return f"{n / 1e6:.1f}M"


def markdown(rows):
    out = []
    out.append("### autoresearch, depth 8 (the Phase 1 model)\n")
    out.append("| vocab | token tables (wte + value embeds) | lm_head | transformer | total | FLOPs/token | vs 8192 |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|")
    base = next(r for r in rows if r["arch"] == "autoresearch" and r["depth"] == 8 and r["vocab"] == 8192)
    for r in rows:
        if r["arch"] == "autoresearch" and r["depth"] == 8:
            out.append(
                f"| {r['vocab']:,} | {fmt_m(r['wte'] + r['value_embeds'])} | {fmt_m(r['lm_head'])} | "
                f"{fmt_m(r['transformer_matrices'])} | **{fmt_m(r['total'])}** | "
                f"{r['flops_per_token'] / 1e6:.0f}M | {r['flops_per_token'] / base['flops_per_token'] - 1:+.0%} |"
            )
    out.append("\n### nanochat, depth 24 (the GPT-2 speedrun model)\n")
    out.append("| vocab | total params | lm_head | scaling params (horizon rule) | training tokens vs 32768 |")
    out.append("|---:|---:|---:|---:|---:|")
    ref = next(r for r in rows if r["arch"] == "nanochat" and r["vocab"] == 32768)
    for r in rows:
        if r["arch"] == "nanochat":
            out.append(
                f"| {r['vocab']:,} | {fmt_m(r['total'])} | {fmt_m(r['lm_head'])} | "
                f"{fmt_m(r['nanochat_scaling_params'])} | "
                f"{r['nanochat_scaling_params'] / ref['nanochat_scaling_params'] - 1:+.1%} |"
            )
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="write rows as JSON to this path")
    ap.add_argument("--js", help="write rows as a JS file (window.PARAMS = ...) for the dashboard")
    args = ap.parse_args(argv)
    rows = build_tables()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=2)
    if args.js:
        with open(args.js, "w") as f:
            f.write("// Generated by scripts/param_table.py. Do not edit.\n")
            f.write("window.PARAMS = " + json.dumps(rows, indent=1) + ";\n")
    if not args.json and not args.js:
        print(markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
