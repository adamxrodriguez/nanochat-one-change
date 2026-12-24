"""
How much text does one token carry, for each vocab size?

A bigger vocabulary learns longer pieces ("ing", " the", " because"), so the same text becomes
fewer tokens. We measure that as bytes per token on the pinned validation shard. It turns the
sweep's tokens/second into bytes/second, which is the number that is fair across vocab sizes.

Runs on the GPU box inside the autoresearch environment (needs tiktoken and pyarrow), after
prepare.py has trained each tokenizer:

  uv run python scripts/tokenizer_stats.py --vocabs 4096 8192 16384 32768 \
      --out experiment/results/tokenizer_stats.tsv --examples experiment/results/tokenizer_examples.json
"""

import argparse
import json
import os
import pickle

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")
VAL_FILE = os.path.join(CACHE_DIR, "data", "shard_06542.parquet")  # pinned val shard (prepare.py)
EXAMPLES = [
    "The quick brown fox jumps over the lazy dog.",
    "Tokenization is the first thing a language model does with your text.",
    "In 2019, training GPT-2 cost about $43,000.",
]


def tokenizer_dir(vocab):
    # same rule as the patched prepare.py
    return os.path.join(CACHE_DIR, "tokenizer" if vocab == 8192 else f"tokenizer_{vocab}")


def load(vocab):
    with open(os.path.join(tokenizer_dir(vocab), "tokenizer.pkl"), "rb") as f:
        return pickle.load(f)


def val_texts(max_docs):
    import pyarrow.parquet as pq
    texts = []
    pf = pq.ParquetFile(VAL_FILE)
    for i in range(pf.num_row_groups):
        texts.extend(pf.read_row_group(i).column("text").to_pylist())
        if len(texts) >= max_docs:
            break
    return texts[:max_docs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocabs", nargs="+", type=int, required=True)
    ap.add_argument("--docs", type=int, default=5000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples")
    args = ap.parse_args()

    texts = val_texts(args.docs)
    nbytes = sum(len(t.encode("utf-8")) for t in texts)
    examples = {}
    with open(args.out, "w") as f:
        f.write("vocab_size\tbytes_per_token\tdocs\ttokens\tbytes\n")
        for v in args.vocabs:
            enc = load(v)
            ntok = sum(len(ids) for ids in enc.encode_ordinary_batch(texts))
            f.write(f"{v}\t{nbytes / ntok:.4f}\t{len(texts)}\t{ntok}\t{nbytes}\n")
            print(f"vocab {v:>6}: {nbytes / ntok:.3f} bytes/token over {len(texts)} val docs")
            examples[v] = [[enc.decode([t]) for t in enc.encode_ordinary(s)] for s in EXAMPLES]
    if args.examples:
        with open(args.examples, "w") as f:
            json.dump({"sentences": EXAMPLES, "pieces": examples}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
