"""
Checks that run anywhere (stdlib only, no GPU, no torch):

  python3 -m unittest discover -s tests -v

Tests that need the pinned upstream code look for it in $UPSTREAM_DIR or third_party/
(run scripts/fetch_upstream.sh first) and are skipped if it is missing.
"""

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FIX = os.path.join(ROOT, "tests", "fixtures")

import param_table  # noqa: E402
import parse_run_log  # noqa: E402
import summarize  # noqa: E402

H100_BF16_PEAK_FLOPS = 989.5e12  # same constant as autoresearch train.py


def slurp(path):
    with open(path) as f:
        return f.read()


def upstream(name):
    for base in (os.environ.get("UPSTREAM_DIR"), os.path.join(ROOT, "third_party")):
        if base and os.path.isdir(os.path.join(base, name)):
            return os.path.join(base, name)
    return None


class ParamTableTest(unittest.TestCase):
    def test_matches_autoresearch_sample_output(self):
        # program.md sample output: num_params_M 50.3 at depth 8, vocab 8192
        r = param_table.count(8, 8192, "autoresearch")
        self.assertEqual(r["total"], 50_332_176)
        self.assertEqual(round(r["total"] / 1e6, 1), 50.3)

    def test_flops_reproduce_reported_mfu(self):
        # program.md sample: 953 steps, 300.1 s, mfu 39.80%. train.py computes steady-state MFU
        # over (steps - 10) steps of 2**19 tokens. Our FLOPs/token must reproduce it.
        r = param_table.count(8, 8192, "autoresearch")
        mfu = 100 * r["flops_per_token"] * 2**19 * (953 - 10) / 300.1 / H100_BF16_PEAK_FLOPS
        self.assertAlmostEqual(mfu, 39.80, delta=0.05)

    def test_vocab_only_moves_token_tables_and_lm_head(self):
        a = param_table.count(8, 8192)
        b = param_table.count(8, 32768)
        self.assertEqual(a["transformer_matrices"], b["transformer_matrices"])
        self.assertEqual(b["wte"], 4 * a["wte"])
        self.assertEqual(b["value_embeds"], 4 * a["value_embeds"])
        self.assertEqual(b["lm_head"], 4 * a["lm_head"])

    def test_nanochat_horizon_shrinks_with_smaller_vocab(self):
        big = param_table.count(24, 32768, "nanochat")["nanochat_scaling_params"]
        small = param_table.count(24, 8192, "nanochat")["nanochat_scaling_params"]
        self.assertLess(small, big)
        self.assertAlmostEqual(small / big - 1, -0.052, delta=0.001)


class ParseRunLogTest(unittest.TestCase):
    def test_ok(self):
        r = parse_run_log.parse_file(os.path.join(FIX, "run_ok.log"))
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["val_bpb"], 0.9979)
        self.assertEqual(r["num_steps"], 953)
        self.assertEqual(r["vocab_size"], 8192)
        self.assertEqual(r["seed"], 42)

    def test_oom(self):
        r = parse_run_log.parse_file(os.path.join(FIX, "run_oom.log"))
        self.assertEqual(r["status"], "oom")
        self.assertIn("out of memory", r["error"])

    def test_crash(self):
        r = parse_run_log.parse_file(os.path.join(FIX, "run_crash.log"))
        self.assertEqual(r["status"], "crash")
        self.assertIn("FileNotFoundError", r["error"])

    def test_append_tsv_and_set_does_not_override_parsed(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.tsv")
            with redirect_stdout(io.StringIO()):
                parse_run_log.main([os.path.join(FIX, "run_ok.log"), "--append", out,
                                    "--set", "phase=1", "--set", "seed=999"])
                parse_run_log.main([os.path.join(FIX, "run_oom.log"), "--append", out, "--set", "phase=1"])
            with open(out) as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["phase"], "1")
        self.assertEqual(rows[0]["seed"], "42")  # parsed value wins over --set
        self.assertEqual(rows[1]["status"], "oom")


def row(vocab, seed, bpb, status="ok", depth=8):
    return {"phase": "1" if depth == 8 else "1b", "depth": str(depth), "vocab_size": str(vocab), "seed": str(seed),
            "device_batch": "128", "status": status, "val_bpb": "" if bpb is None else str(bpb),
            "training_seconds": "300", "total_tokens_M": "450", "num_params_M": "50.3",
            "peak_vram_mb": "40960"}


class SummarizeTest(unittest.TestCase):
    def test_verdicts(self):
        rows = (
            [row(8192, s, b) for s, b in [(1, 1.000), (2, 1.001), (3, 0.999)]]
            + [row(16384, s, b) for s, b in [(1, 0.990), (2, 0.991), (3, 0.989)]]   # clearly better
            + [row(32768, s, b) for s, b in [(1, 1.0005), (2, 0.9995), (3, 1.001)]]  # inside noise
            + [row(4096, s, b) for s, b in [(1, 1.020), (2, 1.021), (3, 1.019)]]   # clearly worse
            + [row(4096, 4, None, status="crash")]
        )
        s = summarize.summarize(rows, {8192: 4.0})
        calls = {v["vocab"]: v["call"] for v in s["verdicts"]}
        self.assertEqual(calls, {4096: "worse", 16384: "better", 32768: "no clear difference"})
        a4096 = next(a for a in s["arms"] if a["vocab"] == 4096)
        self.assertEqual((a4096["runs"], a4096["ok"], a4096["failed"]), (4, 3, 1))
        a8192 = next(a for a in s["arms"] if a["vocab"] == 8192)
        self.assertAlmostEqual(a8192["tokens_per_sec"]["mean"], 1.5e6)
        self.assertAlmostEqual(a8192["bytes_per_sec"], 6.0e6)

    def test_single_seed_gives_no_verdict(self):
        s = summarize.summarize([row(8192, 1, 1.0), row(16384, 1, 0.9)])
        self.assertEqual(s["verdicts"][0]["call"], "not enough seeds")

    def test_pending_when_no_runs(self):
        with tempfile.TemporaryDirectory() as d:
            out, js = os.path.join(d, "s.json"), os.path.join(d, "r.js")
            with redirect_stdout(io.StringIO()):
                summarize.main(["--tsv", "--out", out, "--js", js, "--tok", os.path.join(d, "none.tsv")])
            data = json.loads(slurp(out))
            self.assertEqual(data["status"], "pending")
            self.assertTrue(slurp(js).splitlines()[1].startswith("window.RESULTS = "))


def sweep(depth, table):
    """table: {vocab: [val_bpb for seeds 1, 2, 3]} -> rows at one depth."""
    return [row(v, i + 1, bpb, depth=depth) for v, bpbs in table.items() for i, bpb in enumerate(bpbs)]


NOISE = [0.0, 0.001, -0.001]


def arm(center):
    return [center + n for n in NOISE]


class SpeedrunTriggerTest(unittest.TestCase):
    """The Phase 3 rule in experiment/HYPOTHESIS.md, as summarize.py computes it."""

    def trigger(self, rows):
        return summarize.summarize(rows)["speedrun_trigger"]

    def test_fires_when_both_depths_agree_and_clear_the_margin(self):
        rows = (sweep(8, {8192: arm(1.000), 16384: arm(0.990), 32768: arm(1.010)})
                + sweep(12, {8192: arm(0.950), 16384: arm(0.940), 32768: arm(0.955)}))
        t = self.trigger(rows)
        self.assertEqual((t["status"], t["vocab"]), ("triggered", 16384))

    def test_not_triggered_when_the_winner_drifts_with_depth(self):
        rows = (sweep(8, {8192: arm(0.990), 16384: arm(1.000), 32768: arm(1.010)})
                + sweep(12, {8192: arm(0.950), 16384: arm(0.940), 32768: arm(0.955)}))
        t = self.trigger(rows)
        self.assertEqual(t["status"], "not triggered")
        self.assertIn("changes with depth", t["reason"])

    def test_not_triggered_inside_the_noise(self):
        rows = (sweep(8, {8192: arm(1.000), 16384: arm(0.990), 32768: arm(1.010)})
                + sweep(12, {8192: arm(0.950), 16384: arm(0.9400), 32768: arm(0.9415)}))
        self.assertEqual(self.trigger(rows)["status"], "not triggered")

    def test_not_triggered_when_the_default_wins(self):
        rows = (sweep(8, {8192: arm(1.000), 32768: arm(0.990)})
                + sweep(12, {8192: arm(0.950), 32768: arm(0.930)}))
        self.assertEqual(self.trigger(rows)["status"], "not triggered")

    def test_pending_until_depth_12_has_run(self):
        t = self.trigger(sweep(8, {8192: arm(1.000), 16384: arm(0.990), 32768: arm(1.010)}))
        self.assertEqual(t["status"], "pending")
        self.assertEqual(self.trigger([])["status"], "pending")


class UpstreamPatchTest(unittest.TestCase):
    """The knobs patch must apply to the pinned autoresearch and change nothing at defaults."""

    def setUp(self):
        self.src = upstream("autoresearch")
        if not self.src:
            self.skipTest("pinned autoresearch not found (set UPSTREAM_DIR or run fetch_upstream.sh)")
        self.tmp = tempfile.mkdtemp()
        for f in ("prepare.py", "train.py"):
            shutil.copy(os.path.join(self.src, f), self.tmp)
        patch = os.path.join(ROOT, "experiment", "patches", "autoresearch-knobs.patch")
        subprocess.run(["patch", "-p1", "-s", "-i", patch], cwd=self.tmp, check=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def read(self, name, patched=True):
        return slurp(os.path.join(self.tmp if patched else self.src, name))

    def eval_assignment(self, source, name):
        line = next(ln for ln in source.splitlines() if re.match(rf"^{name} = ", ln))
        env = {"os": os}
        exec(line.split("#")[0], env)
        return env[name]

    def test_defaults_are_upstream_values(self):
        saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("AUTORESEARCH_")}
        try:
            prep, train = self.read("prepare.py"), self.read("train.py")
            self.assertEqual(self.eval_assignment(prep, "VOCAB_SIZE"), 8192)
            self.assertEqual(self.eval_assignment(train, "DEPTH"), 8)
            self.assertEqual(self.eval_assignment(train, "DEVICE_BATCH_SIZE"), 128)
            self.assertEqual(self.eval_assignment(train, "SEED"), 42)
            self.assertIn('"tokenizer" if VOCAB_SIZE == 8192', prep)
        finally:
            os.environ.update(saved)

    def test_metric_is_untouched(self):
        def body(src):
            start = src.index("def evaluate_bpb")
            return hashlib.sha256(src[start:].encode()).hexdigest()
        self.assertEqual(body(self.read("prepare.py")), body(self.read("prepare.py", patched=False)))

    def test_summary_prints_the_new_fields(self):
        train = self.read("train.py")
        for key in ("vocab_size", "device_batch", "seed"):
            self.assertRegex(train, rf'print\(f"{key}:\s+')


class SpeedrunLineTest(unittest.TestCase):
    def test_tok_train_line_is_unique(self):
        src = upstream("nanochat")
        if not src:
            self.skipTest("pinned nanochat not found")
        lines = slurp(os.path.join(src, "runs", "speedrun.sh")).splitlines()
        self.assertEqual([ln for ln in lines if ln == "python -m scripts.tok_train"], ["python -m scripts.tok_train"])


class DashboardBpeTest(unittest.TestCase):
    def test_bpe_playground_in_node(self):
        if not shutil.which("node"):
            self.skipTest("node not installed")
        out = subprocess.run(["node", os.path.join(ROOT, "tests", "bpe_test.mjs")],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)


if __name__ == "__main__":
    unittest.main()
