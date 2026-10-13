"""Scheduler-free worker plumbing tests with a recording mock, no research data."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "examples/run_matchgpr.sh"


class PortableWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="matchgpr-worker-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.run_root = self.base / "run with spaces"
        data = self.run_root / "local_data"
        data.mkdir(parents=True)
        # Mock command invocation only: no raw tensor parsing or model fitting.
        for name in ("train_readouts.npz", "query_readouts.npz", "train_labels.csv"):
            (data / name).touch()
        self.log = self.base / "calls.jsonl"
        self.mock = self.base / "mock python"
        self.mock.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['MATCHGPR_TEST_LOG'], 'a') as handle:\n"
            "    handle.write(json.dumps({'argv':sys.argv[1:], 'cwd':os.getcwd(), 'threads':os.environ['OPENBLAS_NUM_THREADS']})+'\\n')\n"
            "if os.environ.get('MATCHGPR_TEST_FAIL') == sys.argv[3]:\n"
            "    sys.exit(7)\n"
        )
        self.mock.chmod(0o700)
        self.env = {
            **os.environ, "MATCHGPR_ROOT": str(ROOT), "MATCHGPR_RUN_ROOT": str(self.run_root),
            "MATCHGPR_PYTHON": str(self.mock), "MATCHGPR_SPLIT_MODE": "held_out_position",
            "MATCHGPR_SEED": "12345", "MATCHGPR_TEST_LOG": str(self.log),
        }

    def run_worker(self):
        return subprocess.run(["bash", str(WORKER)], env=self.env, cwd=self.base,
                              capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_all_five_stages_and_paths_with_spaces(self):
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([c["argv"][2] for c in calls], ["verify", "featurize", "featurize", "train", "predict"])
        self.assertTrue(all(c["argv"][:2] == ["-m", "matchgpr"] for c in calls))
        self.assertTrue(all(Path(c["cwd"]).resolve() == ROOT.resolve() and c["threads"] == "1" for c in calls))
        train = calls[3]["argv"]
        self.assertEqual(train[train.index("--labels") + 1], str(self.run_root / "local_data/train_labels.csv"))
        self.assertEqual(train[train.index("--seed") + 1], "12345")
        self.assertNotIn("--labels", calls[4]["argv"])

    def test_stops_on_failed_training(self):
        self.env["MATCHGPR_TEST_FAIL"] = "train"
        self.assertEqual(self.run_worker().returncode, 7)
        self.assertEqual([c["argv"][2] for c in self.calls()], ["verify", "featurize", "featurize", "train"])

    def test_requires_explicit_environment(self):
        del self.env["MATCHGPR_PYTHON"]
        self.assertNotEqual(self.run_worker().returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_refuses_existing_output_before_compute(self):
        (self.run_root / "local_data/train_features.npz").touch()
        self.assertEqual(self.run_worker().returncode, 2)
        self.assertEqual(self.calls(), [])

    def test_invalid_seed_stops_before_compute(self):
        self.env["MATCHGPR_SEED"] = "not-a-seed"
        self.assertEqual(self.run_worker().returncode, 2)
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
