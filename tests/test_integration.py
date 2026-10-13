"""Synthetic regression/safety tests; no research labels or test seeds."""
import json
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from matchgpr import FeatureSet, fit, load_model, from_arrays
from matchgpr.api import BLOCKS, _backend


def fixture():
    rng = np.random.default_rng(20261013)
    widths = (12, 10, 20, 8, 32, 12, 6)
    blocks = {k: rng.normal(size=(204, w)) for k, w in zip(BLOCKS, widths, strict=True)}
    features = FeatureSet(blocks, np.asarray([f"synthetic-{i}" for i in range(204)]),
                          np.tile(np.arange(1, 52), 4), "a" * 64).validate()
    y = blocks[BLOCKS[0]][:192, 0] + 0.05 * rng.normal(size=192)
    return features, y


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all, cls.y = fixture()
        cls.train, cls.query = cls.all.subset(np.arange(192)), cls.all.subset(np.arange(192, 204))
        cls.model = fit(cls.train, cls.y, split_mode="held_out_position", seed=42)

    def test_original_numerical_backend_parity(self):
        engine, v131 = _backend()
        candidate = json.loads((Path(__file__).resolve().parents[1] / "matchgpr/assets/candidate.json").read_text())
        scheme = engine.load_schemes({"candidates": [candidate]}, self.all.blocks)[0]
        train, query = np.arange(192), np.arange(192, 204)
        cache = engine.FoldProjectionCache(self.y, 40)
        dimension = self.model.metadata["selected_dimension_multiplier"]
        left, right, _, _ = engine.reduced_blocks(scheme, self.all.blocks, train, query, dimension, cache)
        original = v131.v116.base.v83.fit_model(scheme, left, self.y, 42 * 100_000 + dimension, 3)
        expected = engine.predict_model(original, scheme, right, return_std=True)
        actual = self.model.predict(self.query, return_std=True)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

    def test_save_load_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint"
            self.model.save(path)
            loaded = load_model(path)
            for a, b in zip(self.model.predict(self.query, True), loaded.predict(self.query, True), strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(FileExistsError):
                self.model.save(path)
            raw = Path(tmp) / "features.npz"
            self.query.save(raw)
            np.testing.assert_array_equal(FeatureSet.load(raw).blocks[BLOCKS[0]], self.query.blocks[BLOCKS[0]])
            with self.assertRaises(FileExistsError):
                self.query.save(raw)
            with (path / "model.npz").open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_train192_only(self):
        with self.assertRaises(ValueError):
            fit(self.query, np.zeros(12), split_mode="random_mutation", seed=42)
        with self.assertRaises(ValueError):
            fit(self.train, np.full(192, np.nan), split_mode="random_mutation", seed=42)
        with self.assertRaises(ValueError):
            fit(self.train, np.zeros(192), split_mode="random_mutation", seed=42)

    def test_inner_position_isolation(self):
        for fold in self.model.metadata["inner_folds"]:
            a, b = self.train.positions[fold["train"]], self.train.positions[fold["validation"]]
            self.assertEqual(np.intersect1d(a, b).size, 0)

    def test_reference_guard(self):
        bad = FeatureSet(self.query.blocks, self.query.ids, self.query.positions, "b" * 64)
        with self.assertRaises(ValueError):
            self.model.predict(bad)

    def test_duplicate_ids_rejected(self):
        bad = FeatureSet(self.query.blocks, np.repeat("same", 12), self.query.positions, "a" * 64)
        with self.assertRaises(ValueError):
            bad.validate()

    def test_raw_ids_rejected_before_feature_build(self):
        from matchgpr.api import PAIR_KEYS, SINGLE_KEYS
        raw = {k: np.empty(0) for k in (*PAIR_KEYS, *SINGLE_KEYS, "wt_contact_mean")}
        raw.update(sample_ids=np.asarray(["same", "same"]), position_mature=np.asarray([1, 2]))
        with self.assertRaisesRegex(ValueError, "sample_ids"):
            from_arrays(raw)

    def test_cli_train_align_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.train.save(root / "train.npz")
            self.query.save(root / "query.npz")
            with (root / "labels.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sample_id", "fitness"])
                writer.writerows(reversed(list(zip(self.train.ids, self.y, strict=True))))
            def run(*args):
                return subprocess.run([sys.executable, "-m", "matchgpr", *map(str, args)],
                                      check=True, capture_output=True, text=True)
            run("train", "--features", root / "train.npz", "--labels", root / "labels.csv",
                "--split-mode", "held_out_position", "--seed", 42, "--output", root / "model")
            run("predict", "--model", root / "model", "--features", root / "query.npz",
                "--output", root / "predictions.csv")
            with (root / "predictions.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["sample_id"] for r in rows], list(self.query.ids))
            np.testing.assert_allclose([float(r["predicted_fitness"]) for r in rows],
                                       self.model.predict(self.query), rtol=1e-10, atol=1e-10)
            with self.assertRaises(subprocess.CalledProcessError):
                run("predict", "--model", root / "model", "--features", root / "query.npz",
                    "--output", root / "predictions.csv")


if __name__ == "__main__":
    unittest.main()
