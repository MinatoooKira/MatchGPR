#!/usr/bin/env python3
"""V131: fixed-192 Pair radial invariants plus compressed AF3 Single invariants."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import benchmark_af3_single_pair_fusion_v125 as v125
import benchmark_pair_only_relative_radial_v116 as v116

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tem1_af3_single_pair_invariant_v131.json"
LOCK = ROOT / "artifacts/analysis/af3_single_pair_invariant_v131_preregistration_lock.json"
ENGINE = v116.base.engine


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_invariants(arrays: dict[str, np.ndarray]) -> np.ndarray:
    absolute = np.asarray(arrays["af3_single_site_absolute"], dtype=np.float64)
    delta = np.asarray(arrays["af3_single_site_delta"], dtype=np.float64)
    norm_abs = np.linalg.norm(absolute, axis=1)
    norm_delta = np.linalg.norm(delta, axis=1)
    max_abs = np.max(np.abs(absolute), axis=1)
    max_delta = np.max(np.abs(delta), axis=1)
    ratio = norm_delta / np.maximum(norm_abs, 1e-12)
    cosine = np.sum(absolute * delta, axis=1) / np.maximum(norm_abs * norm_delta, 1e-12)
    # Keep only label-free scale and alignment statistics; no residue identity is used.
    return np.stack([norm_abs, norm_delta, max_abs, max_delta, ratio, cosine], axis=1)


def build_registry(arrays, positions, anchors, threshold):
    registry, metadata = v116.build_registry(arrays, positions, anchors, threshold)
    values = _single_invariants(arrays)
    if values.shape != (len(positions), 6) or not np.isfinite(values).all():
        raise ValueError(f"invalid V131 Single invariant block: {values.shape}")
    registry["single_invariants"] = values
    metadata["v131_single_invariants"] = {
        "construction": "site absolute/delta norms, peaks, delta-to-absolute norm ratio and cosine",
        "fitness_free": True,
        "forbidden_inputs_absent": True,
        "train_size_contract": 192,
    }
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


def verify() -> dict:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    args, _ = parser.parse_known_args()
    if args.config.resolve() != CONFIG.resolve() or args.phase != "exploration":
        raise ValueError("V131 only permits its frozen exploration configuration")
    config = json.loads(CONFIG.read_text())
    lock = json.loads(LOCK.read_text())
    paths = {"configuration": CONFIG, "feature_script": Path(__file__).resolve(), **{name: ROOT / rel for name, rel in config["inputs"].items()}}
    for name, path in paths.items():
        if lock["input_sha256"].get(name) != sha256(path):
            raise ValueError(f"V131 frozen-input hash mismatch: {name}")
    if lock.get("confirmation_results_read") is not False:
        raise ValueError("V131 confirmation must remain sealed")
    if lock.get("exploration_seeds") != config["exploration"]["outer_seeds"] or lock.get("unopened_confirmation_seeds") != config["confirmation"]["outer_seeds"]:
        raise ValueError("V131 seed mismatch")
    if args.output_dir.resolve() != (ROOT / config["output_dir"]).resolve() or args.output_dir.exists():
        raise FileExistsError("refusing V131 output")
    if config["exploration"]["train_sizes"] != [192] or config["confirmation"]["train_sizes"] != [192]:
        raise ValueError("V131 train size must remain fixed at 192")
    return config


def main() -> int:
    config = verify()
    v116.base.v14.merge_af3_batches = v125.merge_single_pair_af3_batches
    ENGINE.build_registry = build_registry
    ENGINE.fit_model = v116.base.v83.fit_model
    return ENGINE.main()


if __name__ == "__main__":
    raise SystemExit(main())
