#!/usr/bin/env python3
"""V116: mutation-relative Pair phase plus fixed radial invariants."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_directional_relative_fusion_v107 as v107
import benchmark_pair_only_sequence_spectral_v39 as relative_view

base = v107.base
CONFIG = ROOT / "configs/tem1_pair_only_relative_radial_v116.json"
LOCK = ROOT / "artifacts/analysis/pair_only_relative_radial_v116_preregistration_lock.json"
base.CONFIG = CONFIG
base.LOCK = LOCK
PARENT_BUILD_REGISTRY = base.build_registry
WT_BASIS_PATH = ROOT / "artifacts/features/full_pair_v5/wt_channel_basis_64.npz"
WT_BASIS_SHA256 = "6d62ca7be2d1d525e5fcc1606a2847f4b50b2fe542ad33ce57db155572f56ccb"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _radial_invariants(arrays: dict[str, np.ndarray], positions: np.ndarray) -> np.ndarray:
    """Summarize relative Fourier phase fields without labels or identities."""
    if _sha256(WT_BASIS_PATH) != WT_BASIS_SHA256:
        raise ValueError("V116 WT Pair channel-basis hash mismatch")
    basis = np.load(WT_BASIS_PATH, allow_pickle=False)["basis"].astype(np.float64)[:, :16]
    row_abs = np.asarray(arrays["pair_row_absolute"], dtype=np.float64)
    col_abs = np.asarray(arrays["pair_column_absolute"], dtype=np.float64)
    row_delta = np.asarray(arrays["pair_row_delta"], dtype=np.float64)
    col_delta = np.asarray(arrays["pair_column_delta"], dtype=np.float64)
    positions_zero = np.asarray(positions, dtype=np.int64) - 1
    residue_basis = relative_view._relative_fourier_basis(
        row_delta.shape[1], positions_zero, np.arange(1, 17, dtype=np.float64)
    )
    abs_field = relative_view._relative_bilinear(row_abs, col_abs, residue_basis, basis)
    delta_field = relative_view._relative_bilinear(row_delta, col_delta, residue_basis, basis)
    width = abs_field.shape[1] // 2
    abs_row, abs_col = abs_field[:, :width], abs_field[:, width:]
    delta_row, delta_col = delta_field[:, :width], delta_field[:, width:]

    def norm(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x, axis=1)

    def max_abs(x: np.ndarray) -> np.ndarray:
        return np.max(np.abs(x), axis=1)

    def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return norm(num) / np.maximum(norm(den), 1e-12)

    def cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        den = np.maximum(norm(left) * norm(right), 1e-12)
        return np.sum(left * right, axis=1) / den

    return np.stack(
        [
            norm(abs_row), norm(abs_col), norm(delta_row), norm(delta_col),
            max_abs(abs_row), max_abs(abs_col), max_abs(delta_row), max_abs(delta_col),
            ratio(delta_row, abs_row), ratio(delta_col, abs_col),
            cosine(abs_row, delta_row), cosine(abs_col, delta_col),
        ],
        axis=1,
    )


def build_registry(arrays, positions, anchors, threshold):
    registry, metadata = PARENT_BUILD_REGISTRY(arrays, positions, anchors, threshold)
    radial = _radial_invariants(arrays, positions)
    if radial.shape != (len(positions), 12) or not np.isfinite(radial).all():
        raise ValueError(f"invalid V116 radial invariant block: {radial.shape}")
    registry["relative_radial_invariants"] = radial
    metadata["v116_relative_radial"] = {
        "construction": "mutation-centred relative Fourier Pair row/column norms, maxima, delta-to-absolute ratios and absolute-delta cosines",
        "relative_frequencies": list(range(1, 17)),
        "channel_components": 16,
        "fitness_free": True,
        "forbidden_inputs_absent": True,
    }
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


base.build_registry = build_registry


def verify():
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    args, _ = parser.parse_known_args()
    if args.phase != "exploration" or args.config.resolve() != CONFIG.resolve():
        raise ValueError("V116 only permits its frozen exploration configuration")
    config = json.loads(CONFIG.read_text())
    lock = json.loads(LOCK.read_text())
    paths = {
        "configuration": CONFIG,
        "feature_script": Path(__file__).resolve(),
        **{name: ROOT / relative for name, relative in config["inputs"].items()},
    }
    for name, path in paths.items():
        if lock["input_sha256"].get(name) != _sha256(path):
            raise ValueError(f"V116 frozen-input hash mismatch: {name}")
    if lock.get("confirmation_results_read") is not False:
        raise ValueError("V116 confirmation must remain sealed")
    if lock.get("exploration_seeds") != config["exploration"]["outer_seeds"]:
        raise ValueError("V116 exploration seeds differ from the preregistration lock")
    if lock.get("unopened_confirmation_seeds") != config["confirmation"]["outer_seeds"]:
        raise ValueError("V116 confirmation seeds differ from the preregistration lock")
    if args.output_dir.resolve() != (ROOT / config["output_dir"]).resolve():
        raise ValueError("V116 output directory differs from the frozen configuration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite V116 output: {args.output_dir}")
    return config


base.verify = verify


if __name__ == "__main__":
    raise SystemExit(base.main())
