#!/usr/bin/env python3
"""V83: paired Pair-only relative-Fourier and anchor-coupling transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_directional_heat_coupling_v66 as directional_view
import benchmark_pair_only_embeddings_v18 as engine
import benchmark_pair_only_directional_heat_v49 as pair_loader
import benchmark_pair_only_sequence_spectral_v39 as relative_view
import benchmark_pair_graph_scattering_v14 as v14

LOCK_PATH = ROOT / "artifacts/analysis/pair_only_relative_coupling_ensemble_v83_preregistration_lock.json"
CONFIG_PATH = ROOT / "configs/tem1_pair_only_relative_coupling_ensemble_v83.json"
ORIGINAL_FIT_MODEL = engine.fit_model


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_registry(arrays, positions, anchors, threshold):
    if relative_view._sha256(relative_view.WT_BASIS_PATH) != relative_view.WT_BASIS_SHA256:
        raise ValueError("V83 WT Pair channel-basis hash mismatch")
    registry, metadata = pair_loader.build_registry(arrays, positions, anchors, threshold)
    row_abs = np.asarray(arrays["pair_row_absolute"], dtype=np.float64)
    col_abs = np.asarray(arrays["pair_column_absolute"], dtype=np.float64)
    row_delta = np.asarray(arrays["pair_row_delta"], dtype=np.float64)
    col_delta = np.asarray(arrays["pair_column_delta"], dtype=np.float64)
    basis = np.load(relative_view.WT_BASIS_PATH, allow_pickle=False)["basis"].astype(np.float64)[:, :16]
    frequencies = np.arange(1, 17, dtype=np.float64)
    residue_basis = relative_view._relative_fourier_basis(
        row_delta.shape[1], np.asarray(positions, dtype=np.int64) - 1, frequencies
    )
    delta = relative_view._relative_bilinear(row_delta, col_delta, residue_basis, basis)
    absolute = relative_view._relative_bilinear(row_abs, col_abs, residue_basis, basis)
    registry["relative_fourier_absdelta_k16_c16"] = np.concatenate([absolute, delta], axis=1)
    coupling_registry, coupling_metadata = directional_view.build_registry(
        arrays, positions, anchors, threshold
    )
    key = "pair_crossgram_anchor_heat"
    registry[key] = coupling_registry[key]
    metadata["v83_relative_coupling"] = {
        "relative_view": "V39 mutation-relative Pair Fourier absolute/delta projection",
        "directional_view": "V66 WT-heat pooled row/column Pair cross-field coupling at six anchors",
        "directional_source_metadata": coupling_metadata.get("v66_directional_heat_coupling"),
        "features_fitness_free": True,
        "forbidden_inputs_absent": True,
    }
    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions) or not np.isfinite(values).all():
            raise ValueError(f"invalid V83 Pair-only feature block {name}: {values.shape}")
        registry[name] = values
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


def fit_model(scheme, train_blocks, y, seed: int, restarts: int):
    # Keep optimizer restarts matched across views; the candidate index is not signal.
    canonical_seed = (seed // 100_000) * 100_000 + (seed % 1_000)
    return ORIGINAL_FIT_MODEL(scheme, train_blocks, y, canonical_seed, restarts)


def verify_preregistration() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    args, _ = parser.parse_known_args()
    if args.phase != "exploration" or args.config.resolve() != CONFIG_PATH.resolve():
        raise ValueError("V83 only permits its locked exploration configuration")
    config = json.loads(CONFIG_PATH.read_text())
    lock = json.loads(LOCK_PATH.read_text())
    if args.output_dir.resolve() != (ROOT / config["output_dir"]).resolve():
        raise ValueError("V83 output directory differs from its frozen configuration")
    paths = {
        "configuration": CONFIG_PATH,
        "feature_script": Path(__file__).resolve(),
        "v39_feature_parent": ROOT / "scripts/benchmark_pair_only_sequence_spectral_v39.py",
        "v66_feature_parent": ROOT / "scripts/benchmark_pair_only_directional_heat_coupling_v66.py",
        "v55_feature_parent": ROOT / "scripts/benchmark_pair_only_directional_channel_width_v55.py",
        "v64_feature_parent": ROOT / "scripts/benchmark_pair_only_direction_coupling_v64.py",
        "v49_feature_parent": ROOT / "scripts/benchmark_pair_only_directional_heat_v49.py",
        "benchmark_engine": ROOT / "scripts/benchmark_pair_only_embeddings_v18.py",
        "feature_loader": ROOT / "scripts/benchmark_pair_graph_scattering_v14.py",
        "role_feature_loader": ROOT / "scripts/benchmark_pair_role_gram_v15.py",
        "gpr_implementation": ROOT / "matchevo/gpr.py",
        "reduction_implementation": ROOT / "matchevo/reduction.py",
        "pair_features": ROOT / "matchevo/pair_features.py",
        "pair_research_features": ROOT / "matchevo/pair_research_features.py",
        "active_pair_features": ROOT / "matchevo/active_pair_features.py",
        "cohort": ROOT / "data/tem1_firnberg/processed/af3_cohort.csv",
        "reference_fasta": ROOT / "data/tem1_firnberg/processed/reference_mature.fasta",
        "design": ROOT / "configs/tem1_pair_auto_research_v4.json",
        "v22_lock": ROOT / "configs/tem1_pair_only_v22_selection_lock.json",
        "pair_feature_batches_manifest": ROOT / "artifacts/features/af3_batches_v1/input_manifest.json",
        "wt_channel_basis": ROOT / "artifacts/features/full_pair_v5/wt_channel_basis_64.npz",
    }
    for name, path in paths.items():
        if lock["input_sha256"].get(name) != sha256(path):
            raise ValueError(f"V83 preregistration hash mismatch: {name}")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite V83 output: {args.output_dir}")


def main() -> int:
    verify_preregistration()
    v14.merge_af3_batches = pair_loader.merge_pair_only_af3_batches
    engine.build_registry = build_registry
    engine.fit_model = fit_model
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
