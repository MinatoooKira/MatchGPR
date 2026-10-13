#!/usr/bin/env python3
"""V91: add label-free global Pair-delta stability invariants to V83 views."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_directional_heat_v49 as pair_loader
import benchmark_pair_only_embeddings_v18 as engine
import benchmark_pair_only_relative_coupling_ensemble_v83 as v83
import benchmark_pair_graph_scattering_v14 as v14

CONFIG = ROOT / "configs/tem1_pair_only_global_delta_invariants_v91.json"
LOCK = ROOT / "artifacts/analysis/pair_only_global_delta_invariants_v91_preregistration_lock.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _summaries(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.column_stack([
        np.mean(values, axis=1),
        np.std(values, axis=1),
        np.quantile(values, 0.10, axis=1),
        np.quantile(values, 0.25, axis=1),
        np.quantile(values, 0.50, axis=1),
        np.quantile(values, 0.75, axis=1),
        np.quantile(values, 0.90, axis=1),
        np.max(values, axis=1),
    ])


def _relation_summaries(wt: np.ndarray, delta: np.ndarray) -> list[np.ndarray]:
    delta_norm = np.sqrt(np.mean(delta * delta, axis=-1))
    wt_norm = np.sqrt(np.mean(wt * wt, axis=-1))
    ratio = delta_norm / np.maximum(wt_norm, 1e-8)
    cosine = np.sum(wt * delta, axis=-1) / np.maximum(
        np.linalg.norm(wt, axis=-1) * np.linalg.norm(delta, axis=-1), 1e-8
    )
    return [_summaries(delta_norm), _summaries(ratio), _summaries(cosine)]


def global_delta_invariants(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Summarize Pair perturbation magnitude and WT-relative direction globally.

    These summaries use only AF3 Pair tensors. They retain no residue identity
    and no fitness-derived quantity; row/column and symmetric/antisymmetric
    channels are kept as separate structural views.
    """
    row_abs = np.asarray(arrays["pair_row_absolute"], dtype=np.float64)
    col_abs = np.asarray(arrays["pair_column_absolute"], dtype=np.float64)
    row_delta = np.asarray(arrays["pair_row_delta"], dtype=np.float64)
    col_delta = np.asarray(arrays["pair_column_delta"], dtype=np.float64)
    row_wt, col_wt = row_abs - row_delta, col_abs - col_delta
    pairs = (
        (row_wt, row_delta),
        (col_wt, col_delta),
        ((row_wt + col_wt) / 2.0, (row_delta + col_delta) / 2.0),
        ((row_wt - col_wt) / 2.0, (row_delta - col_delta) / 2.0),
    )
    blocks = []
    for wt, delta in pairs:
        blocks.extend(_relation_summaries(wt, delta))
    result = np.concatenate(blocks, axis=1)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError(f"invalid V91 global Pair-delta invariant shape {result.shape}")
    return result


def build_registry(arrays, positions, anchors, threshold):
    registry, metadata = v83.build_registry(arrays, positions, anchors, threshold)
    registry["global_pair_delta_invariants"] = global_delta_invariants(arrays)
    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions) or not np.isfinite(values).all():
            raise ValueError(f"invalid V91 Pair-only block {name}: {values.shape}")
        registry[name] = values
    metadata["v91_global_delta_invariants"] = {
        "hypothesis": "high-fitness false negatives may be associated with Pair perturbation stability not retained by pooled directional views",
        "summaries": ["mean", "std", "q10", "q25", "q50", "q75", "q90", "max"],
        "views": ["row", "column", "symmetric", "antisymmetric"],
        "relations": ["delta magnitude", "delta/WT magnitude ratio", "WT-delta cosine"],
        "fitness_free": True,
        "forbidden_inputs_absent": True,
    }
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


def verify() -> dict:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    args, _ = parser.parse_known_args()
    if args.phase != "exploration" or args.config.resolve() != CONFIG.resolve():
        raise ValueError("V91 only permits the frozen exploration config")
    config = json.loads(CONFIG.read_text()); lock = json.loads(LOCK.read_text())
    paths = {
        "configuration": CONFIG, "feature_script": Path(__file__),
        "v83_feature_script": ROOT / "scripts/benchmark_pair_only_relative_coupling_ensemble_v83.py",
        "v83_config": ROOT / "configs/tem1_pair_only_relative_coupling_ensemble_v83.json",
        "v83_lock": ROOT / "artifacts/analysis/pair_only_relative_coupling_ensemble_v83_preregistration_lock.json",
        "v39_feature_parent": ROOT / "scripts/benchmark_pair_only_sequence_spectral_v39.py",
        "v66_feature_parent": ROOT / "scripts/benchmark_pair_only_directional_heat_coupling_v66.py",
        "v49_feature_parent": ROOT / "scripts/benchmark_pair_only_directional_heat_v49.py",
        "benchmark_engine": ROOT / "scripts/benchmark_pair_only_embeddings_v18.py",
        "feature_loader": ROOT / "scripts/benchmark_pair_graph_scattering_v14.py",
        "role_loader": ROOT / "scripts/benchmark_pair_role_gram_v15.py",
        "gpr": ROOT / "matchevo/gpr.py", "reduction": ROOT / "matchevo/reduction.py",
        "pair_features": ROOT / "matchevo/pair_features.py", "pair_research": ROOT / "matchevo/pair_research_features.py",
        "active_features": ROOT / "matchevo/active_pair_features.py",
        "cohort": ROOT / "data/tem1_firnberg/processed/af3_cohort.csv",
        "reference_fasta": ROOT / "data/tem1_firnberg/processed/reference_mature.fasta",
        "design": ROOT / "configs/tem1_pair_auto_research_v4.json", "v22_lock": ROOT / "configs/tem1_pair_only_v22_selection_lock.json",
        "manifest": ROOT / "artifacts/features/af3_batches_v1/input_manifest.json", "wt_basis": ROOT / "artifacts/features/full_pair_v5/wt_channel_basis_64.npz",
    }
    for name, path in paths.items():
        if lock["input_sha256"].get(name) != sha(path):
            raise ValueError(f"V91 frozen-input hash mismatch: {name}")
    if lock.get("confirmation_results_read") is not False:
        raise ValueError("V91 confirmation must remain sealed")
    if args.output_dir.resolve() != (ROOT / config["output_dir"]).resolve():
        raise ValueError("V91 output directory mismatch")
    if (ROOT / config["output_dir"]).exists():
        raise FileExistsError("refusing to overwrite V91 output")
    return config


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--validate-only", action="store_true")
    args, _ = parser.parse_known_args()
    config = verify()
    v14.merge_af3_batches = pair_loader.merge_pair_only_af3_batches
    engine.build_registry = build_registry
    engine.fit_model = v83.fit_model
    if args.validate_only:
        variants, positions, _ = engine.read_variants(ROOT / "data/tem1_firnberg/processed/af3_cohort.csv")
        design = json.loads((ROOT / "configs/tem1_pair_auto_research_v4.json").read_text())
        sequence = engine.read_fasta(ROOT / "data/tem1_firnberg/processed/reference_mature.fasta")
        anchors = np.asarray(design["active_site"]["mature_positions_one_based"], dtype=int)
        arrays = pair_loader.merge_pair_only_af3_batches(ROOT / "artifacts/features/af3_batches_v1")
        registry, _ = build_registry(arrays, positions, anchors - 1, float(design["active_site"]["wt_contact_threshold"]))
        schemes = engine.load_schemes(config, registry)
        if len(variants) != 320 or any(not np.isfinite(values).all() for values in registry.values()):
            raise ValueError("V91 Pair smoke-test alignment/finite check failed")
        if [sequence[p - 1] for p in anchors] != design["active_site"]["expected_residues"]:
            raise ValueError("V91 anchor mapping mismatch")
        print(json.dumps({"smoke": "passed", "variants": len(variants), "scheme_count": len(schemes), "global_invariant_shape": list(registry["global_pair_delta_invariants"].shape), "forbidden_sources_loaded": False, "confirmation_results_read": False, "outputs_absent": not (ROOT / config["output_dir"]).exists()}))
        return 0
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
