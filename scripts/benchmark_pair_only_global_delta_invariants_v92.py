#!/usr/bin/env python3
"""V92: separate global Pair-delta invariant families into GPR blocks."""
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
from benchmark_pair_only_global_delta_invariants_v91 import global_delta_invariants

CONFIG = ROOT / "configs/tem1_pair_only_global_delta_invariants_v92.json"
LOCK = ROOT / "artifacts/analysis/pair_only_global_delta_invariants_v92_preregistration_lock.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_registry(arrays, positions, anchors, threshold):
    registry, metadata = v83.build_registry(arrays, positions, anchors, threshold)
    invariants = global_delta_invariants(arrays)
    # V91 layout: four ordered views, each with magnitude, ratio, cosine blocks;
    # each relation contributes eight fixed distribution summaries.
    relation_width = 8
    view_width = relation_width * 3
    registry["global_delta_magnitude"] = np.concatenate(
        [invariants[:, i * view_width : i * view_width + relation_width] for i in range(4)], axis=1
    )
    registry["global_delta_ratio"] = np.concatenate(
        [invariants[:, i * view_width + relation_width : i * view_width + 2 * relation_width] for i in range(4)], axis=1
    )
    registry["global_delta_cosine"] = np.concatenate(
        [invariants[:, i * view_width + 2 * relation_width : (i + 1) * view_width] for i in range(4)], axis=1
    )
    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions) or not np.isfinite(values).all():
            raise ValueError(f"invalid V92 Pair-only block {name}: {values.shape}")
        registry[name] = values
    metadata["v92_global_delta_invariants"] = {
        "parent": "V91 global Pair-delta invariants",
        "split_blocks": ["global_delta_magnitude", "global_delta_ratio", "global_delta_cosine"],
        "block_dimensions": {name: int(registry[name].shape[1]) for name in ("global_delta_magnitude", "global_delta_ratio", "global_delta_cosine")},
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
        raise ValueError("V92 only permits the frozen exploration config")
    config = json.loads(CONFIG.read_text()); lock = json.loads(LOCK.read_text())
    paths = {
        "configuration": CONFIG, "feature_script": Path(__file__),
        "v83_feature_script": ROOT / "scripts/benchmark_pair_only_relative_coupling_ensemble_v83.py",
        "v83_config": ROOT / "configs/tem1_pair_only_relative_coupling_ensemble_v83.json",
        "v83_lock": ROOT / "artifacts/analysis/pair_only_relative_coupling_ensemble_v83_preregistration_lock.json",
        "v91_feature_script": ROOT / "scripts/benchmark_pair_only_global_delta_invariants_v91.py",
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
            raise ValueError(f"V92 frozen-input hash mismatch: {name}")
    if lock.get("confirmation_results_read") is not False:
        raise ValueError("V92 confirmation must remain sealed")
    if args.output_dir.resolve() != (ROOT / config["output_dir"]).resolve():
        raise ValueError("V92 output directory mismatch")
    if (ROOT / config["output_dir"]).exists():
        raise FileExistsError("refusing to overwrite V92 output")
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
            raise ValueError("V92 Pair smoke-test alignment/finite check failed")
        if [sequence[p - 1] for p in anchors] != design["active_site"]["expected_residues"]:
            raise ValueError("V92 anchor mapping mismatch")
        print(json.dumps({"smoke": "passed", "variants": len(variants), "scheme_count": len(schemes), "split_shapes": {name: list(registry[name].shape) for name in ("global_delta_magnitude", "global_delta_ratio", "global_delta_cosine")}, "forbidden_sources_loaded": False, "confirmation_results_read": False, "outputs_absent": not (ROOT / config["output_dir"]).exists()}))
        return 0
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
