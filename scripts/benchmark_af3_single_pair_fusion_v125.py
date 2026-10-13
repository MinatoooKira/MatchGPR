#!/usr/bin/env python3
"""V125: AF3 Single plus AF3 Pair fusion with a fixed 192-sample train size.

The representation is label-free.  AF3 Single site/global deltas are added to
the established directional Pair views; all reduction, dimension selection,
target transformation and GPR fitting remain in the nested V18 evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import benchmark_pair_only_embeddings_v18 as engine
import benchmark_pair_only_global_delta_invariants_v92 as base
import benchmark_pair_only_relative_coupling_ensemble_v83 as v83
import benchmark_pair_graph_scattering_v14 as v14
from benchmark_pair_only_directional_heat_v49 import PAIR_ARCHIVE_KEYS


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tem1_af3_single_pair_fusion_v125.json"
LOCK = ROOT / "artifacts/analysis/af3_single_pair_fusion_v125_preregistration_lock.json"

SINGLE_KEYS = (
    "af3_single_site_absolute",
    "af3_single_site_delta",
    "af3_single_global_mean_delta",
)
ARCHIVE_KEYS = PAIR_ARCHIVE_KEYS + SINGLE_KEYS
PARENT_BUILD_REGISTRY = base.build_registry
base.CONFIG = CONFIG
base.LOCK = LOCK


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge_single_pair_af3_batches(directory: Path) -> dict[str, np.ndarray]:
    """Merge only the frozen AF3 Pair and AF3 Single arrays in cohort order."""
    paths = sorted(directory.rglob("features.npz"))
    if not paths:
        raise ValueError(f"no AF3 feature batches below {directory}")
    per_variant: dict[str, list[np.ndarray]] = {}
    references: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(set(ARCHIVE_KEYS).difference(data.files))
            if missing:
                raise ValueError(f"{path} lacks required Single+Pair keys: {missing}")
            rows = len(data["mutant_mature"])
            for name in ARCHIVE_KEYS:
                values = data[name]
                if name.startswith("wt_"):
                    if name in references:
                        np.testing.assert_allclose(references[name], values, rtol=0, atol=0)
                    else:
                        references[name] = values.copy()
                elif values.ndim >= 1 and values.shape[0] == rows:
                    per_variant.setdefault(name, []).append(values.copy())
    merged = {name: np.concatenate(parts, axis=0) for name, parts in per_variant.items()}
    merged.update(references)
    return merged


def build_registry(arrays, positions, anchors, threshold):
    registry, metadata = PARENT_BUILD_REGISTRY(arrays, positions, anchors, threshold)
    site_absolute = np.asarray(arrays["af3_single_site_absolute"], dtype=np.float64)
    site_delta = np.asarray(arrays["af3_single_site_delta"], dtype=np.float64)
    global_delta = np.asarray(arrays["af3_single_global_mean_delta"], dtype=np.float64)
    n = len(positions)
    for name, values in {
        "single_site_absolute": site_absolute,
        "single_site_delta": site_delta,
        "single_global_mean_delta": global_delta,
        "single_site_absdelta": np.concatenate([site_absolute, site_delta], axis=1),
        "single_site_delta_global": np.concatenate([site_delta, global_delta], axis=1),
    }.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != n or not np.isfinite(values).all():
            raise ValueError(f"invalid V125 Single block {name}: {values.shape}")
        registry[name] = values
    single_blocks = [
            "single_site_absolute",
            "single_site_delta",
            "single_global_mean_delta",
            "single_site_absdelta",
            "single_site_delta_global",
        ]
    metadata["v125_single_pair"] = {
        "single_blocks": single_blocks,
        "pair_parent": "V92/V83 directional Pair views",
        "single_feature_shapes": {
            name: list(registry[name].shape) for name in single_blocks
        },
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
    if args.config.resolve() != CONFIG.resolve():
        raise ValueError("V125 runner only permits its frozen configuration")
    config = json.loads(CONFIG.read_text())
    lock = json.loads(LOCK.read_text())
    paths = {
        "configuration": CONFIG,
        "feature_script": Path(__file__).resolve(),
        **{name: ROOT / relative for name, relative in config["inputs"].items()},
    }
    for name, path in paths.items():
        if lock["input_sha256"].get(name) != sha256(path):
            raise ValueError(f"V125 frozen-input hash mismatch: {name}")
    if lock.get("confirmation_results_read") is not False:
        raise ValueError("V125 confirmation must remain sealed")
    if lock.get("exploration_seeds") != config["exploration"]["outer_seeds"]:
        raise ValueError("V125 exploration seeds differ from the preregistration lock")
    if lock.get("unopened_confirmation_seeds") != config["confirmation"]["outer_seeds"]:
        raise ValueError("V125 confirmation seeds differ from the preregistration lock")
    if args.output_dir.resolve() != (ROOT / config["output_dir"]).resolve():
        raise ValueError("V125 output directory differs from its frozen configuration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite V125 output: {args.output_dir}")
    if config["exploration"]["train_sizes"] != [192] or config["confirmation"]["train_sizes"] != [192]:
        raise ValueError("V125 train size must remain fixed at 192")
    return config


def smoke(config: dict) -> int:
    variants, positions, _ = engine.read_variants(ROOT / "data/tem1_firnberg/processed/af3_cohort.csv")
    design = json.loads((ROOT / "configs/tem1_pair_auto_research_v4.json").read_text())
    sequence = engine.read_fasta(ROOT / "data/tem1_firnberg/processed/reference_mature.fasta")
    anchors = np.asarray(design["active_site"]["mature_positions_one_based"], dtype=int)
    if [sequence[p - 1] for p in anchors] != design["active_site"]["expected_residues"]:
        raise ValueError("active-site mapping mismatch")
    arrays = merge_single_pair_af3_batches(ROOT / "artifacts/features/af3_batches_v1")
    if arrays["mutant_mature"].astype(str).tolist() != variants:
        raise ValueError("AF3 Single+Pair feature order does not match cohort")
    if not np.array_equal(arrays["position_mature"].astype(int), positions):
        raise ValueError("AF3 Single+Pair positions do not match cohort")
    registry, metadata = build_registry(
        arrays, positions, anchors - 1, float(design["active_site"]["wt_contact_threshold"])
    )
    schemes = engine.load_schemes(config, registry)
    if len(variants) != 320 or any(not np.isfinite(values).all() for values in registry.values()):
        raise ValueError("V125 Single+Pair smoke-test alignment/finite check failed")
    print(json.dumps({
        "smoke": "passed",
        "variants": len(variants),
        "scheme_count": len(schemes),
        "train_sizes": config["exploration"]["train_sizes"],
        "single_shapes": metadata["v125_single_pair"]["single_feature_shapes"],
        "forbidden_sources_loaded": False,
        "confirmation_results_read": False,
        "outputs_absent": not (ROOT / config["output_dir"]).exists(),
    }, sort_keys=True))
    return 0


def main() -> int:
    config = verify()
    if "--validate-only" in __import__("sys").argv:
        v14.merge_af3_batches = merge_single_pair_af3_batches
        engine.build_registry = build_registry
        return smoke(config)
    # Wire the frozen Single+Pair loader into the established nested evaluator
    # without invoking an older version's verification routine.
    v14.merge_af3_batches = merge_single_pair_af3_batches
    engine.build_registry = build_registry
    engine.fit_model = v83.fit_model
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
