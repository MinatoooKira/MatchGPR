#!/usr/bin/env python3
"""Auto-research benchmark for mechanism-aware AF3 Pairformer features."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matchevo.active_pair_features import degree_matched_background, graph_hop_sets
from matchevo.evaluation import nested_training_indices, regression_metrics, split_indices
from matchevo.gpr import ExactAdditiveMatern52GPR, ExactMatern52GPR
from matchevo.pair_features import contact_pool_pair_features
from matchevo.pair_research_features import (
    dynamic_pool_field,
    dynamic_pool_pair_channels,
    functional_path_weights,
    graph_position_descriptors,
    mutation_contact_weights,
    pair_perturbation_field,
    permute_contact_graph,
    physical_perturbation_field,
    sequence_distance_contact,
)
from matchevo.reduction import PCAProjector, PLSProjector


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str
    values: np.ndarray
    dimensions: tuple[int, ...]
    eligible_main: bool = True
    residualize_sequence: bool = False


def read_variants(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [row["mutant_mature"] for row in rows],
        np.asarray([int(row["position_mature"]) for row in rows]),
        np.asarray([float(row["DMS_score"]) for row in rows]),
    )


def read_fasta(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">"):
        raise ValueError("reference FASTA is malformed")
    return "".join(lines[1:])


def merge_af3_batches(directory: Path) -> dict[str, np.ndarray]:
    paths = sorted(directory.rglob("features.npz"))
    if not paths:
        raise ValueError(f"no AF3 feature batches below {directory}")
    per_variant: dict[str, list[np.ndarray]] = {}
    references: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path) as data:
            rows = len(data["mutant_mature"])
            for name in data.files:
                values = data[name]
                if name.startswith("wt_"):
                    if name in references:
                        np.testing.assert_allclose(references[name], values, rtol=0, atol=0)
                    else:
                        references[name] = values.copy()
                elif values.ndim >= 1 and values.shape[0] == rows:
                    per_variant.setdefault(name, []).append(values.copy())
    merged = {name: np.concatenate(values, axis=0) for name, values in per_variant.items()}
    merged.update(references)
    return merged


def subset_esm(
    esm_path: Path, benchmark_variants: Path, cohort_variants: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    benchmark_ids, _, _ = read_variants(benchmark_variants)
    index = {mutant: row for row, mutant in enumerate(benchmark_ids)}
    selected = np.asarray([index[mutant] for mutant in cohort_variants], dtype=np.int64)
    with np.load(esm_path) as data:
        if data["mutant_mature"].astype(str).tolist() != benchmark_ids:
            raise ValueError("ESM output and benchmark variant order differ")
        local = data["local_mean_hidden_delta"].astype(np.float64)[selected]
        site = data["site_hidden_delta"].astype(np.float64)[selected]
        global_delta = data["global_mean_hidden_delta"].astype(np.float64)[selected]
        esm = np.concatenate(
            [site, *(local[:, index] for index in range(local.shape[1])), global_delta],
            axis=1,
        )
        llr = data["masked_marginal_llr"].astype(np.float64)[selected, None]
    return llr, esm


def _concat(*arrays: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(array, dtype=np.float64) for array in arrays], axis=1)


def _select_weights(
    weights: np.ndarray, labels: tuple[str, ...], prefixes: tuple[str, ...]
) -> tuple[np.ndarray, tuple[str, ...]]:
    selected = [
        index for index, label in enumerate(labels) if label.startswith(prefixes)
    ]
    if not selected:
        raise ValueError(f"no structural weights matched prefixes {prefixes}")
    return weights[:, selected, :], tuple(labels[index] for index in selected)


def build_specs(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    active_zero_based: np.ndarray,
    contact_threshold: float,
    dimensions: tuple[int, ...],
    extra_topology_contrasts: bool = False,
) -> tuple[list[FeatureSpec], dict[str, object]]:
    contact = np.asarray(arrays["wt_contact_mean"], dtype=np.float64)
    row_abs = arrays["pair_row_absolute"].astype(np.float64)
    col_abs = arrays["pair_column_absolute"].astype(np.float64)
    row_delta = arrays["pair_row_delta"].astype(np.float64)
    col_delta = arrays["pair_column_delta"].astype(np.float64)

    prior_abs = contact_pool_pair_features(row_abs, col_abs, contact, positions)
    prior_delta = contact_pool_pair_features(row_delta, col_delta, contact, positions)
    prior = _concat(prior_abs, prior_delta)

    topk_weights = np.stack(
        [mutation_contact_weights(contact, positions, top_k=k) for k in (8, 16, 32)],
        axis=1,
    )
    topk = _concat(
        dynamic_pool_pair_channels(row_abs, col_abs, topk_weights),
        dynamic_pool_pair_channels(row_delta, col_delta, topk_weights),
    )

    path_weights, path_labels, path_metadata = functional_path_weights(
        contact,
        positions,
        active_zero_based,
        threshold=contact_threshold,
    )
    dual_weights, dual_labels = _select_weights(
        path_weights,
        path_labels,
        ("mutation_heat", "functional_bridge_heat"),
    )
    bridge_weights, bridge_labels = _select_weights(
        path_weights,
        path_labels,
        ("functional_bridge_heat", "geodesic_corridor", "path_"),
    )
    dual_delta = dynamic_pool_pair_channels(row_delta, col_delta, dual_weights)
    bridge_delta = dynamic_pool_pair_channels(row_delta, col_delta, bridge_weights)

    invariant_field, invariant_labels = pair_perturbation_field(
        row_abs, col_abs, row_delta, col_delta
    )
    physical_field, physical_labels = physical_perturbation_field(arrays)
    contact_weights, contact_labels = _select_weights(
        path_weights,
        path_labels,
        ("global", "mutation_contact", "mutation_heat"),
    )
    invariant_contact = _concat(
        dynamic_pool_field(invariant_field, contact_weights),
        graph_position_descriptors(
            contact, positions, active_zero_based, threshold=contact_threshold
        ),
    )
    invariant_path = _concat(
        dynamic_pool_field(invariant_field, path_weights),
        graph_position_descriptors(
            contact, positions, active_zero_based, threshold=contact_threshold
        ),
    )
    invariant_path_physical = _concat(
        invariant_path,
        dynamic_pool_field(physical_field, path_weights),
    )

    permuted_contact = permute_contact_graph(contact)
    permuted_prior = _concat(
        contact_pool_pair_features(row_abs, col_abs, permuted_contact, positions),
        contact_pool_pair_features(row_delta, col_delta, permuted_contact, positions),
    )
    sequence_contact = sequence_distance_contact(len(contact))
    sequence_prior = _concat(
        contact_pool_pair_features(row_abs, col_abs, sequence_contact, positions),
        contact_pool_pair_features(row_delta, col_delta, sequence_contact, positions),
    )

    sets = graph_hop_sets(contact, active_zero_based, contact_threshold)
    pseudo_active = degree_matched_background(
        contact, sets["core"], sets["extended2"], contact_threshold
    )
    pseudo_weights, pseudo_labels, _ = functional_path_weights(
        contact,
        positions,
        pseudo_active,
        threshold=contact_threshold,
    )
    pseudo_invariant = _concat(
        dynamic_pool_field(invariant_field, pseudo_weights),
        graph_position_descriptors(
            contact, positions, pseudo_active, threshold=contact_threshold
        ),
    )

    specs = [
        FeatureSpec("prior_contact_pool_abs_delta_pca", "reference", prior, dimensions),
        FeatureSpec("topk_contact_multiscale_abs_delta_pca", "contact_multiscale", topk, dimensions),
        FeatureSpec("dual_heat_delta_pca", "graph_diffusion", dual_delta, dimensions),
        FeatureSpec("functional_bridge_delta_pca", "functional_path", bridge_delta, dimensions),
        FeatureSpec("prior_plus_functional_bridge_delta_pca", "combination", _concat(prior, bridge_delta), dimensions),
        FeatureSpec("invariant_contact_field_pca", "invariant_field", invariant_contact, dimensions),
        FeatureSpec("invariant_functional_path_field_pca", "invariant_path", invariant_path, dimensions),
        FeatureSpec("invariant_functional_path_plus_physical_pca", "invariant_path", invariant_path_physical, dimensions),
        FeatureSpec("prior_plus_invariant_functional_path_pca", "combination", _concat(prior, invariant_path), dimensions),
        FeatureSpec("topk_plus_invariant_functional_path_pca", "combination", _concat(topk, invariant_path), dimensions),
        FeatureSpec("invariant_field_flat_pca", "invariant_field", invariant_field.reshape(len(invariant_field), -1), dimensions),
        FeatureSpec("permuted_contact_pool_abs_delta_pca", "negative_control", permuted_prior, dimensions, False),
        FeatureSpec("sequence_distance_pool_abs_delta_pca", "negative_control", sequence_prior, dimensions, False),
        FeatureSpec("pseudo_active_invariant_path_pca", "negative_control", pseudo_invariant, dimensions, False),
    ]
    if extra_topology_contrasts:
        sequence_topk_weights = np.stack(
            [
                mutation_contact_weights(sequence_contact, positions, top_k=k)
                for k in (8, 16, 32)
            ],
            axis=1,
        )
        sequence_topk = _concat(
            dynamic_pool_pair_channels(row_abs, col_abs, sequence_topk_weights),
            dynamic_pool_pair_channels(row_delta, col_delta, sequence_topk_weights),
        )
        permuted_topk_weights = np.stack(
            [
                mutation_contact_weights(permuted_contact, positions, top_k=k)
                for k in (8, 16, 32)
            ],
            axis=1,
        )
        permuted_topk = _concat(
            dynamic_pool_pair_channels(row_abs, col_abs, permuted_topk_weights),
            dynamic_pool_pair_channels(row_delta, col_delta, permuted_topk_weights),
        )
        sequence_path_weights, _, _ = functional_path_weights(
            sequence_contact,
            positions,
            active_zero_based,
            threshold=contact_threshold,
        )
        sequence_invariant = _concat(
            dynamic_pool_field(invariant_field, sequence_path_weights),
            graph_position_descriptors(
                sequence_contact,
                positions,
                active_zero_based,
                threshold=contact_threshold,
            ),
        )
        topk_contrast = _concat(topk - sequence_topk, topk - permuted_topk)
        path_contrast = _concat(
            invariant_path - sequence_invariant,
            invariant_path - pseudo_invariant,
        )
        contrast_hybrid = _concat(topk, invariant_path, topk_contrast, path_contrast)
        specs.extend(
            [
                FeatureSpec(
                    "topology_contrast_topk_pca",
                    "topology_contrast",
                    topk_contrast,
                    dimensions,
                ),
                FeatureSpec(
                    "topology_contrast_path_pca",
                    "topology_contrast",
                    path_contrast,
                    dimensions,
                ),
                FeatureSpec(
                    "topology_contrast_hybrid_pca",
                    "topology_contrast",
                    contrast_hybrid,
                    dimensions,
                ),
                FeatureSpec(
                    "topk_path_sequence_residual_pca",
                    "sequence_residual",
                    _concat(topk, invariant_path),
                    dimensions,
                    True,
                    True,
                ),
                FeatureSpec(
                    "path_physical_sequence_residual_pca",
                    "sequence_residual",
                    invariant_path_physical,
                    dimensions,
                    True,
                    True,
                ),
                FeatureSpec(
                    "topology_contrast_hybrid_sequence_residual_pca",
                    "topology_contrast_residual",
                    contrast_hybrid,
                    dimensions,
                    True,
                    True,
                ),
            ]
        )
    metadata = {
        "path_weight_labels": list(path_labels),
        "dual_weight_labels": list(dual_labels),
        "bridge_weight_labels": list(bridge_labels),
        "contact_weight_labels": list(contact_labels),
        "pseudo_weight_labels": list(pseudo_labels),
        "invariant_field_labels": list(invariant_labels),
        "physical_field_labels": list(physical_labels),
        "pseudo_active_one_based": (pseudo_active + 1).tolist(),
        "mutation_to_active_hops": path_metadata["mutation_to_active_hops"].tolist(),
        "raw_feature_dimensions": {spec.name: int(spec.values.shape[1]) for spec in specs},
    }
    return specs, metadata


def inner_splits(
    train: np.ndarray,
    positions: np.ndarray,
    split_mode: str,
    seed: int,
    folds: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    result = []
    for fold in range(folds):
        left_local, right_local = split_indices(
            positions[train], seed + 100_000 + fold, 1.0 / folds, split_mode
        )
        result.append((train[left_local], train[right_local]))
    return result


def select_esm_dimension(
    esm: np.ndarray,
    llr: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    dimensions: tuple[int, ...],
    seed: int,
) -> tuple[int, float]:
    scores = {dimension: [] for dimension in dimensions}
    for fold_index, (left, right) in enumerate(folds):
        maximum = min(max(dimensions), len(left) - 1, esm.shape[1])
        projector = PCAProjector(maximum, standardize=True).fit(esm[left])
        left_esm = projector.transform(esm[left])
        right_esm = projector.transform(esm[right])
        for dimension in dimensions:
            usable = min(dimension, maximum)
            model = ExactAdditiveMatern52GPR(
                optimizer_restarts=1, seed=seed + fold_index
            ).fit({"esm": left_esm[:, :usable], "llr": llr[left]}, y[left])
            prediction = model.predict(
                {"esm": right_esm[:, :usable], "llr": llr[right]}
            )
            score = float(spearmanr(y[right], prediction).statistic)
            if np.isfinite(score):
                scores[dimension].append(score)
    means = {key: float(np.mean(value)) if value else -np.inf for key, value in scores.items()}
    selected = max(dimensions, key=lambda dimension: (means[dimension], -dimension))
    return selected, means[selected]


def select_pair_dimension(
    spec: FeatureSpec,
    esm: np.ndarray,
    esm_dimension: int,
    llr: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    reducer: str = "pca",
    pca_standardize: bool = True,
) -> tuple[int, float]:
    scores = {dimension: [] for dimension in spec.dimensions}
    for fold_index, (left, right) in enumerate(folds):
        esm_usable = min(esm_dimension, len(left) - 1, esm.shape[1])
        esm_projector = PCAProjector(esm_usable, standardize=True).fit(esm[left])
        left_esm = esm_projector.transform(esm[left])
        right_esm = esm_projector.transform(esm[right])
        maximum = min(max(spec.dimensions), len(left) - 1, spec.values.shape[1])
        if reducer == "pls":
            projector = PLSProjector(maximum, standardize=True).fit(
                spec.values[left], y[left]
            )
        else:
            projector = PCAProjector(
                maximum, standardize=pca_standardize
            ).fit(spec.values[left])
        left_pair = projector.transform(spec.values[left])
        right_pair = projector.transform(spec.values[right])
        for dimension in spec.dimensions:
            usable = min(dimension, maximum)
            selected_left_pair = left_pair[:, :usable]
            selected_right_pair = right_pair[:, :usable]
            if spec.residualize_sequence:
                selected_left_pair, selected_right_pair = residualize_pair_against_sequence(
                    np.concatenate([llr[left], left_esm], axis=1),
                    np.concatenate([llr[right], right_esm], axis=1),
                    selected_left_pair,
                    selected_right_pair,
                )
            model = ExactAdditiveMatern52GPR(
                optimizer_restarts=1, seed=seed + fold_index
            ).fit(
                {
                    "esm": left_esm,
                    "llr": llr[left],
                    "pair": selected_left_pair,
                },
                y[left],
            )
            prediction = model.predict(
                {
                    "esm": right_esm,
                    "llr": llr[right],
                    "pair": selected_right_pair,
                }
            )
            score = float(spearmanr(y[right], prediction).statistic)
            if np.isfinite(score):
                scores[dimension].append(score)
    means = {key: float(np.mean(value)) if value else -np.inf for key, value in scores.items()}
    selected = max(spec.dimensions, key=lambda dimension: (means[dimension], -dimension))
    return selected, means[selected]


def residualize_pair_against_sequence(
    train_sequence: np.ndarray,
    evaluation_sequence: np.ndarray,
    train_pair: np.ndarray,
    evaluation_pair: np.ndarray,
    ridge_alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the train-estimated linear sequence component from pair scores."""
    train_sequence = np.asarray(train_sequence, dtype=np.float64)
    evaluation_sequence = np.asarray(evaluation_sequence, dtype=np.float64)
    train_pair = np.asarray(train_pair, dtype=np.float64)
    evaluation_pair = np.asarray(evaluation_pair, dtype=np.float64)
    mean = train_sequence.mean(axis=0)
    scale = train_sequence.std(axis=0)
    scale[scale == 0.0] = 1.0
    left = (train_sequence - mean) / scale
    right = (evaluation_sequence - mean) / scale
    coefficient = np.linalg.solve(
        left.T @ left + ridge_alpha * np.eye(left.shape[1]),
        left.T @ train_pair,
    )
    return train_pair - left @ coefficient, evaluation_pair - right @ coefficient


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)
    numerator = np.linalg.norm(left.T @ right, ord="fro") ** 2
    denominator = np.linalg.norm(left.T @ left, ord="fro") * np.linalg.norm(
        right.T @ right, ord="fro"
    )
    return float(numerator / denominator) if denominator > 0 else 0.0


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--af3-features", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--esm-features", type=Path, required=True)
    parser.add_argument("--benchmark-variants", type=Path, required=True)
    parser.add_argument("--reference-fasta", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=192)
    parser.add_argument("--seeds", default="200,201,202,203,204,205,206,207,208,209")
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--optimizer-restarts", type=int, default=2)
    parser.add_argument("--include", default="all")
    args = parser.parse_args()

    design = json.loads(args.design.read_text())
    active = np.asarray(design["active_site"]["mature_positions_one_based"], dtype=np.int64)
    expected = design["active_site"]["expected_residues"]
    sequence = read_fasta(args.reference_fasta)
    observed = [sequence[position - 1] for position in active]
    if observed != expected:
        raise ValueError(f"active-site mapping mismatch: expected {expected}, observed {observed}")

    variants, positions, y = read_variants(args.cohort)
    arrays = merge_af3_batches(args.af3_features)
    if arrays["mutant_mature"].astype(str).tolist() != variants:
        raise ValueError("AF3 batch order does not match cohort")
    if not np.array_equal(arrays["position_mature"].astype(int), positions):
        raise ValueError("AF3 positions do not match cohort")
    llr, esm = subset_esm(args.esm_features, args.benchmark_variants, variants)

    dimensions = tuple(design["reduction"]["pca_dimensions"])
    specs, feature_metadata = build_specs(
        arrays,
        positions,
        active - 1,
        float(design["active_site"]["wt_contact_threshold"]),
        dimensions,
        bool(design.get("extra_topology_contrasts", False)),
    )
    if args.include != "all":
        requested = set(args.include.split(","))
        known = {spec.name for spec in specs}
        if requested - known:
            raise ValueError(f"unknown schemes: {sorted(requested - known)}")
        specs = [spec for spec in specs if spec.name in requested]

    results: list[dict[str, object]] = []
    for split_mode in ("random_mutation", "held_out_position"):
        for seed in parse_ints(args.seeds):
            pool, test = split_indices(positions, seed, 0.20, split_mode)
            train = nested_training_indices(pool, args.train_size, seed + 10_000)
            folds = inner_splits(train, positions, split_mode, seed, args.inner_folds)
            esm_dimension, esm_inner_score = select_esm_dimension(
                esm, llr, y, folds, dimensions, seed
            )
            esm_projector = PCAProjector(
                min(esm_dimension, len(train) - 1, esm.shape[1]), standardize=True
            ).fit(esm[train])
            train_esm = esm_projector.transform(esm[train])
            test_esm = esm_projector.transform(esm[test])
            common = {
                "split_mode": split_mode,
                "seed": seed,
                "train_size": len(train),
                "test_size": len(test),
                "selected_esm_dimension": train_esm.shape[1],
                "esm_inner_spearman": esm_inner_score,
            }
            baseline = ExactAdditiveMatern52GPR(
                optimizer_restarts=args.optimizer_restarts, seed=seed
            ).fit({"esm": train_esm, "llr": llr[train]}, y[train])
            baseline_prediction, baseline_std = baseline.predict(
                {"esm": test_esm, "llr": llr[test]}, return_std=True
            )
            baseline_metrics = regression_metrics(y[test], baseline_prediction, baseline_std)
            baseline_spearman = float(baseline_metrics["spearman"])
            results.append(
                {
                    **common,
                    "scheme": "llr_plus_esm_baseline",
                    "family": "baseline",
                    "eligible_main": False,
                    "selected_pair_dimension": 0,
                    "pair_inner_spearman": float("nan"),
                    "paired_spearman_gain": 0.0,
                    "pair_only_spearman": float("nan"),
                    "pair_sequence_linear_cka": float("nan"),
                    "gpr_parameters": json.dumps(baseline.optimization_result_, sort_keys=True),
                    **baseline_metrics,
                }
            )

            sequence_block = np.concatenate([llr[train], train_esm], axis=1)
            for spec in specs:
                selected, inner_score = select_pair_dimension(
                    spec, esm, esm_dimension, llr, y, folds, seed
                )
                usable = min(selected, len(train) - 1, spec.values.shape[1])
                projector = PCAProjector(usable, standardize=True).fit(spec.values[train])
                train_pair = projector.transform(spec.values[train])
                test_pair = projector.transform(spec.values[test])
                if spec.residualize_sequence:
                    train_pair, test_pair = residualize_pair_against_sequence(
                        np.concatenate([llr[train], train_esm], axis=1),
                        np.concatenate([llr[test], test_esm], axis=1),
                        train_pair,
                        test_pair,
                    )

                model = ExactAdditiveMatern52GPR(
                    optimizer_restarts=args.optimizer_restarts, seed=seed
                ).fit(
                    {"esm": train_esm, "llr": llr[train], "pair": train_pair},
                    y[train],
                )
                prediction, uncertainty = model.predict(
                    {"esm": test_esm, "llr": llr[test], "pair": test_pair},
                    return_std=True,
                )
                metrics = regression_metrics(y[test], prediction, uncertainty)
                pair_only = ExactMatern52GPR(
                    optimizer_restarts=args.optimizer_restarts, seed=seed
                ).fit(train_pair, y[train])
                pair_prediction = pair_only.predict(test_pair)
                pair_only_spearman = float(
                    spearmanr(y[test], pair_prediction).statistic
                )
                results.append(
                    {
                        **common,
                        "scheme": spec.name,
                        "family": spec.family,
                        "eligible_main": spec.eligible_main,
                        "selected_pair_dimension": usable,
                        "pair_inner_spearman": inner_score,
                        "paired_spearman_gain": float(metrics["spearman"]) - baseline_spearman,
                        "pair_only_spearman": pair_only_spearman,
                        "pair_sequence_linear_cka": linear_cka(train_pair, sequence_block),
                        "gpr_parameters": json.dumps(model.optimization_result_, sort_keys=True),
                        **metrics,
                    }
                )

            print(
                json.dumps(
                    {
                        "event": "outer_replicate_complete",
                        "split_mode": split_mode,
                        "seed": seed,
                        "train_size": len(train),
                        "schemes": len(specs),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in results for key in row})
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    grouped: dict[str, dict[str, dict[str, float | int]]] = {}
    for split_mode in ("random_mutation", "held_out_position"):
        grouped[split_mode] = {}
        names = sorted({row["scheme"] for row in results if row["split_mode"] == split_mode})
        for name in names:
            rows = [
                row for row in results
                if row["split_mode"] == split_mode and row["scheme"] == name
            ]
            spearman = np.asarray([float(row["spearman"]) for row in rows])
            gain = np.asarray([float(row["paired_spearman_gain"]) for row in rows])
            pair_only = np.asarray([float(row["pair_only_spearman"]) for row in rows])
            cka = np.asarray([float(row["pair_sequence_linear_cka"]) for row in rows])
            dimensions_used = np.asarray([float(row["selected_pair_dimension"]) for row in rows])
            grouped[split_mode][name] = {
                "mean_spearman": float(np.nanmean(spearman)),
                "std_spearman": float(np.nanstd(spearman)),
                "mean_paired_gain": float(np.nanmean(gain)),
                "std_paired_gain": float(np.nanstd(gain)),
                "positive_gain_fraction": float(np.mean(gain > 0)),
                "mean_pair_only_spearman": float(np.nanmean(pair_only)) if np.isfinite(pair_only).any() else float("nan"),
                "mean_pair_sequence_linear_cka": float(np.nanmean(cka)) if np.isfinite(cka).any() else float("nan"),
                "mean_selected_pair_dimension": float(np.nanmean(dimensions_used)),
                "replicates": len(rows),
            }

    payload = {
        "schema_version": "matchevo-pair-auto-research-benchmark-3",
        "design": str(args.design.resolve()),
        "train_size": args.train_size,
        "seeds": list(parse_ints(args.seeds)),
        "evaluated_schemes": [spec.name for spec in specs],
        "feature_metadata": feature_metadata,
        "summary": grouped,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
