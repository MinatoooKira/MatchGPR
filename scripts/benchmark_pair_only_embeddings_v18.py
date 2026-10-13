#!/usr/bin/env python3
"""Leakage-safe Pair-only GPR benchmark for AF3 Pair embedding research.

This runner deliberately has no LLR or ESM feature argument.  Every supervised
operation (PLS, dimension selection, GPR fitting) is fitted inside the current
training fold.  PCA is also fitted inside the fold so test-distribution
covariance cannot leak into the representation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_graph_scattering_v14 as v14
import benchmark_pair_role_gram_v15 as v15
from matchevo.active_pair_features import degree_matched_background, graph_hop_sets
from matchevo.evaluation import nested_training_indices, regression_metrics, split_indices
from matchevo.gpr import ExactAdditiveMatern52GPR, ExactMatern52GPR
from matchevo.pair_features import contact_pool_pair_features
from matchevo.pair_research_features import (
    graph_scattering_invariants,
    pair_perturbation_field,
    permute_contact_graph,
    physical_perturbation_field,
    sequence_distance_contact,
)
from matchevo.reduction import PCAProjector, PLSProjector


@dataclass(frozen=True)
class Scheme:
    name: str
    block_keys: tuple[str, ...]
    reducer: str
    kernel: str
    joint: bool
    dimension_scales: tuple[float, ...]
    postprocess: str
    target_transform: str


@dataclass
class TargetMappedGPR:
    """Monotonic target transform around a fitted GPR, mapped back to fitness."""

    base: Any
    transformed_sorted: np.ndarray
    fitness_sorted: np.ndarray
    optimization_result_: dict[str, Any]

    def _inverse(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        transformed = self.transformed_sorted
        fitness = self.fitness_sorted
        result = np.interp(values, transformed, fitness)
        if len(transformed) > 1:
            left_slope = (fitness[1] - fitness[0]) / max(
                transformed[1] - transformed[0], 1e-12
            )
            right_slope = (fitness[-1] - fitness[-2]) / max(
                transformed[-1] - transformed[-2], 1e-12
            )
            left = values < transformed[0]
            right = values > transformed[-1]
            result[left] = fitness[0] + left_slope * (values[left] - transformed[0])
            result[right] = fitness[-1] + right_slope * (values[right] - transformed[-1])
        return result

    def predict(self, values, return_std: bool = False):
        if not return_std:
            return self._inverse(self.base.predict(values))
        mean, std = self.base.predict(values, return_std=True)
        mapped = self._inverse(mean)
        upper = self._inverse(mean + std)
        lower = self._inverse(mean - std)
        return mapped, np.maximum((upper - lower) / 2.0, 0.0)


def read_variants(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [row["mutant_mature"] for row in rows],
        np.asarray([int(row["position_mature"]) for row in rows], dtype=np.int64),
        np.asarray([float(row["DMS_score"]) for row in rows], dtype=np.float64),
    )


def read_fasta(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return "".join(lines[1:])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def signed_log(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.log1p(np.abs(values))


def build_registry(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct every frozen label-free Pair representation exactly once."""
    contact = arrays["wt_contact_mean"].astype(np.float64)
    row_abs = arrays["pair_row_absolute"].astype(np.float64)
    col_abs = arrays["pair_column_absolute"].astype(np.float64)
    row_delta = arrays["pair_row_delta"].astype(np.float64)
    col_delta = arrays["pair_column_delta"].astype(np.float64)
    registry: dict[str, np.ndarray] = {}
    registry["wt_contact_absolute"] = contact_pool_pair_features(
        row_abs, col_abs, contact, positions
    )
    registry["wt_contact_delta"] = contact_pool_pair_features(
        row_delta, col_delta, contact, positions
    )
    registry["wt_contact"] = np.concatenate(
        [registry["wt_contact_absolute"], registry["wt_contact_delta"]], axis=1
    )
    pair_field, pair_field_labels = pair_perturbation_field(
        row_abs, col_abs, row_delta, col_delta
    )
    physical_field, physical_labels = physical_perturbation_field(arrays)
    registry["pair_field_log"] = signed_log(pair_field).reshape(len(positions), -1)
    registry["physical_field_log"] = signed_log(physical_field).reshape(len(positions), -1)

    pseudo = degree_matched_background(
        contact,
        anchors,
        graph_hop_sets(contact, anchors, threshold)["extended2"],
        threshold,
    )
    graph_specs = {
        "true": (contact, anchors),
        "permuted": (permute_contact_graph(contact), anchors),
        "sequence": (sequence_distance_contact(len(contact)), anchors),
        "pseudo": (contact, pseudo),
    }
    role_views: dict[str, dict[str, np.ndarray]] = {}
    for name, (graph, role_anchors) in graph_specs.items():
        scatter, _ = graph_scattering_invariants(
            row_abs,
            col_abs,
            row_delta,
            col_delta,
            graph,
            positions,
            role_anchors,
            threshold=threshold,
        )
        registry[f"scatter_{name}"] = scatter
        if name == "sequence":
            for suffix, steps in (
                ("s1", (1,)),
                ("s12", (1, 2)),
                ("s1248", (1, 2, 4, 8)),
                ("s148", (1, 4, 8)),
            ):
                multiscale, _ = graph_scattering_invariants(
                    row_abs,
                    col_abs,
                    row_delta,
                    col_delta,
                    graph,
                    positions,
                    role_anchors,
                    threshold=threshold,
                    diffusion_steps=steps,
                )
                registry[f"scatter_sequence_{suffix}"] = multiscale
        role_views[name] = v15.role_gram_blocks(
            arrays, graph, positions, role_anchors, threshold
        )

    for feature in ("delta", "delta_wt"):
        common = np.mean(
            np.stack([role_views[name][feature] for name in graph_specs], axis=0),
            axis=0,
        )
        for name in graph_specs:
            registry[f"role_{name}_{feature}"] = role_views[name][feature] - common

    sample_count = len(positions)
    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != sample_count:
            raise ValueError(f"feature block {name} has invalid shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"feature block {name} contains non-finite values")
        registry[name] = values
    metadata = {
        "active_anchors_zero_based": anchors.tolist(),
        "pseudo_anchors_zero_based": pseudo.tolist(),
        "pair_field_labels": list(pair_field_labels),
        "physical_field_labels": list(physical_labels),
        "raw_dimensions": {name: int(values.shape[1]) for name, values in registry.items()},
        "role_contrast": "topology view minus the unweighted mean of true, permuted, sequence and pseudo views",
        "channel_invariance": "field, scattering and role-Gram blocks are invariant to shared orthogonal Pair-channel rotations",
    }
    return registry, metadata


def load_schemes(config: dict[str, Any], registry: dict[str, np.ndarray]) -> list[Scheme]:
    schemes: list[Scheme] = []
    seen: set[str] = set()
    for item in config["candidates"]:
        name = str(item["name"])
        if name in seen:
            raise ValueError(f"duplicate candidate name: {name}")
        seen.add(name)
        keys = tuple(str(key) for key in item["blocks"])
        missing = sorted(set(keys).difference(registry))
        if missing:
            raise ValueError(f"candidate {name} references missing blocks {missing}")
        reducer = str(item["reducer"])
        kernel = str(item["kernel"])
        joint = bool(item["joint"])
        valid_reducer = reducer in {
            "pca_std",
            "pca_centered",
            "pls_std",
            "pls_rank_std",
            "pls_rank_gaussian_std",
            "screen_raw",
        }
        valid_reducer = valid_reducer or reducer.startswith("screen_pca_")
        valid_reducer = valid_reducer or reducer.startswith("screen_rank_pca_")
        valid_reducer = valid_reducer or reducer.startswith("soft_rank_pca_a")
        if not valid_reducer:
            raise ValueError(f"unknown reducer {reducer}")
        if kernel not in {
            "single",
            "additive",
            "matern12",
            "matern32",
            "matern52",
            "rbf",
        }:
            raise ValueError(f"unknown kernel {kernel}")
        if joint and kernel == "additive":
            raise ValueError("joint raw projection must use a single GPR kernel")
        configured_scales = item.get("dimension_scales")
        if configured_scales is None:
            scales = tuple(1.0 for _ in keys)
        else:
            scales = tuple(float(value) for value in configured_scales)
        if len(scales) != len(keys) or any(value <= 0.0 for value in scales):
            raise ValueError(f"candidate {name} has invalid dimension scales")
        postprocess = str(item.get("postprocess", "none"))
        if postprocess not in {"none", "l2_each", "l2_joint"}:
            raise ValueError(f"candidate {name} has invalid postprocess {postprocess}")
        if joint:
            scales = (1.0,)
        if kernel == "additive" and postprocess == "l2_joint":
            raise ValueError("additive kernels cannot use joint L2 postprocessing")
        target_transform = str(item.get("target_transform", "raw"))
        if target_transform not in {
            "raw",
            "rank_uniform",
            "rank_gaussian",
            "rank_logit",
            "rank_sine",
            "rank_power_half",
            "rank_power_two",
        }:
            raise ValueError(
                f"candidate {name} has invalid target transform {target_transform}"
            )
        schemes.append(
            Scheme(
                name,
                keys,
                reducer,
                kernel,
                joint,
                scales,
                postprocess,
                target_transform,
            )
        )
    return schemes


def materialize_blocks(
    scheme: Scheme, registry: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    if scheme.joint:
        return {"joint__" + scheme.name: np.concatenate([registry[key] for key in scheme.block_keys], axis=1)}
    return {key: registry[key] for key in scheme.block_keys}


class FoldProjectionCache:
    """Cache maximal fold-local projections; smaller dimensions use prefixes."""

    def __init__(self, y: np.ndarray, max_dimension: int):
        self.y = np.asarray(y, dtype=np.float64)
        self.max_dimension = int(max_dimension)
        self.cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, int, float | None]] = {}

    def project(
        self,
        key: str,
        values: np.ndarray,
        train: np.ndarray,
        evaluation: np.ndarray,
        reducer: str,
        dimension: int,
    ) -> tuple[np.ndarray, np.ndarray, int, float | None]:
        cache_key = (
            key,
            reducer,
            train.tobytes(),
            evaluation.tobytes(),
            values.shape,
        )
        if cache_key not in self.cache:
            upper = min(self.max_dimension, len(train) - 1, values.shape[1])
            if upper < 1:
                raise ValueError("projection has no usable dimension")
            if reducer == "pca_std":
                projector = PCAProjector(upper, standardize=True).fit(values[train])
                explained = float(np.sum(projector.explained_variance_ratio_))
            elif reducer == "pca_centered":
                projector = PCAProjector(upper, standardize=False).fit(values[train])
                explained = float(np.sum(projector.explained_variance_ratio_))
            elif reducer in {"pls_std", "pls_rank_std", "pls_rank_gaussian_std"}:
                target = np.asarray(self.y[train], dtype=np.float64)
                if reducer == "pls_rank_std":
                    target = (rankdata(target) - 0.5) / len(target)
                elif reducer == "pls_rank_gaussian_std":
                    quantiles = (rankdata(target) - 0.5) / len(target)
                    target = norm.ppf(np.clip(quantiles, 1e-6, 1.0 - 1e-6))
                projector = PLSProjector(upper, standardize=True).fit(
                    values[train], target
                )
                upper = int(projector.n_components_)
                explained = None
            elif reducer == "screen_raw":
                mean = values[train].mean(axis=0)
                scale = values[train].std(axis=0)
                scale[scale == 0.0] = 1.0
                left_source = (values[train] - mean) / scale
                right_source = (values[evaluation] - mean) / scale
                target = self.y[train] - float(np.mean(self.y[train]))
                ordering = np.argsort(-np.abs(left_source.T @ target), kind="stable")
                upper = min(upper, values.shape[1])
                selected = ordering[:upper]
                train_projection = left_source[:, selected]
                eval_projection = right_source[:, selected]
                explained = None
                self.cache[cache_key] = (
                    train_projection,
                    eval_projection,
                    upper,
                    explained,
                )
                usable = min(int(dimension), upper)
                return (
                    train_projection[:, :usable],
                    eval_projection[:, :usable],
                    usable,
                    explained,
                )
            elif reducer.startswith(("screen_pca_", "screen_rank_pca_")):
                rank_target = reducer.startswith("screen_rank_pca_")
                screen_count = int(reducer.rsplit("_", 1)[1])
                mean = values[train].mean(axis=0)
                scale = values[train].std(axis=0)
                scale[scale == 0.0] = 1.0
                left_source = (values[train] - mean) / scale
                right_source = (values[evaluation] - mean) / scale
                target = rankdata(self.y[train]) if rank_target else self.y[train]
                target = target - float(np.mean(target))
                ordering = np.argsort(-np.abs(left_source.T @ target), kind="stable")
                selected = ordering[: min(screen_count, values.shape[1])]
                upper = min(upper, len(train) - 1, len(selected))
                projector = PCAProjector(upper, standardize=False).fit(
                    left_source[:, selected]
                )
                train_projection = projector.transform(left_source[:, selected])
                eval_projection = projector.transform(right_source[:, selected])
                explained = float(np.sum(projector.explained_variance_ratio_))
                self.cache[cache_key] = (
                    train_projection,
                    eval_projection,
                    upper,
                    explained,
                )
                usable = min(int(dimension), upper)
                return (
                    train_projection[:, :usable],
                    eval_projection[:, :usable],
                    usable,
                    explained,
                )
            elif reducer.startswith("soft_rank_pca_a"):
                alpha_code = reducer.removeprefix("soft_rank_pca_a")
                alpha = int(alpha_code) / 100.0
                if alpha <= 0.0:
                    raise ValueError("soft rank-PCA exponent must be positive")
                mean = values[train].mean(axis=0)
                scale = values[train].std(axis=0)
                scale[scale == 0.0] = 1.0
                left_source = (values[train] - mean) / scale
                right_source = (values[evaluation] - mean) / scale
                target = rankdata(self.y[train]).astype(np.float64)
                target -= float(np.mean(target))
                numerator = left_source.T @ target
                denominator = np.sqrt(
                    np.sum(left_source**2, axis=0) * float(target @ target)
                )
                correlation = np.divide(
                    numerator,
                    denominator,
                    out=np.zeros_like(numerator),
                    where=denominator > 1e-12,
                )
                weights = (np.abs(correlation) + 1e-3) ** alpha
                weighted_left = left_source * weights
                weighted_right = right_source * weights
                upper = min(upper, len(train) - 1, values.shape[1])
                projector = PCAProjector(upper, standardize=False).fit(weighted_left)
                train_projection = projector.transform(weighted_left)
                eval_projection = projector.transform(weighted_right)
                explained = float(np.sum(projector.explained_variance_ratio_))
                self.cache[cache_key] = (
                    train_projection,
                    eval_projection,
                    upper,
                    explained,
                )
                usable = min(int(dimension), upper)
                return (
                    train_projection[:, :usable],
                    eval_projection[:, :usable],
                    usable,
                    explained,
                )
            else:
                raise ValueError(f"unknown reducer: {reducer}")
            train_projection = projector.transform(values[train])[:, :upper]
            eval_projection = projector.transform(values[evaluation])[:, :upper]
            self.cache[cache_key] = (
                train_projection,
                eval_projection,
                upper,
                explained,
            )
        train_projection, eval_projection, upper, explained = self.cache[cache_key]
        usable = min(int(dimension), upper)
        return (
            train_projection[:, :usable],
            eval_projection[:, :usable],
            usable,
            explained,
        )


def reduced_blocks(
    scheme: Scheme,
    registry: dict[str, np.ndarray],
    train: np.ndarray,
    evaluation: np.ndarray,
    dimension: int,
    cache: FoldProjectionCache,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int], dict[str, float | None]]:
    source = materialize_blocks(scheme, registry)
    train_blocks: dict[str, np.ndarray] = {}
    eval_blocks: dict[str, np.ndarray] = {}
    used: dict[str, int] = {}
    explained: dict[str, float | None] = {}
    for block_index, (key, values) in enumerate(source.items()):
        scale = scheme.dimension_scales[block_index]
        block_dimension = max(1, int(round(dimension * scale)))
        left, right, rank, variance = cache.project(
            key, values, train, evaluation, scheme.reducer, block_dimension
        )
        if scheme.postprocess == "l2_each":
            left = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
            right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
        train_blocks[key] = left
        eval_blocks[key] = right
        used[key] = rank
        explained[key] = variance
    return train_blocks, eval_blocks, used, explained


def fit_model(
    scheme: Scheme,
    train_blocks: dict[str, np.ndarray],
    y: np.ndarray,
    seed: int,
    restarts: int,
):
    y = np.asarray(y, dtype=np.float64)
    quantiles = (rankdata(y) - 0.5) / len(y)
    if scheme.target_transform == "rank_uniform":
        transformed_y = quantiles
    elif scheme.target_transform == "rank_gaussian":
        transformed_y = norm.ppf(np.clip(quantiles, 1e-6, 1.0 - 1e-6))
    elif scheme.target_transform == "rank_logit":
        clipped = np.clip(quantiles, 1e-6, 1.0 - 1e-6)
        transformed_y = np.log(clipped / (1.0 - clipped))
    elif scheme.target_transform == "rank_sine":
        transformed_y = np.sin(np.pi * (quantiles - 0.5))
    elif scheme.target_transform == "rank_power_half":
        centered = quantiles - 0.5
        transformed_y = np.sign(centered) * np.sqrt(np.abs(centered))
    elif scheme.target_transform == "rank_power_two":
        centered = quantiles - 0.5
        transformed_y = np.sign(centered) * np.abs(centered) ** 2
    else:
        transformed_y = y
    if scheme.kernel == "additive":
        base = ExactAdditiveMatern52GPR(optimizer_restarts=restarts, seed=seed).fit(
            train_blocks, transformed_y
        )
    else:
        matrix = np.concatenate(list(train_blocks.values()), axis=1)
        if scheme.postprocess == "l2_joint":
            matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        kernel_family = "matern52" if scheme.kernel == "single" else scheme.kernel
        base = ExactMatern52GPR(
            optimizer_restarts=restarts,
            seed=seed,
            kernel_family=kernel_family,
        ).fit(matrix, transformed_y)
    if scheme.target_transform == "raw":
        return base
    ordering = np.argsort(transformed_y, kind="stable")
    transformed_sorted = transformed_y[ordering]
    fitness_sorted = y[ordering]
    unique, inverse = np.unique(transformed_sorted, return_inverse=True)
    averaged = np.asarray(
        [fitness_sorted[inverse == index].mean() for index in range(len(unique))]
    )
    optimization = {
        **(base.optimization_result_ or {}),
        "target_transform": scheme.target_transform,
    }
    return TargetMappedGPR(base, unique, averaged, optimization)


def predict_model(model, scheme: Scheme, blocks: dict[str, np.ndarray], return_std: bool = False):
    if scheme.kernel == "additive":
        return model.predict(blocks, return_std=return_std)
    matrix = np.concatenate(list(blocks.values()), axis=1)
    if scheme.postprocess == "l2_joint":
        matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return model.predict(matrix, return_std=return_std)


def valid_spearman(observed: np.ndarray, predicted: np.ndarray) -> float:
    predicted = np.asarray(predicted, dtype=np.float64)
    if not np.isfinite(predicted).all() or float(np.std(predicted)) <= 1e-12:
        return float("nan")
    score = float(spearmanr(observed, predicted).statistic)
    return score if np.isfinite(score) else float("nan")


def inner_splits(
    train: np.ndarray, positions: np.ndarray, mode: str, seed: int, folds: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        tuple(
            train[index]
            for index in split_indices(
                positions[train], seed + 100_000 + fold, 1.0 / folds, mode
            )
        )
        for fold in range(folds)
    ]


def select_dimension(
    scheme: Scheme,
    registry: dict[str, np.ndarray],
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    dimensions: tuple[int, ...],
    seed: int,
    scheme_index: int,
    cache: FoldProjectionCache,
    restarts: int,
) -> tuple[int, float, dict[int, float]]:
    scores: dict[int, list[float]] = {dimension: [] for dimension in dimensions}
    for fold_index, (left, right) in enumerate(folds):
        for dimension in dimensions:
            left_blocks, right_blocks, _, _ = reduced_blocks(
                scheme, registry, left, right, dimension, cache
            )
            model_seed = seed * 100_000 + scheme_index * 1_000 + dimension * 10 + fold_index
            model = fit_model(scheme, left_blocks, y[left], model_seed, restarts)
            prediction = predict_model(model, scheme, right_blocks)
            score = valid_spearman(y[right], prediction)
            if np.isfinite(score):
                scores[dimension].append(score)
    means = {
        dimension: float(np.mean(values)) if len(values) == len(folds) else -np.inf
        for dimension, values in scores.items()
    }
    selected = max(dimensions, key=lambda dimension: (means[dimension], -dimension))
    if not np.isfinite(means[selected]):
        raise RuntimeError(f"all inner dimensions failed for {scheme.name}")
    return selected, means[selected], means


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="") as handle:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    rows: list[dict[str, Any]], schemes: list[Scheme], train_sizes: tuple[int, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    rankings: list[dict[str, Any]] = []
    for train_size in train_sizes:
        per_scheme: dict[str, dict[str, Any]] = {}
        for scheme in schemes:
            per_scheme[scheme.name] = {}
            for mode in ("random_mutation", "held_out_position"):
                subset = [
                    row
                    for row in rows
                    if int(row["train_size"]) == train_size
                    and row["scheme"] == scheme.name
                    and row["split_mode"] == mode
                ]
                valid = [row for row in subset if row["status"] == "ok"]
                scores = np.asarray([float(row["spearman"]) for row in valid])
                dims = np.asarray([float(row["effective_dimension"]) for row in valid])
                summary = {
                    "train_size": train_size,
                    "scheme": scheme.name,
                    "split_mode": mode,
                    "mean_spearman": float(np.mean(scores)) if len(scores) else float("nan"),
                    "std_spearman": float(np.std(scores, ddof=1)) if len(scores) > 1 else float("nan"),
                    "min_spearman": float(np.min(scores)) if len(scores) else float("nan"),
                    "max_spearman": float(np.max(scores)) if len(scores) else float("nan"),
                    "mean_effective_dimension": float(np.mean(dims)) if len(dims) else float("nan"),
                    "valid_replicates": len(valid),
                    "total_replicates": len(subset),
                }
                summaries.append(summary)
                per_scheme[scheme.name][mode] = summary
        for scheme in schemes:
            left = per_scheme[scheme.name]["random_mutation"]
            right = per_scheme[scheme.name]["held_out_position"]
            split_means = [float(left["mean_spearman"]), float(right["mean_spearman"])]
            valid = all(np.isfinite(split_means)) and all(
                int(item["valid_replicates"]) == int(item["total_replicates"])
                for item in (left, right)
            )
            rankings.append(
                {
                    "train_size": train_size,
                    "scheme": scheme.name,
                    "reducer": scheme.reducer,
                    "kernel": scheme.kernel,
                    "joint": scheme.joint,
                    "random_mutation_mean_spearman": split_means[0],
                    "held_out_position_mean_spearman": split_means[1],
                    "worst_split_mean_spearman": min(split_means) if valid else float("nan"),
                    "two_split_mean_spearman": float(np.mean(split_means)) if valid else float("nan"),
                    "mean_effective_dimension": float(
                        np.mean(
                            [
                                float(left["mean_effective_dimension"]),
                                float(right["mean_effective_dimension"]),
                            ]
                        )
                    ),
                    "valid": valid,
                }
            )
    rankings.sort(
        key=lambda row: (
            int(row["train_size"]),
            bool(row["valid"]),
            float(row["worst_split_mean_spearman"])
            if row["valid"]
            else -np.inf,
            float(row["two_split_mean_spearman"]) if row["valid"] else -np.inf,
            -float(row["mean_effective_dimension"])
            if np.isfinite(float(row["mean_effective_dimension"]))
            else -np.inf,
        ),
        reverse=True,
    )
    ranks_by_train: dict[int, int] = {}
    for row in rankings:
        train_size = int(row["train_size"])
        ranks_by_train[train_size] = ranks_by_train.get(train_size, 0) + 1
        row["rank"] = ranks_by_train[train_size]
    return summaries, rankings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--af3-features", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--reference-fasta", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("exploration", "confirmation"), required=True)
    parser.add_argument("--include", default="all")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--train-sizes", default=None)
    parser.add_argument("--dimensions", default=None)
    parser.add_argument("--inner-folds", type=int, default=None)
    parser.add_argument("--optimizer-restarts-inner", type=int, default=None)
    parser.add_argument("--optimizer-restarts-outer", type=int, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    phase_config = config[args.phase]
    seeds = parse_ints(args.seeds) if args.seeds else tuple(phase_config["outer_seeds"])
    train_sizes = (
        parse_ints(args.train_sizes)
        if args.train_sizes
        else tuple(phase_config["train_sizes"])
    )
    dimensions = (
        parse_ints(args.dimensions)
        if args.dimensions
        else tuple(phase_config["dimensions"])
    )
    inner_folds_count = args.inner_folds or int(phase_config["inner_folds"])
    restarts_inner = (
        args.optimizer_restarts_inner
        if args.optimizer_restarts_inner is not None
        else int(phase_config["optimizer_restarts_inner"])
    )
    restarts_outer = (
        args.optimizer_restarts_outer
        if args.optimizer_restarts_outer is not None
        else int(phase_config["optimizer_restarts_outer"])
    )
    if not seeds or not train_sizes or not dimensions:
        raise ValueError("seeds, train sizes and dimensions must be non-empty")

    design = json.loads(args.design.read_text())
    sequence = read_fasta(args.reference_fasta)
    anchors = np.asarray(
        design["active_site"]["mature_positions_one_based"], dtype=np.int64
    )
    if [sequence[position - 1] for position in anchors] != design["active_site"]["expected_residues"]:
        raise ValueError("active-site mapping mismatch")
    variants, positions, y = read_variants(args.cohort)
    arrays = v14.merge_af3_batches(args.af3_features)
    if arrays["mutant_mature"].astype(str).tolist() != variants:
        raise ValueError("AF3 feature order does not match cohort")
    if not np.array_equal(arrays["position_mature"].astype(int), positions):
        raise ValueError("AF3 positions do not match cohort")
    registry, feature_metadata = build_registry(
        arrays,
        positions,
        anchors - 1,
        float(design["active_site"]["wt_contact_threshold"]),
    )
    schemes = load_schemes(config, registry)
    if args.include != "all":
        wanted = set(args.include.split(","))
        schemes = [scheme for scheme in schemes if scheme.name in wanted]
        missing = sorted(wanted.difference({scheme.name for scheme in schemes}))
        if missing:
            raise ValueError(f"unknown requested candidates: {missing}")
    if not schemes:
        raise ValueError("no schemes selected")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "matchevo-pair-only-benchmark-1",
        "phase": args.phase,
        "config": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "forbidden_inputs_absent": True,
        "variant_count": len(variants),
        "seeds": list(seeds),
        "train_sizes": list(train_sizes),
        "dimensions": list(dimensions),
        "inner_folds": inner_folds_count,
        "optimizer_restarts_inner": restarts_inner,
        "optimizer_restarts_outer": restarts_outer,
        "schemes": [scheme.__dict__ for scheme in schemes],
        "feature_metadata": feature_metadata,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    results: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for train_size in train_sizes:
        for split_mode in ("random_mutation", "held_out_position"):
            for seed in seeds:
                pool, test = split_indices(positions, seed, 0.20, split_mode)
                train = nested_training_indices(pool, train_size, seed + 10_000)
                folds = inner_splits(
                    train, positions, split_mode, seed, inner_folds_count
                )
                max_scale = max(max(scheme.dimension_scales) for scheme in schemes)
                cache = FoldProjectionCache(
                    y, max(1, int(np.ceil(max(dimensions) * max_scale)))
                )
                overlap = float(
                    np.mean(np.isin(positions[test], np.unique(positions[train])))
                )
                common = {
                    "phase": args.phase,
                    "split_mode": split_mode,
                    "seed": seed,
                    "train_size": len(train),
                    "test_size": len(test),
                    "train_unique_positions": len(np.unique(positions[train])),
                    "test_unique_positions": len(np.unique(positions[test])),
                    "test_mutation_position_overlap_fraction": overlap,
                }
                for scheme_index, scheme in enumerate(schemes):
                    try:
                        selected, inner_score, inner_scores = select_dimension(
                            scheme,
                            registry,
                            y,
                            folds,
                            dimensions,
                            seed,
                            scheme_index,
                            cache,
                            restarts_inner,
                        )
                        train_blocks, test_blocks, used, explained = reduced_blocks(
                            scheme, registry, train, test, selected, cache
                        )
                        model_seed = seed * 100_000 + scheme_index * 1_000 + selected
                        model = fit_model(
                            scheme,
                            train_blocks,
                            y[train],
                            model_seed,
                            restarts_outer,
                        )
                        prediction, uncertainty = predict_model(
                            model, scheme, test_blocks, return_std=True
                        )
                        score = valid_spearman(y[test], prediction)
                        if not np.isfinite(score):
                            raise RuntimeError("non-finite or constant outer prediction")
                        metrics = regression_metrics(y[test], prediction, uncertainty)
                        effective = int(sum(used.values()))
                        result = {
                            **common,
                            "scheme": scheme.name,
                            "blocks": json.dumps(list(scheme.block_keys)),
                            "reducer": scheme.reducer,
                            "kernel": scheme.kernel,
                            "joint": scheme.joint,
                            "status": "ok",
                            "requested_dimension": selected,
                            "effective_dimension": effective,
                            "used_dimensions": json.dumps(used, sort_keys=True),
                            "inner_spearman": inner_score,
                            "inner_scores": json.dumps(inner_scores, sort_keys=True),
                            "explained_variance_at_max_dimension": json.dumps(
                                explained, sort_keys=True
                            ),
                            "gpr_parameters": json.dumps(
                                model.optimization_result_, sort_keys=True
                            ),
                            **metrics,
                        }
                        results.append(result)
                        for index, value, spread in zip(
                            test, prediction, uncertainty, strict=True
                        ):
                            predictions.append(
                                {
                                    "phase": args.phase,
                                    "split_mode": split_mode,
                                    "seed": seed,
                                    "train_size": len(train),
                                    "scheme": scheme.name,
                                    "mutant_mature": variants[index],
                                    "position_mature": int(positions[index]),
                                    "actual_fitness": float(y[index]),
                                    "predicted_fitness": float(value),
                                    "predicted_std": float(spread),
                                }
                            )
                    except Exception as error:  # retain an auditable failed row
                        results.append(
                            {
                                **common,
                                "scheme": scheme.name,
                                "blocks": json.dumps(list(scheme.block_keys)),
                                "reducer": scheme.reducer,
                                "kernel": scheme.kernel,
                                "joint": scheme.joint,
                                "status": "failed",
                                "failure": f"{type(error).__name__}: {error}",
                                "spearman": float("nan"),
                            }
                        )
                write_csv(args.output_dir / "results.partial.csv", results)
                if predictions:
                    write_csv(args.output_dir / "predictions.partial.csv", predictions)
                print(
                    json.dumps(
                        {
                            "event": "outer_replicate_complete",
                            "phase": args.phase,
                            "train_size": train_size,
                            "split_mode": split_mode,
                            "seed": seed,
                            "schemes": len(schemes),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    write_csv(args.output_dir / "results.csv", results)
    write_csv(args.output_dir / "predictions.csv", predictions)
    summary_rows, ranking_rows = summarize(results, schemes, train_sizes)
    write_csv(args.output_dir / "summary.csv", summary_rows)
    write_csv(args.output_dir / "ranking.csv", ranking_rows)
    best_by_train: dict[str, Any] = {}
    for train_size in train_sizes:
        eligible = [
            row
            for row in ranking_rows
            if int(row["train_size"]) == train_size and bool(row["valid"])
        ]
        best_by_train[str(train_size)] = eligible[0] if eligible else None
    final = {
        **manifest,
        "best_by_train_size": best_by_train,
        "result_files": {
            name: sha256(args.output_dir / name)
            for name in ("results.csv", "predictions.csv", "summary.csv", "ranking.csv")
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(final, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    (args.output_dir / ".complete").write_text("complete\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
