"""Deterministic splits and regression metrics for MatchEvo benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def split_indices(
    positions: np.ndarray,
    seed: int,
    test_fraction: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions)
    generator = np.random.default_rng(seed)
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must lie strictly between zero and one")
    if mode == "random_mutation":
        order = generator.permutation(len(positions))
        test_count = max(1, round(test_fraction * len(positions)))
        return order[test_count:], order[:test_count]
    if mode == "held_out_position":
        unique_positions = generator.permutation(np.unique(positions))
        target = max(1, round(test_fraction * len(positions)))
        held_out: list[int] = []
        count = 0
        for position in unique_positions:
            held_out.append(int(position))
            count += int(np.sum(positions == position))
            if count >= target:
                break
        test_mask = np.isin(positions, held_out)
        return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
    raise ValueError(f"unknown split mode: {mode}")


def nested_training_indices(pool: np.ndarray, train_size: int, seed: int) -> np.ndarray:
    if train_size > len(pool):
        raise ValueError(f"train size {train_size} exceeds pool size {len(pool)}")
    generator = np.random.default_rng(seed)
    return generator.permutation(pool)[:train_size]


def regression_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    predictive_std: np.ndarray,
    top_fraction: float = 0.10,
) -> dict[str, float]:
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    predictive_std = np.asarray(predictive_std, dtype=np.float64)
    if not (len(observed) == len(predicted) == len(predictive_std)):
        raise ValueError("metric arrays must have equal lengths")
    k = max(1, round(top_fraction * len(observed)))
    top_observed = set(np.argpartition(observed, -k)[-k:])
    top_predicted = set(np.argpartition(predicted, -k)[-k:])
    overlap = len(top_observed.intersection(top_predicted))
    lower = predicted - 1.96 * predictive_std
    upper = predicted + 1.96 * predictive_std
    return {
        "spearman": float(spearmanr(observed, predicted).statistic),
        "pearson": float(pearsonr(observed, predicted).statistic),
        "mae": float(np.mean(np.abs(observed - predicted))),
        "rmse": float(np.sqrt(np.mean((observed - predicted) ** 2))),
        "top_k_recall": overlap / k,
        "top_k_enrichment": (overlap / k) / (k / len(observed)),
        "interval_coverage_95": float(np.mean((observed >= lower) & (observed <= upper))),
        "mean_predictive_std": float(np.mean(predictive_std)),
    }

