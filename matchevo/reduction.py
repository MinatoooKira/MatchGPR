"""Leakage-safe projection and geometry diagnostics without scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr


def pairwise_squared_distances(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = x if y is None else np.asarray(y, dtype=np.float64)
    distances = (
        np.sum(x * x, axis=1)[:, None]
        + np.sum(y * y, axis=1)[None, :]
        - 2.0 * (x @ y.T)
    )
    return np.maximum(distances, 0.0)


@dataclass
class PCAProjector:
    n_components: int
    standardize: bool = False
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    components_: np.ndarray | None = None
    explained_variance_ratio_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "PCAProjector":
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("PCA input must be a two-dimensional matrix")
        max_components = min(x.shape)
        if not 1 <= self.n_components <= max_components:
            raise ValueError(
                f"n_components={self.n_components} outside [1, {max_components}]"
            )
        self.mean_ = x.mean(axis=0)
        if self.standardize:
            scale = x.std(axis=0)
            scale[scale == 0.0] = 1.0
        else:
            scale = np.ones(x.shape[1], dtype=np.float64)
        self.scale_ = scale
        centered = (x - self.mean_) / self.scale_
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        total = float(np.sum(singular_values**2))
        self.components_ = vt[: self.n_components]
        if total == 0.0:
            self.explained_variance_ratio_ = np.zeros(self.n_components)
        else:
            self.explained_variance_ratio_ = (
                singular_values[: self.n_components] ** 2 / total
            )
        return self

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.scale_ is None or self.components_ is None:
            raise RuntimeError("PCA projector is not fitted")

    def source_transform(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.scale_

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.source_transform(x) @ self.components_.T

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        self._check_fitted()
        standardized = np.asarray(z, dtype=np.float64) @ self.components_
        return standardized * self.scale_ + self.mean_


@dataclass
class GaussianRandomProjector:
    n_components: int
    seed: int
    matrix_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "GaussianRandomProjector":
        x = np.asarray(x)
        if x.ndim != 2 or self.n_components < 1:
            raise ValueError("random projection requires a 2D input and positive size")
        generator = np.random.default_rng(self.seed)
        self.matrix_ = generator.normal(
            0.0, 1.0 / np.sqrt(self.n_components), (x.shape[1], self.n_components)
        )
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.matrix_ is None:
            raise RuntimeError("random projector is not fitted")
        return np.asarray(x, dtype=np.float64) @ self.matrix_


@dataclass
class PLSProjector:
    """PLS1/NIPALS projection; labels must come from the training fold only."""

    n_components: int
    standardize: bool = True
    x_mean_: np.ndarray | None = None
    x_scale_: np.ndarray | None = None
    y_mean_: float | None = None
    rotations_: np.ndarray | None = None
    n_components_: int = 0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PLSProjector":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("PLS requires matching 2D X and 1D y arrays")
        if not 1 <= self.n_components <= min(x.shape):
            raise ValueError("invalid PLS component count")
        self.x_mean_ = x.mean(axis=0)
        if self.standardize:
            self.x_scale_ = x.std(axis=0)
            self.x_scale_[self.x_scale_ == 0.0] = 1.0
        else:
            self.x_scale_ = np.ones(x.shape[1])
        self.y_mean_ = float(y.mean())
        x_residual = (x - self.x_mean_) / self.x_scale_
        y_residual = y - self.y_mean_
        weights, loadings = [], []
        for _ in range(self.n_components):
            weight = x_residual.T @ y_residual
            norm = np.linalg.norm(weight)
            if norm < 1e-12:
                # A labelled fold may have lower supervised rank than the
                # requested upper bound.  Retain the identifiable components
                # instead of treating this ordinary low-rank case as a fit
                # failure; callers record the effective rank separately.
                break
            weight /= norm
            score = x_residual @ weight
            denominator = float(score @ score)
            if denominator < 1e-12:
                break
            loading = x_residual.T @ score / denominator
            y_loading = float(y_residual @ score / denominator)
            x_residual -= np.outer(score, loading)
            y_residual -= score * y_loading
            weights.append(weight)
            loadings.append(loading)
        if not weights:
            raise ValueError("PLS has no identifiable supervised component")
        weight_matrix = np.column_stack(weights)
        loading_matrix = np.column_stack(loadings)
        self.rotations_ = weight_matrix @ np.linalg.pinv(
            loading_matrix.T @ weight_matrix
        )
        self.n_components_ = len(weights)
        return self

    def source_transform(self, x: np.ndarray) -> np.ndarray:
        if self.x_mean_ is None or self.x_scale_ is None:
            raise RuntimeError("PLS projector is not fitted")
        return (np.asarray(x, dtype=np.float64) - self.x_mean_) / self.x_scale_

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.rotations_ is None:
            raise RuntimeError("PLS projector is not fitted")
        return self.source_transform(x) @ self.rotations_


def _upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def distance_spearman(x: np.ndarray, z: np.ndarray) -> float:
    raw = np.sqrt(_upper_triangle_values(pairwise_squared_distances(x)))
    projected = np.sqrt(_upper_triangle_values(pairwise_squared_distances(z)))
    result = spearmanr(raw, projected).statistic
    return float(result)


def knn_recall(x: np.ndarray, z: np.ndarray, k: int = 10) -> float:
    if not 1 <= k < len(x):
        raise ValueError("k must be between 1 and n_samples - 1")
    raw_d2 = pairwise_squared_distances(x)
    projected_d2 = pairwise_squared_distances(z)
    np.fill_diagonal(raw_d2, np.inf)
    np.fill_diagonal(projected_d2, np.inf)
    raw_neighbors = np.argpartition(raw_d2, kth=k - 1, axis=1)[:, :k]
    projected_neighbors = np.argpartition(projected_d2, kth=k - 1, axis=1)[:, :k]
    recalls = [
        len(set(left).intersection(right)) / k
        for left, right in zip(raw_neighbors, projected_neighbors, strict=True)
    ]
    return float(np.mean(recalls))


def _matern52_from_distances(distances: np.ndarray) -> np.ndarray:
    nonzero = distances[distances > 0]
    length_scale = float(np.median(nonzero)) if len(nonzero) else 1.0
    scaled = np.sqrt(5.0) * distances / length_scale
    return (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)


def matern_kernel_relative_error(x: np.ndarray, z: np.ndarray) -> float:
    """Compare Matérn geometry after independently fitting a median length scale."""
    raw = np.sqrt(pairwise_squared_distances(x))
    projected = np.sqrt(pairwise_squared_distances(z))
    k_raw = _matern52_from_distances(raw)
    k_projected = _matern52_from_distances(projected)
    denominator = np.linalg.norm(k_raw, ord="fro")
    if denominator == 0.0:
        return 0.0
    return float(np.linalg.norm(k_raw - k_projected, ord="fro") / denominator)


def relative_reconstruction_error(projector: PCAProjector, x: np.ndarray) -> float:
    source = projector.source_transform(x)
    reconstructed = projector.transform(x) @ projector.components_
    denominator = np.linalg.norm(source, ord="fro")
    if denominator == 0.0:
        return 0.0
    return float(np.linalg.norm(source - reconstructed, ord="fro") / denominator)


def principal_angles_degrees(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    singular_values = np.linalg.svd(left @ right.T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(singular_values, -1.0, 1.0)))


def bootstrap_subspace_stability(
    x: np.ndarray,
    n_components: int,
    standardize: bool,
    seed: int,
    replicates: int = 20,
) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    reference = PCAProjector(n_components, standardize=standardize).fit(x)
    generator = np.random.default_rng(seed)
    all_angles: list[np.ndarray] = []
    for _ in range(replicates):
        indices = generator.integers(0, len(x), size=len(x))
        bootstrap = PCAProjector(n_components, standardize=standardize).fit(x[indices])
        all_angles.append(
            principal_angles_degrees(reference.components_, bootstrap.components_)
        )
    angles = np.concatenate(all_angles)
    return {
        "mean_principal_angle_degrees": float(np.mean(angles)),
        "max_principal_angle_degrees": float(np.max(angles)),
    }


def projection_diagnostics(
    source: np.ndarray,
    projected: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    return {
        "distance_spearman": distance_spearman(source, projected),
        "knn_recall": knn_recall(source, projected, k=k),
        "matern_kernel_relative_frobenius_error": matern_kernel_relative_error(
            source, projected
        ),
    }
