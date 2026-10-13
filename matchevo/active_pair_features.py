"""Active-site-aware, label-free views of mutation-centred AF3 pair tensors.

All residue sets and spatial weights in this module are derived from the WT
contact matrix plus an explicitly audited anchor list.  No fitness labels are
used here; supervised reduction (PLS) remains the responsibility of the
training-fold benchmark code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _pair_arrays(row: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row = np.asarray(row, dtype=np.float64)
    column = np.asarray(column, dtype=np.float64)
    if row.shape != column.shape or row.ndim != 3:
        raise ValueError("pair arrays must have equal [N,L,C] shapes")
    return row, column


def _direction_views(
    row: np.ndarray, column: np.ndarray, direction: str
) -> tuple[np.ndarray, ...]:
    row, column = _pair_arrays(row, column)
    if direction == "row":
        return (row,)
    if direction == "column":
        return (column,)
    if direction == "row_column":
        return row, column
    if direction == "symmetric_antisymmetric":
        return (row + column) / 2.0, (row - column) / 2.0
    raise ValueError(f"unknown pair direction view: {direction}")


def symmetrized_contact(contact: np.ndarray) -> np.ndarray:
    contact = np.asarray(contact, dtype=np.float64)
    if contact.ndim != 2 or contact.shape[0] != contact.shape[1]:
        raise ValueError("contact matrix must be square")
    result = np.clip((contact + contact.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(result, 0.0)
    return result


def graph_hop_sets(
    contact: np.ndarray,
    anchors_zero_based: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Return core, one-hop pocket, and two-hop extended residue sets."""
    graph = symmetrized_contact(contact)
    anchors = np.unique(np.asarray(anchors_zero_based, dtype=np.int64))
    if (
        anchors.ndim != 1
        or len(anchors) == 0
        or np.any(anchors < 0)
        or np.any(anchors >= len(graph))
    ):
        raise ValueError("invalid active-site anchors")
    adjacency = graph >= threshold
    one_hop = np.unique(np.concatenate([anchors, np.flatnonzero(adjacency[anchors].any(0))]))
    two_hop = np.unique(
        np.concatenate([one_hop, np.flatnonzero(adjacency[one_hop].any(0))])
    )
    return {"core": anchors, "pocket1": one_hop, "extended2": two_hop}


def degree_matched_background(
    contact: np.ndarray,
    targets_zero_based: np.ndarray,
    excluded_zero_based: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Greedily match contact degrees without consulting assay labels."""
    graph = symmetrized_contact(contact)
    targets = np.asarray(targets_zero_based, dtype=np.int64)
    excluded = set(np.asarray(excluded_zero_based, dtype=np.int64).tolist())
    degree = (graph >= threshold).sum(axis=1)
    weighted_degree = graph.sum(axis=1)
    available = [index for index in range(len(graph)) if index not in excluded]
    chosen: list[int] = []
    for target in targets:
        if not available:
            raise ValueError("not enough residues for a degree-matched background")
        best = min(
            available,
            key=lambda index: (
                abs(int(degree[index]) - int(degree[target])),
                abs(float(weighted_degree[index]) - float(weighted_degree[target])),
                abs(index - int(target)),
                index,
            ),
        )
        chosen.append(best)
        available.remove(best)
    return np.asarray(chosen, dtype=np.int64)


def direct_anchor_features(
    row: np.ndarray,
    column: np.ndarray,
    anchors_zero_based: np.ndarray,
    direction: str = "symmetric_antisymmetric",
) -> np.ndarray:
    """Flatten mutation-to-anchor pair channels while preserving anchor identity."""
    anchors = np.asarray(anchors_zero_based, dtype=np.int64)
    views = _direction_views(row, column, direction)
    if np.any(anchors < 0) or np.any(anchors >= views[0].shape[1]):
        raise ValueError("anchor outside pair residue axis")
    return np.concatenate(
        [view[:, anchors, :].reshape(len(view), -1) for view in views], axis=1
    )


def _pool_view(values: np.ndarray, indices: np.ndarray, statistics: tuple[str, ...]) -> np.ndarray:
    selected = values[:, indices, :]
    outputs = []
    for statistic in statistics:
        if statistic == "mean":
            outputs.append(selected.mean(axis=1))
        elif statistic == "rms":
            outputs.append(np.sqrt(np.mean(selected**2, axis=1)))
        elif statistic == "std":
            outputs.append(selected.std(axis=1))
        elif statistic == "max_abs":
            outputs.append(np.max(np.abs(selected), axis=1))
        else:
            raise ValueError(f"unknown pool statistic: {statistic}")
    return np.concatenate(outputs, axis=1)


def residue_set_pool_features(
    row: np.ndarray,
    column: np.ndarray,
    residue_sets: dict[str, np.ndarray],
    direction: str = "symmetric_antisymmetric",
    statistics: tuple[str, ...] = ("mean", "rms", "max_abs"),
) -> np.ndarray:
    """Pool channels over one or more ordered, label-free residue sets."""
    views = _direction_views(row, column, direction)
    outputs = []
    for indices in residue_sets.values():
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            raise ValueError("cannot pool an empty residue set")
        for view in views:
            outputs.append(_pool_view(view, indices, statistics))
    return np.concatenate(outputs, axis=1)


def normalized_laplacian(contact: np.ndarray) -> np.ndarray:
    adjacency = symmetrized_contact(contact)
    degree = adjacency.sum(axis=1)
    inverse_root = np.zeros_like(degree)
    positive = degree > 1e-12
    inverse_root[positive] = 1.0 / np.sqrt(degree[positive])
    normalized_adjacency = inverse_root[:, None] * adjacency * inverse_root[None, :]
    return np.eye(len(adjacency)) - normalized_adjacency


def active_heat_weights(
    contact: np.ndarray,
    anchors_zero_based: np.ndarray,
    times: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> np.ndarray:
    """Diffuse an active-site seed over the WT normalized contact graph."""
    laplacian = normalized_laplacian(contact)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    seed = np.zeros(len(laplacian), dtype=np.float64)
    seed[np.asarray(anchors_zero_based, dtype=np.int64)] = 1.0
    seed /= seed.sum()
    spectral_seed = eigenvectors.T @ seed
    weights = []
    for time in times:
        if time <= 0:
            raise ValueError("diffusion times must be positive")
        heat = eigenvectors @ (np.exp(-time * eigenvalues) * spectral_seed)
        heat = np.clip(heat, 0.0, None)
        heat /= heat.sum()
        weights.append(heat)
    return np.stack(weights)


def weighted_pool_features(
    row: np.ndarray,
    column: np.ndarray,
    weights: np.ndarray,
    direction: str = "symmetric_antisymmetric",
) -> np.ndarray:
    """Return weighted mean and centred RMS for each spatial weight vector."""
    views = _direction_views(row, column, direction)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 2 or weights.shape[1] != views[0].shape[1]:
        raise ValueError("weights must have shape [K,L]")
    weights = np.clip(weights, 0.0, None)
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 1e-12):
        raise ValueError("each spatial weight vector must have positive mass")
    weights = weights / totals
    outputs = []
    for view in views:
        mean = np.einsum("kl,nlc->nkc", weights, view, optimize=True)
        second = np.einsum("kl,nlc->nkc", weights, view**2, optimize=True)
        std = np.sqrt(np.maximum(second - mean**2, 0.0))
        outputs.extend([mean.reshape(len(view), -1), std.reshape(len(view), -1)])
    return np.concatenate(outputs, axis=1)


def contrast_pool_features(
    row: np.ndarray,
    column: np.ndarray,
    foreground_zero_based: np.ndarray,
    background_zero_based: np.ndarray,
    direction: str = "symmetric_antisymmetric",
) -> np.ndarray:
    """Contrast channel means/RMS in an active set and matched background."""
    views = _direction_views(row, column, direction)
    foreground = np.asarray(foreground_zero_based, dtype=np.int64)
    background = np.asarray(background_zero_based, dtype=np.int64)
    outputs = []
    for view in views:
        left = view[:, foreground, :]
        right = view[:, background, :]
        outputs.extend(
            [
                left.mean(axis=1) - right.mean(axis=1),
                np.sqrt(np.mean(left**2, axis=1))
                - np.sqrt(np.mean(right**2, axis=1)),
            ]
        )
    return np.concatenate(outputs, axis=1)


def targeted_physical_features(
    arrays: dict[str, np.ndarray], anchors_zero_based: np.ndarray
) -> np.ndarray:
    """Select PAE/contact/distance mutation-to-anchor outputs and uncertainty."""
    anchors = np.asarray(anchors_zero_based, dtype=np.int64)
    pieces = []
    for quantity in ("pae", "contact", "distance"):
        for direction in ("row", "column"):
            for suffix in ("absolute", "delta", "sample_std"):
                values = np.asarray(arrays[f"{quantity}_{direction}_{suffix}"], dtype=np.float64)
                pieces.append(values[:, anchors])
    return np.concatenate(pieces, axis=1)


def active_seeded_spatial_basis(
    contact: np.ndarray,
    anchors_zero_based: np.ndarray,
    components: int,
    times: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
) -> np.ndarray:
    """Construct a deterministic active-seeded heat-kernel spatial basis."""
    laplacian = normalized_laplacian(contact)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    anchors = np.asarray(anchors_zero_based, dtype=np.int64)
    seeds = np.eye(len(laplacian), dtype=np.float64)[:, anchors]
    spectral_seeds = eigenvectors.T @ seeds
    profiles = []
    for time in times:
        profiles.append(
            eigenvectors @ (np.exp(-time * eigenvalues)[:, None] * spectral_seeds)
        )
    source = np.concatenate(profiles, axis=1)
    u, singular_values, _ = np.linalg.svd(source, full_matrices=False)
    rank = int(np.sum(singular_values > 1e-10))
    if not 1 <= components <= rank:
        raise ValueError(f"requested {components} spatial modes but active basis rank is {rank}")
    basis = u[:, :components]
    # Resolve SVD sign ambiguity for bitwise-stable manifests and tests.
    for index in range(basis.shape[1]):
        pivot = int(np.argmax(np.abs(basis[:, index])))
        if basis[pivot, index] < 0:
            basis[:, index] *= -1.0
    return basis


def spatial_pair_tensor(
    row: np.ndarray, column: np.ndarray, basis: np.ndarray
) -> np.ndarray:
    """Project the residue axis and retain pair channels for train-only PCA."""
    row, column = _pair_arrays(row, column)
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != row.shape[1]:
        raise ValueError("spatial basis does not match pair residue axis")
    row_projected = np.einsum("lk,nlc->nkc", basis, row, optimize=True)
    column_projected = np.einsum("lk,nlc->nkc", basis, column, optimize=True)
    return np.concatenate([row_projected, column_projected], axis=2)


@dataclass
class SeparableChannelProjector:
    """Train-only PCA on channels after a fixed label-free spatial projection."""

    n_components: int
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    components_: np.ndarray | None = None

    def fit(self, tensor: np.ndarray) -> "SeparableChannelProjector":
        tensor = np.asarray(tensor, dtype=np.float64)
        if tensor.ndim != 3:
            raise ValueError("separable projection requires [N,K,C]")
        matrix = tensor.reshape(-1, tensor.shape[-1])
        if not 1 <= self.n_components <= min(matrix.shape):
            raise ValueError("invalid channel component count")
        self.mean_ = matrix.mean(axis=0)
        self.scale_ = matrix.std(axis=0)
        self.scale_[self.scale_ == 0.0] = 1.0
        standardized = (matrix - self.mean_) / self.scale_
        _, _, vt = np.linalg.svd(standardized, full_matrices=False)
        self.components_ = vt[: self.n_components]
        return self

    def transform(self, tensor: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.components_ is None:
            raise RuntimeError("separable projector is not fitted")
        tensor = np.asarray(tensor, dtype=np.float64)
        standardized = (tensor - self.mean_) / self.scale_
        projected = np.einsum("nkc,dc->nkd", standardized, self.components_)
        return projected.reshape(len(tensor), -1)
