"""Label-free compression of mutation-centred AF3 pair representations."""

from __future__ import annotations

import numpy as np


def _as_pair_cross(row: np.ndarray, column: np.ndarray) -> np.ndarray:
    row = np.asarray(row, dtype=np.float64)
    column = np.asarray(column, dtype=np.float64)
    if row.shape != column.shape or row.ndim not in (2, 3):
        raise ValueError("pair row and column must have equal [N,L] or [N,L,C] shapes")
    if row.ndim == 2:
        row = row[..., None]
        column = column[..., None]
    return np.concatenate([row, column], axis=-1)


def flatten_pair_cross(row: np.ndarray, column: np.ndarray) -> np.ndarray:
    cross = _as_pair_cross(row, column)
    return cross.reshape(cross.shape[0], -1)


def contact_graph_basis(contact: np.ndarray, components: int) -> tuple[np.ndarray, np.ndarray]:
    """Return low-frequency normalized-Laplacian modes of the WT contact graph."""
    contact = np.asarray(contact, dtype=np.float64)
    if contact.ndim != 2 or contact.shape[0] != contact.shape[1]:
        raise ValueError("contact graph must be square")
    if not 1 <= components < contact.shape[0]:
        raise ValueError("invalid graph component count")
    adjacency = np.clip((contact + contact.T) / 2.0, 0.0, None)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    inverse_root = np.zeros_like(degree)
    positive = degree > 1e-12
    inverse_root[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = inverse_root[:, None] * adjacency * inverse_root[None, :]
    laplacian = np.eye(len(contact)) - normalized
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    order = np.argsort(eigenvalues)
    selected = order[1 : components + 1]
    return eigenvectors[:, selected], eigenvalues[selected]


def graph_spectral_pair_features(
    row: np.ndarray, column: np.ndarray, basis: np.ndarray
) -> np.ndarray:
    """Project the residue axis of a pair cross onto a fixed WT graph basis."""
    cross = _as_pair_cross(row, column)
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != cross.shape[1]:
        raise ValueError("graph basis does not match pair residue axis")
    projected = np.einsum("lk,nlc->nkc", basis, cross, optimize=True)
    return projected.reshape(projected.shape[0], -1)


def contact_pool_pair_features(
    row: np.ndarray,
    column: np.ndarray,
    wt_contact: np.ndarray,
    positions_one_based: np.ndarray,
) -> np.ndarray:
    """Pool pair crosses globally and by each site's WT contact neighbourhood."""
    cross = _as_pair_cross(row, column)
    wt_contact = np.asarray(wt_contact, dtype=np.float64)
    positions = np.asarray(positions_one_based, dtype=np.int64) - 1
    if wt_contact.shape != (cross.shape[1], cross.shape[1]):
        raise ValueError("WT contact matrix does not match pair residue axis")
    if positions.shape != (cross.shape[0],) or np.any(positions < 0) or np.any(
        positions >= cross.shape[1]
    ):
        raise ValueError("invalid mutation positions")

    pooled = []
    for sample_index, position in enumerate(positions):
        values = cross[sample_index]
        weights = np.clip(
            (wt_contact[position] + wt_contact[:, position]) / 2.0, 0.0, None
        )
        weights[position] = 0.0
        if weights.sum() <= 1e-12:
            weights = np.ones(len(weights), dtype=np.float64)
            weights[position] = 0.0
        weights /= weights.sum()
        weighted_mean = np.sum(weights[:, None] * values, axis=0)
        weighted_variance = np.sum(
            weights[:, None] * (values - weighted_mean) ** 2, axis=0
        )
        pooled.append(
            np.concatenate(
                [
                    values.mean(axis=0),
                    values.std(axis=0),
                    weighted_mean,
                    np.sqrt(np.maximum(weighted_variance, 0.0)),
                    values[position],
                ]
            )
        )
    return np.stack(pooled)
