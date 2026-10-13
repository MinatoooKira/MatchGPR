#!/usr/bin/env python3
"""320-variant Auto Research for functional AF3 Pair sub-kernels.

This exploratory benchmark keeps the frozen LLR + ESM + Pair additive GPR
contract, but represents Pair as independently reduced structural blocks.  All
PCA fitting and dimension selection are confined to the training folds.
"""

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
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_research_v3 as prior
from matchevo.active_pair_features import (
    active_seeded_spatial_basis,
    degree_matched_background,
    direct_anchor_features,
    graph_hop_sets,
    spatial_pair_tensor,
)
from matchevo.evaluation import nested_training_indices, regression_metrics, split_indices
from matchevo.gpr import ExactAdditiveMatern52GPR, ExactMatern52GPR
from matchevo.pair_features import contact_graph_basis, contact_pool_pair_features, graph_spectral_pair_features
from matchevo.pair_research_features import (
    dynamic_pool_field,
    dynamic_pool_pair_channels,
    functional_path_weights,
    graph_scattering_invariants,
    graph_heat_kernels,
    graph_hop_distances,
    pair_perturbation_field,
    permute_contact_graph,
    sequence_distance_contact,
)
from matchevo.reduction import PCAProjector


@dataclass(frozen=True)
class Scheme:
    name: str
    family: str
    blocks: dict[str, np.ndarray]
    eligible_main: bool = True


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
    return "".join(lines[1:])


def merge_af3_batches(directory: Path) -> dict[str, np.ndarray]:
    return prior.merge_af3_batches(directory)


def subset_esm(
    esm_path: Path, benchmark_variants: Path, cohort_variants: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    return prior.subset_esm(esm_path, benchmark_variants, cohort_variants)


def _select(weights: np.ndarray, labels: tuple[str, ...], prefixes: tuple[str, ...]) -> np.ndarray:
    indices = [i for i, label in enumerate(labels) if label.startswith(prefixes)]
    if not indices:
        raise ValueError(f"no weights matched {prefixes}")
    return weights[:, indices, :]


def _concat(*values: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(value, dtype=np.float64) for value in values], axis=1)


def _split_anchor_blocks(
    values: np.ndarray, anchors: np.ndarray, *, prefix: str
) -> dict[str, np.ndarray]:
    """Split a compact per-anchor block into independent GPR blocks.

    Several earlier experiments concatenated all six catalytic anchors before
    PCA.  That forces one global Pair length scale and can wash out a strong
    response at one chemically distinct anchor.  Keeping each ordered anchor
    as its own additive block lets the nested GPR learn separate amplitudes
    without selecting an anchor using fitness labels.
    """
    values = np.asarray(values, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.int64)
    if values.ndim != 2 or len(anchors) < 1 or values.shape[1] % len(anchors) != 0:
        raise ValueError("compact anchor block does not divide by anchor count")
    width = values.shape[1] // len(anchors)
    return {
        f"{prefix}_anchor_{int(anchor) + 1:03d}": values[:, i * width : (i + 1) * width]
        for i, anchor in enumerate(anchors)
    }


def direct_wt_relation_features(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    row_wt: np.ndarray,
    column_wt: np.ndarray,
    anchors: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Describe each mutation-to-anchor Pair perturbation relative to WT.

    For each ordered anchor and for symmetric/antisymmetric Pair views, emit
    projection onto the WT vector, cosine, orthogonal displacement, norm ratio,
    and a bounded signed-angle proxy.  The operation is purely structural and
    preserves the identity of each active anchor.
    """
    anchors = np.asarray(anchors, dtype=np.int64)
    delta_sym = (row_delta[:, anchors, :] + column_delta[:, anchors, :]) / 2.0
    delta_anti = (row_delta[:, anchors, :] - column_delta[:, anchors, :]) / 2.0
    wt_sym = (row_wt[:, anchors, :] + column_wt[:, anchors, :]) / 2.0
    wt_anti = (row_wt[:, anchors, :] - column_wt[:, anchors, :]) / 2.0
    pieces = []
    for delta, wt in ((delta_sym, wt_sym), (delta_anti, wt_anti)):
        delta_norm = np.linalg.norm(delta, axis=-1)
        wt_norm = np.linalg.norm(wt, axis=-1)
        dot = np.sum(delta * wt, axis=-1)
        projection = dot / np.maximum(wt_norm**2, epsilon)
        cosine = dot / np.maximum(delta_norm * wt_norm, epsilon)
        orthogonal = np.sqrt(
            np.maximum(delta_norm**2 - projection**2 * wt_norm**2, 0.0)
        ) / np.maximum(wt_norm, epsilon)
        norm_ratio = delta_norm / np.maximum(wt_norm, epsilon)
        signed_angle = cosine * np.minimum(norm_ratio, 4.0)
        pieces.append(np.stack([projection, cosine, orthogonal, norm_ratio, signed_angle], axis=-1))
    return np.concatenate(pieces, axis=2).reshape(len(row_delta), -1)


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 1e-12):
        raise ValueError("path weights have no positive mass")
    return weights / totals


def _weighted_pair_mean(
    row: np.ndarray, column: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Return symmetric and antisymmetric channel means for sample-wise weights."""
    weights = _normalize_weights(weights)
    symmetric = (row + column) / 2.0
    antisymmetric = (row - column) / 2.0
    return np.concatenate(
        [np.einsum("nl,nlc->nc", weights, symmetric, optimize=True),
         np.einsum("nl,nlc->nc", weights, antisymmetric, optimize=True)],
        axis=1,
    )


def _pair_geometry(path: np.ndarray, corridor: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Bounded, channel-rotation-invariant relations between path vectors."""
    path_norm = np.linalg.norm(path, axis=1)
    corridor_norm = np.linalg.norm(corridor, axis=1)
    cosine = np.sum(path * corridor, axis=1) / np.maximum(path_norm * corridor_norm, epsilon)
    path_anti = path[:, path.shape[1] // 2:]
    corridor_anti = corridor[:, corridor.shape[1] // 2:]
    path_fraction = np.linalg.norm(path_anti, axis=1) / np.maximum(path_norm, epsilon)
    corridor_fraction = np.linalg.norm(corridor_anti, axis=1) / np.maximum(corridor_norm, epsilon)
    return np.column_stack([
        np.log1p(path_norm / np.maximum(corridor_norm, epsilon)),
        np.log1p(corridor_norm / np.maximum(path_norm, epsilon)),
        np.clip(cosine, -1.0, 1.0),
        path_fraction,
        corridor_fraction,
    ])


def anchor_path_blocks(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> dict[str, np.ndarray]:
    """Construct per-anchor path responses without averaging anchor identities."""
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    positions_zero = np.asarray(positions, dtype=np.int64) - 1
    anchors = np.asarray(anchors, dtype=np.int64)
    distances = graph_hop_distances(graph, contact_threshold)
    relative_parts: list[np.ndarray] = []
    difference_parts: list[np.ndarray] = []
    geometry_parts: list[np.ndarray] = []
    corridor_parts: list[np.ndarray] = []
    for anchor in anchors:
        total = distances[positions_zero, anchor]
        distance_from_mutation = distances[positions_zero]
        distance_to_anchor = distances[:, anchor]
        slack = distance_from_mutation + distance_to_anchor[None, :] - total[:, None]
        corridor = np.exp(-1.5 * slack) * np.exp(-0.12 * (distance_from_mutation + distance_to_anchor[None, :]))
        corridor = _normalize_weights(corridor)
        progress = distance_from_mutation / np.maximum(total[:, None], 1.0)
        near_path = np.exp(-2.0 * slack)
        segment_weights = []
        for low, high in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, np.inf)):
            segment = near_path * ((progress >= low) & (progress < high))
            empty = segment.sum(axis=1) <= 1e-12
            segment[empty] = near_path[empty]
            segment_weights.append(_normalize_weights(segment))
        path = _normalize_weights(np.mean(segment_weights, axis=0))
        path_mean = _weighted_pair_mean(row_delta, column_delta, path)
        corridor_mean = _weighted_pair_mean(row_delta, column_delta, corridor)
        direct_anchor = np.concatenate([
            (row_delta[:, anchor, :] + column_delta[:, anchor, :]) / 2.0,
            (row_delta[:, anchor, :] - column_delta[:, anchor, :]) / 2.0,
        ], axis=1)
        relative_parts.append(path_mean - direct_anchor)
        difference_parts.append(path_mean - corridor_mean)
        corridor_parts.append(corridor_mean)
        geometry_parts.append(_pair_geometry(path_mean, corridor_mean))
    return {
        "relative": np.concatenate(relative_parts, axis=1),
        "difference": np.concatenate(difference_parts, axis=1),
        "corridor": np.concatenate(corridor_parts, axis=1),
        "geometry": np.concatenate(geometry_parts, axis=1),
    }


def anchor_path_triplet_blocks(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> dict[str, np.ndarray]:
    """Retain mutation-to-anchor path thirds instead of averaging them.

    ``anchor_path_blocks`` uses the same mutation row/column Pair field but
    averages its near-mutation, middle-route, and near-anchor weights.  That
    can erase a local response at one end of the route.  This variant keeps
    the three ordered path thirds as separate blocks for each anchor and
    exposes both the direct-anchor contrast and the corridor contrast.  The
    graph and the mutation position are the only conditioning variables; no
    fitness-derived or amino-acid descriptors are used.
    """
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    positions_zero = np.asarray(positions, dtype=np.int64) - 1
    anchors = np.asarray(anchors, dtype=np.int64)
    distances = graph_hop_distances(graph, contact_threshold)
    triplets: list[np.ndarray] = []
    relative: list[np.ndarray] = []
    contrast: list[np.ndarray] = []
    geometry: list[np.ndarray] = []
    for anchor in anchors:
        total = distances[positions_zero, anchor]
        distance_from_mutation = distances[positions_zero]
        distance_to_anchor = distances[:, anchor]
        slack = distance_from_mutation + distance_to_anchor[None, :] - total[:, None]
        corridor_weight = _normalize_weights(
            np.exp(-1.5 * slack)
            * np.exp(-0.12 * (distance_from_mutation + distance_to_anchor[None, :]))
        )
        corridor_mean = _weighted_pair_mean(row_delta, column_delta, corridor_weight)
        progress = distance_from_mutation / np.maximum(total[:, None], 1.0)
        near_path = np.exp(-2.0 * slack)
        segment_means: list[np.ndarray] = []
        for low, high in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, np.inf)):
            segment = near_path * ((progress >= low) & (progress < high))
            empty = segment.sum(axis=1) <= 1e-12
            segment[empty] = near_path[empty]
            segment_means.append(
                _weighted_pair_mean(row_delta, column_delta, _normalize_weights(segment))
            )
        direct_anchor = np.concatenate(
            [
                (row_delta[:, anchor, :] + column_delta[:, anchor, :]) / 2.0,
                (row_delta[:, anchor, :] - column_delta[:, anchor, :]) / 2.0,
            ],
            axis=1,
        )
        triplets.append(np.concatenate(segment_means, axis=1))
        relative.append(np.concatenate([value - direct_anchor for value in segment_means], axis=1))
        contrast.append(np.concatenate([value - corridor_mean for value in segment_means], axis=1))
        geometry.append(np.concatenate([_pair_geometry(value, corridor_mean) for value in segment_means], axis=1))
    return {
        "triplet": np.concatenate(triplets, axis=1),
        "relative": np.concatenate(relative, axis=1),
        "contrast": np.concatenate(contrast, axis=1),
        "geometry": np.concatenate(geometry, axis=1),
    }


def _vector_cosine(left: np.ndarray, right: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.clip(numerator / np.maximum(denominator, epsilon), -1.0, 1.0)


def anchor_path_scalar_invariants(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    row_wt: np.ndarray,
    column_wt: np.ndarray,
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compact channel-rotation-invariant mutation-to-anchor path features.

    For each active anchor and symmetric/antisymmetric Pair view, the graph
    path is divided into mutation, middle, and active thirds.  Each third
    contributes perturbation energy, energy relative to the WT Pair field,
    directional coherence, and delta-vs-WT cosine.  Additional scalars encode
    energy transfer and directional continuity between thirds.  No fitness
    label or amino-acid descriptor enters the construction.
    """
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    row_wt = np.asarray(row_wt, dtype=np.float64)
    column_wt = np.asarray(column_wt, dtype=np.float64)
    positions_zero = np.asarray(positions, dtype=np.int64) - 1
    anchors = np.asarray(anchors, dtype=np.int64)
    distances = graph_hop_distances(graph, contact_threshold)
    delta_views = ((row_delta + column_delta) / 2.0, (row_delta - column_delta) / 2.0)
    wt_views = ((row_wt + column_wt) / 2.0, (row_wt - column_wt) / 2.0)
    outputs: list[np.ndarray] = []
    for anchor in anchors:
        total = distances[positions_zero, anchor]
        distance_from_mutation = distances[positions_zero]
        distance_to_anchor = distances[:, anchor]
        slack = distance_from_mutation + distance_to_anchor[None, :] - total[:, None]
        progress = distance_from_mutation / np.maximum(total[:, None], 1.0)
        near_path = np.exp(-2.0 * slack)
        segment_weights: list[np.ndarray] = []
        for low, high in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, np.inf)):
            segment = near_path * ((progress >= low) & (progress < high))
            empty = segment.sum(axis=1) <= 1e-12
            segment[empty] = near_path[empty]
            segment_weights.append(_normalize_weights(segment))
        for delta, wt in zip(delta_views, wt_views, strict=True):
            segment_means: list[np.ndarray] = []
            segment_energies: list[np.ndarray] = []
            pieces: list[np.ndarray] = []
            for weight in segment_weights:
                delta_mean = np.einsum("nl,nlc->nc", weight, delta, optimize=True)
                wt_mean = np.einsum("nl,nlc->nc", weight, wt, optimize=True)
                delta_energy = np.sqrt(
                    np.einsum("nl,nlc->n", weight, delta * delta, optimize=True)
                )
                wt_energy = np.sqrt(
                    np.einsum("nl,nlc->n", weight, wt * wt, optimize=True)
                )
                coherence = np.linalg.norm(delta_mean, axis=1) / np.maximum(delta_energy, epsilon)
                relative_energy = np.clip(
                    np.log(np.maximum(delta_energy, epsilon) / np.maximum(wt_energy, epsilon)),
                    -8.0,
                    8.0,
                )
                pieces.extend(
                    [
                        np.log1p(delta_energy),
                        relative_energy,
                        np.clip(coherence, 0.0, 1.0),
                        _vector_cosine(delta_mean, wt_mean, epsilon),
                    ]
                )
                segment_means.append(delta_mean)
                segment_energies.append(delta_energy)
            for left, right in ((0, 1), (1, 2), (0, 2)):
                pieces.append(
                    np.clip(
                        np.log(
                            np.maximum(segment_energies[right], epsilon)
                            / np.maximum(segment_energies[left], epsilon)
                        ),
                        -8.0,
                        8.0,
                    )
                )
                pieces.append(_vector_cosine(segment_means[left], segment_means[right], epsilon))
            direct_delta = delta[:, anchor, :]
            direct_wt = wt[:, anchor, :]
            pieces.append(_vector_cosine(direct_delta, segment_means[2], epsilon))
            pieces.append(_vector_cosine(direct_delta, direct_wt, epsilon))
            outputs.append(np.column_stack(pieces))
    return np.concatenate(outputs, axis=1)


def _wt_normalized_delta(
    row_absolute: np.ndarray,
    column_absolute: np.ndarray,
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Express each Pair delta relative to the local WT vector magnitude."""
    row_absolute = np.asarray(row_absolute, dtype=np.float64)
    column_absolute = np.asarray(column_absolute, dtype=np.float64)
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    row_wt = row_absolute - row_delta
    column_wt = column_absolute - column_delta
    row_scale = np.sqrt(np.mean(row_wt * row_wt, axis=-1, keepdims=True))
    column_scale = np.sqrt(np.mean(column_wt * column_wt, axis=-1, keepdims=True))
    return (
        row_delta / np.maximum(row_scale, epsilon),
        column_delta / np.maximum(column_scale, epsilon),
    )


def _transport_relation_field(
    values: np.ndarray,
    direct: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compare every residue's Pair vector with one mutation-anchor vector."""
    direct_norm = np.linalg.norm(direct, axis=1)
    value_norm = np.linalg.norm(values, axis=2)
    dot = np.einsum("nc,nlc->nl", direct, values, optimize=True)
    projection = dot / np.maximum(direct_norm[:, None] ** 2, epsilon)
    cosine = dot / np.maximum(direct_norm[:, None] * value_norm, epsilon)
    orthogonal = np.sqrt(
        np.maximum(value_norm**2 - projection**2 * direct_norm[:, None] ** 2, 0.0)
    ) / np.maximum(direct_norm[:, None], epsilon)
    norm_ratio = value_norm / np.maximum(direct_norm[:, None], epsilon)
    signed_angle = cosine * np.minimum(norm_ratio, 4.0)
    return np.stack(
        [projection, cosine, orthogonal, norm_ratio, signed_angle], axis=-1
    )


def anchor_transport_blocks(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> dict[str, np.ndarray]:
    """Build anchor-conditioned propagation/alignment summaries.

    For each active anchor, the direct mutation-to-anchor Pair vector is used
    only as a reference direction.  Along graph-derived bridge/corridor/path
    weights, the representation records projection, cosine alignment,
    orthogonal displacement, and norm ratio.  No fitness labels enter this
    construction.
    """
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    positions_zero = np.asarray(positions, dtype=np.int64) - 1
    anchors = np.asarray(anchors, dtype=np.int64)
    distances = graph_hop_distances(graph, contact_threshold)
    heat = graph_heat_kernels(graph, (0.5, 1.0, 2.0, 4.0))
    symmetric = (row_delta + column_delta) / 2.0
    antisymmetric = (row_delta - column_delta) / 2.0
    all_bridge: list[np.ndarray] = []
    all_corridor: list[np.ndarray] = []
    all_path: list[np.ndarray] = []
    all_contrast: list[np.ndarray] = []
    for anchor in anchors:
        direct_symmetric = symmetric[:, anchor, :]
        direct_antisymmetric = antisymmetric[:, anchor, :]
        relation_symmetric = _transport_relation_field(symmetric, direct_symmetric)
        relation_antisymmetric = _transport_relation_field(antisymmetric, direct_antisymmetric)
        relation = np.concatenate([relation_symmetric, relation_antisymmetric], axis=-1)
        total = distances[positions_zero, anchor]
        distance_from_mutation = distances[positions_zero]
        distance_to_anchor = distances[:, anchor]
        slack = distance_from_mutation + distance_to_anchor[None, :] - total[:, None]
        corridor = []
        for beta in (0.75, 1.5, 3.0):
            corridor.append(
                _normalize_weights(
                    np.exp(-beta * slack)
                    * np.exp(-0.12 * (distance_from_mutation + distance_to_anchor[None, :]))
                )
            )
        bridge = []
        for time_index in range(heat.shape[0]):
            bridge.append(
                _normalize_weights(
                    heat[time_index, positions_zero, :]
                    * heat[time_index, anchor, :][None, :]
                    + 1e-12
                )
            )
        progress = distance_from_mutation / np.maximum(total[:, None], 1.0)
        near_path = np.exp(-2.0 * slack)
        path = []
        for low, high in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, np.inf)):
            segment = near_path * ((progress >= low) & (progress < high))
            empty = segment.sum(axis=1) <= 1e-12
            segment[empty] = near_path[empty]
            path.append(_normalize_weights(segment))

        def pool(weight_list: list[np.ndarray]) -> np.ndarray:
            pieces = []
            for weight in weight_list:
                pieces.append(dynamic_pool_field(relation, weight[:, :, None].transpose(0, 2, 1)))
            return np.concatenate(pieces, axis=1)

        # dynamic_pool_field expects [N,L,F] and [N,K,L].  Keep the relation
        # field in that convention and pool each scale independently.
        def pool_relation(weight_list: list[np.ndarray]) -> np.ndarray:
            return np.concatenate(
                [dynamic_pool_field(relation, weight[:, None, :]) for weight in weight_list],
                axis=1,
            )

        bridge_values = pool_relation(bridge)
        corridor_values = pool_relation(corridor)
        path_values = pool_relation(path)
        all_bridge.append(bridge_values)
        all_corridor.append(corridor_values)
        all_path.append(path_values)
        # A direct topology-aware contrast is more stable than concatenating
        # all raw scales: mean bridge response minus the tightest corridor.
        all_contrast.append(bridge_values[:, : corridor_values.shape[1]] - corridor_values)
    return {
        "bridge": np.concatenate(all_bridge, axis=1),
        "corridor": np.concatenate(all_corridor, axis=1),
        "path": np.concatenate(all_path, axis=1),
        "contrast": np.concatenate(all_contrast, axis=1),
    }


def anchor_shell_blocks(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> dict[str, np.ndarray]:
    """Pool the mutation Pair field in discrete mutation/anchor/path shells.

    Continuous shortest-path weights can blur a mutation's local structural
    response with the active-site response.  This representation keeps those
    roles separate: each anchor contributes four mutation-distance shells,
    four anchor-distance shells, and four shortest-path slack shells.  Every
    shell retains symmetric and row/column antisymmetric Pair channels.  The
    construction is label-free and uses only the WT contact graph plus the
    AF3 mutation delta.
    """
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    positions_zero = np.asarray(positions, dtype=np.int64) - 1
    anchors = np.asarray(anchors, dtype=np.int64)
    distances = graph_hop_distances(graph, contact_threshold)
    shell_parts: list[np.ndarray] = []
    route_contrasts: list[np.ndarray] = []
    # The final bin captures all graph distances >= 3.  Keeping these bins
    # discrete makes the feature less sensitive to small AF3 contact changes.
    for anchor in anchors:
        d_mut = distances[positions_zero]
        d_anchor = distances[:, anchor]
        total = distances[positions_zero, anchor]
        slack = d_mut + d_anchor[None, :] - total[:, None]
        groups: list[np.ndarray] = []
        anchor_field = np.broadcast_to(d_anchor[None, :], d_mut.shape)
        for values in (d_mut, anchor_field, slack):
            local: list[np.ndarray] = []
            for low, high in ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, np.inf)):
                weight = (values >= low) & (values < high)
                # For a disconnected/degenerate shell, retain a stable broad
                # context rather than introducing NaNs or zero-mass rows.
                weight = weight.astype(np.float64)
                empty = weight.sum(axis=1) <= 0
                if np.any(empty):
                    weight[empty] = 1.0
                local.append(_normalize_weights(weight))
            groups.append(np.stack(local, axis=1))
        # [N, 12, L] in mutation, anchor, route order.
        weights = np.concatenate(groups, axis=1)
        pooled = np.concatenate(
            [_weighted_pair_mean(row_delta, column_delta, weights[:, k, :]) for k in range(weights.shape[1])],
            axis=1,
        )
        shell_parts.append(pooled)
        # Explicitly expose the shortest-path shell relative to the local and
        # anchor shells while retaining the full shell block for PCA.
        mutation_near = pooled[:, 0:256]
        anchor_near = pooled[:, 4 * 256:5 * 256]
        route_near = pooled[:, 8 * 256:9 * 256]
        route_contrasts.append(np.concatenate([route_near - mutation_near, route_near - anchor_near], axis=1))
    return {
        "shell": np.concatenate(shell_parts, axis=1),
        "route_contrast": np.concatenate(route_contrasts, axis=1),
    }


def graph_blocks(
    arrays: dict[str, np.ndarray],
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> dict[str, np.ndarray]:
    row_abs = arrays["pair_row_absolute"].astype(np.float64)
    col_abs = arrays["pair_column_absolute"].astype(np.float64)
    row_delta = arrays["pair_row_delta"].astype(np.float64)
    col_delta = arrays["pair_column_delta"].astype(np.float64)
    # The compact absolute row/column views are mutant Pair values.  Recover
    # the actual WT-conditioned views before constructing the WT transport
    # block; using mutant absolute values here would leak the mutation into a
    # block intended to encode only the fixed structural reference.
    row_wt = row_abs - row_delta
    col_wt = col_abs - col_delta

    path_weights, path_labels, _ = functional_path_weights(
        graph, positions, anchors, threshold=contact_threshold
    )
    bridge = _select(path_weights, path_labels, ("functional_bridge_heat",))
    corridor = _select(path_weights, path_labels, ("geodesic_corridor",))
    progress = _select(
        path_weights,
        path_labels,
        ("path_mutation_third", "path_middle_third", "path_active_third"),
    )
    field, _ = pair_perturbation_field(row_abs, col_abs, row_delta, col_delta)

    contact_pool = _concat(
        contact_pool_pair_features(row_abs, col_abs, graph, positions),
        contact_pool_pair_features(row_delta, col_delta, graph, positions),
    )
    direct = direct_anchor_features(row_delta, col_delta, anchors)
    direct_wt_relation = direct_wt_relation_features(
        row_delta,
        col_delta,
        row_wt,
        col_wt,
        anchors,
    )
    bridge_pair = dynamic_pool_pair_channels(row_delta, col_delta, bridge)
    corridor_pair = dynamic_pool_pair_channels(row_delta, col_delta, corridor)
    progress_pair = dynamic_pool_pair_channels(row_delta, col_delta, progress)
    geometry = _concat(
        dynamic_pool_field(field, bridge),
        dynamic_pool_field(field, corridor),
        dynamic_pool_field(field, progress),
    )
    spectral_basis, _ = contact_graph_basis(graph, components=min(32, len(graph) - 1))
    spectral = graph_spectral_pair_features(row_delta, col_delta, spectral_basis)
    active_rank = min(32, len(anchors) * 6, len(graph) - 1)
    active_basis = active_seeded_spatial_basis(graph, anchors, components=active_rank)
    active_seeded = spatial_pair_tensor(row_delta, col_delta, active_basis).reshape(len(row_delta), -1)
    anchor_path = anchor_path_blocks(
        row_delta,
        col_delta,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    anchor_path_triplet = anchor_path_triplet_blocks(
        row_delta,
        col_delta,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    path_scalar_invariants = anchor_path_scalar_invariants(
        row_delta,
        col_delta,
        row_wt,
        col_wt,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    graph_scattering, _ = graph_scattering_invariants(
        row_abs,
        col_abs,
        row_delta,
        col_delta,
        graph,
        positions,
        anchors,
        threshold=contact_threshold,
    )
    anchor_transport = anchor_transport_blocks(
        row_delta,
        col_delta,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    anchor_transport_absolute = anchor_transport_blocks(
        row_wt,
        col_wt,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    row_normalized_delta, col_normalized_delta = _wt_normalized_delta(
        row_abs, col_abs, row_delta, col_delta
    )
    anchor_path_normalized = anchor_path_blocks(
        row_normalized_delta,
        col_normalized_delta,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    anchor_transport_normalized = anchor_transport_blocks(
        row_normalized_delta,
        col_normalized_delta,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    anchor_shell = anchor_shell_blocks(
        row_delta,
        col_delta,
        graph,
        positions,
        anchors,
        contact_threshold,
    )
    # AF3 also reports compact channel-RMS summaries of the Pair delta.  Keep
    # these as a small, separate additive block so the benchmark can test
    # whether graph-aware pooling adds value beyond global Pair energy.
    pair_channel_rms = np.concatenate(
        [
            np.asarray(arrays["pair_global_channel_rms_delta"], dtype=np.float64),
            np.asarray(arrays["pair_contact_weighted_channel_rms_delta"], dtype=np.float64),
        ],
        axis=1,
    )
    return {
        "contact": contact_pool,
        "direct": direct,
        "direct_wt_relation": direct_wt_relation,
        "bridge": bridge_pair,
        "corridor": corridor_pair,
        "progress": progress_pair,
        "geometry": geometry,
        "spectral": spectral,
        "active_seeded": active_seeded,
        "anchor_path_relative": anchor_path["relative"],
        "anchor_path_difference": anchor_path["difference"],
        "anchor_path_corridor": anchor_path["corridor"],
        "anchor_path_geometry": anchor_path["geometry"],
        "anchor_path_triplet": anchor_path_triplet["triplet"],
        "anchor_path_triplet_relative": anchor_path_triplet["relative"],
        "anchor_path_triplet_contrast": anchor_path_triplet["contrast"],
        "anchor_path_triplet_geometry": anchor_path_triplet["geometry"],
        "anchor_path_scalar_invariants": path_scalar_invariants,
        "graph_scattering_invariants": graph_scattering,
        "anchor_transport_bridge": anchor_transport["bridge"],
        "anchor_transport_corridor": anchor_transport["corridor"],
        "anchor_transport_path": anchor_transport["path"],
        "anchor_transport_contrast": anchor_transport["contrast"],
        "anchor_transport_absolute_path": anchor_transport_absolute["path"],
        "anchor_transport_absolute_contrast": anchor_transport_absolute["contrast"],
        "anchor_path_normalized_relative": anchor_path_normalized["relative"],
        "anchor_transport_normalized_path": anchor_transport_normalized["path"],
        "anchor_transport_normalized_contrast": anchor_transport_normalized["contrast"],
        "anchor_shell": anchor_shell["shell"],
        "anchor_shell_route_contrast": anchor_shell["route_contrast"],
        "pair_channel_rms": pair_channel_rms,
    }


def build_schemes(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> tuple[list[Scheme], dict[str, object]]:
    contact = arrays["wt_contact_mean"].astype(np.float64)
    graphs = {
        "true": contact,
        "permuted": permute_contact_graph(contact),
        "sequence": sequence_distance_contact(len(contact)),
    }
    views = {name: graph_blocks(arrays, graph, positions, anchors, contact_threshold) for name, graph in graphs.items()}
    pseudo = degree_matched_background(
        contact,
        anchors,
        graph_hop_sets(contact, anchors, contact_threshold)["extended2"],
        contact_threshold,
    )
    pseudo_views = graph_blocks(arrays, contact, positions, pseudo, contact_threshold)
    row_abs = arrays["pair_row_absolute"].astype(np.float64)
    col_abs = arrays["pair_column_absolute"].astype(np.float64)
    row_delta = arrays["pair_row_delta"].astype(np.float64)
    col_delta = arrays["pair_column_delta"].astype(np.float64)
    row_wt = row_abs - row_delta
    col_wt = col_abs - col_delta
    pseudo_direct = direct_anchor_features(row_delta, col_delta, pseudo)
    pseudo_direct_wt_relation = direct_wt_relation_features(
        row_delta, col_delta, row_wt, col_wt, pseudo
    )
    true = views["true"]
    true_direct_relation_per_anchor = _split_anchor_blocks(
        true["direct_wt_relation"], anchors, prefix="pair_direct_wt_relation"
    )
    pseudo_direct_relation_per_anchor = _split_anchor_blocks(
        pseudo_direct_wt_relation, pseudo, prefix="pair_direct_wt_relation"
    )
    anchor_ids = np.asarray(anchors, dtype=np.int64)
    true_path_per_anchor = _split_anchor_blocks(
        true["anchor_path_relative"], anchor_ids, prefix="pair_path_relative"
    )
    true_transport_per_anchor = _split_anchor_blocks(
        true["anchor_transport_path"], anchor_ids, prefix="pair_transport_path"
    )
    true_contrast_per_anchor = _split_anchor_blocks(
        true["anchor_transport_contrast"], anchor_ids, prefix="pair_transport_contrast"
    )
    schemes = [
        Scheme("wt_contact_pool", "reference", {"pair": true["contact"]}),
        Scheme("active_direct", "active_direct", {"pair": true["direct"]}),
        Scheme("active_direct_delta", "active_direct", {"pair_direct_delta": true["direct"]}),
        Scheme(
            "active_direct_wt_relation",
            "active_direct_wt_relation",
            {"pair_direct_wt_relation": true["direct_wt_relation"]},
        ),
        Scheme(
            "active_direct_wt_relation_per_anchor",
            "active_direct_wt_relation_per_anchor",
            true_direct_relation_per_anchor,
        ),
        Scheme(
            "wt_contact_plus_direct_delta",
            "contact_plus_direct_anchor",
            {"pair_wt_contact": true["contact"], "pair_direct_delta": true["direct"]},
        ),
        Scheme(
            "wt_contact_plus_direct_relation",
            "contact_plus_direct_wt_relation",
            {
                "pair_wt_contact": true["contact"],
                "pair_direct_wt_relation": true["direct_wt_relation"],
            },
        ),
        Scheme(
            "wt_contact_plus_direct_relation_per_anchor",
            "contact_plus_direct_wt_relation_per_anchor",
            {"pair_wt_contact": true["contact"], **true_direct_relation_per_anchor},
        ),
        Scheme("path_concat", "functional_path", {"pair": _concat(true["bridge"], true["corridor"], true["progress"])}),
        Scheme("geometry_invariant", "pair_geometry", {"pair": true["geometry"]}),
        Scheme("graph_spectral", "graph_spectral", {"pair": true["spectral"]}),
        Scheme("active_seeded_spatial", "active_seeded", {"pair": true["active_seeded"]}),
        Scheme("anchor_path_relative", "anchor_path_relative", {"pair": true["anchor_path_relative"]}),
        Scheme("anchor_path_geometry", "anchor_path_geometry", {"pair": true["anchor_path_geometry"]}),
        Scheme(
            "anchor_path_subkernels",
            "anchor_path_subkernels",
            {
                "pair_corridor": true["anchor_path_corridor"],
                "pair_relative": true["anchor_path_relative"],
                "pair_difference": true["anchor_path_difference"],
                "pair_geometry": true["anchor_path_geometry"],
            },
        ),
        Scheme("anchor_transport_contrast", "anchor_transport", {"pair": true["anchor_transport_contrast"]}),
        Scheme("anchor_transport_path", "anchor_transport", {"pair": true["anchor_transport_path"]}),
        Scheme(
            "anchor_transport_subkernels",
            "anchor_transport_subkernels",
            {
                "pair_bridge": true["anchor_transport_bridge"],
                "pair_corridor": true["anchor_transport_corridor"],
                "pair_path": true["anchor_transport_path"],
                "pair_contrast": true["anchor_transport_contrast"],
            },
        ),
        Scheme(
            "anchor_path_transport_hybrid",
            "anchor_path_transport_hybrid",
            {
                "pair_path_relative": true["anchor_path_relative"],
                "pair_transport_path": true["anchor_transport_path"],
                "pair_transport_contrast": true["anchor_transport_contrast"],
            },
        ),
        Scheme(
            "anchor_path_transport_minimal",
            "anchor_path_transport_hybrid",
            {
                "pair_path_relative": true["anchor_path_relative"],
                "pair_transport_path": true["anchor_transport_path"],
            },
        ),
        Scheme(
            "anchor_path_triplet",
            "anchor_path_triplet",
            {"pair_path_triplet": true["anchor_path_triplet"]},
        ),
        Scheme(
            "anchor_path_triplet_relative",
            "anchor_path_triplet",
            {"pair_path_triplet_relative": true["anchor_path_triplet_relative"]},
        ),
        Scheme(
            "anchor_path_triplet_contrast",
            "anchor_path_triplet",
            {"pair_path_triplet_contrast": true["anchor_path_triplet_contrast"]},
        ),
        Scheme(
            "wt_contact_plus_anchor_path_triplet",
            "contact_plus_anchor_path_triplet",
            {
                "pair_wt_contact": true["contact"],
                "pair_path_triplet": true["anchor_path_triplet"],
            },
        ),
        Scheme(
            "wt_contact_plus_anchor_path_triplet_contrast",
            "contact_plus_anchor_path_triplet",
            {
                "pair_wt_contact": true["contact"],
                "pair_path_triplet_contrast": true["anchor_path_triplet_contrast"],
            },
        ),
        Scheme(
            "active_path_scalar_invariants",
            "active_path_scalar_invariants",
            {"pair_path_scalar_invariants": true["anchor_path_scalar_invariants"]},
        ),
        Scheme(
            "wt_contact_plus_path_scalar_invariants",
            "contact_plus_path_scalar_invariants",
            {
                "pair_wt_contact": true["contact"],
                "pair_path_scalar_invariants": true["anchor_path_scalar_invariants"],
            },
        ),
        Scheme(
            "active_graph_scattering_invariants",
            "active_graph_scattering_invariants",
            {"pair_graph_scattering": true["graph_scattering_invariants"]},
        ),
        Scheme(
            "wt_contact_plus_graph_scattering_invariants",
            "contact_plus_graph_scattering_invariants",
            {
                "pair_wt_contact": true["contact"],
                "pair_graph_scattering": true["graph_scattering_invariants"],
            },
        ),
        Scheme(
            "anchor_path_transport_per_anchor",
            "anchor_path_transport_per_anchor",
            {**true_path_per_anchor, **true_transport_per_anchor},
        ),
        Scheme(
            "anchor_path_transport_per_anchor_with_contrast",
            "anchor_path_transport_per_anchor",
            {
                **true_path_per_anchor,
                **true_transport_per_anchor,
                **true_contrast_per_anchor,
            },
        ),
        # Add the active-site path blocks to the established WT contact pool.
        # This isolates whether the functional routing representation adds
        # information beyond the current reference baseline, rather than
        # replacing that baseline with a different scale of Pair features.
        Scheme(
            "wt_contact_plus_anchor_path",
            "contact_plus_functional_path",
            {
                "pair_wt_contact": true["contact"],
                "pair_path_relative": true["anchor_path_relative"],
                "pair_transport_path": true["anchor_transport_path"],
            },
        ),
        Scheme(
            "wt_contact_plus_anchor_path_per_anchor",
            "contact_plus_functional_path_per_anchor",
            {"pair_wt_contact": true["contact"], **true_path_per_anchor, **true_transport_per_anchor},
        ),
        Scheme(
            "wt_contact_plus_anchor_path_per_anchor_with_contrast",
            "contact_plus_functional_path_per_anchor",
            {
                "pair_wt_contact": true["contact"],
                **true_path_per_anchor,
                **true_transport_per_anchor,
                **true_contrast_per_anchor,
            },
        ),
        Scheme(
            "wt_contact_plus_anchor_path_contrast",
            "contact_plus_functional_path",
            {
                "pair_wt_contact": true["contact"],
                "pair_path_relative": true["anchor_path_relative"],
                "pair_transport_path": true["anchor_transport_path"],
                "pair_transport_contrast": true["anchor_transport_contrast"],
            },
        ),
        Scheme(
            "wt_contact_plus_direct_anchor",
            "contact_plus_direct_anchor",
            {"pair_wt_contact": true["contact"], "pair_direct": true["direct"]},
        ),
        Scheme(
            "wt_contact_plus_anchor_shell_route",
            "contact_plus_shell",
            {"pair_wt_contact": true["contact"], "pair_shell_route": true["anchor_shell_route_contrast"]},
        ),
        Scheme(
            "pair_channel_rms",
            "pair_channel_rms",
            {"pair_channel_rms": true["pair_channel_rms"]},
        ),
        Scheme(
            "wt_contact_plus_pair_channel_rms",
            "contact_plus_pair_channel_rms",
            {"pair_wt_contact": true["contact"], "pair_channel_rms": true["pair_channel_rms"]},
        ),
        Scheme(
            "wt_contact_plus_anchor_path_plus_pair_channel_rms",
            "contact_plus_functional_path_and_pair_rms",
            {
                "pair_wt_contact": true["contact"],
                "pair_path_relative": true["anchor_path_relative"],
                "pair_transport_path": true["anchor_transport_path"],
                "pair_channel_rms": true["pair_channel_rms"],
            },
        ),
        Scheme(
            "anchor_path_transport_wt_delta_hybrid",
            "anchor_path_transport_wt_delta",
            {
                "pair_delta_path_relative": true["anchor_path_relative"],
                "pair_delta_transport": true["anchor_transport_path"],
                "pair_wt_transport": true["anchor_transport_absolute_path"],
                "pair_wt_contrast": true["anchor_transport_absolute_contrast"],
            },
        ),
        Scheme(
            "anchor_path_transport_wt_normalized",
            "anchor_path_transport_normalized",
            {
                "pair_normalized_path_relative": true["anchor_path_normalized_relative"],
                "pair_normalized_transport_path": true["anchor_transport_normalized_path"],
            },
        ),
        Scheme(
            "anchor_path_transport_true_minus_sequence",
            "topology_contrast",
            {
                "pair_path_relative_true_minus_sequence": (
                    true["anchor_path_relative"]
                    - views["sequence"]["anchor_path_relative"]
                ),
                "pair_transport_path_true_minus_sequence": (
                    true["anchor_transport_path"]
                    - views["sequence"]["anchor_transport_path"]
                ),
            },
        ),
        Scheme(
            "anchor_path_transport_true_minus_permuted",
            "topology_contrast",
            {
                "pair_path_relative_true_minus_permuted": (
                    true["anchor_path_relative"]
                    - views["permuted"]["anchor_path_relative"]
                ),
                "pair_transport_path_true_minus_permuted": (
                    true["anchor_transport_path"]
                    - views["permuted"]["anchor_transport_path"]
                ),
            },
        ),
        Scheme(
            "anchor_shell_transport",
            "anchor_shell_transport",
            {
                "pair_shell": true["anchor_shell"],
                "pair_route_contrast": true["anchor_shell_route_contrast"],
            },
        ),
        Scheme(
            "anchor_shell_route_contrast",
            "anchor_shell_transport",
            {"pair_route_contrast": true["anchor_shell_route_contrast"]},
        ),
        Scheme(
            "anchor_shell_true_minus_sequence",
            "topology_contrast",
            {
                "pair_shell_true_minus_sequence": true["anchor_shell"] - views["sequence"]["anchor_shell"],
                "pair_route_true_minus_sequence": true["anchor_shell_route_contrast"] - views["sequence"]["anchor_shell_route_contrast"],
            },
        ),
        Scheme(
            "anchor_shell_true_minus_permuted",
            "topology_contrast",
            {
                "pair_shell_true_minus_permuted": true["anchor_shell"] - views["permuted"]["anchor_shell"],
                "pair_route_true_minus_permuted": true["anchor_shell_route_contrast"] - views["permuted"]["anchor_shell_route_contrast"],
            },
        ),
        Scheme(
            "anchor_path_transport_normalized_true_minus_sequence",
            "topology_contrast_normalized",
            {
                "pair_normalized_path_true_minus_sequence": (
                    true["anchor_path_normalized_relative"]
                    - views["sequence"]["anchor_path_normalized_relative"]
                ),
                "pair_normalized_transport_true_minus_sequence": (
                    true["anchor_transport_normalized_path"]
                    - views["sequence"]["anchor_transport_normalized_path"]
                ),
            },
        ),
        Scheme(
            "anchor_path_transport_normalized_true_minus_permuted",
            "topology_contrast_normalized",
            {
                "pair_normalized_path_true_minus_permuted": (
                    true["anchor_path_normalized_relative"]
                    - views["permuted"]["anchor_path_normalized_relative"]
                ),
                "pair_normalized_transport_true_minus_permuted": (
                    true["anchor_transport_normalized_path"]
                    - views["permuted"]["anchor_transport_normalized_path"]
                ),
            },
        ),
        Scheme(
            "functional_subkernels",
            "additive_pair_subkernels",
            {
                "pair_direct": true["direct"],
                "pair_bridge": true["bridge"],
                "pair_corridor": true["corridor"],
                "pair_geometry": true["geometry"],
            },
        ),
        Scheme(
            "functional_subkernels_no_direct",
            "additive_pair_subkernels",
            {
                "pair_bridge": true["bridge"],
                "pair_corridor": true["corridor"],
                "pair_geometry": true["geometry"],
            },
        ),
        Scheme(
            "spectral_active_subkernels",
            "additive_pair_subkernels",
            {"pair_spectral": true["spectral"], "pair_active": true["active_seeded"]},
        ),
        Scheme("permuted_functional_subkernels", "negative_control", {
            "pair_direct": views["permuted"]["direct"],
            "pair_bridge": views["permuted"]["bridge"],
            "pair_corridor": views["permuted"]["corridor"],
            "pair_geometry": views["permuted"]["geometry"],
        }, False),
        Scheme("sequence_functional_subkernels", "negative_control", {
            "pair_direct": views["sequence"]["direct"],
            "pair_bridge": views["sequence"]["bridge"],
            "pair_corridor": views["sequence"]["corridor"],
            "pair_geometry": views["sequence"]["geometry"],
        }, False),
        Scheme("pseudo_active_subkernels", "negative_control", {
            "pair_direct": pseudo_views["direct"],
            "pair_bridge": pseudo_views["bridge"],
            "pair_corridor": pseudo_views["corridor"],
            "pair_geometry": pseudo_views["geometry"],
        }, False),
        Scheme("permuted_anchor_path_subkernels", "negative_control", {
            "pair_corridor": views["permuted"]["anchor_path_corridor"],
            "pair_relative": views["permuted"]["anchor_path_relative"],
            "pair_difference": views["permuted"]["anchor_path_difference"],
            "pair_geometry": views["permuted"]["anchor_path_geometry"],
        }, False),
        Scheme("sequence_anchor_path_subkernels", "negative_control", {
            "pair_corridor": views["sequence"]["anchor_path_corridor"],
            "pair_relative": views["sequence"]["anchor_path_relative"],
            "pair_difference": views["sequence"]["anchor_path_difference"],
            "pair_geometry": views["sequence"]["anchor_path_geometry"],
        }, False),
        Scheme("permuted_anchor_transport_subkernels", "negative_control", {
            "pair_bridge": views["permuted"]["anchor_transport_bridge"],
            "pair_corridor": views["permuted"]["anchor_transport_corridor"],
            "pair_path": views["permuted"]["anchor_transport_path"],
            "pair_contrast": views["permuted"]["anchor_transport_contrast"],
        }, False),
        Scheme("sequence_anchor_transport_subkernels", "negative_control", {
            "pair_bridge": views["sequence"]["anchor_transport_bridge"],
            "pair_corridor": views["sequence"]["anchor_transport_corridor"],
            "pair_path": views["sequence"]["anchor_transport_path"],
            "pair_contrast": views["sequence"]["anchor_transport_contrast"],
        }, False),
        Scheme("pseudo_anchor_transport_subkernels", "negative_control", {
            "pair_bridge": pseudo_views["anchor_transport_bridge"],
            "pair_corridor": pseudo_views["anchor_transport_corridor"],
            "pair_path": pseudo_views["anchor_transport_path"],
            "pair_contrast": pseudo_views["anchor_transport_contrast"],
        }, False),
        Scheme("permuted_anchor_path_transport_hybrid", "negative_control", {
            "pair_path_relative": views["permuted"]["anchor_path_relative"],
            "pair_transport_path": views["permuted"]["anchor_transport_path"],
            "pair_transport_contrast": views["permuted"]["anchor_transport_contrast"],
        }, False),
        Scheme("permuted_anchor_path_transport_minimal", "negative_control", {
            "pair_path_relative": views["permuted"]["anchor_path_relative"],
            "pair_transport_path": views["permuted"]["anchor_transport_path"],
        }, False),
        Scheme("permuted_wt_contact_plus_anchor_path", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_relative": views["permuted"]["anchor_path_relative"],
            "pair_transport_path": views["permuted"]["anchor_transport_path"],
        }, False),
        Scheme(
            "permuted_anchor_path_transport_per_anchor",
            "negative_control",
            {
                **_split_anchor_blocks(
                    views["permuted"]["anchor_path_relative"], anchor_ids, prefix="pair_path_relative"
                ),
                **_split_anchor_blocks(
                    views["permuted"]["anchor_transport_path"], anchor_ids, prefix="pair_transport_path"
                ),
            },
            False,
        ),
        Scheme(
            "sequence_anchor_path_transport_per_anchor",
            "negative_control",
            {
                **_split_anchor_blocks(
                    views["sequence"]["anchor_path_relative"], anchor_ids, prefix="pair_path_relative"
                ),
                **_split_anchor_blocks(
                    views["sequence"]["anchor_transport_path"], anchor_ids, prefix="pair_transport_path"
                ),
            },
            False,
        ),
        Scheme("sequence_wt_contact_plus_anchor_path", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_relative": views["sequence"]["anchor_path_relative"],
            "pair_transport_path": views["sequence"]["anchor_transport_path"],
        }, False),
        Scheme("permuted_wt_contact_plus_anchor_path_plus_pair_channel_rms", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_relative": views["permuted"]["anchor_path_relative"],
            "pair_transport_path": views["permuted"]["anchor_transport_path"],
            "pair_channel_rms": true["pair_channel_rms"],
        }, False),
        Scheme("sequence_wt_contact_plus_anchor_path_plus_pair_channel_rms", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_relative": views["sequence"]["anchor_path_relative"],
            "pair_transport_path": views["sequence"]["anchor_transport_path"],
            "pair_channel_rms": true["pair_channel_rms"],
        }, False),
        Scheme("sequence_anchor_path_transport_hybrid", "negative_control", {
            "pair_path_relative": views["sequence"]["anchor_path_relative"],
            "pair_transport_path": views["sequence"]["anchor_transport_path"],
            "pair_transport_contrast": views["sequence"]["anchor_transport_contrast"],
        }, False),
        Scheme("sequence_anchor_path_transport_minimal", "negative_control", {
            "pair_path_relative": views["sequence"]["anchor_path_relative"],
            "pair_transport_path": views["sequence"]["anchor_transport_path"],
        }, False),
        Scheme("permuted_anchor_path_triplet", "negative_control", {
            "pair_path_triplet": views["permuted"]["anchor_path_triplet"],
        }, False),
        Scheme("sequence_anchor_path_triplet", "negative_control", {
            "pair_path_triplet": views["sequence"]["anchor_path_triplet"],
        }, False),
        Scheme("permuted_wt_contact_plus_anchor_path_triplet", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_triplet": views["permuted"]["anchor_path_triplet"],
        }, False),
        Scheme("sequence_wt_contact_plus_anchor_path_triplet", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_triplet": views["sequence"]["anchor_path_triplet"],
        }, False),
        Scheme("permuted_path_scalar_invariants", "negative_control", {
            "pair_path_scalar_invariants": views["permuted"]["anchor_path_scalar_invariants"],
        }, False),
        Scheme("sequence_path_scalar_invariants", "negative_control", {
            "pair_path_scalar_invariants": views["sequence"]["anchor_path_scalar_invariants"],
        }, False),
        Scheme("pseudo_path_scalar_invariants", "negative_control", {
            "pair_path_scalar_invariants": pseudo_views["anchor_path_scalar_invariants"],
        }, False),
        Scheme("permuted_wt_contact_plus_path_scalar_invariants", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_scalar_invariants": views["permuted"]["anchor_path_scalar_invariants"],
        }, False),
        Scheme("sequence_wt_contact_plus_path_scalar_invariants", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_scalar_invariants": views["sequence"]["anchor_path_scalar_invariants"],
        }, False),
        Scheme("pseudo_wt_contact_plus_path_scalar_invariants", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_path_scalar_invariants": pseudo_views["anchor_path_scalar_invariants"],
        }, False),
        Scheme("permuted_graph_scattering_invariants", "negative_control", {
            "pair_graph_scattering": views["permuted"]["graph_scattering_invariants"],
        }, False),
        Scheme("sequence_graph_scattering_invariants", "negative_control", {
            "pair_graph_scattering": views["sequence"]["graph_scattering_invariants"],
        }, False),
        Scheme("pseudo_graph_scattering_invariants", "negative_control", {
            "pair_graph_scattering": pseudo_views["graph_scattering_invariants"],
        }, False),
        Scheme("permuted_wt_contact_plus_graph_scattering_invariants", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_graph_scattering": views["permuted"]["graph_scattering_invariants"],
        }, False),
        Scheme("sequence_wt_contact_plus_graph_scattering_invariants", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_graph_scattering": views["sequence"]["graph_scattering_invariants"],
        }, False),
        Scheme("pseudo_wt_contact_plus_graph_scattering_invariants", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_graph_scattering": pseudo_views["graph_scattering_invariants"],
        }, False),
        Scheme("pseudo_anchor_path_transport_hybrid", "negative_control", {
            "pair_path_relative": pseudo_views["anchor_path_relative"],
            "pair_transport_path": pseudo_views["anchor_transport_path"],
            "pair_transport_contrast": pseudo_views["anchor_transport_contrast"],
        }, False),
        Scheme("pseudo_anchor_path_transport_minimal", "negative_control", {
            "pair_path_relative": pseudo_views["anchor_path_relative"],
            "pair_transport_path": pseudo_views["anchor_transport_path"],
        }, False),
        Scheme("permuted_anchor_path_transport_wt_delta_hybrid", "negative_control", {
            "pair_delta_path_relative": views["permuted"]["anchor_path_relative"],
            "pair_delta_transport": views["permuted"]["anchor_transport_path"],
            "pair_wt_transport": views["permuted"]["anchor_transport_absolute_path"],
            "pair_wt_contrast": views["permuted"]["anchor_transport_absolute_contrast"],
        }, False),
        Scheme("permuted_anchor_path_transport_wt_normalized", "negative_control", {
            "pair_normalized_path_relative": views["permuted"]["anchor_path_normalized_relative"],
            "pair_normalized_transport_path": views["permuted"]["anchor_transport_normalized_path"],
        }, False),
        Scheme("permuted_anchor_path_transport_true_minus_sequence", "negative_control", {
            "pair_path_relative_permuted_minus_sequence": (
                views["permuted"]["anchor_path_relative"]
                - views["sequence"]["anchor_path_relative"]
            ),
            "pair_transport_path_permuted_minus_sequence": (
                views["permuted"]["anchor_transport_path"]
                - views["sequence"]["anchor_transport_path"]
            ),
        }, False),
        Scheme("permuted_anchor_shell_transport", "negative_control", {
            "pair_shell": views["permuted"]["anchor_shell"],
            "pair_route_contrast": views["permuted"]["anchor_shell_route_contrast"],
        }, False),
        Scheme("sequence_anchor_shell_transport", "negative_control", {
            "pair_shell": views["sequence"]["anchor_shell"],
            "pair_route_contrast": views["sequence"]["anchor_shell_route_contrast"],
        }, False),
        Scheme("permuted_anchor_path_transport_normalized_true_minus_sequence", "negative_control", {
            "pair_normalized_path_permuted_minus_sequence": (
                views["permuted"]["anchor_path_normalized_relative"]
                - views["sequence"]["anchor_path_normalized_relative"]
            ),
            "pair_normalized_transport_permuted_minus_sequence": (
                views["permuted"]["anchor_transport_normalized_path"]
                - views["sequence"]["anchor_transport_normalized_path"]
            ),
        }, False),
        Scheme("sequence_anchor_path_transport_wt_delta_hybrid", "negative_control", {
            "pair_delta_path_relative": views["sequence"]["anchor_path_relative"],
            "pair_delta_transport": views["sequence"]["anchor_transport_path"],
            "pair_wt_transport": views["sequence"]["anchor_transport_absolute_path"],
            "pair_wt_contrast": views["sequence"]["anchor_transport_absolute_contrast"],
        }, False),
        Scheme("sequence_anchor_path_transport_wt_normalized", "negative_control", {
            "pair_normalized_path_relative": views["sequence"]["anchor_path_normalized_relative"],
            "pair_normalized_transport_path": views["sequence"]["anchor_transport_normalized_path"],
        }, False),
        Scheme("pseudo_anchor_path_transport_wt_delta_hybrid", "negative_control", {
            "pair_delta_path_relative": pseudo_views["anchor_path_relative"],
            "pair_delta_transport": pseudo_views["anchor_transport_path"],
            "pair_wt_transport": pseudo_views["anchor_transport_absolute_path"],
            "pair_wt_contrast": pseudo_views["anchor_transport_absolute_contrast"],
        }, False),
        Scheme("pseudo_anchor_path_transport_wt_normalized", "negative_control", {
            "pair_normalized_path_relative": pseudo_views["anchor_path_normalized_relative"],
            "pair_normalized_transport_path": pseudo_views["anchor_transport_normalized_path"],
        }, False),
        Scheme("pseudo_anchor_path_subkernels", "negative_control", {
            "pair_corridor": pseudo_views["anchor_path_corridor"],
            "pair_relative": pseudo_views["anchor_path_relative"],
            "pair_difference": pseudo_views["anchor_path_difference"],
            "pair_geometry": pseudo_views["anchor_path_geometry"],
        }, False),
        Scheme("pseudo_direct_delta", "negative_control", {
            "pair_direct_delta": pseudo_direct,
        }, False),
        Scheme("pseudo_direct_wt_relation", "negative_control", {
            "pair_direct_wt_relation": pseudo_direct_wt_relation,
        }, False),
        Scheme("pseudo_direct_wt_relation_per_anchor", "negative_control", {
            **pseudo_direct_relation_per_anchor,
        }, False),
        Scheme("wt_contact_plus_pseudo_direct_delta", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_direct_delta": pseudo_direct,
        }, False),
        Scheme("wt_contact_plus_pseudo_direct_relation", "negative_control", {
            "pair_wt_contact": true["contact"],
            "pair_direct_wt_relation": pseudo_direct_wt_relation,
        }, False),
        Scheme("wt_contact_plus_pseudo_direct_relation_per_anchor", "negative_control", {
            "pair_wt_contact": true["contact"],
            **pseudo_direct_relation_per_anchor,
        }, False),
    ]
    metadata = {
        "active_anchors_zero_based": anchors.tolist(),
        "pseudo_anchors_zero_based": pseudo.tolist(),
        "graph_controls": ["permuted", "sequence", "pseudo_active"],
        "wt_pair_reconstruction": "pair_absolute_minus_pair_delta",
        "raw_dimensions": {
            scheme.name: {name: int(values.shape[1]) for name, values in scheme.blocks.items()}
            for scheme in schemes
        },
    }
    return schemes, metadata


def fit_reduced_blocks(
    scheme: Scheme,
    train: np.ndarray,
    test: np.ndarray,
    dimension: int,
    standardize: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    train_blocks: dict[str, np.ndarray] = {}
    test_blocks: dict[str, np.ndarray] = {}
    used: dict[str, int] = {}
    for name, values in scheme.blocks.items():
        usable = min(dimension, len(train) - 1, values.shape[1])
        projector = PCAProjector(usable, standardize=standardize).fit(values[train])
        train_blocks[name] = projector.transform(values[train])
        test_blocks[name] = projector.transform(values[test])
        used[name] = usable
    return train_blocks, test_blocks, used


def inner_splits(train: np.ndarray, positions: np.ndarray, mode: str, seed: int, folds: int):
    return [
        tuple(train[index] for index in split_indices(positions[train], seed + 100_000 + fold, 1.0 / folds, mode))
        for fold in range(folds)
    ]


def select_dimension(
    scheme: Scheme,
    esm: np.ndarray,
    llr: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    dimensions: tuple[int, ...],
    seed: int,
) -> tuple[int, float]:
    scores = {dimension: [] for dimension in dimensions}
    for fold_index, (left, right) in enumerate(folds):
        esm_dim = min(max(dimensions), len(left) - 1, esm.shape[1])
        esm_projector = prior.PCAProjector(esm_dim, standardize=True).fit(esm[left])
        left_esm = esm_projector.transform(esm[left])
        right_esm = esm_projector.transform(esm[right])
        for dimension in dimensions:
            left_pair, right_pair, _ = fit_reduced_blocks(scheme, left, right, dimension)
            model = ExactAdditiveMatern52GPR(optimizer_restarts=1, seed=seed + fold_index).fit(
                {"esm": left_esm, "llr": llr[left], **left_pair}, y[left]
            )
            prediction = model.predict({"esm": right_esm, "llr": llr[right], **right_pair})
            score = float(spearmanr(y[right], prediction).statistic)
            if np.isfinite(score):
                scores[dimension].append(score)
    means = {dimension: float(np.mean(values)) if values else -np.inf for dimension, values in scores.items()}
    selected = max(dimensions, key=lambda dimension: (means[dimension], -dimension))
    return selected, means[selected]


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
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=192)
    parser.add_argument("--seeds", default="610,611,612,613,614,615,616,617,618,619")
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--optimizer-restarts", type=int, default=2)
    parser.add_argument("--dimensions", default="8,16,32")
    parser.add_argument("--include", default="all")
    args = parser.parse_args()

    design = json.loads(args.design.read_text())
    sequence = read_fasta(args.reference_fasta)
    active = np.asarray(design["active_site"]["mature_positions_one_based"], dtype=np.int64)
    if [sequence[position - 1] for position in active] != design["active_site"]["expected_residues"]:
        raise ValueError("active-site mapping mismatch")
    variants, positions, y = read_variants(args.cohort)
    arrays = merge_af3_batches(args.af3_features)
    if arrays["mutant_mature"].astype(str).tolist() != variants:
        raise ValueError("AF3 feature order does not match cohort")
    if not np.array_equal(arrays["position_mature"].astype(int), positions):
        raise ValueError("AF3 positions do not match cohort")
    llr, esm = subset_esm(args.esm_features, args.benchmark_variants, variants)
    dimensions = parse_ints(args.dimensions)
    schemes, metadata = build_schemes(
        arrays,
        positions,
        active - 1,
        float(design["active_site"]["wt_contact_threshold"]),
    )
    if args.include != "all":
        wanted = set(args.include.split(","))
        schemes = [scheme for scheme in schemes if scheme.name in wanted]
    results: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    for split_mode in ("random_mutation", "held_out_position"):
        for seed in parse_ints(args.seeds):
            pool, test = split_indices(positions, seed, 0.20, split_mode)
            train = nested_training_indices(pool, args.train_size, seed + 10_000)
            folds = inner_splits(train, positions, split_mode, seed, args.inner_folds)
            esm_dimension, esm_inner = prior.select_esm_dimension(esm, llr, y, folds, dimensions, seed)
            esm_projector = prior.PCAProjector(min(esm_dimension, len(train) - 1, esm.shape[1]), standardize=True).fit(esm[train])
            train_esm = esm_projector.transform(esm[train])
            test_esm = esm_projector.transform(esm[test])
            overlap = float(np.mean(np.isin(positions[test], np.unique(positions[train]))))
            common = {
                "split_mode": split_mode,
                "seed": seed,
                "train_size": len(train),
                "test_size": len(test),
                "train_unique_positions": len(np.unique(positions[train])),
                "test_unique_positions": len(np.unique(positions[test])),
                "test_mutation_position_overlap_fraction": overlap,
                "selected_esm_dimension": train_esm.shape[1],
                "esm_inner_spearman": esm_inner,
            }
            baseline = ExactAdditiveMatern52GPR(optimizer_restarts=args.optimizer_restarts, seed=seed).fit(
                {"esm": train_esm, "llr": llr[train]}, y[train]
            )
            baseline_prediction, baseline_std = baseline.predict({"esm": test_esm, "llr": llr[test]}, return_std=True)
            baseline_metrics = regression_metrics(y[test], baseline_prediction, baseline_std)
            baseline_spearman = float(baseline_metrics["spearman"])
            results.append({**common, "scheme": "llr_plus_esm_baseline", "family": "baseline", "eligible_main": False,
                            "selected_pair_dimension": 0, "paired_spearman_gain": 0.0,
                            "pair_only_spearman": float("nan"), "gpr_parameters": json.dumps(baseline.optimization_result_, sort_keys=True), **baseline_metrics})
            for index, prediction, uncertainty in zip(test, baseline_prediction, baseline_std, strict=True):
                predictions.append({"split_mode": split_mode, "seed": seed, "scheme": "llr_plus_esm_baseline", "prediction_kind": "baseline", "mutant_mature": variants[index],
                                    "position_mature": int(positions[index]), "actual_fitness": float(y[index]), "predicted_fitness": float(prediction), "predicted_std": float(uncertainty)})

            for scheme in schemes:
                selected, inner_score = select_dimension(scheme, esm, llr, y, folds, dimensions, seed)
                train_pair, test_pair, used = fit_reduced_blocks(scheme, train, test, selected)
                model = ExactAdditiveMatern52GPR(optimizer_restarts=args.optimizer_restarts, seed=seed).fit(
                    {"esm": train_esm, "llr": llr[train], **train_pair}, y[train]
                )
                prediction, uncertainty = model.predict({"esm": test_esm, "llr": llr[test], **test_pair}, return_std=True)
                metrics = regression_metrics(y[test], prediction, uncertainty)
                pair_matrix_train = np.concatenate(list(train_pair.values()), axis=1)
                pair_matrix_test = np.concatenate(list(test_pair.values()), axis=1)
                pair_only = ExactMatern52GPR(optimizer_restarts=1, seed=seed).fit(pair_matrix_train, y[train])
                pair_only_prediction, pair_only_std = pair_only.predict(
                    pair_matrix_test, return_std=True
                )
                results.append({**common, "scheme": scheme.name, "family": scheme.family, "eligible_main": scheme.eligible_main,
                                "requested_pair_dimension": selected, "selected_pair_dimension": int(min(used.values())),
                                "effective_pair_dimension": int(pair_matrix_train.shape[1]), "pair_inner_spearman": inner_score,
                                "paired_spearman_gain": float(metrics["spearman"] - baseline_spearman),
                                "pair_only_spearman": float(spearmanr(y[test], pair_only_prediction).statistic),
                                "pair_block_names": json.dumps(sorted(scheme.blocks)),
                                "gpr_parameters": json.dumps(model.optimization_result_, sort_keys=True), **metrics})
                for index, value, spread in zip(test, prediction, uncertainty, strict=True):
                    predictions.append({"split_mode": split_mode, "seed": seed, "scheme": scheme.name, "prediction_kind": "fusion", "mutant_mature": variants[index],
                                        "position_mature": int(positions[index]), "actual_fitness": float(y[index]), "predicted_fitness": float(value), "predicted_std": float(spread)})
                for index, value, spread in zip(
                    test, pair_only_prediction, pair_only_std, strict=True
                ):
                    predictions.append({"split_mode": split_mode, "seed": seed, "scheme": scheme.name, "prediction_kind": "pair_only", "mutant_mature": variants[index],
                                        "position_mature": int(positions[index]), "actual_fitness": float(y[index]), "predicted_fitness": float(value), "predicted_std": float(spread)})
            print(json.dumps({"event": "outer_replicate_complete", "split_mode": split_mode, "seed": seed, "train_size": len(train), "schemes": len(schemes)}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        fields = sorted({key for row in results for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(results)
    with args.predictions.open("w", newline="") as handle:
        fields = sorted({key for row in predictions for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(predictions)

    grouped: dict[str, dict[str, dict[str, float | int]]] = {}
    for mode in ("random_mutation", "held_out_position"):
        grouped[mode] = {}
        for name in sorted({row["scheme"] for row in results if row["split_mode"] == mode}):
            rows = [row for row in results if row["split_mode"] == mode and row["scheme"] == name]
            gain = np.asarray([float(row["paired_spearman_gain"]) for row in rows])
            score = np.asarray([float(row["spearman"]) for row in rows])
            pair_only = np.asarray([float(row["pair_only_spearman"]) for row in rows])
            dims = np.asarray([float(row["selected_pair_dimension"]) for row in rows])
            se = float(np.nanstd(gain, ddof=1) / np.sqrt(len(gain))) if len(gain) > 1 else float("nan")
            grouped[mode][name] = {
                "mean_spearman": float(np.nanmean(score)),
                "std_spearman": float(np.nanstd(score)),
                "mean_paired_gain": float(np.nanmean(gain)),
                "paired_gain_ci95_low": float(np.nanmean(gain) - 1.96 * se),
                "paired_gain_ci95_high": float(np.nanmean(gain) + 1.96 * se),
                "positive_gain_fraction": float(np.mean(gain > 0)),
                "mean_pair_only_spearman": float(np.nanmean(pair_only)) if np.isfinite(pair_only).any() else float("nan"),
                "mean_selected_pair_dimension": float(np.nanmean(dims)),
                "replicates": len(rows),
            }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": "matchevo-pair-subkernels-320-1", "variant_count": len(variants), "train_size": args.train_size,
               "seeds": list(parse_ints(args.seeds)), "dimensions": list(dimensions), "evaluated_schemes": [scheme.name for scheme in schemes],
               "metadata": metadata, "summary": grouped}
    args.summary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
