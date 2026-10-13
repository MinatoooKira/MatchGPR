"""Mechanism-aware compression of mutation-centred AF3 pair representations.

The functions in this module are deliberately label-free.  They use only the
WT contact graph, audited functional anchors, and WT/mutant AF3 outputs.  This
lets the benchmark fit every supervised transformation strictly inside the
training fold while keeping the structural construction fixed and auditable.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path

from .active_pair_features import normalized_laplacian, symmetrized_contact


def _validate_pair_arrays(
    row_absolute: np.ndarray,
    column_absolute: np.ndarray,
    row_delta: np.ndarray,
    column_delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = tuple(
        np.asarray(values, dtype=np.float64)
        for values in (row_absolute, column_absolute, row_delta, column_delta)
    )
    if any(values.ndim != 3 for values in arrays):
        raise ValueError("pair arrays must have shape [N,L,C]")
    if len({values.shape for values in arrays}) != 1:
        raise ValueError("pair arrays must have equal shapes")
    return arrays


def pair_perturbation_field(
    row_absolute: np.ndarray,
    column_absolute: np.ndarray,
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return channel-rotation-invariant WT-to-mutant pair perturbations.

    For the row and column directions separately, the field contains the RMS
    delta, relative RMS delta, cosine displacement, signed radial displacement,
    and the orthogonal displacement.  Symmetric and antisymmetric delta RMS
    values retain directional information without exposing all 128 channels to
    the small-sample regressor.
    """
    row_abs, col_abs, row_delta, col_delta = _validate_pair_arrays(
        row_absolute, column_absolute, row_delta, column_delta
    )
    row_wt = row_abs - row_delta
    col_wt = col_abs - col_delta
    channel_count = row_abs.shape[-1]
    root_channels = np.sqrt(float(channel_count))

    outputs: list[np.ndarray] = []
    labels: list[str] = []
    for name, absolute, delta, wt in (
        ("row", row_abs, row_delta, row_wt),
        ("column", col_abs, col_delta, col_wt),
    ):
        delta_norm = np.linalg.norm(delta, axis=-1)
        wt_norm = np.linalg.norm(wt, axis=-1)
        absolute_norm = np.linalg.norm(absolute, axis=-1)
        delta_rms = delta_norm / root_channels
        wt_rms = wt_norm / root_channels
        relative_rms = delta_rms / np.maximum(wt_rms, epsilon)
        cosine = np.sum(absolute * wt, axis=-1) / np.maximum(
            absolute_norm * wt_norm, epsilon
        )
        cosine_displacement = 1.0 - np.clip(cosine, -1.0, 1.0)
        radial_rms = (
            np.sum(delta * wt, axis=-1)
            / np.maximum(wt_norm, epsilon)
            / root_channels
        )
        orthogonal_rms = np.sqrt(
            np.maximum(delta_rms**2 - radial_rms**2, 0.0)
        )
        outputs.extend(
            [delta_rms, relative_rms, cosine_displacement, radial_rms, orthogonal_rms]
        )
        labels.extend(
            [
                f"{name}_delta_rms",
                f"{name}_relative_delta_rms",
                f"{name}_cosine_displacement",
                f"{name}_radial_delta_rms",
                f"{name}_orthogonal_delta_rms",
            ]
        )

    symmetric_delta = (row_delta + col_delta) / 2.0
    antisymmetric_delta = (row_delta - col_delta) / 2.0
    outputs.extend(
        [
            np.sqrt(np.mean(symmetric_delta**2, axis=-1)),
            np.sqrt(np.mean(antisymmetric_delta**2, axis=-1)),
        ]
    )
    labels.extend(["symmetric_delta_rms", "antisymmetric_delta_rms"])
    return np.stack(outputs, axis=-1), tuple(labels)


def physical_perturbation_field(
    arrays: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return residue-resolved AF3 output changes and sample uncertainty."""
    outputs: list[np.ndarray] = []
    labels: list[str] = []
    for quantity in ("contact", "distance", "pae"):
        row_delta = np.asarray(arrays[f"{quantity}_row_delta"], dtype=np.float64)
        col_delta = np.asarray(arrays[f"{quantity}_column_delta"], dtype=np.float64)
        row_std = np.asarray(arrays[f"{quantity}_row_sample_std"], dtype=np.float64)
        col_std = np.asarray(arrays[f"{quantity}_column_sample_std"], dtype=np.float64)
        outputs.extend(
            [
                (row_delta + col_delta) / 2.0,
                (row_delta - col_delta) / 2.0,
                (row_std + col_std) / 2.0,
            ]
        )
        labels.extend(
            [
                f"{quantity}_delta_symmetric",
                f"{quantity}_delta_antisymmetric",
                f"{quantity}_sample_std",
            ]
        )
    return np.stack(outputs, axis=-1), tuple(labels)


def graph_heat_kernels(
    contact: np.ndarray, times: tuple[float, ...]
) -> np.ndarray:
    """Return exp(-tL) for the WT normalized contact-graph Laplacian."""
    laplacian = normalized_laplacian(contact)
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    kernels = []
    for time in times:
        if time <= 0.0:
            raise ValueError("heat-kernel times must be positive")
        kernel = (eigenvectors * np.exp(-time * eigenvalues)[None, :]) @ eigenvectors.T
        kernel = np.clip(kernel, 0.0, None)
        kernel /= np.maximum(kernel.sum(axis=1, keepdims=True), 1e-12)
        kernels.append(kernel)
    return np.stack(kernels)


def graph_hop_distances(contact: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """All-pairs hop distances on a thresholded, symmetrized WT graph."""
    graph = symmetrized_contact(contact)
    adjacency = (graph >= threshold).astype(np.float64)
    # Sequential neighbours make the graph robust to a locally low AF3 contact
    # probability without introducing any mutation or fitness information.
    indices = np.arange(len(graph) - 1)
    adjacency[indices, indices + 1] = 1.0
    adjacency[indices + 1, indices] = 1.0
    distances = shortest_path(adjacency, directed=False, unweighted=True)
    if not np.isfinite(distances).all():
        raise ValueError("WT contact graph remains disconnected")
    return np.asarray(distances, dtype=np.float64)


def graph_scattering_invariants(
    row_absolute: np.ndarray,
    column_absolute: np.ndarray,
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    contact: np.ndarray,
    positions_one_based: np.ndarray,
    anchors_zero_based: np.ndarray,
    threshold: float = 0.5,
    diffusion_steps: tuple[int, ...] = (1, 2, 4),
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Multiscale graph scattering of the channel-invariant Pair field.

    Pairformer channels do not have individually calibrated physical meanings,
    so this representation first converts each mutation row/column into the 12
    orthogonal-channel-rotation-invariant fields returned by
    :func:`pair_perturbation_field`.  A lazy normalized random walk on the
    label-free WT contact graph then supplies dyadic diffusion wavelets.  The
    zeroth-order field, first-order absolute wavelet responses, and all ordered
    second-order responses are pooled globally, at the mutation, at each
    audited functional anchor, and over their union.

    The construction keeps the full spatial perturbation field rather than a
    single shortest path.  It uses no fitness labels or amino-acid descriptor,
    and is exactly invariant to a shared orthogonal rotation of Pair channels.
    """
    row_abs, col_abs, row_delta, col_delta = _validate_pair_arrays(
        row_absolute, column_absolute, row_delta, column_delta
    )
    sample_count, length, _ = row_abs.shape
    graph = symmetrized_contact(contact)
    if graph.shape != (length, length):
        raise ValueError("contact graph and Pair residue axes do not match")
    positions = np.asarray(positions_one_based, dtype=np.int64) - 1
    anchors = np.asarray(anchors_zero_based, dtype=np.int64)
    if positions.shape != (sample_count,) or np.any(positions < 0) or np.any(positions >= length):
        raise ValueError("invalid mutation positions")
    if len(anchors) < 1 or np.any(anchors < 0) or np.any(anchors >= length):
        raise ValueError("invalid functional anchors")
    steps = tuple(int(value) for value in diffusion_steps)
    if not steps or any(value < 1 for value in steps) or tuple(sorted(set(steps))) != steps:
        raise ValueError("diffusion steps must be unique increasing positive integers")

    adjacency = np.where(graph >= threshold, graph, 0.0)
    np.fill_diagonal(adjacency, 0.0)
    sequential = np.arange(length - 1)
    adjacency[sequential, sequential + 1] = np.maximum(
        adjacency[sequential, sequential + 1], 1.0
    )
    adjacency[sequential + 1, sequential] = adjacency[sequential, sequential + 1]
    degree = adjacency.sum(axis=1)
    if np.any(degree <= 0.0):
        raise ValueError("contact graph contains isolated residues")
    inverse_root = 1.0 / np.sqrt(degree)
    normalized = inverse_root[:, None] * adjacency * inverse_root[None, :]
    transition = 0.5 * (np.eye(length) + normalized)

    powers: dict[int, np.ndarray] = {0: np.eye(length)}
    current = np.eye(length)
    for step in range(1, max(steps) + 1):
        current = current @ transition
        if step in steps:
            powers[step] = current.copy()
    bands: list[np.ndarray] = []
    previous = powers[0]
    for step in steps:
        bands.append(previous - powers[step])
        previous = powers[step]

    field, field_labels = pair_perturbation_field(
        row_abs, col_abs, row_delta, col_delta
    )
    # Signed log compression prevents a few high relative-RMS cells from
    # dominating the fold-local standardization while preserving zero and sign.
    field = np.sign(field) * np.log1p(np.abs(field))

    anchor_weights = powers[steps[min(1, len(steps) - 1)]][anchors]
    anchor_weights = np.clip(anchor_weights, 0.0, None)
    anchor_weights /= np.maximum(anchor_weights.sum(axis=1, keepdims=True), 1e-12)
    mutation_weights = powers[steps[min(1, len(steps) - 1)]][positions]
    mutation_weights = np.clip(mutation_weights, 0.0, None)
    mutation_weights /= np.maximum(mutation_weights.sum(axis=1, keepdims=True), 1e-12)
    active_weights = anchor_weights.mean(axis=0)
    active_weights /= np.maximum(active_weights.sum(), 1e-12)

    pool_names = (
        "global_mean",
        "global_rms",
        "mutation_diffusion",
        *(f"anchor_{int(anchor) + 1:03d}" for anchor in anchors),
        "active_union",
    )

    def apply_filter(signal: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        flattened = signal.transpose(0, 2, 1).reshape(-1, length)
        transformed = flattened @ matrix
        return transformed.reshape(sample_count, signal.shape[2], length).transpose(0, 2, 1)

    def pool(signal: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
        global_mean = signal.mean(axis=1)
        global_rms = np.sqrt(np.mean(signal**2, axis=1))
        mutation_mean = np.einsum("nl,nlf->nf", mutation_weights, signal, optimize=True)
        anchor_mean = np.einsum("al,nlf->naf", anchor_weights, signal, optimize=True)
        active_mean = np.einsum("l,nlf->nf", active_weights, signal, optimize=True)
        values = np.concatenate(
            [
                global_mean,
                global_rms,
                mutation_mean,
                anchor_mean.reshape(sample_count, -1),
                active_mean,
            ],
            axis=1,
        )
        labels = [
            f"{prefix}_{pool_name}_{field_name}"
            for pool_name in pool_names
            for field_name in field_labels
        ]
        return values, labels

    outputs: list[np.ndarray] = []
    labels: list[str] = []
    values, names = pool(field, "order0")
    outputs.append(values)
    labels.extend(names)
    first_order: list[np.ndarray] = []
    for index, (step, band) in enumerate(zip(steps, bands, strict=True)):
        response = np.abs(apply_filter(field, band))
        first_order.append(response)
        values, names = pool(response, f"order1_step{step}")
        outputs.append(values)
        labels.extend(names)
        for later_index in range(index + 1, len(bands)):
            later_step = steps[later_index]
            second = np.abs(apply_filter(response, bands[later_index]))
            values, names = pool(
                second, f"order2_step{step}_step{later_step}"
            )
            outputs.append(values)
            labels.extend(names)
    result = np.concatenate(outputs, axis=1)
    if result.shape[1] != len(labels) or not np.all(np.isfinite(result)):
        raise ValueError("invalid graph-scattering Pair features")
    return result, tuple(labels)


def _normalize_dynamic_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    if weights.ndim != 3:
        raise ValueError("dynamic weights must have shape [N,K,L]")
    totals = weights.sum(axis=2, keepdims=True)
    if np.any(totals <= 1e-12):
        raise ValueError("every dynamic weight vector must have positive mass")
    return weights / totals


def mutation_contact_weights(
    contact: np.ndarray,
    positions_one_based: np.ndarray,
    top_k: int | None = None,
) -> np.ndarray:
    """Return one mutation-centred contact weight vector per variant."""
    graph = symmetrized_contact(contact)
    positions = np.asarray(positions_one_based, dtype=np.int64) - 1
    result = []
    for position in positions:
        weights = graph[position].copy()
        weights[position] = 0.0
        if top_k is not None and top_k < len(weights):
            keep = np.argpartition(weights, -top_k)[-top_k:]
            mask = np.zeros(len(weights), dtype=bool)
            mask[keep] = True
            weights[~mask] = 0.0
        if weights.sum() <= 1e-12:
            weights[:] = 1.0
            weights[position] = 0.0
        result.append(weights)
    return _normalize_dynamic_weights(np.asarray(result)[:, None, :])[:, 0, :]


def functional_path_weights(
    contact: np.ndarray,
    positions_one_based: np.ndarray,
    anchors_zero_based: np.ndarray,
    threshold: float = 0.5,
    heat_times: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    corridor_betas: tuple[float, ...] = (0.75, 1.5, 3.0),
) -> tuple[np.ndarray, tuple[str, ...], dict[str, np.ndarray]]:
    """Build mutation-conditioned multiscale and mutation-to-function weights.

    The bridge heat profiles are products of heat diffused from the mutation
    and from the active-site anchors.  Corridor profiles use shortest-path
    slack d(m,j)+d(j,A)-d(m,A), so residues lying on a shortest functional path
    receive the largest weight.  Three progress segments preserve whether a
    response occurs near the mutation, in the bridge, or near the active site.
    """
    graph = symmetrized_contact(contact)
    positions = np.asarray(positions_one_based, dtype=np.int64) - 1
    anchors = np.unique(np.asarray(anchors_zero_based, dtype=np.int64))
    if np.any(positions < 0) or np.any(positions >= len(graph)):
        raise ValueError("invalid mutation positions")
    if len(anchors) == 0 or np.any(anchors < 0) or np.any(anchors >= len(graph)):
        raise ValueError("invalid functional anchors")

    heat = graph_heat_kernels(graph, heat_times)
    active_heat = heat[:, anchors, :].mean(axis=1)
    distances = graph_hop_distances(graph, threshold)
    distance_to_active = distances[:, anchors].min(axis=1)

    all_weights: list[np.ndarray] = []
    nearest_anchor = np.empty(len(positions), dtype=np.int64)
    mutation_to_active_distance = np.empty(len(positions), dtype=np.float64)
    path_slack = np.empty((len(positions), len(graph)), dtype=np.float64)
    labels = ["global"]
    all_weights.append(np.ones((len(positions), len(graph)), dtype=np.float64))

    direct_contact = mutation_contact_weights(graph, positions + 1)
    all_weights.append(direct_contact)
    labels.append("mutation_contact")

    for time_index, time in enumerate(heat_times):
        mutation_profiles = heat[time_index, positions, :]
        all_weights.append(mutation_profiles)
        labels.append(f"mutation_heat_t{time:g}")
        bridge = mutation_profiles * active_heat[time_index][None, :]
        bridge += 1e-12 * mutation_profiles
        all_weights.append(bridge)
        labels.append(f"functional_bridge_heat_t{time:g}")

    for sample_index, position in enumerate(positions):
        anchor_distances = distances[position, anchors]
        selected_anchor = anchors[int(np.argmin(anchor_distances))]
        nearest_anchor[sample_index] = selected_anchor
        total_distance = distances[position, selected_anchor]
        mutation_to_active_distance[sample_index] = total_distance
        path_slack[sample_index] = (
            distances[position] + distances[:, selected_anchor] - total_distance
        )

    distance_from_mutation = distances[positions]
    for beta in corridor_betas:
        corridor = np.exp(-beta * path_slack) * np.exp(
            -0.12 * (distance_from_mutation + distance_to_active[None, :])
        )
        all_weights.append(corridor)
        labels.append(f"geodesic_corridor_beta{beta:g}")

    denominator = np.maximum(mutation_to_active_distance[:, None], 1.0)
    progress = distance_from_mutation / denominator
    near_path = np.exp(-2.0 * path_slack)
    segments = (
        ("path_mutation_third", progress < 1.0 / 3.0),
        (
            "path_middle_third",
            (progress >= 1.0 / 3.0) & (progress <= 2.0 / 3.0),
        ),
        ("path_active_third", progress > 2.0 / 3.0),
    )
    for label, mask in segments:
        weights = near_path * mask
        empty = weights.sum(axis=1) <= 1e-12
        weights[empty] = near_path[empty]
        all_weights.append(weights)
        labels.append(label)

    stacked = np.stack(all_weights, axis=1)
    metadata = {
        "nearest_anchor_zero_based": nearest_anchor,
        "mutation_to_active_hops": mutation_to_active_distance,
        "path_slack": path_slack,
        "distance_to_active_hops": distance_to_active,
    }
    return _normalize_dynamic_weights(stacked), tuple(labels), metadata


def dynamic_pool_field(
    field: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Pool a residue-resolved scalar field with mean, SD, and mean magnitude."""
    field = np.asarray(field, dtype=np.float64)
    weights = _normalize_dynamic_weights(weights)
    if field.ndim != 3 or field.shape[:2] != (weights.shape[0], weights.shape[2]):
        raise ValueError("field [N,L,F] and weights [N,K,L] do not match")
    mean = np.einsum("nkl,nlf->nkf", weights, field, optimize=True)
    second = np.einsum("nkl,nlf->nkf", weights, field**2, optimize=True)
    std = np.sqrt(np.maximum(second - mean**2, 0.0))
    mean_abs = np.einsum("nkl,nlf->nkf", weights, np.abs(field), optimize=True)
    return np.concatenate(
        [mean.reshape(len(field), -1), std.reshape(len(field), -1), mean_abs.reshape(len(field), -1)],
        axis=1,
    )


def dynamic_pool_pair_channels(
    row: np.ndarray,
    column: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Pool directional pair channels over sample-specific structural regions."""
    row = np.asarray(row, dtype=np.float64)
    column = np.asarray(column, dtype=np.float64)
    weights = _normalize_dynamic_weights(weights)
    if row.shape != column.shape or row.ndim != 3:
        raise ValueError("pair channels must have equal [N,L,C] shapes")
    if row.shape[:2] != (weights.shape[0], weights.shape[2]):
        raise ValueError("pair channels and dynamic weights do not match")
    views = ((row + column) / 2.0, (row - column) / 2.0)
    outputs = []
    for view in views:
        mean = np.einsum("nkl,nlc->nkc", weights, view, optimize=True)
        second = np.einsum("nkl,nlc->nkc", weights, view**2, optimize=True)
        std = np.sqrt(np.maximum(second - mean**2, 0.0))
        outputs.extend([mean.reshape(len(view), -1), std.reshape(len(view), -1)])
    return np.concatenate(outputs, axis=1)


def role_gram_pair_features(
    row_delta: np.ndarray,
    column_delta: np.ndarray,
    weights: np.ndarray,
    *,
    row_wt: np.ndarray | None = None,
    column_wt: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Encode relations among structural roles in Pair-channel space.

    Each structural role is a label-free residue weighting (for example a
    mutation diffusion, one catalytic-anchor diffusion, or a functional-path
    segment).  The weighted symmetric and antisymmetric Pair-delta vectors are
    compared through channel inner products.  Their Gram entries are exactly
    invariant to a shared orthogonal rotation of the Pairformer channel axis,
    while retaining whether two structural roles perturb the same latent
    channel directions.  This is information that scalar channel norms and
    graph scattering discard.

    If WT row/column views are supplied, matching delta-to-WT role cross-Gram
    matrices are appended.  No fitness label or amino-acid descriptor enters
    the construction.
    """
    row_delta = np.asarray(row_delta, dtype=np.float64)
    column_delta = np.asarray(column_delta, dtype=np.float64)
    weights = _normalize_dynamic_weights(weights)
    if row_delta.shape != column_delta.shape or row_delta.ndim != 3:
        raise ValueError("Pair deltas must have equal [N,L,C] shapes")
    if row_delta.shape[:2] != (weights.shape[0], weights.shape[2]):
        raise ValueError("Pair deltas and structural-role weights do not match")
    if (row_wt is None) != (column_wt is None):
        raise ValueError("WT row and column views must be supplied together")

    role_count = weights.shape[1]
    channel_count = row_delta.shape[2]
    upper = np.triu_indices(role_count)

    def pool(row: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        symmetric = (row + column) / 2.0
        antisymmetric = (row - column) / 2.0
        return (
            np.einsum("nrl,nlc->nrc", weights, symmetric, optimize=True),
            np.einsum("nrl,nlc->nrc", weights, antisymmetric, optimize=True),
        )

    def gram(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.einsum("nrc,nsc->nrs", left, right, optimize=True) / float(
            channel_count
        )

    delta_symmetric, delta_antisymmetric = pool(row_delta, column_delta)
    delta_symmetric_gram = gram(delta_symmetric, delta_symmetric)
    delta_antisymmetric_gram = gram(delta_antisymmetric, delta_antisymmetric)
    delta_cross_gram = gram(delta_symmetric, delta_antisymmetric)
    outputs = [
        delta_symmetric_gram[:, upper[0], upper[1]],
        delta_antisymmetric_gram[:, upper[0], upper[1]],
        delta_cross_gram.reshape(len(row_delta), -1),
    ]
    labels = [
        *(f"delta_symmetric_gram_r{left:02d}_r{right:02d}" for left, right in zip(*upper)),
        *(f"delta_antisymmetric_gram_r{left:02d}_r{right:02d}" for left, right in zip(*upper)),
        *(
            f"delta_sym_anti_cross_r{left:02d}_r{right:02d}"
            for left in range(role_count)
            for right in range(role_count)
        ),
    ]

    if row_wt is not None and column_wt is not None:
        row_wt = np.asarray(row_wt, dtype=np.float64)
        column_wt = np.asarray(column_wt, dtype=np.float64)
        if row_wt.shape != row_delta.shape or column_wt.shape != row_delta.shape:
            raise ValueError("WT Pair views must match Pair-delta shapes")
        wt_symmetric, wt_antisymmetric = pool(row_wt, column_wt)
        outputs.extend(
            [
                gram(delta_symmetric, wt_symmetric).reshape(len(row_delta), -1),
                gram(delta_antisymmetric, wt_antisymmetric).reshape(len(row_delta), -1),
            ]
        )
        labels.extend(
            f"delta_wt_symmetric_cross_r{left:02d}_r{right:02d}"
            for left in range(role_count)
            for right in range(role_count)
        )
        labels.extend(
            f"delta_wt_antisymmetric_cross_r{left:02d}_r{right:02d}"
            for left in range(role_count)
            for right in range(role_count)
        )

    result = np.concatenate(outputs, axis=1)
    if result.shape[1] != len(labels) or not np.isfinite(result).all():
        raise ValueError("invalid role-Gram Pair features")
    return result, tuple(labels)


def graph_position_descriptors(
    contact: np.ndarray,
    positions_one_based: np.ndarray,
    anchors_zero_based: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Compact WT graph context retained outside normalized spatial pooling."""
    graph = symmetrized_contact(contact)
    positions = np.asarray(positions_one_based, dtype=np.int64) - 1
    distances = graph_hop_distances(graph, threshold)
    anchors = np.asarray(anchors_zero_based, dtype=np.int64)
    degree = (graph >= threshold).sum(axis=1).astype(np.float64)
    strength = graph.sum(axis=1)
    probabilities = graph / np.maximum(strength[:, None], 1e-12)
    entropy = -np.sum(
        np.where(probabilities > 0.0, probabilities * np.log(probabilities + 1e-12), 0.0),
        axis=1,
    )
    effective_neighbours = np.exp(entropy)
    active_distance = distances[:, anchors].min(axis=1)
    return np.column_stack(
        [
            degree[positions],
            strength[positions],
            effective_neighbours[positions],
            active_distance[positions],
        ]
    )


def permute_contact_graph(contact: np.ndarray, seed: int = 271828) -> np.ndarray:
    """Deterministic topology negative control preserving the matrix spectrum."""
    graph = symmetrized_contact(contact)
    permutation = np.random.default_rng(seed).permutation(len(graph))
    return graph[np.ix_(permutation, permutation)]


def sequence_distance_contact(length: int, scale: float = 8.0) -> np.ndarray:
    """Sequence-local pseudo contact graph used as a non-3D negative control."""
    indices = np.arange(length)
    graph = np.exp(-np.abs(indices[:, None] - indices[None, :]) / scale)
    np.fill_diagonal(graph, 0.0)
    return graph
