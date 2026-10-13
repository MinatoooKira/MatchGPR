#!/usr/bin/env python3
"""V49: preserve directional AF3 Pair row/column responses in WT heat pools.

Only Pair tensors and the frozen WT contact graph are loaded from AF3 feature
archives. The established V18 nested evaluator handles fold-local PCA, target
ranking, GPR fitting, and outer-test scoring.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_embeddings_v18 as engine
import benchmark_pair_graph_scattering_v14 as v14
import benchmark_pair_role_gram_v15 as v15
from matchevo.active_pair_features import degree_matched_background, graph_hop_sets
from matchevo.pair_features import contact_pool_pair_features
from matchevo.pair_research_features import (
    graph_heat_kernels,
    graph_scattering_invariants,
    permute_contact_graph,
    sequence_distance_contact,
)

WT_BASIS_PATH = ROOT / "artifacts/features/full_pair_v5/wt_channel_basis_64.npz"
WT_BASIS_SHA256 = "6d62ca7be2d1d525e5fcc1606a2847f4b50b2fe542ad33ce57db155572f56ccb"
HEAT_TIMES = (0.5, 2.0, 8.0)
PAIR_ARCHIVE_KEYS = (
    "mutant_mature",
    "position_mature",
    "pair_row_absolute",
    "pair_column_absolute",
    "pair_row_delta",
    "pair_column_delta",
    "wt_contact_mean",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge_pair_only_af3_batches(directory: Path) -> dict[str, np.ndarray]:
    """Read only AF3 Pair tensors, WT Pair contact topology, and row IDs."""
    paths = sorted(directory.rglob("features.npz"))
    if not paths:
        raise ValueError(f"no AF3 feature batches below {directory}")
    per_variant: dict[str, list[np.ndarray]] = {}
    references: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(set(PAIR_ARCHIVE_KEYS).difference(data.files))
            if missing:
                raise ValueError(f"{path} lacks required Pair-only keys: {missing}")
            rows = len(data["mutant_mature"])
            for name in PAIR_ARCHIVE_KEYS:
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


def _project(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return np.einsum("nlc,ck->nlk", values, basis, optimize=True)


def _pool(values: np.ndarray, kernels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Pool [N,L,C] fields at centers and heat scales to [N,center,time,C]."""
    output = []
    for center in centers:
        weights = kernels[:, int(center), :]
        output.append(np.einsum("ts,nsc->ntc", weights, values, optimize=True))
    return np.stack(output, axis=1)


def _sample_center_pool(
    values: np.ndarray, kernels: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    pooled = [
        _pool(values[i : i + 1], kernels, centers[i : i + 1])[0, 0]
        for i in range(len(centers))
    ]
    return np.stack(pooled)


def build_registry(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if _sha256(WT_BASIS_PATH) != WT_BASIS_SHA256:
        raise ValueError("WT Pair channel-basis hash mismatch")

    contact = np.asarray(arrays["wt_contact_mean"], dtype=np.float64)
    row_abs = np.asarray(arrays["pair_row_absolute"], dtype=np.float64)
    col_abs = np.asarray(arrays["pair_column_absolute"], dtype=np.float64)
    row_delta = np.asarray(arrays["pair_row_delta"], dtype=np.float64)
    col_delta = np.asarray(arrays["pair_column_delta"], dtype=np.float64)
    positions = np.asarray(positions, dtype=np.int64)
    anchors = np.asarray(anchors, dtype=np.int64)
    count = len(positions)

    registry: dict[str, np.ndarray] = {}
    registry["wt_contact"] = np.concatenate(
        [
            contact_pool_pair_features(row_abs, col_abs, contact, positions),
            contact_pool_pair_features(row_delta, col_delta, contact, positions),
        ],
        axis=1,
    )

    sequence_graph = sequence_distance_contact(len(contact))
    scatter, _ = graph_scattering_invariants(
        row_abs,
        col_abs,
        row_delta,
        col_delta,
        sequence_graph,
        positions,
        anchors,
        threshold=threshold,
    )
    registry["scatter_sequence"] = scatter

    pseudo = degree_matched_background(
        contact,
        anchors,
        graph_hop_sets(contact, anchors, threshold)["extended2"],
        threshold,
    )
    graph_specs = {
        "true": (contact, anchors),
        "permuted": (permute_contact_graph(contact), anchors),
        "sequence": (sequence_graph, anchors),
        "pseudo": (contact, pseudo),
    }
    role_views = {
        name: v15.role_gram_blocks(
            arrays, graph, positions, role_anchors, threshold
        )
        for name, (graph, role_anchors) in graph_specs.items()
    }
    common = np.mean(
        np.stack([role_views[name]["delta_wt"] for name in graph_specs], axis=0),
        axis=0,
    )
    registry["role_sequence_delta_wt"] = role_views["sequence"]["delta_wt"] - common

    basis = np.load(WT_BASIS_PATH, allow_pickle=False)["basis"].astype(np.float64)[:, :16]
    row_abs_projected = _project(row_abs, basis)
    col_abs_projected = _project(col_abs, basis)
    row_delta_projected = _project(row_delta, basis)
    col_delta_projected = _project(col_delta, basis)
    kernels = graph_heat_kernels(contact, HEAT_TIMES)
    positions_zero = positions - 1

    row_mutation_delta = _sample_center_pool(row_delta_projected, kernels, positions_zero)
    col_mutation_delta = _sample_center_pool(col_delta_projected, kernels, positions_zero)
    row_mutation_abs = _sample_center_pool(row_abs_projected, kernels, positions_zero)
    col_mutation_abs = _sample_center_pool(col_abs_projected, kernels, positions_zero)

    row_anchor_delta = _pool(row_delta_projected, kernels, anchors)
    col_anchor_delta = _pool(col_delta_projected, kernels, anchors)
    row_anchor_abs = _pool(row_abs_projected, kernels, anchors)
    col_anchor_abs = _pool(col_abs_projected, kernels, anchors)

    registry["heat_mutation_directional_delta"] = np.concatenate(
        [row_mutation_delta.reshape(count, -1), col_mutation_delta.reshape(count, -1)],
        axis=1,
    )
    registry["heat_anchor_directional_delta"] = np.concatenate(
        [row_anchor_delta.reshape(count, -1), col_anchor_delta.reshape(count, -1)],
        axis=1,
    )
    repeated_row_mutation_delta = np.tile(row_mutation_delta.reshape(count, -1), (1, len(anchors)))
    repeated_col_mutation_delta = np.tile(col_mutation_delta.reshape(count, -1), (1, len(anchors)))
    row_anchor_delta_flat = row_anchor_delta.reshape(count, -1)
    col_anchor_delta_flat = col_anchor_delta.reshape(count, -1)
    registry["heat_anchor_minus_mutation_directional_delta"] = np.concatenate(
        [
            row_anchor_delta_flat - repeated_row_mutation_delta,
            col_anchor_delta_flat - repeated_col_mutation_delta,
        ],
        axis=1,
    )

    symmetric_abs = (row_anchor_abs + col_anchor_abs) / 2.0
    symmetric_delta = (row_anchor_delta + col_anchor_delta) / 2.0
    registry["heat_anchor_symmetric_absdelta"] = np.concatenate(
        [symmetric_abs.reshape(count, -1), symmetric_delta.reshape(count, -1)],
        axis=1,
    )
    registry["heat_anchor_directional_absdelta"] = np.concatenate(
        [
            row_anchor_abs.reshape(count, -1),
            col_anchor_abs.reshape(count, -1),
            row_anchor_delta_flat,
            col_anchor_delta_flat,
        ],
        axis=1,
    )
    row_abs_flat = row_anchor_abs.reshape(count, -1)
    col_abs_flat = col_anchor_abs.reshape(count, -1)
    repeated_row_mutation_abs = np.tile(row_mutation_abs.reshape(count, -1), (1, len(anchors)))
    repeated_col_mutation_abs = np.tile(col_mutation_abs.reshape(count, -1), (1, len(anchors)))
    registry["heat_anchor_minus_mutation_directional_absdelta"] = np.concatenate(
        [
            row_abs_flat - repeated_row_mutation_abs,
            col_abs_flat - repeated_col_mutation_abs,
            row_anchor_delta_flat - repeated_row_mutation_delta,
            col_anchor_delta_flat - repeated_col_mutation_delta,
        ],
        axis=1,
    )

    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != count or not np.isfinite(values).all():
            raise ValueError(f"invalid Pair-only V49 feature block {name}: {values.shape}")
        registry[name] = values

    metadata = {
        "active_anchors_zero_based": anchors.tolist(),
        "pseudo_anchors_zero_based": pseudo.tolist(),
        "forbidden_inputs_absent": True,
        "archive_fields_loaded": list(PAIR_ARCHIVE_KEYS),
        "pair_directionality": "row and column Pair tensors remain separate through heat pooling",
        "heat_times": list(HEAT_TIMES),
        "channel_basis_sha256": WT_BASIS_SHA256,
        "channel_basis_components": 16,
        "raw_dimensions": {name: int(values.shape[1]) for name, values in registry.items()},
    }
    return registry, metadata


def main() -> int:
    v14.merge_af3_batches = merge_pair_only_af3_batches
    engine.build_registry = build_registry
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
