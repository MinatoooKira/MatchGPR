#!/usr/bin/env python3
"""V64: channel-invariant row/column cross-Gram Pair features."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_directional_heat_v49 as pair_loader
import benchmark_pair_only_embeddings_v18 as engine
import benchmark_pair_graph_scattering_v14 as v14
from matchevo.pair_research_features import graph_heat_kernels
from matchevo.active_pair_features import symmetrized_contact


HEAT_TIMES = (0.5, 2.0, 8.0)
FIELD_NAMES = ("row_absolute", "column_absolute", "row_delta", "column_delta")
PAIR_INDICES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
EPSILON = 1e-8


def direction_coupling_field(projected: tuple[np.ndarray, ...]) -> np.ndarray:
    if len(projected) != 4 or len({value.shape for value in projected}) != 1:
        raise ValueError("V64 requires four identically-shaped projected Pair fields")
    fields = [np.asarray(value, dtype=np.float64) for value in projected]
    diagonals = [np.sqrt(np.mean(value * value, axis=-1)) for value in fields]
    coupled = []
    for left, right in PAIR_INDICES:
        a = fields[left]
        b = fields[right]
        dot = np.sum(a * b, axis=-1)
        denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        coupled.append(dot / np.maximum(denominator, EPSILON))
    diagonal_features = [np.log1p(value) for value in diagonals]
    return np.stack([*diagonal_features, *coupled], axis=-1)


def mutation_contact_pool(field: np.ndarray, contact: np.ndarray, positions: np.ndarray) -> np.ndarray:
    graph = symmetrized_contact(contact)
    outputs = []
    for sample_index, position in enumerate(np.asarray(positions, dtype=np.int64) - 1):
        weights = graph[position].copy()
        weights[position] = 0.0
        if weights.sum() <= EPSILON:
            weights[:] = 1.0
            weights[position] = 0.0
        weights /= weights.sum()
        values = field[sample_index]
        mean = weights @ values
        rms = np.sqrt(weights @ (values * values))
        outputs.append(np.concatenate([values[position], mean, rms]))
    return np.asarray(outputs, dtype=np.float64)


def anchor_heat_pool(field: np.ndarray, contact: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    kernels = graph_heat_kernels(contact, HEAT_TIMES)
    pooled = []
    for anchor in np.asarray(anchors, dtype=np.int64):
        for heat in kernels:
            weights = heat[anchor]
            pooled.append(np.einsum("l,nlf->nf", weights, field, optimize=True))
    return np.concatenate(pooled, axis=1)


def build_registry(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    registry, metadata = pair_loader.build_registry(arrays, positions, anchors, threshold)
    if pair_loader._sha256(pair_loader.WT_BASIS_PATH) != pair_loader.WT_BASIS_SHA256:
        raise ValueError("WT Pair channel-basis hash mismatch")
    basis = np.load(pair_loader.WT_BASIS_PATH, allow_pickle=False)["basis"].astype(np.float64)[:, :16]
    projected = tuple(
        pair_loader._project(np.asarray(arrays[f"pair_{name}"], dtype=np.float64), basis)
        for name in FIELD_NAMES
    )
    field = direction_coupling_field(projected)
    contact = np.asarray(arrays["wt_contact_mean"], dtype=np.float64)
    registry["pair_crossgram_mutation"] = mutation_contact_pool(field, contact, positions)
    registry["pair_crossgram_anchor_heat"] = anchor_heat_pool(field, contact, anchors)

    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions) or not np.isfinite(values).all():
            raise ValueError(f"invalid V64 Pair-only feature block {name}: {values.shape}")
        registry[name] = values

    metadata["v64_direction_coupling"] = {
        "fields": list(FIELD_NAMES),
        "per_residue_terms": ["four channel RMS diagonals", "six pairwise cross-field channel cosines"],
        "pair_channel_basis_components": 16,
        "pair_channel_basis_sha256": pair_loader.WT_BASIS_SHA256,
        "mutation_pool": "mutation position-local coupling plus WT contact weighted mean and RMS",
        "anchor_pool": "six frozen catalytic anchors x heat times 0.5, 2.0 and 8.0",
        "channel_rotation_invariant": True,
        "forbidden_inputs_absent": True,
    }
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


def main() -> int:
    v14.merge_af3_batches = pair_loader.merge_pair_only_af3_batches
    engine.build_registry = build_registry
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
