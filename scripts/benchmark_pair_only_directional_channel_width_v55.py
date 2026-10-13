#!/usr/bin/env python3
"""V55: compare frozen Pair channel-basis widths in directional heat pools."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_directional_heat_v49 as directional
import benchmark_pair_only_embeddings_v18 as engine
from matchevo.pair_research_features import graph_heat_kernels

HEAT_TIMES = (0.5, 2.0, 8.0)
CHANNEL_WIDTHS = (16, 32, 64)


def build_registry(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    registry, metadata = directional.build_registry(arrays, positions, anchors, threshold)
    basis_path = directional.WT_BASIS_PATH
    if directional._sha256(basis_path) != directional.WT_BASIS_SHA256:
        raise ValueError("WT Pair channel-basis hash mismatch")
    basis_all = np.load(basis_path, allow_pickle=False)["basis"].astype(np.float64)
    contact = np.asarray(arrays["wt_contact_mean"], dtype=np.float64)
    row_abs = np.asarray(arrays["pair_row_absolute"], dtype=np.float64)
    col_abs = np.asarray(arrays["pair_column_absolute"], dtype=np.float64)
    row_delta = np.asarray(arrays["pair_row_delta"], dtype=np.float64)
    col_delta = np.asarray(arrays["pair_column_delta"], dtype=np.float64)
    kernels = graph_heat_kernels(contact, HEAT_TIMES)
    anchors = np.asarray(anchors, dtype=np.int64)

    registry["heat_anchor_directional_absdelta_c16"] = registry[
        "heat_anchor_directional_absdelta"
    ]
    for width in CHANNEL_WIDTHS[1:]:
        channel_basis = basis_all[:, :width]
        projected = [
            directional._project(values, channel_basis)
            for values in (row_abs, col_abs, row_delta, col_delta)
        ]
        row_abs_projected, col_abs_projected, row_delta_projected, col_delta_projected = projected
        row_anchor_abs = directional._pool(row_abs_projected, kernels, anchors)
        col_anchor_abs = directional._pool(col_abs_projected, kernels, anchors)
        row_anchor_delta = directional._pool(row_delta_projected, kernels, anchors)
        col_anchor_delta = directional._pool(col_delta_projected, kernels, anchors)
        registry[f"heat_anchor_directional_absdelta_c{width}"] = np.concatenate(
            [
                row_anchor_abs.reshape(len(positions), -1),
                col_anchor_abs.reshape(len(positions), -1),
                row_anchor_delta.reshape(len(positions), -1),
                col_anchor_delta.reshape(len(positions), -1),
            ],
            axis=1,
        )

    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions) or not np.isfinite(values).all():
            raise ValueError(f"invalid Pair-only V55 feature block {name}: {values.shape}")
        registry[name] = values

    metadata["v55_channel_widths"] = {
        "widths": list(CHANNEL_WIDTHS),
        "basis_sha256": directional.WT_BASIS_SHA256,
        "row_column_directionality_preserved": True,
        "forbidden_inputs_absent": True,
    }
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


def main() -> int:
    directional.v14.merge_af3_batches = directional.merge_pair_only_af3_batches
    engine.build_registry = build_registry
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
