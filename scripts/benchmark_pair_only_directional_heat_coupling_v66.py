#!/usr/bin/env python3
"""V66: combine fixed directional Pair heat and cross-Gram coupling views."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_directional_channel_width_v55 as heat
import benchmark_pair_only_direction_coupling_v64 as coupling
import benchmark_pair_only_directional_heat_v49 as pair_loader
import benchmark_pair_only_embeddings_v18 as engine
import benchmark_pair_graph_scattering_v14 as v14


def build_registry(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    registry, metadata = heat.build_registry(arrays, positions, anchors, threshold)
    coupling_registry, coupling_metadata = coupling.build_registry(
        arrays, positions, anchors, threshold
    )
    key = "pair_crossgram_anchor_heat"
    registry[key] = coupling_registry[key]
    metadata["v66_directional_heat_coupling"] = {
        "directional_heat_block": "heat_anchor_directional_absdelta_c16",
        "coupling_block": key,
        "heat_parent_width": 16,
        "coupling_metadata": coupling_metadata["v64_direction_coupling"],
        "feature_construction_label_free": True,
        "forbidden_inputs_absent": True,
    }
    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions) or not np.isfinite(values).all():
            raise ValueError(f"invalid V66 Pair-only feature block {name}: {values.shape}")
        registry[name] = values
    metadata["raw_dimensions"] = {name: int(values.shape[1]) for name, values in registry.items()}
    return registry, metadata


def main() -> int:
    v14.merge_af3_batches = pair_loader.merge_pair_only_af3_batches
    engine.build_registry = build_registry
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
