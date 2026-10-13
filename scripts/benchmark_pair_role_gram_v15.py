#!/usr/bin/env python3
"""V15 nested-CV benchmark for channel-invariant structural role Grams.

The evaluation engine, GPRs, fold-local PCA, predictions, and reporting schema
are inherited unchanged from the frozen V14 benchmark.  Only the preregistered
Pair feature construction and matched negative-control schemes are replaced.
"""

from __future__ import annotations

import numpy as np

import benchmark_pair_graph_scattering_v14 as engine
from matchevo.active_pair_features import degree_matched_background, graph_hop_sets
from matchevo.pair_research_features import (
    functional_path_weights,
    graph_heat_kernels,
    permute_contact_graph,
    role_gram_pair_features,
    sequence_distance_contact,
)


def structural_role_weights(
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return 16 mutation/path roles plus six anchor-resolved heat roles."""
    path, path_labels, _ = functional_path_weights(
        graph,
        positions,
        anchors,
        threshold=threshold,
        heat_times=(0.5, 1.0, 2.0, 4.0),
        corridor_betas=(0.75, 1.5, 3.0),
    )
    anchor_heat = graph_heat_kernels(graph, (1.0,))[0][anchors]
    anchor_heat = np.clip(anchor_heat, 0.0, None)
    anchor_heat /= np.maximum(anchor_heat.sum(axis=1, keepdims=True), 1e-12)
    anchor_heat = np.broadcast_to(
        anchor_heat[None, :, :], (len(positions), len(anchors), len(graph))
    ).copy()
    labels = (
        *path_labels,
        *(f"anchor_{int(anchor) + 1:03d}_heat_t1" for anchor in anchors),
    )
    result = np.concatenate([path, anchor_heat], axis=1)
    if result.shape != (len(positions), len(labels), len(graph)):
        raise ValueError("invalid structural-role weight shape")
    np.testing.assert_allclose(result.sum(axis=2), 1.0, atol=1e-10, rtol=1e-10)
    return result, labels


def role_gram_blocks(
    arrays: dict[str, np.ndarray],
    graph: np.ndarray,
    positions: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
) -> dict[str, np.ndarray]:
    row_absolute = arrays["pair_row_absolute"].astype(np.float64)
    column_absolute = arrays["pair_column_absolute"].astype(np.float64)
    row_delta = arrays["pair_row_delta"].astype(np.float64)
    column_delta = arrays["pair_column_delta"].astype(np.float64)
    row_wt = row_absolute - row_delta
    column_wt = column_absolute - column_delta
    weights, _ = structural_role_weights(
        graph, positions, anchors, threshold
    )
    delta, _ = role_gram_pair_features(row_delta, column_delta, weights)
    delta_wt, _ = role_gram_pair_features(
        row_delta,
        column_delta,
        weights,
        row_wt=row_wt,
        column_wt=column_wt,
    )
    return {"delta": delta, "delta_wt": delta_wt}


def build_schemes(
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    anchors: np.ndarray,
    contact_threshold: float,
) -> tuple[list[engine.Scheme], dict[str, object]]:
    contact = arrays["wt_contact_mean"].astype(np.float64)
    graphs = {
        "true": contact,
        "permuted": permute_contact_graph(contact),
        "sequence": sequence_distance_contact(len(contact)),
    }
    pseudo = degree_matched_background(
        contact,
        anchors,
        graph_hop_sets(contact, anchors, contact_threshold)["extended2"],
        contact_threshold,
    )
    views = {
        name: role_gram_blocks(
            arrays, graph, positions, anchors, contact_threshold
        )
        for name, graph in graphs.items()
    }
    views["pseudo"] = role_gram_blocks(
        arrays, contact, positions, pseudo, contact_threshold
    )

    row_absolute = arrays["pair_row_absolute"].astype(np.float64)
    column_absolute = arrays["pair_column_absolute"].astype(np.float64)
    row_delta = arrays["pair_row_delta"].astype(np.float64)
    column_delta = arrays["pair_column_delta"].astype(np.float64)
    wt_contact = engine._concat(
        engine.contact_pool_pair_features(
            row_absolute, column_absolute, contact, positions
        ),
        engine.contact_pool_pair_features(
            row_delta, column_delta, contact, positions
        ),
    )

    schemes: list[engine.Scheme] = [
        engine.Scheme("wt_contact_pool", "reference", {"pair": wt_contact})
    ]
    for feature_name, suffix in (
        ("delta", "role_gram_delta"),
        ("delta_wt", "role_gram_delta_wt"),
    ):
        schemes.extend(
            [
                engine.Scheme(
                    f"active_{suffix}",
                    suffix,
                    {f"pair_{suffix}": views["true"][feature_name]},
                ),
                engine.Scheme(
                    f"wt_contact_plus_{suffix}",
                    f"contact_plus_{suffix}",
                    {
                        "pair_wt_contact": wt_contact,
                        f"pair_{suffix}": views["true"][feature_name],
                    },
                ),
            ]
        )
        for control in ("permuted", "sequence", "pseudo"):
            schemes.extend(
                [
                    engine.Scheme(
                        f"{control}_{suffix}",
                        "negative_control",
                        {f"pair_{suffix}": views[control][feature_name]},
                        False,
                    ),
                    engine.Scheme(
                        f"{control}_wt_contact_plus_{suffix}",
                        "negative_control",
                        {
                            "pair_wt_contact": wt_contact,
                            f"pair_{suffix}": views[control][feature_name],
                        },
                        False,
                    ),
                ]
            )

    metadata = {
        "active_anchors_zero_based": anchors.tolist(),
        "pseudo_anchors_zero_based": pseudo.tolist(),
        "graph_controls": ["permuted", "sequence", "pseudo_active"],
        "role_count": 22,
        "role_definition": "16 mutation/path roles plus six anchor-resolved heat roles",
        "channel_invariance": "shared orthogonal Pair-channel rotations",
        "raw_dimensions": {
            scheme.name: {
                name: int(values.shape[1]) for name, values in scheme.blocks.items()
            }
            for scheme in schemes
        },
    }
    return schemes, metadata


def main() -> int:
    engine.build_schemes = build_schemes
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
