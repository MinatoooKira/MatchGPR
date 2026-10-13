#!/usr/bin/env python3
"""V39 Pair-only benchmark: global DCT and mutation-relative Fourier Pair views."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_pair_only_embeddings_v18 as engine


WT_BASIS_PATH = (
    ROOT / "artifacts" / "features" / "full_pair_v5" / "wt_channel_basis_64.npz"
)
WT_BASIS_SHA256 = "6d62ca7be2d1d525e5fcc1606a2847f4b50b2fe542ad33ce57db155572f56ccb"
V18_BUILD_REGISTRY = engine.build_registry


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dct_basis(length: int, components: int) -> np.ndarray:
    positions = np.arange(length, dtype=np.float64)[:, None]
    frequencies = np.arange(components, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (positions + 0.5) * frequencies / float(length))
    basis[:, 0] *= np.sqrt(1.0 / length)
    if components > 1:
        basis[:, 1:] *= np.sqrt(2.0 / length)
    return basis


def _relative_fourier_basis(
    length: int, positions_zero_based: np.ndarray, frequencies: np.ndarray
) -> np.ndarray:
    offsets = (
        np.arange(length, dtype=np.float64)[None, :, None]
        - positions_zero_based[:, None, None]
    )
    phase = 2.0 * np.pi * offsets * frequencies[None, None, :] / float(length)
    scale = np.sqrt(2.0 / length)
    constant = np.full((len(positions_zero_based), length, 1), np.sqrt(1.0 / length))
    return np.concatenate([constant, scale * np.cos(phase), scale * np.sin(phase)], axis=2)


def _global_bilinear(
    row: np.ndarray,
    column: np.ndarray,
    residue_basis: np.ndarray,
    channel_basis: np.ndarray,
) -> np.ndarray:
    row_projected = np.einsum(
        "lr,nlc,ck->nrk", residue_basis, row, channel_basis, optimize=True
    )
    column_projected = np.einsum(
        "lr,nlc,ck->nrk", residue_basis, column, channel_basis, optimize=True
    )
    return np.concatenate(
        [row_projected.reshape(len(row), -1), column_projected.reshape(len(row), -1)],
        axis=1,
    )


def _relative_bilinear(
    row: np.ndarray,
    column: np.ndarray,
    residue_basis: np.ndarray,
    channel_basis: np.ndarray,
) -> np.ndarray:
    row_projected = np.einsum(
        "nlr,nlc,ck->nrk", residue_basis, row, channel_basis, optimize=True
    )
    column_projected = np.einsum(
        "nlr,nlc,ck->nrk", residue_basis, column, channel_basis, optimize=True
    )
    return np.concatenate(
        [row_projected.reshape(len(row), -1), column_projected.reshape(len(row), -1)],
        axis=1,
    )


def build_registry(arrays, positions, anchors, threshold):
    if _sha256(WT_BASIS_PATH) != WT_BASIS_SHA256:
        raise ValueError("WT channel-basis hash mismatch")
    registry, metadata = V18_BUILD_REGISTRY(arrays, positions, anchors, threshold)
    row_abs = np.asarray(arrays["pair_row_absolute"], dtype=np.float64)
    col_abs = np.asarray(arrays["pair_column_absolute"], dtype=np.float64)
    row_delta = np.asarray(arrays["pair_row_delta"], dtype=np.float64)
    col_delta = np.asarray(arrays["pair_column_delta"], dtype=np.float64)
    channel_basis = np.load(WT_BASIS_PATH, allow_pickle=False)["basis"].astype(np.float64)
    length = row_delta.shape[1]

    for residues, channels in ((8, 16), (16, 16), (32, 16), (16, 32), (32, 32)):
        spatial = _dct_basis(length, residues)
        channel = channel_basis[:, :channels]
        delta = _global_bilinear(row_delta, col_delta, spatial, channel)
        absolute = _global_bilinear(row_abs, col_abs, spatial, channel)
        registry[f"sequence_dct_delta_r{residues}_c{channels}"] = delta
        registry[f"sequence_dct_absdelta_r{residues}_c{channels}"] = np.concatenate(
            [absolute, delta], axis=1
        )

    positions_zero_based = np.asarray(positions, dtype=np.int64) - 1
    for label, frequencies in (
        ("k8", np.arange(1, 9, dtype=np.float64)),
        ("k16", np.arange(1, 17, dtype=np.float64)),
        ("dyadic", np.asarray([1, 2, 4, 8, 16, 32, 64], dtype=np.float64)),
    ):
        spatial = _relative_fourier_basis(length, positions_zero_based, frequencies)
        channel = channel_basis[:, :16]
        delta = _relative_bilinear(row_delta, col_delta, spatial, channel)
        absolute = _relative_bilinear(row_abs, col_abs, spatial, channel)
        registry[f"relative_fourier_delta_{label}_c16"] = delta
        registry[f"relative_fourier_absdelta_{label}_c16"] = np.concatenate(
            [absolute, delta], axis=1
        )

    for name, values in registry.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(positions):
            raise ValueError(f"invalid feature block {name}: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite feature block {name}")
        registry[name] = values
    metadata["v39"] = {
        "wt_channel_basis_sha256": WT_BASIS_SHA256,
        "global_sequence_basis": "orthonormal DCT-II",
        "relative_sequence_basis": "mutation-centred Fourier cosine/sine",
        "forbidden_inputs_absent": True,
    }
    metadata["raw_dimensions"] = {
        name: int(values.shape[1]) for name, values in registry.items()
    }
    return registry, metadata


def main() -> int:
    engine.build_registry = build_registry
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
