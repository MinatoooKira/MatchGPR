"""Thin V131 adapter. No new feature selection, kernels, or test-label inputs."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
ROOT = ASSETS.parents[1]
BLOCKS = (
    "wt_contact", "scatter_sequence", "role_sequence_delta_wt",
    "pair_crossgram_anchor_heat", "relative_fourier_absdelta_k16_c16",
    "relative_radial_invariants", "single_invariants",
)
SCALES = (20, 20, 20, 20, 8, 4, 4)
ANCHORS = np.asarray([45, 48, 105, 141, 145, 209], dtype=np.int64)
PAIR_KEYS = ("pair_row_absolute", "pair_column_absolute", "pair_row_delta", "pair_column_delta")
SINGLE_KEYS = ("af3_single_site_absolute", "af3_single_site_delta")
SCHEMA = "matchgpr-v131-features-v1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _backend():
    # Preserve historical bare-module imports without changing frozen sources.
    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    engine = importlib.import_module("benchmark_pair_only_embeddings_v18")
    v131 = importlib.import_module("benchmark_af3_single_pair_invariant_v131")
    for module in (engine, v131, importlib.import_module("matchevo.gpr")):
        if not Path(module.__file__).resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError("conflicting MatchEvo import: use a clean environment/process")
    for name in ("benchmark_pair_only_directional_heat_v49", "benchmark_pair_only_sequence_spectral_v39", "benchmark_pair_only_relative_radial_v116"):
        module = importlib.import_module(name)
        module.WT_BASIS_PATH = ASSETS / "wt_channel_basis_64.npz"
    engine.fit_model = v131.v116.base.v83.fit_model
    return engine, v131


def _reference_hash(contact):
    return hashlib.sha256(
        np.ascontiguousarray(contact, dtype=np.float64).tobytes()
        + (ASSETS / "reference_mature.fasta").read_bytes()
        + (ASSETS / "wt_channel_basis_64.npz").read_bytes()
    ).hexdigest()


@dataclass
class FeatureSet:
    blocks: dict[str, np.ndarray]
    ids: np.ndarray
    positions: np.ndarray
    reference_hash: str

    def validate(self):
        n = len(self.ids)
        if self.ids.ndim != 1 or self.positions.shape != (n,) or n < 1:
            raise ValueError("IDs and positions must be nonempty 1D aligned arrays")
        if len(set(self.ids.astype(str))) != n:
            raise ValueError("sample IDs must be unique")
        if not np.issubdtype(self.positions.dtype, np.integer) or np.any((self.positions < 1) | (self.positions > 263)):
            raise ValueError("positions must be integer mature TEM-1 indices 1..263")
        if set(self.blocks) != set(BLOCKS):
            raise ValueError("expected exactly the seven frozen V131 blocks")
        for name in BLOCKS:
            values = self.blocks[name]
            if values.ndim != 2 or values.shape[0] != n or values.shape[1] < 1 or not np.isfinite(values).all():
                raise ValueError(f"invalid block: {name}")
        if self.blocks["single_invariants"].shape[1] != 6 or self.blocks["relative_radial_invariants"].shape[1] != 12:
            raise ValueError("Single/radial widths must be 6/12")
        if len(self.reference_hash) != 64 or any(c not in "0123456789abcdef" for c in self.reference_hash):
            raise ValueError("missing reference SHA256")
        return self

    def subset(self, indices):
        indices = np.asarray(indices)
        return FeatureSet({k: self.blocks[k][indices].copy() for k in BLOCKS},
                          self.ids[indices].copy(), self.positions[indices].copy(), self.reference_hash).validate()

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            np.savez_compressed(handle, **self.blocks, sample_ids=self.ids.astype(str),
                                position_mature=self.positions, schema=np.asarray(SCHEMA),
                                reference_hash=np.asarray(self.reference_hash))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["schema"]) != SCHEMA:
                raise ValueError("feature schema mismatch")
            return cls({k: np.asarray(data[k], dtype=np.float64).copy() for k in BLOCKS},
                       data["sample_ids"].astype(str), data["position_mature"].copy(),
                       str(data["reference_hash"])).validate()


def from_arrays(arrays: dict[str, np.ndarray]) -> FeatureSet:
    """Label-free features from aligned Pair/Single readouts, for frozen TEM-1."""
    required = (*PAIR_KEYS, *SINGLE_KEYS, "wt_contact_mean", "position_mature", "sample_ids")
    missing = sorted(set(required) - set(arrays))
    if missing:
        raise ValueError(f"missing raw readout arrays: {missing}")
    positions = np.asarray(arrays["position_mature"])
    ids = np.asarray(arrays["sample_ids"]).astype(str)
    if ids.ndim != 1 or len(ids) == 0 or len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be nonempty, unique, and one-dimensional")
    n = len(ids)
    if positions.shape != (n,) or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("position_mature must be aligned integer indices")
    if np.any((positions < 1) | (positions > 263)):
        raise ValueError("mature positions must lie in 1..263")
    clean = {}
    for key in PAIR_KEYS:
        values = np.asarray(arrays[key])
        if values.shape != (n, 263, 128) or not np.isfinite(values).all():
            raise ValueError(f"{key} must be finite [N,263,128]")
        clean[key] = values
    for key in SINGLE_KEYS:
        values = np.asarray(arrays[key])
        if values.shape != (n, 384) or not np.isfinite(values).all():
            raise ValueError(f"{key} must be finite [N,384]")
        clean[key] = values
    contact = np.asarray(arrays["wt_contact_mean"], dtype=np.float64)
    if contact.shape != (263, 263) or not np.isfinite(contact).all() or np.any((contact < 0) | (contact > 1)):
        raise ValueError("wt_contact_mean must be finite contact probabilities [263,263]")
    clean["wt_contact_mean"] = contact
    _, v131 = _backend()
    registry, _ = v131.build_registry(clean, positions, ANCHORS - 1, 0.5)
    return FeatureSet({k: registry[k] for k in BLOCKS}, ids, positions.copy(), _reference_hash(contact)).validate()


def from_npz(path) -> FeatureSet:
    """Load only the allowed raw readouts; mutant_mature can act as sample IDs."""
    with np.load(path, allow_pickle=False) as data:
        keys = (*PAIR_KEYS, *SINGLE_KEYS, "wt_contact_mean", "position_mature")
        arrays = {k: data[k].copy() for k in keys}
        id_key = "sample_ids" if "sample_ids" in data.files else "mutant_mature"
        arrays["sample_ids"] = data[id_key].astype(str)
    return from_arrays(arrays)


@dataclass
class FrozenModel:
    projectors: dict
    model: object
    metadata: dict

    def predict(self, features: FeatureSet, return_std=False):
        features.validate()
        if features.reference_hash != self.metadata["reference_hash"]:
            raise ValueError("WT reference/contact mismatch between training and query")
        reduced = []
        for name in BLOCKS:
            p = self.projectors[name]
            if features.blocks[name].shape[1] != len(p.mean_):
                raise ValueError(f"feature width changed: {name}")
            reduced.append(p.transform(features.blocks[name]))
        return self.model.predict(np.concatenate(reduced, axis=1), return_std=return_std)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        arrays = {}
        for name, p in self.projectors.items():
            for attr in ("mean_", "scale_", "components_"):
                arrays[name + "__" + attr] = getattr(p, attr)
        base = self.model.base
        for attr in ("x_mean_", "x_scale_", "x_train_", "alpha_", "theta_"):
            arrays["gp__" + attr] = getattr(base, attr)
        arrays.update(gp_cho=base.cho_[0], gp_lower=np.asarray(base.cho_[1]),
                      gp_y_mean=np.asarray(base.y_mean_), gp_y_scale=np.asarray(base.y_scale_),
                      target_sorted=self.model.transformed_sorted, fitness_sorted=self.model.fitness_sorted)
        path = directory / "model.npz"
        with path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        metadata = {**self.metadata, "model_sha256": _sha(path),
                    "optimization": self.model.optimization_result_}
        (directory / "model.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def fit(features: FeatureSet, fitness: np.ndarray, *, split_mode: str, seed: int) -> FrozenModel:
    """Train on exactly 192 labeled rows; query/test labels are never accepted."""
    features.validate()
    y = np.asarray(fitness, dtype=np.float64)
    if len(features.ids) != 192 or y.shape != (192,) or not np.isfinite(y).all():
        raise ValueError("fit requires exactly 192 aligned finite fitness labels")
    if np.std(y) <= 1e-12:
        raise ValueError("constant training fitness cannot support Spearman selection")
    if split_mode not in ("random_mutation", "held_out_position"):
        raise ValueError("unknown split_mode")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    engine, v131 = _backend()
    scheme = engine.load_schemes({"candidates": [json.loads((ASSETS / "candidate.json").read_text())]}, features.blocks)[0]
    train = np.arange(192)
    folds = engine.inner_splits(train, features.positions, split_mode, int(seed), 3)
    for left, right in folds:
        if len(left) < 2 or len(right) < 2 or set(left) & set(right):
            raise ValueError("invalid inner split")
        if split_mode == "held_out_position" and np.intersect1d(features.positions[left], features.positions[right]).size:
            raise ValueError("position leakage in inner split")
    cache = engine.FoldProjectionCache(y, 40)
    selected, score, scores = engine.select_dimension(scheme, features.blocks, y, folds, (1, 2), int(seed), 0, cache, 1)
    from matchevo.reduction import PCAProjector
    projectors, reduced = {}, {}
    for name, scale in zip(BLOCKS, SCALES, strict=True):
        width = min(max(1, int(round(selected * scale))), 191, features.blocks[name].shape[1])
        p = PCAProjector(min(40, 191, features.blocks[name].shape[1]), standardize=True).fit(features.blocks[name])
        p.components_ = p.components_[:width].copy()
        p.n_components = width
        projectors[name] = p
        reduced[name] = p.transform(features.blocks[name])
    model = v131.v116.base.v83.fit_model(scheme, reduced, y, int(seed) * 100_000 + selected, 3)
    training_hash = hashlib.sha256(y.tobytes() + features.positions.tobytes())
    for name in BLOCKS:
        training_hash.update(np.ascontiguousarray(features.blocks[name], dtype=np.float64).tobytes())
    training_hash.update(json.dumps(features.ids.tolist(), ensure_ascii=False).encode())
    metadata = {
        "schema": "matchgpr-v131-model-v1", "version": "0.131.1", "candidate": scheme.name,
        "train_size": 192, "split_mode": split_mode, "seed": int(seed),
        "selected_dimension_multiplier": selected, "inner_mean_spearman": score,
        "inner_dimension_scores": {str(k): v for k, v in scores.items()},
        "effective_dimensions": {k: p.n_components for k, p in projectors.items()},
        "inner_folds": [{"train": a.tolist(), "validation": b.tolist()} for a, b in folds],
        "training_sha256": training_hash.hexdigest(), "reference_hash": features.reference_hash,
        "target_transform": "rank_uniform", "prediction_scale": "training-inverse-mapped fitness",
        "uncertainty": "inverse-mapped GP scale proxy, not empirically calibrated coverage",
    }
    return FrozenModel(projectors, model, metadata)


def load_model(directory) -> FrozenModel:
    directory = Path(directory)
    metadata = json.loads((directory / "model.json").read_text())
    if metadata.get("schema") != "matchgpr-v131-model-v1" or metadata.get("train_size") != 192 or metadata.get("candidate") != "pair_radial_plus_single_invariants_w4":
        raise ValueError("model contract mismatch")
    if _sha(directory / "model.npz") != metadata["model_sha256"]:
        raise ValueError("model checkpoint hash mismatch")
    engine, _ = _backend()
    from matchevo.gpr import ExactMatern52GPR
    from matchevo.reduction import PCAProjector
    with np.load(directory / "model.npz", allow_pickle=False) as data:
        projectors = {}
        for name in BLOCKS:
            p = PCAProjector(int(metadata["effective_dimensions"][name]), standardize=True)
            for attr in ("mean_", "scale_", "components_"):
                setattr(p, attr, data[name + "__" + attr].copy())
            projectors[name] = p
        base = ExactMatern52GPR(optimizer_restarts=3)
        for attr in ("x_mean_", "x_scale_", "x_train_", "alpha_", "theta_"):
            setattr(base, attr, data["gp__" + attr].copy())
        base.cho_ = (data["gp_cho"].copy(), bool(data["gp_lower"]))
        base.y_mean_, base.y_scale_ = float(data["gp_y_mean"]), float(data["gp_y_scale"])
        model = engine.TargetMappedGPR(base, data["target_sorted"].copy(), data["fitness_sorted"].copy(), metadata["optimization"])
    return FrozenModel(projectors, model, metadata)
