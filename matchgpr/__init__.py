"""Frozen MatchEvo V131 integration API."""
from .api import FeatureSet, FrozenModel, from_arrays, from_npz, fit, load_model

__version__ = "0.131.1"
__all__ = ["FeatureSet", "FrozenModel", "from_arrays", "from_npz", "fit", "load_model"]
