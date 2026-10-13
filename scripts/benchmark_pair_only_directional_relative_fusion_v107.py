#!/usr/bin/env python3
"""V107: fixed directional plus mutation-relative Pair fusion."""
from __future__ import annotations

from pathlib import Path

import benchmark_pair_only_global_delta_invariants_v92 as base

ROOT = Path(__file__).resolve().parents[1]
base.CONFIG = ROOT / "configs/tem1_pair_only_directional_relative_fusion_v107.json"
base.LOCK = ROOT / "artifacts/analysis/pair_only_directional_relative_fusion_v107_preregistration_lock.json"


if __name__ == "__main__":
    raise SystemExit(base.main())
