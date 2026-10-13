"""Command-line integration for the frozen V131 package."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .api import ROOT, FeatureSet, fit, from_npz, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check the complete source-release hash manifest")
    p = commands.add_parser("featurize", help="label-free features from one aligned raw readout NPZ")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("train", help="train on exactly 192 rows; never accepts test labels")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--split-mode", choices=("random_mutation", "held_out_position"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("predict", help="predict without any label file")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        manifest = json.loads((ROOT / "FREEZE_MANIFEST.json").read_text())
        for rel, expected in manifest["files"].items():
            path = ROOT / rel
            if not path.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError("manifest path escapes release")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"freeze hash mismatch: {rel}")
        print(json.dumps({"verified_files": len(manifest["files"]), "release": manifest["release"]}))
    elif args.command == "featurize":
        features = from_npz(args.raw)
        features.save(args.output)
        print(json.dumps({"rows": len(features.ids), "blocks": {k: list(v.shape) for k, v in features.blocks.items()}}))
    elif args.command == "train":
        features = FeatureSet.load(args.features)
        with args.labels.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 192 or len(features.ids) != 192:
            raise ValueError("training features and label CSV must each contain exactly 192 rows")
        ids = [r["sample_id"] for r in rows]
        if len(set(ids)) != 192 or set(ids) != set(features.ids.astype(str)):
            raise ValueError("training sample IDs do not match exactly")
        labels = {r["sample_id"]: float(r["fitness"]) for r in rows}
        y = np.asarray([labels[str(i)] for i in features.ids])
        model = fit(features, y, split_mode=args.split_mode, seed=args.seed)
        model.save(args.output)
        print(json.dumps(model.metadata, sort_keys=True))
    else:
        model = load_model(args.model)
        features = FeatureSet.load(args.features)
        mean, std = model.predict(features, return_std=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "position_mature", "predicted_fitness", "predictive_std_proxy"])
            writer.writerows(zip(features.ids, features.positions, mean, std, strict=True))
        print(json.dumps({"predictions": len(mean), "output": str(args.output)}))


if __name__ == "__main__":
    main()
