"""Run locked EyeBP on aligned NPZ inputs, then build one cache per take.

Input session IDs must equal EgoExo4D take names. No labels are read here.
Raw MP4/VRS alignment and eye orientation must be established upstream.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "timesformer/datasets"))
from bp_features import FEATURE_DIMS, WINDOW_KEYS, pool_windows, hr_style_bp_summary


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_exports(paths, output, model):
    """Validate every export before writing; never merge/reset a take silently."""
    records = {}
    sources = []
    for path in paths:
        path = Path(path)
        source_hash = sha256(path)
        with np.load(path, allow_pickle=False) as data:
            if bool(data["calibrated"].item()) or int(data["model_id"].item()) != model:
                raise ValueError(f"Expected uncalibrated model {model} export: {path}")
            if "absolute_bp" in data:
                raise ValueError(f"Uncalibrated export must not contain absolute BP: {path}")
            if tuple(data["target_names"].tolist()) != ("SBP", "DBP", "MAP"):
                raise ValueError(f"Unexpected BP target order: {path}")
            names = data["session"].astype(str)
            starts, ends = data["start_s"], data["end_s"]
            if names.ndim != 1 or starts.shape != names.shape or ends.shape != names.shape:
                raise ValueError(f"Invalid session/timestamp dimensions: {path}")
            if not len(names) or not np.isfinite(starts).all() or not np.isfinite(ends).all():
                raise ValueError(f"Empty or nonfinite timestamps: {path}")
            if not np.allclose(ends - starts, 30, rtol=0, atol=1e-6):
                raise ValueError(f"Expected complete 30s windows: {path}")
            for bank, key in WINDOW_KEYS.items():
                values = data[key]
                if values.shape != (len(names), FEATURE_DIMS[bank] // 2) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key}: {path}")
            for name in dict.fromkeys(names):
                if not name or Path(name).name != name or name in {".", ".."}:
                    raise ValueError(f"Use plain take names as session IDs: {name!r}")
                indices = np.flatnonzero(names == name)
                if name in records or not np.all(np.diff(indices) == 1):
                    raise ValueError(f"Take {name} is repeated/noncontiguous; preserve one stateful export per take")
                if np.any(starts[indices[1:]] < ends[indices[:-1]] - 1e-6):
                    raise ValueError(f"Overlapping/unordered windows for {name}")
                row = dict(take_name=name, model_id=model, calibrated=False,
                           fold=data["fold"], seed=data["seed"],
                           start_s=starts[indices], end_s=ends[indices],
                           interpretation="Surrogate-conditioned domain-transfer features; not calibrated BP",
                           source_sha256=source_hash)
                if "initial_bp_surrogate_used" in data:
                    row["initial_bp_surrogate_used"] = data["initial_bp_surrogate_used"]
                for bank, key in WINDOW_KEYS.items():
                    row[key] = data[key][indices]
                    row[f"pooled_{bank}"] = pool_windows(row[key])
                row["pooled_bp_hr"] = hr_style_bp_summary(row["surrogate_conditioned_delta_bp"])
                records[name] = row
        sources.append(dict(path=str(path.resolve()), sha256=source_hash))
    if not records:
        raise ValueError("No takes to cache")
    output = Path(output)
    targets = [output / f"{name}.npz" for name in records] + [output / "index.json"]
    for path in targets:
        if path.exists():
            raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    for name, row in records.items():
        with (output / f"{name}.npz").open("xb") as stream:
            np.savez_compressed(stream, **row)
    index = dict(model_id=model, calibrated=False, pooling="concatenated mean and population std",
                 dimensions=FEATURE_DIMS, sources=sources,
                 takes={name: len(row["start_s"]) for name, row in records.items()})
    with (output / "index.json").open("x") as stream:
        json.dump(index, stream, indent=2)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", nargs="+", type=Path, help="Already aligned raw 30s NPZs")
    source.add_argument("--exports", nargs="+", type=Path, help="Existing uncalibrated infer.py outputs")
    parser.add_argument("--deployment", type=Path, default=Path("/mnt/scratch/bdemirel/EyeBP_locked_30s"))
    parser.add_argument("--model", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    exports = args.exports
    if args.inputs:
        if (args.output / "index.json").exists():
            raise FileExistsError(args.output / "index.json")
        export_dir = args.output / "window_exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        exports = []
        for i, path in enumerate(args.inputs):
            destination = export_dir / f"{i:05d}_{path.stem}.npz"
            subprocess.run([sys.executable, "-B", str(args.deployment / "infer.py"),
                            "--input", str(path), "--output", str(destination),
                            "--model", str(args.model), "--uncalibrated",
                            "--device", args.device, "--threads", str(args.threads)], check=True)
            exports.append(destination)
    index = cache_exports(exports, args.output, args.model)
    print(f"Cached {len(index['takes'])} takes for model {args.model} in {args.output}")


if __name__ == "__main__":
    main()
