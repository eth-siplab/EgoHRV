"""Restore the full proficiency cohort, imputing short takes with TRAIN mean tokens."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from prepare_eyebp_features import sha256
from bp_features import FEATURE_DIMS, WINDOW_KEYS, hr_style_bp_summary, pool_windows, take_name


def training_token_means(exports, train_names):
    """Fit token-weighted means using available TRAIN takes only."""
    sums = {key: None for key in WINDOW_KEYS.values()}
    counts = {key: 0 for key in sums}
    included, hashes = [], {}
    for name in sorted(set(train_names)):
        path = Path(exports) / f"{name}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            for key in sums:
                values = np.asarray(data[key], dtype=np.float64)
                if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid TRAIN tokens: {path}, {key}")
                total = values.sum(0)
                sums[key] = total if sums[key] is None else sums[key] + total
                counts[key] += len(values)
        included.append(name)
        hashes[name] = sha256(path)
    if not included:
        raise ValueError("No usable training tokens")
    return {key: (sums[key] / counts[key]).astype(np.float32) for key in sums}, counts, included, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=Path("results/eyebp/corpus/model1/window_exports"))
    parser.add_argument("--source", type=Path, default=Path("/local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d"))
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/scratch/bdemirel/egovital_processed/manifests/egoexo4d.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/eyebp/original_protocol_bp_mean"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    splits = {}
    for split in ("train", "val", "test"):
        lines = (args.source / f"ego/splits/{split}.csv").read_text().splitlines()
        splits[split] = {take_name(line.rsplit(None, 1)[0]) for line in lines if line.strip()}
    if any(splits[a] & splits[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Overlapping source takes")
    rows = {r["take_id"]: r for r in map(json.loads, args.manifest.read_text().splitlines())}
    means, counts, included, hashes = training_token_means(args.exports, splits["train"])
    all_names = sorted(set.union(*splits.values()))
    missing = [n for n in all_names if not (args.exports / f"{n}.npz").exists()]
    for name in missing:
        if name not in rows or float(rows[name]["duration_sec"]) >= 30:
            raise ValueError(f"Missing export for a take that is not short: {name}")
    cache = args.output / "model1"
    cache.mkdir(parents=True)
    np.savez_compressed(args.output / "training_mean_tokens.npz", **means,
                        train_takes=np.asarray(included), counts_json=json.dumps(counts))
    for name in all_names:
        path = args.exports / f"{name}.npz"
        imputed = not path.exists()
        if imputed:
            data = {key: value[None] for key, value in means.items()}
            data.update(model_id=1, calibrated=False, fold=9, seed=1,
                        interpretation="Short-take imputation from TRAIN mean tokens; not measured BP",
                        original_duration_s=float(rows[name]["duration_sec"]))
        else:
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            if int(data["model_id"]) != 1 or bool(data["calibrated"]):
                raise ValueError(f"Invalid source model/calibration: {path}")
            data["source_sha256"] = sha256(path)
        data.update(take_name=name, imputed_from_training_mean=imputed)
        for bank, key in WINDOW_KEYS.items():
            data[f"pooled_{bank}"] = pool_windows(data[key])
        data["pooled_bp_hr"] = hr_style_bp_summary(data["surrogate_conditioned_delta_bp"])
        np.savez_compressed(cache / f"{name}.npz", **data)
    provenance = dict(model_id=1, calibrated=False, dimensions=FEATURE_DIMS,
                      token_mean_fit_split="train", mean_token_counts=counts,
                      mean_fit_train_takes=included, mean_fit_source_hashes=hashes,
                      imputed_takes=missing, actual_bp_takes=len(all_names) - len(missing),
                      counts={s: dict(takes=len(n), imputed=len(n & set(missing))) for s, n in splits.items()},
                      source_split_hashes={s: sha256(args.source / f"ego/splits/{s}.csv") for s in splits})
    (cache / "index.json").write_text(json.dumps(provenance, indent=2))
    base = Path(__file__).resolve().parents[1]
    for view in ("ego", "exo"):
        split_dir = args.output / f"covered_{view}_splits"
        split_dir.mkdir()
        for split in splits:
            src = args.source / f"{view}/splits/{split}.csv"
            # Keep exact source bytes, ordering, views and labels.
            shutil.copyfile(src, split_dir / f"{split}.csv")
            view_names = {take_name(line.rsplit(None, 1)[0]) for line in src.read_text().splitlines() if line.strip()}
            if view_names != splits[split]:
                raise ValueError(f"Different {view} cohort in {split}")
        cfg = yaml.safe_load((base / f"configs/EgoExo4D/TimeSformer_divST_16x16_448_ego_4gpus_{view}hr.yaml").read_text())
        cfg["DATA"].update(PATH_TO_DATA_DIR=str(split_dir.resolve()), USE_PHYS=False, USE_HRV=False,
                           USE_BP=True, BP_FEATURE_DIR=str(cache.resolve()), BP_FEATURE_BANK="bp_hr",
                           BP_FEATURE_DIM=15, BP_MODEL=1)
        # Single-GPU execution preserves per-device batch=1 and effective batch=64.
        cfg["NUM_GPUS"] = 1
        cfg["TRAIN"]["BATCH_SIZE"] = 1
        cfg["TEST"]["BATCH_SIZE"] = 1
        cfg["SOLVER"]["USE_BF16"] = False
        cfg["GLOBAL_BATCH_SIZE"] = 64
        cfg["LOG_MODEL_INFO"] = False
        cfg["MODEL"]["ACTIVATION_CHECKPOINT"] = True
        cfg["TIMESFORMER"]["PRETRAINED_MODEL"] = "/local/home/bdemirel/.cache/torch/hub/checkpoints/jx_vit_base_p16_224-80ecf9dd.pth"
        cfg["OUTPUT_DIR"] = str((args.output / f"video_{view}_bp").resolve())
        (args.output / f"video_{view}_bp.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (args.output / "protocol.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance["counts"], indent=2))


if __name__ == "__main__":
    main()
