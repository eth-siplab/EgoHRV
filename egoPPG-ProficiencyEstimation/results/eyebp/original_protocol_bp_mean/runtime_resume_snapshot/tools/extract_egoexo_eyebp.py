"""Extract frozen EyeBP features using the existing synchronized EgoVital export.

Reuses the saved EgoExo4D timing manifest and source eye order (no extra mirror).
No synchronization estimation or modification of source recordings is performed.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from egovital.data.common import filler_frame_mask
from egovital.data.resample import interpolate_to_grid
from egovital.data.windowed import read_mp4_window, read_right_imu_window
from prepare_eyebp_features import cache_exports, sha256
from bp_features import take_name


def load_window(root, row, start, imu_description, max_gap=0.25):
    """Use the same origins as egovital.preprocessing.native.load_native_interval."""
    et_origin = float(row["et_first_observed_sec"])
    imu_origin = float(row["imu_first_timestamp_sec"]) + float(row["overlap_start_relative_sec"])
    et_start = et_origin + start
    frames, times = read_mp4_window(root / row["et_path"], et_start, et_start + 30)
    keep = ~filler_frame_mask(frames)
    frames, times = frames[keep], times[keep]
    grid = et_start + np.arange(900, dtype=np.float64) / 30
    if len(times) < 2 or times[0] > grid[0] + 1e-5 or times[-1] < grid[-1] - 1e-5:
        raise ValueError("incomplete_observed_eye_coverage")
    relevant = (times[:-1] < grid[-1]) & (times[1:] > grid[0])
    if np.any(np.diff(times)[relevant] > max_gap):
        raise ValueError("eye_gap_exceeds_threshold")
    if frames.shape[1:] != (240, 640):
        raise ValueError(f"unexpected_eye_shape:{frames.shape}")
    # Area resize each source eye separately before temporal interpolation.
    # This preserves the existing source order and avoids full-resolution 900-frame buffers.
    small = np.empty((len(frames), 48, 128), dtype=np.float32)
    for begin in range(0, len(frames), 32):
        batch = torch.from_numpy(frames[begin:begin + 32].copy()).float()
        left = F.interpolate(batch[:, None, :, :320], size=(48, 64), mode="area")[:, 0]
        right = F.interpolate(batch[:, None, :, 320:], size=(48, 64), mode="area")[:, 0]
        small[begin:begin + len(batch)] = torch.cat((left, right), -1).numpy()
    aligned, observed = interpolate_to_grid(small, times, grid)
    # Pixel intensities remain raw 0..255; EyeBP performs its own differences.
    video = np.clip(aligned, 0, 255).astype(np.uint8)
    native_start = imu_origin + start
    imu, imu_times = read_right_imu_window(root / row["imu_path"], native_start, native_start + 30)
    if len(imu_times) < 2 or not np.isfinite(imu).all() or np.any(np.diff(imu_times) <= 0):
        raise ValueError("invalid_native_right_imu")
    imu24 = imu_description(imu_times, imu[:, :3], imu[:, 3:], native_start, native_start + 30)
    return video, imu24, dict(observed_eye_frames=int(observed.sum()),
                             native_right_imu_samples=len(imu_times), imu_coverage=float(imu24[-2]))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/scratch/bdemirel/egoexo4d_eye_imu_v2"))
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/scratch/bdemirel/egovital_processed/manifests/egoexo4d.jsonl"))
    parser.add_argument("--splits", type=Path, default=Path("/local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d/ego/splits"),
                        help="Preserve the existing proficiency benchmark assignments")
    parser.add_argument("--deployment", type=Path, default=Path("/mnt/scratch/bdemirel/EyeBP_locked_30s"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=int, choices=(1, 2, 3), nargs="+", default=[1, 2, 3])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Limit takes for a real-data smoke test")
    parser.add_argument("--max-windows", type=int, help="Limit windows per take for smoke testing")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.deployment))
    from infer import Predictor, imu_description
    split_lines = {s: (args.splits / f"{s}.csv").read_text().splitlines() for s in ("train", "val", "test")}
    requested = {take_name(line.rsplit(None, 1)[0]) for lines in split_lines.values() for line in lines if line.strip()}
    rows = {}
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        if row["take_id"] in requested:
            if row["take_id"] in rows:
                raise ValueError(f"Ambiguous recording for {row['take_id']}")
            rows[row["take_id"]] = row
    selected = sorted(requested)
    if args.limit is not None:
        # A smoke run should exercise eligible takes, rather than only short recordings.
        selected = [n for n in selected if n in rows and rows[n]["valid"] and rows[n]["duration_sec"] >= 30][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(root=str(args.root.resolve()), manifest=str(args.manifest.resolve()),
                  manifest_sha256=sha256(args.manifest), script_sha256=sha256(Path(__file__)),
                  deployment_manifest_sha256=sha256(args.deployment / "manifest.json"),
                  split_hashes={s: sha256(args.splits / f"{s}.csv") for s in split_lines},
                  models=sorted(set(args.models)), device=args.device, limit=args.limit,
                  max_windows=args.max_windows, eye_order="source_order_as_existing_egovital", mirror=False,
                  timing="existing EgoVital manifest origins; no resynchronization", max_eye_gap_s=0.25)
    config_path = args.output / "run_config.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text()) != config:
            raise ValueError("Output already exists or resume configuration differs")
    else:
        write_json(config_path, config)
    models = {m: Predictor(model=m, device=args.device) for m in config["models"]}
    exports = {m: [] for m in models}
    statuses = {}
    started = time.monotonic()
    for index, name in enumerate(selected):
        row = rows.get(name)
        if row is None or not row["valid"] or float(row["duration_sec"]) < 30:
            statuses[name] = dict(status="excluded", reason="missing_manifest" if row is None else
                                  "invalid_manifest" if not row["valid"] else "shorter_than_30s")
            continue
        destinations = {m: args.output / f"model{m}" / "window_exports" / f"{name}.npz" for m in models}
        if args.resume and all(p.exists() for p in destinations.values()):
            with np.load(next(iter(destinations.values())), allow_pickle=False) as data:
                statuses[name] = dict(status="cached", windows=len(data["end_s"]))
            for m, path in destinations.items():
                exports[m].append(path)
            continue
        if any(p.exists() for p in destinations.values()):
            # Partial takes can be recomputed statefully, preserving already finished models.
            if not args.resume:
                raise FileExistsError(next(p for p in destinations.values() if p.exists()))
        outputs = {m: [] for m in models}
        starts, quality, skipped = [], [], []
        count = int(float(row["duration_sec"]) // 30)
        if args.max_windows is not None:
            count = min(count, args.max_windows)
        for window in range(count):
            start = float(window * 30)
            try:
                video, imu24, qc = load_window(args.root, row, start, imu_description)
            except (ValueError, RuntimeError) as exc:
                skipped.append(dict(start_s=start, reason=str(exc)))
                continue
            for m, predictor in models.items():
                if not starts:
                    predictor.reset(predictor.statistics["bp0"]["mean"], reference_end_s=start)
                outputs[m].append(predictor.step(video, imu24, end_s=start + 30))
            starts.append(start)
            quality.append(qc)
        if not starts:
            statuses[name] = dict(status="excluded", reason="no_complete_usable_windows", skipped=skipped)
            continue
        for m, path in destinations.items():
            if not path.exists():
                values = outputs[m]
                payload = dict(session=np.asarray([name] * len(starts)), start_s=starts,
                               end_s=np.asarray(starts) + 30, target_names=np.asarray(["SBP", "DBP", "MAP"]),
                               calibrated=False, model_id=m, fold=models[m].fold, seed=models[m].seed,
                               source_manifest_sha256=config["manifest_sha256"],
                               initial_bp_surrogate_used=models[m].statistics["bp0"]["mean"],
                               interpretation="Surrogate-conditioned features; not calibrated BP measurements")
                for key in ("features", "joint_features"):
                    payload[key] = np.stack([o[key] for o in values])
                payload["surrogate_conditioned_delta_bp"] = np.stack([o["delta_bp"] for o in values])
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **payload)
                temporary.replace(path)
            exports[m].append(path)
        statuses[name] = dict(status="ok", windows=len(starts), quality=quality, skipped=skipped)
        write_json(args.output / "status.json", dict(completed=len(statuses), total=len(selected),
                   elapsed_s=time.monotonic() - started, takes=statuses))
        print(f"{index + 1}/{len(selected)} {name}: {len(starts)} windows; elapsed {time.monotonic() - started:.1f}s", flush=True)
    covered = {name for name, status in statuses.items() if status["status"] in {"ok", "cached"}}
    for m, paths in exports.items():
        directory = args.output / f"model{m}"
        if not (directory / "index.json").exists():
            cache_exports(paths, directory, m)
    covered_dir = args.output / "covered_splits"
    covered_dir.mkdir(exist_ok=True)
    for split, lines in split_lines.items():
        (covered_dir / f"{split}.csv").write_text("\n".join(
            line for line in lines if line.strip() and take_name(line.rsplit(None, 1)[0]) in covered) + "\n")
    write_json(args.output / "status.json", dict(completed=len(statuses), total=len(selected),
               eligible_takes=len(covered), elapsed_s=time.monotonic() - started, takes=statuses))
    print(f"Done: {len(covered)}/{len(selected)} takes; coverage-matched splits: {covered_dir}", flush=True)


if __name__ == "__main__":
    main()
