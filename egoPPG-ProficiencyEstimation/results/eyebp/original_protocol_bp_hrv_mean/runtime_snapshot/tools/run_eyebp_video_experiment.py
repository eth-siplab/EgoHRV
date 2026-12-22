"""Run the original 15-epoch Ego/Exo proficiency model augmented with BP.

Wait for the shared feature extraction, preserve its cohort, and use BF16 to
fit full-resolution TimeSformer on a single GPU without changing its inputs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "timesformer/datasets"))
from bp_features import take_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=("ego", "exo"), required=True)
    parser.add_argument("--corpus", type=Path, default=Path("results/eyebp/corpus"))
    parser.add_argument("--wait-for-features", action="store_true")
    args = parser.parse_args()
    # Index files are the last cache artifacts; covered_splits is written afterward.
    ready = args.corpus / "status.json"
    while True:
        if ready.exists():
            status = json.loads(ready.read_text())
            if (status.get("completed") == status.get("total") and
                (args.corpus / "model1/index.json").exists() and
                all((args.corpus / f"covered_splits/{s}.csv").exists() for s in ("train", "val", "test"))):
                break
        if not args.wait_for_features:
            raise RuntimeError("Feature extraction is not complete")
        print("Waiting for complete BP features and coverage-matched proficiency splits...", flush=True)
        time.sleep(30)
    split_dir = args.corpus / f"covered_{args.view}_splits"
    split_dir.mkdir(exist_ok=True)
    source = Path("/local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d") / args.view / "splits"
    counts = {}
    for split in ("train", "val", "test"):
        cohort = {take_name(line.rsplit(None, 1)[0]) for line in
                  (args.corpus / f"covered_splits/{split}.csv").read_text().splitlines() if line.strip()}
        lines = [line for line in (source / f"{split}.csv").read_text().splitlines()
                 if line.strip() and take_name(line.rsplit(None, 1)[0]) in cohort]
        if {take_name(line.rsplit(None, 1)[0]) for line in lines} != cohort:
            raise ValueError(f"Incomplete {args.view} views for the {split} proficiency cohort")
        (split_dir / f"{split}.csv").write_text("\n".join(lines) + "\n")
        counts[split] = len(lines)
    base = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((base / "configs/EgoExo4D/TimeSformer_egobp.yaml").read_text())
    cfg["DATA"]["PATH_TO_DATA_DIR"] = str(split_dir.resolve())
    cfg["DATA"]["BP_FEATURE_DIR"] = str((args.corpus / "model1").resolve())
    cfg["TRAIN"].update(BATCH_SIZE=1, AUTO_RESUME=True, EVAL_PERIOD=1, CHECKPOINT_PERIOD=1)
    cfg["TEST"]["BATCH_SIZE"] = 1
    cfg["SOLVER"]["USE_BF16"] = True
    cfg["TIMESFORMER"]["PRETRAINED_MODEL"] = "/local/home/bdemirel/.cache/torch/hub/checkpoints/jx_vit_base_p16_224-80ecf9dd.pth"
    cfg["GLOBAL_BATCH_SIZE"] = 64
    cfg["LOG_MODEL_INFO"] = False
    cfg["OUTPUT_DIR"] = str((args.corpus / f"video_{args.view}_bp").resolve())
    config_path = args.corpus / f"video_{args.view}_bp.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Starting {args.view} + BP proficiency: {counts}, 15 epochs, BF16", flush=True)
    subprocess.run([sys.executable, "-B", "-m", "tools.run_net", "--cfg", str(config_path)], check=True, cwd=base)


if __name__ == "__main__":
    main()
