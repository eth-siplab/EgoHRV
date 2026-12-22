"""Extract frozen BP inputs, then train/evaluate four-class proficiency probes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/eyebp/corpus"))
    parser.add_argument("--models", type=int, choices=(1, 2, 3), nargs="+", default=[1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tools = Path(__file__).resolve().parent
    command = [sys.executable, "-B", str(tools / "extract_egoexo_eyebp.py"),
               "--output", str(args.output), "--models", *map(str, args.models),
               "--device", args.device, "--threads", str(args.threads)]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)
    annotation_root = Path("/local/data/shared/EgoExo4D/annotations")
    summary = []
    for model in sorted(set(args.models)):
        for bank in ("bp", "joint", "full"):
            destination = args.output / f"proficiency_model{model}_{bank}"
            if not (args.resume and (destination / "metrics.json").exists()):
                subprocess.run([sys.executable, "-B", str(tools / "evaluate_eyebp_proficiency.py"),
                                "--splits", str(args.output / "covered_splits"),
                                "--takes-json", "/mnt/scratch/bdemirel/egoexo4d_eye_imu_v2/takes.json",
                                "--cache", str(args.output / f"model{model}"), "--model", str(model),
                                "--bank", bank, "--output", str(destination),
                                "--allow-participant-overlap",  # Preserve the repo's original protocol.
                                "--annotations", str(annotation_root / "proficiency_demonstrator_train.json"),
                                str(annotation_root / "proficiency_demonstrator_val.json")], check=True)
            result = json.loads((destination / "metrics.json").read_text())
            for split, metrics in result["metrics"].items():
                summary.append(dict(model=model, bank=bank, split=split, n=metrics["n"],
                                    accuracy=metrics["accuracy"], balanced_accuracy=metrics["balanced_accuracy"],
                                    macro_f1=metrics["macro_f1"]))
    with (args.output / "proficiency_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Proficiency results: {args.output / 'proficiency_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
