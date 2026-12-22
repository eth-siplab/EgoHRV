"""Queue the repository HRV encoder + BP fusion after current BP runs finish."""
import argparse
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import time

import yaml

from prepare_eyebp_features import sha256
from bp_features import take_name
from hrv_features import load_hrv_tokens


def dependency_finished(root):
    """Require the final table and successful end-of-test logs for both views."""
    if not (root / "proficiency_bp_metrics.json").exists():
        return False
    jobs = json.loads((root / "running_jobs.json").read_text())
    for view in ("ego", "exo"):
        log = root / jobs[view].get("log", f"{view}_training.log")
        if not log.exists() or '"split": "test_final"' not in log.read_text(errors="replace"):
            return False
        pid = jobs[view]["pid"]
        proc = Path(f"/proc/{pid}")
        try:
            cmd = (proc / "cmdline").read_bytes().decode().split("\0")
            state = (proc / "stat").read_text().split(") ", 1)[1].split()[0]
        except FileNotFoundError:
            continue
        configured = Path(jobs[view].get("config", root / f"video_{view}_bp.yaml"))
        if not configured.is_absolute():
            configured = root / configured
        if state != "Z" and "tools.run_net" in cmd and str(configured) in cmd:
            return False
    return True


def prepare(dependency, output, hrv_root):
    if output.exists():
        raise FileExistsError(output)
    records = {}
    for split in ("train", "val", "test"):
        source = dependency / f"covered_ego_splits/{split}.csv"
        names = {take_name(line.rsplit(None, 1)[0]) for line in source.read_text().splitlines() if line.strip()}
        for name in sorted(names):
            tokens = load_hrv_tokens(hrv_root, name)
            path = hrv_root / f"{name}_hrs.npy"
            records[name] = dict(split=split, length=len(tokens) // 2, sha256=sha256(path))
    output.mkdir(parents=True)
    for view in ("ego", "exo"):
        cfg = yaml.safe_load((dependency / f"video_{view}_bp.yaml").read_text())
        cfg["DATA"].update(USE_BP_HRV=True, USE_BP=True, USE_HRV=True, USE_PHYS=False,
                           HRV_FEATURE_DIR=str(hrv_root.resolve()))
        cfg["OUTPUT_DIR"] = str((output / f"video_{view}_bp").resolve())
        cfg["TRAIN"]["AUTO_RESUME"] = False
        (output / f"video_{view}_bp_hrv.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    protocol = dict(method="BP + repository HRV temporal encoder", dependency=str(dependency),
                    bp_cache=str((dependency / "model1").resolve()),
                    bp_imputation="preserved TRAIN-only mean-token fallback for short takes",
                    bp_projection_dim=50, hrv_projection_dim=128,
                    hrv_root=str(hrv_root.resolve()), hrv_format="interleaved predicted HR mean/log-variance",
                    hrv_architecture="existing two-layer Transformer + learned temporal attention pooling",
                    hrv_files=records,
                    source_generator="egoPPG/ml/trainer/PhysNetSA_hrv_Trainer.py",
                    source_loader="timesformer/datasets/egoexo4d.py",
                    reporting="separate joint-method table; equal Ego and mean-Exo probability fusion")
    bp_protocol = json.loads((dependency / "protocol.json").read_text())
    protocol.update(token_mean_fit_split=bp_protocol["token_mean_fit_split"],
                    counts=bp_protocol["counts"], source_split_hashes=bp_protocol["source_split_hashes"])
    # Pin queued code now so later workspace edits cannot affect these workers.
    base = Path(__file__).resolve().parents[1]
    runtime = output / "runtime_snapshot"
    for directory in ("tools", "timesformer"):
        shutil.copytree(base / directory, runtime / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    template = runtime / "results/eyebp/proficiency_bp_table_template.tex"
    template.parent.mkdir(parents=True)
    shutil.copyfile(base / "results/eyebp/proficiency_bp_table_template.tex", template)
    protocol["runtime_snapshot"] = str(runtime)
    protocol["runtime_source_hashes"] = {str(p.relative_to(runtime)): sha256(p) for p in runtime.rglob("*.py")}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency", type=Path, default=Path("results/eyebp/original_protocol_bp_mean"))
    parser.add_argument("--output", type=Path, default=Path("results/eyebp/original_protocol_bp_hrv_mean"))
    parser.add_argument("--hrv-root", type=Path, default=Path("/local/home/bdemirel/Projects/HRV_ego/predicted_hrs_v/egoPPG/egoexo4d"))
    parser.add_argument("--prepared", action="store_true", help="Resume an already validated waiting queue")
    args = parser.parse_args()
    args.dependency = args.dependency.resolve()
    args.output = args.output.resolve()
    if args.prepared:
        protocol = json.loads((args.output / "protocol.json").read_text())
        if protocol["dependency"] != str(args.dependency):
            raise ValueError("Prepared dependency differs")
    else:
        protocol = prepare(args.dependency, args.output, args.hrv_root)
    queue_file = args.output / "queue_status.json"
    queue_file.write_text(json.dumps(dict(status="waiting_for_both_BP_runs", dependency=str(args.dependency)), indent=2))
    print(f"Validated {len(protocol['hrv_files'])} HRV files; waiting for both BP runs and table", flush=True)
    while not dependency_finished(args.dependency):
        time.sleep(30)
    print("Both BP runs finished. Starting fresh BP + HRV training.", flush=True)
    base = args.output / "runtime_snapshot"
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    children = []
    jobs = {}
    for view, gpus in (("ego", "0"), ("exo", "3,6")):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpus, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
                   MPLCONFIGDIR=f"/tmp/eyebp_hrv_{view}")
        command = [sys.executable, "-u", "-B", "-m", "tools.run_net", "--cfg",
                   str(args.output / f"video_{view}_bp_hrv.yaml")]
        if view == "exo":
            command += ["--init_method", f"tcp://127.0.0.1:{port}"]
        with (args.output / f"{view}_training.log").open("x") as log:
            child = subprocess.Popen(command, cwd=base, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child)
        jobs[view] = dict(pid=child.pid, gpus=gpus, config=command[command.index("--cfg") + 1])
    (args.output / "running_jobs.json").write_text(json.dumps(jobs, indent=2))
    queue_file.write_text(json.dumps(dict(status="training", jobs=jobs), indent=2))
    codes = [child.wait() for child in children]
    if any(codes):
        queue_file.write_text(json.dumps(dict(status="failed", return_codes=codes), indent=2))
        raise RuntimeError(f"Joint-method training failed: {codes}; see per-view logs")
    subprocess.run([sys.executable, "-B", str(base / "tools/finalize_eyebp_table.py"),
                    "--corpus", str(args.output), "--split-root", str(args.dependency),
                    "--method", "bp_hrv"], cwd=base, check=True)
    queue_file.write_text(json.dumps(dict(status="complete"), indent=2))
    print("BP + HRV proficiency table complete", flush=True)


if __name__ == "__main__":
    main()
