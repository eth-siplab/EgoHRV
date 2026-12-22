"""Run matched downstream BP+HRV seeds 0/1/2 with memory-aware GPU queuing."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml


def save(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def free_gpus():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    rows = [tuple(int(x.strip()) for x in line.split(",")) for line in result.stdout.splitlines()]
    return sorted((r for r in rows if r[0] != 7 and r[1] >= 8000), key=lambda r: (r[2], -r[1]))


def prepare(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    snapshot = output / "runtime_snapshot"
    shutil.copytree(source / "runtime_snapshot", snapshot,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    protocol = json.loads((source / "protocol.json").read_text())
    protocol.update(seeds=[0, 1, 2], seed_scope="downstream proficiency initialization/sampling only; frozen BP model1 unchanged",
                    standard_deviation="sample standard deviation, ddof=1",
                    existing_ego_seed10="excluded from three-seed statistics",
                    existing_exo_seed0="reused epoch-15 checkpoint/predictions",
                    source_run=str(source), maximum_parallel_jobs=2, minimum_free_memory_mib=8000)
    save(output / "protocol.json", protocol)
    for seed in (0, 1, 2):
        directory = output / f"seed_{seed}"
        directory.mkdir()
        save(directory / "protocol.json", protocol)
        for view in ("ego", "exo"):
            cfg = yaml.safe_load((source / f"video_{view}_bp_hrv.yaml").read_text())
            cfg["RNG_SEED"] = seed
            devices = 1 if view == "ego" else 2
            cfg["NUM_GPUS"] = devices
            cfg["TRAIN"].update(BATCH_SIZE=devices, AUTO_RESUME=True)
            cfg["TEST"]["BATCH_SIZE"] = devices
            cfg["OUTPUT_DIR"] = str(directory / f"video_{view}_bp")
            (directory / f"{view}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (output / "seed_0/video_exo_bp").symlink_to(source / "video_exo_bp", target_is_directory=True)


def report(source, output, seed):
    snapshot = output / "runtime_snapshot"
    split_root = Path(json.loads((source / "protocol.json").read_text())["dependency"])
    subprocess.run([sys.executable, "-B", str(snapshot / "tools/finalize_eyebp_table.py"),
                    "--corpus", str(output / f"seed_{seed}"), "--split-root", str(split_root),
                    "--method", "bp_hrv"], cwd=snapshot, check=True)


def aggregate(output):
    results = [json.loads((output / f"seed_{s}/proficiency_bp_hrv_metrics.json").read_text()) for s in (0, 1, 2)]
    if any(r["test_takes"] != results[0]["test_takes"] for r in results):
        raise ValueError("Three-seed cohorts do not match")
    methods = ("ego_bp_hrv", "exo_bp_hrv", "ego_exo_bp_hrv")
    rows = []
    for scenario in results[0]["results"]:
        row = dict(scenario=scenario, n=results[0]["results"][scenario]["n"])
        for method in methods:
            values = [r["results"][scenario][method] for r in results]
            row[f"{method}_mean"] = float(np.mean(values))
            row[f"{method}_std"] = float(np.std(values, ddof=1))
            row[f"{method}_seeds"] = values
        rows.append(row)
    save(output / "three_seed_metrics.json", dict(seeds=[0, 1, 2], std_ddof=1, results=rows))
    fields = [k for k in rows[0] if not k.endswith("_seeds")]
    with (output / "three_seed_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    lines = [r"\begin{table*}", r"\centering", r"\begin{tabular}{lccc}", r"\toprule",
             r"Scenario & Ego + BP + HRV & Exo + BP + HRV & Ego + Exo + BP + HRV \\", r"\midrule"]
    for row in rows:
        cells = [row["scenario"]] + [f"${row[m + '_mean']:.2f} \\pm {row[m + '_std']:.2f}$" for m in methods]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Proficiency accuracy (\%): mean $\pm$ sample standard deviation across matched seeds 0, 1, 2. All 448 test takes are retained; short takes use TRAIN-only mean BP tokens. Frozen BP model1 is fixed across seeds.}",
              r"\label{tab:bp_hrv_three_seeds}", r"\end{table*}"]
    (output / "three_seed_table.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/eyebp/original_protocol_bp_hrv_mean"))
    parser.add_argument("--output", type=Path, default=Path("results/eyebp/bp_hrv_three_seeds"))
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    prepare(source, output)
    order = (("ego", 0), ("exo", 1), ("ego", 1), ("exo", 2), ("ego", 2))
    jobs = {f"{v}_{s}": dict(view=v, seed=s, status="pending", attempts=0) for v, s in order}
    save(output / "status.json", dict(status="waiting_for_seed0_final_evaluation", jobs=jobs))
    # Recover the completed original run's final report first; epoch-5 results are excluded.
    final_log = source / "final_exo_evaluation.log"
    while not (final_log.exists() and '"split": "test_final"' in final_log.read_text(errors="replace")):
        time.sleep(30)
    snapshot = output / "runtime_snapshot"
    split_root = Path(json.loads((source / "protocol.json").read_text())["dependency"])
    subprocess.run([sys.executable, "-B", str(snapshot / "tools/finalize_eyebp_table.py"),
                    "--corpus", str(source), "--split-root", str(split_root), "--method", "bp_hrv"], check=True)
    save(source / "queue_status.json", dict(status="complete", evaluation_recovered=True))
    active, reported = {}, set()
    while True:
        for key, (process, handle) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            handle.close(); active.pop(key)
            job = jobs[key]; job["return_code"] = code
            if code == 0 and (output / f"seed_{job['seed']}/video_{job['view']}_bp/results/labels.npy").exists():
                job["status"] = "complete"
            else:
                job["status"] = "pending" if job["attempts"] < 3 else "failed"
                job["retry_after"] = time.time() + 600
        if any(j["status"] == "failed" for j in jobs.values()):
            save(output / "status.json", dict(status="failed", jobs=jobs))
            raise RuntimeError("A seed job failed repeatedly; see its training log")
        for seed in (0, 1, 2):
            ready = all((output / f"seed_{seed}/video_{v}_bp/results/labels.npy").exists() for v in ("ego", "exo"))
            completed = all(j["status"] == "complete" for j in jobs.values() if j["seed"] == seed)
            if ready and completed and seed not in reported:
                report(source, output, seed); reported.add(seed)
        if len(reported) == 3:
            aggregate(output)
            save(output / "status.json", dict(status="complete", jobs=jobs))
            break
        used = {g for k in active for g in jobs[k]["gpus"]}
        available = [row for row in free_gpus() if row[0] not in used]
        while available and len(active) < 2:
            pending = next((j for j in jobs.values() if j["status"] == "pending" and j.get("retry_after", 0) <= time.time()), None)
            if pending is None:
                break
            needed = 1 if pending["view"] == "ego" else 2
            if len(available) < needed:
                break
            allocation = available[:needed]
            available = available[needed:]
            gpus = [row[0] for row in allocation]
            key = f"{pending['view']}_{pending['seed']}"
            cfg = output / f"seed_{pending['seed']}/{pending['view']}.yaml"
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
                       MPLCONFIGDIR=f"/tmp/eyebp_seed_{key}", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            handle = (output / f"seed_{pending['seed']}/{pending['view']}_training.log").open("a")
            command = [sys.executable, "-u", "-B", "-m", "tools.run_net", "--cfg", str(cfg)]
            if needed > 1:
                import socket
                sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
                command += ["--init_method", f"tcp://127.0.0.1:{port}"]
            process = subprocess.Popen(command,
                                       cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            pending.update(status="running", gpus=gpus, pid=process.pid, attempts=pending["attempts"] + 1)
            active[key] = (process, handle)
            print(f"Started {key} on GPUs {gpus}; free memory {[r[1] for r in allocation]} MiB", flush=True)
        save(output / "status.json", dict(status="running", jobs=jobs, reported_seeds=sorted(reported)))
        time.sleep(30)


if __name__ == "__main__":
    main()
