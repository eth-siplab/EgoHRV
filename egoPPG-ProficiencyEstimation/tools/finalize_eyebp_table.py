"""Report video + BP proficiency and the repository's Ego/Exo late fusion."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from evaluate_eyebp_proficiency import read_annotations
from bp_features import take_name


def load_view(corpus, view, split_root=None):
    directory = corpus / f"video_{view}_bp/results"
    scores = np.load(directory / "predictions.npy", allow_pickle=False)
    labels = np.load(directory / "labels.npy", allow_pickle=False)
    rows = [line.rsplit(None, 1) for line in
            ((split_root or corpus) / f"covered_{view}_splits/test.csv").read_text().splitlines() if line.strip()]
    if scores.shape != (len(rows), 4) or labels.shape != (len(rows),):
        raise ValueError(f"Prediction shape does not match {view} test CSV")
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite {view} proficiency predictions")
    probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    by_take, targets = {}, {}
    for index, (path, label) in enumerate(rows):
        name, label = take_name(path), int(label)
        if labels[index] != label:
            raise ValueError(f"Prediction label mismatch for {name}")
        by_take.setdefault(name, []).append(probabilities[index])
        if name in targets and targets[name] != label:
            raise ValueError(f"Inconsistent view labels for {name}")
        targets[name] = label
    return {n: np.mean(p, axis=0) for n, p in by_take.items()}, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("results/eyebp/corpus"))
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--split-root", type=Path, help="Original split directory root when shared by another method")
    parser.add_argument("--method", choices=("bp", "bp_hrv"), default="bp")
    args = parser.parse_args()
    while True:
        paths = [args.corpus / f"video_{v}_bp/results/labels.npy" for v in ("ego", "exo")]
        if all(p.exists() for p in paths):
            break
        if not args.wait:
            raise RuntimeError("Ego + BP and Exo + BP test predictions are not both ready")
        print("Waiting for Ego + BP and Exo + BP proficiency predictions...", flush=True)
        time.sleep(30)
    ego, labels = load_view(args.corpus, "ego", args.split_root)
    exo, exo_labels = load_view(args.corpus, "exo", args.split_root)
    if labels != exo_labels:
        raise ValueError("Ego and Exo proficiency cohorts/labels must match")
    annotation_root = Path("/local/data/shared/EgoExo4D/annotations")
    annotations = read_annotations([annotation_root / f"proficiency_demonstrator_{s}.json" for s in ("train", "val")])
    names = sorted(labels)
    targets = np.asarray([labels[n] for n in names])
    if any(annotations[n]["label"] != labels[n] for n in names):
        raise ValueError("Predictions do not match official proficiency targets")
    method = args.method
    ego_key, exo_key, combined_key = f"ego_{method}", f"exo_{method}", f"ego_exo_{method}"
    matrices = {ego_key: np.stack([ego[n] for n in names]), exo_key: np.stack([exo[n] for n in names]),
                combined_key: np.stack([.5 * (ego[n] + exo[n]) for n in names])}
    scenarios = np.asarray([annotations[n]["scenario"] for n in names])
    display = {"Basketball": "Basketball", "Cooking": "Cooking", "Dancing": "Dance",
               "Music": "Music", "Bouldering": "Rock Climbing", "Soccer": "Soccer", "Overall": None}
    results = {}
    for label, scenario in display.items():
        mask = np.ones(len(names), dtype=bool) if scenario is None else scenarios == scenario
        results[label] = dict(n=int(mask.sum()), **{
            key: float(100 * np.mean(matrix[mask].argmax(1) == targets[mask])) if mask.any() else None
            for key, matrix in matrices.items()})
    template = Path(__file__).resolve().parents[1] / "results/eyebp/proficiency_bp_table_template.tex"
    lines = []
    for line in template.read_text().splitlines():
        name = line.strip().split("&", 1)[0].strip()
        if name in results and "&" in line:
            parts = line.split("&")
            for column, key in ((3, ego_key), (5, exo_key), (7, combined_key)):
                score = results[name][key]
                parts[column] = (" -- " if score is None else f" {score:.2f} ") + (r"\\" if column == 7 else "")
            line = "&".join(parts)
        lines.append(line)
    latex = "\n".join(lines) + "\n"
    caption_start = latex.index("    \\caption{")
    caption_end = latex.index("    \\label{", caption_start)
    protocol_path = args.corpus / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    full_cohort_mean = protocol is not None and protocol.get("token_mean_fit_split") == "train"
    cohort_text = (f"    BP columns use all {len(names)} original test takes; "
                   f"{protocol['counts']['test']['imputed']} short takes use TRAIN mean BP tokens.\n"
                   if full_cohort_mean else
                   f"    BP columns use {len(names)} shared BP-eligible test takes and surrogate-conditioned BP features.\n")
    baseline_text = ("    Other columns retain the supplied reference baseline values.\n"
                     if full_cohort_mean else
                     "    Other columns retain the supplied reference baseline values from the original cohort;\n"
                     "    they require matched-cohort reevaluation before a direct comparison.\n")
    latex = latex[:caption_start] + (
        "    \\caption{\\textbf{Proficiency estimation on EgoExo4D.} Accuracy (\\%).\n"
        + cohort_text +
        "    Ego + Exo + BP averages Ego probabilities and mean Exo-camera probabilities.\n"
        + baseline_text +
        "    BP inputs are surrogate-conditioned features, including imputed tokens, rather than calibrated measurements.}\n") + latex[caption_end:]
    if method == "bp_hrv":
        latex = latex.replace(" + BP (ours)", " + BP + HRV (ours)")
        latex = latex.replace("BP columns use", "BP + HRV columns use")
        latex = latex.replace("Ego + Exo + BP averages", "Ego + Exo + BP + HRV averages")
        latex = latex.replace("tab:results_timesformer_bp", "tab:results_timesformer_bp_hrv")
    (args.corpus / f"proficiency_{method}_table.tex").write_text(latex)
    (args.corpus / f"proficiency_{method}_metrics.json").write_text(json.dumps(
        dict(task="four-class demonstrator proficiency", results=results, test_takes=names,
             method=method,
             fusion="0.5 * Ego softmax + 0.5 * mean Exo-camera softmax",
             protocol=protocol,
             baseline_columns="supplied references" if full_cohort_mean else "supplied references; different cohort"), indent=2))
    with (args.corpus / f"proficiency_{method}_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scenario", "n", *matrices])
        writer.writeheader()
        writer.writerows(dict(scenario=n, **r) for n, r in results.items())
    print(f"Finished proficiency table: {args.corpus / f'proficiency_{method}_table.tex'}", flush=True)


if __name__ == "__main__":
    main()
