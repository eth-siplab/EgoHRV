"""Train a take-level linear proficiency probe on frozen EyeBP exports.

Standardization and fitting use TRAIN only; regularization uses VAL only.
Participant overlap is rejected unless explicitly reproducing the legacy split.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "timesformer/datasets"))
from bp_features import FEATURE_DIMS, load_take_features, take_name
from prepare_eyebp_features import sha256

LABEL_NAMES = ("Novice", "Early Expert", "Intermediate Expert", "Late Expert")


def read_annotations(paths):
    annotations = {}
    for path in paths:
        for item in json.loads(Path(path).read_text())["annotations"]:
            name = take_name(item["video_paths"]["ego"])
            label = LABEL_NAMES.index(item["proficiency_score"])
            if name in annotations and annotations[name]["label"] != label:
                raise ValueError(f"Conflicting proficiency annotations for {name}")
            annotations[name] = dict(label=label, scenario=item["scenario_name"])
    return annotations


def read_split(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        video, label = line.rsplit(None, 1)
        name, label = take_name(video), int(label)
        if label not in range(4):
            raise ValueError(f"Expected proficiency labels 0..3: {path}")
        if name in rows and rows[name] != label:
            raise ValueError(f"Conflicting labels for {name}")
        rows[name] = label  # One observation per take, including exo/egoexo CSVs.
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def check_splits(splits, participants, allow_overlap=False):
    overlaps = {}
    for split, rows in splits.items():
        missing = [name for name in rows if participants.get(name) is None]
        if missing:
            raise ValueError(f"Missing participant IDs in {split}: {missing[:5]}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[a]) & set(splits[b]):
            raise ValueError(f"Takes overlap between {a} and {b}")
        common = {participants[n] for n in splits[a]} & {participants[n] for n in splits[b]}
        overlaps[f"{a}_{b}"] = len(common)
    if any(overlaps.values()) and not allow_overlap:
        raise ValueError(f"Participant overlap: {overlaps}. Generate participant-disjoint splits or explicitly use --allow-participant-overlap for legacy reproduction.")
    return overlaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--takes-json", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--bank", choices=tuple(FEATURE_DIMS), default="bp")
    parser.add_argument("--model", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-participant-overlap", action="store_true")
    parser.add_argument("--annotations", nargs="+", type=Path,
                        help="Official demonstrator annotation JSONs: verify labels and report each scenario")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    splits = {s: read_split(args.splits / f"{s}.csv") for s in ("train", "val", "test")}
    participants = {r["take_name"]: r.get("participant_uid") for r in json.loads(args.takes_json.read_text())}
    overlaps = check_splits(splits, participants, args.allow_participant_overlap)
    annotations = read_annotations(args.annotations) if args.annotations else None
    if annotations is not None:
        for rows in splits.values():
            for name, label in rows.items():
                if name not in annotations or annotations[name]["label"] != label:
                    raise ValueError(f"CSV does not match official proficiency annotation: {name}")
    arrays = {}
    for split, rows in splits.items():
        x = np.stack([load_take_features(args.cache, n, args.bank, args.model) for n in rows])
        arrays[split] = (x, np.asarray(list(rows.values())))
        if set(arrays[split][1]) != set(range(4)):
            raise ValueError(f"All four proficiency classes must be represented in {split}")
    candidates = []
    best = None
    for c in (0.001, 0.01, 0.1, 1., 10., 100.):
        probe = make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight="balanced", max_iter=2000, random_state=0))
        probe.fit(*arrays["train"])
        score = balanced_accuracy_score(arrays["val"][1], probe.predict(arrays["val"][0]))
        candidates.append(dict(C=c, val_balanced_accuracy=float(score)))
        if best is None or score > best[0]:
            best = (score, c, probe)
    scores, predictions = {}, {}
    for split, (x, y) in arrays.items():
        pred = best[2].predict(x)
        scores[split] = dict(n=len(y), accuracy=float(accuracy_score(y, pred)),
                             balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                             macro_f1=float(f1_score(y, pred, labels=range(4), average="macro", zero_division=0)),
                             confusion_matrix=confusion_matrix(y, pred, labels=range(4)).tolist())
        if annotations is not None:
            scenarios = np.asarray([annotations[n]["scenario"] for n in splits[split]])
            scores[split]["per_scenario"] = {
                scenario: dict(n=int((scenarios == scenario).sum()),
                               accuracy=float(accuracy_score(y[scenarios == scenario], pred[scenarios == scenario])))
                for scenario in sorted(set(scenarios))}
        predictions[f"{split}_take"] = np.asarray(list(splits[split]))
        predictions[f"{split}_target"] = y
        predictions[f"{split}_prediction"] = pred
        predictions[f"{split}_probability"] = best[2].predict_proba(x)
    result = dict(task="demonstrator_proficiency_classification", label_names=LABEL_NAMES,
                  model=args.model, bank=args.bank, calibrated=False,
                  interpretation="Surrogate-conditioned transfer; not calibrated physiological BP",
                  selected_C=best[1], selection_metric="validation balanced accuracy",
                  candidates=candidates, participant_overlaps=overlaps, metrics=scores,
                  cache_index=json.loads((args.cache / "index.json").read_text()),
                  split_hashes={s: sha256(args.splits / f"{s}.csv") for s in splits},
                  takes_json_sha256=sha256(args.takes_json),
                  annotation_hashes={str(p): sha256(p) for p in args.annotations or []},
                  splits=str(args.splits.resolve()), takes_json=str(args.takes_json.resolve()))
    args.output.mkdir(parents=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(args.output / "predictions.npz", **predictions)
    # Numeric probe parameters permit inference without loading a pickle.
    scaler, classifier = best[2].steps[0][1], best[2].steps[1][1]
    np.savez_compressed(args.output / "probe.npz", mean=scaler.mean_, scale=scaler.scale_,
                        coef=classifier.coef_, intercept=classifier.intercept_, classes=classifier.classes_)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
