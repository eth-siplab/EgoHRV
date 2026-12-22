"""Make participant-disjoint validation while preserving the existing test set.

Pool the legacy train/val takes, remove all test participants, then hold out
validation participants. Existing split files are never edited.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from evaluate_eyebp_proficiency import check_splits, read_split
from bp_features import take_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--takes-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of development participants")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    original = {s: read_split(args.source / f"{s}.csv") for s in ("train", "val", "test")}
    people = {r["take_name"]: r.get("participant_uid") for r in json.loads(args.takes_json.read_text())}
    check_splits(original, people, allow_overlap=True)
    test_people = {people[n] for n in original["test"]}
    development = {**original["train"], **original["val"]}
    excluded = sorted(n for n in development if people[n] in test_people)
    names = np.asarray([n for n in development if n not in excluded])
    groups = np.asarray([people[n] for n in names])
    train_idx, val_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=args.val_fraction, random_state=args.seed).split(names, groups=groups))
    splits = dict(train={n: development[n] for n in names[train_idx]},
                  val={n: development[n] for n in names[val_idx]}, test=original["test"])
    check_splits(splits, people)
    for split, rows in splits.items():
        if set(rows.values()) != set(range(4)):
            raise ValueError(f"Missing classes in {split}; choose a different seed before any model fitting")
    raw = {}
    for split in ("train", "val", "test"):
        for line in (args.source / f"{split}.csv").read_text().splitlines():
            if line.strip():
                name = take_name(line.rsplit(None, 1)[0])
                raw.setdefault(name, []).append(line)
    args.output.mkdir(parents=True)
    for split, rows in splits.items():
        # Keep every source view once; test contents stay byte-for-byte original.
        lines = [line for name in rows for line in dict.fromkeys(raw[name])]
        content = (args.source / "test.csv").read_text() if split == "test" else "\n".join(lines) + "\n"
        (args.output / f"{split}.csv").write_text(content)
    report = dict(seed=args.seed, validation_participant_fraction=args.val_fraction,
                  source=str(args.source.resolve()), excluded_test_participant_takes=excluded,
                  counts={s: dict(takes=len(r), participants=len({people[n] for n in r})) for s, r in splits.items()},
                  participant_overlaps=check_splits(splits, people))
    (args.output / "protocol.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
