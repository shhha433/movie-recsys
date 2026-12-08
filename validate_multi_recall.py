"""Validate multi-recall candidate files and generated hard negatives."""

import argparse
import csv
from collections import defaultdict

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--hard-negatives", default=None)
    parser.add_argument("--n-items", type=int, default=3884)
    return parser.parse_args()


def validate_candidates(path, n_items):
    data = np.load(path)
    fused = data["fused_candidates"]
    targets = data["targets"]
    if fused.ndim != 2 or len(fused) != len(targets):
        raise ValueError("fused_candidates/targets shape mismatch")
    if np.any(fused < 0) or np.any(fused >= n_items):
        raise ValueError("candidate contains -1 or an out-of-range item index")
    if any(len(set(row.tolist())) != len(row) for row in fused):
        raise ValueError("a user has duplicate candidates after fusion")
    if np.any(targets <= 0) or np.any(targets >= n_items):
        raise ValueError("target contains an invalid item index")
    print(
        f"{path}: rows={len(fused)} k={fused.shape[1]} "
        f"recall={np.mean(np.any(fused == targets[:, None], axis=1)):.6f}"
    )


def validate_hard_negatives(path):
    seen = defaultdict(set)
    current = None
    total = leaks = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            uid = int(row["user_id"])
            item = int(row["target_item_id"])
            if int(row["label"]) == 1:
                history = {int(x) for x in row["history"].split() if x != "0"}
                seen[uid].update(history)
                current = (uid, item, history)
            else:
                if current is None or uid != current[0]:
                    raise ValueError("negative row does not follow its positive group")
                total += 1
                if item in seen[uid] or item == current[1]:
                    leaks += 1
    if leaks:
        raise ValueError(f"{leaks} hard negatives leak target/history/prior likes")
    print(f"{path}: negatives={total} leaks=0")


def main():
    args = parse_args()
    validate_candidates(args.candidates, args.n_items)
    if args.hard_negatives:
        validate_hard_negatives(args.hard_negatives)
    print("multi-recall validation passed")


if __name__ == "__main__":
    main()
