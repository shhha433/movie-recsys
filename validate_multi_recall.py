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
    total = leaks = 0
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    cursor = 0
    while cursor < len(rows):
        group = rows[cursor: cursor + 5]
        if len(group) != 5:
            raise ValueError("hard-negative 文件末尾存在不完整样本组")
        positive = group[0]
        uid = int(positive["user_id"])
        target = int(positive["target_item_id"])
        if int(positive["label"]) != 1:
            raise ValueError(f"第 {cursor + 1} 行应是正样本")
        history = {int(x) for x in positive["history"].split() if x != "0"}
        prior = set(seen[uid])
        for row in group[1:]:
            if int(row["user_id"]) != uid or int(row["label"]) != 0:
                raise ValueError("负样本没有紧跟所属正样本，或 label 不是 0")
            item = int(row["target_item_id"])
            total += 1
            if item in prior or item in history or item == target:
                leaks += 1
        # A positive target is visible only to later groups.
        seen[uid].update(history)
        seen[uid].add(target)
        cursor += 5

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
