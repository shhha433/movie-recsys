"""Tune and apply weighted reciprocal-rank fusion on saved recall channels."""

import argparse
import itertools
import json
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="multi_recall/valid_candidates.npz")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--grid-popular", default="0,0.25,0.5,1.0")
    parser.add_argument("--grid-itemcf", default="0.5,1.0")
    parser.add_argument("--grid-two-tower", default="0.5,1.0")
    parser.add_argument("--output-json", default="multi_recall/fusion_best.json")
    parser.add_argument("--output-candidates", default=None)
    return parser.parse_args()


def fuse_weighted(channels, weights, targets, k, rrf_k):
    n = len(targets)
    output = np.full((n, k), -1, dtype=np.int64)
    scores_out = np.zeros((n, k), dtype=np.float32)
    hits = 0
    for row in range(n):
        scores = {}
        for name, rows in channels.items():
            weight = weights[name]
            for rank, item in enumerate(rows[row], start=1):
                item = int(item)
                if item > 0:
                    scores[item] = scores.get(item, 0.0) + weight / (rrf_k + rank)
        ranked = sorted(scores, key=lambda item: (-scores[item], item))[:k]
        output[row, :len(ranked)] = ranked
        scores_out[row, :len(ranked)] = [scores[x] for x in ranked]
        hits += int(targets[row] in ranked)
    return output, scores_out, hits / n


def main():
    args = parse_args()
    data = np.load(args.candidates)
    targets = data["targets"].astype(np.int64)
    channels = {
        "popular": data["popular"].astype(np.int64),
        "itemcf": data["itemcf"].astype(np.int64),
        "two_tower": data["two_tower"].astype(np.int64),
    }

    grids = {
        "popular": [float(x) for x in args.grid_popular.split(",")],
        "itemcf": [float(x) for x in args.grid_itemcf.split(",")],
        "two_tower": [float(x) for x in args.grid_two_tower.split(",")],
    }
    best = None
    for values in itertools.product(
        grids["popular"], grids["itemcf"], grids["two_tower"]
    ):
        weights = dict(zip(("popular", "itemcf", "two_tower"), values))
        output, scores, recall = fuse_weighted(
            channels, weights, targets, args.k, args.rrf_k
        )
        print(f"weights={weights} Recall@{args.k}={recall:.6f}")
        if best is None or recall > best[0]:
            best = (recall, weights, output, scores)

    recall, weights, output, scores = best
    print(f"\nBEST Recall@{args.k}={recall:.6f} weights={weights}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump({"k": args.k, "rrf_k": args.rrf_k, "recall": recall, "weights": weights}, fh, indent=2)

    if args.output_candidates:
        payload = {key: data[key] for key in data.files}
        payload["fused_candidates"] = output
        payload["fused_scores"] = scores
        np.savez(args.output_candidates, **payload)
        print(f"保存融合候选：{args.output_candidates}")


if __name__ == "__main__":
    main()
