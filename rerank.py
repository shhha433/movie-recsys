"""Business-aware re-ranking after DIN.

This stage performs MMR diversity mixing with an optional popularity penalty.
It does not alter recall or fine-ranking scores; it only changes the final list.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import two_tower as tt
from rank_eval import rank_metric_vectors


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranked", required=True, help="NPZ written by rank_eval.py")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mmr-lambda", type=float, default=0.75)
    parser.add_argument("--popularity-penalty", type=float, default=0.05)
    parser.add_argument("--output-npz", default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def genre_similarity():
    item2idx, n_items = tt.build_vocab()
    genres = torch.tensor(tt.build_genre_matrix(item2idx), dtype=torch.float32)
    genres = F.normalize(genres, p=2, dim=1)
    return torch.matmul(genres, genres.T).numpy(), n_items


def rerank_row(candidates, scores, similarity, popularity, args):
    candidates = [int(x) for x in candidates if int(x) > 0]
    if not candidates:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    utility = torch.sigmoid(torch.tensor(scores[: len(candidates)])).numpy()
    max_popularity = max(1, int(popularity.max()))
    pop_penalty = popularity[candidates].astype(np.float32) / max_popularity

    selected = []
    remaining = list(range(len(candidates)))
    mmr_scores = []
    while remaining and len(selected) < args.top_k:
        best_index = None
        best_value = -np.inf
        for index in remaining:
            redundancy = 0.0
            if selected:
                redundancy = max(
                    float(similarity[candidates[index], candidates[j]])
                    for j in selected
                )
            value = (
                args.mmr_lambda * float(utility[index])
                - (1.0 - args.mmr_lambda) * redundancy
                - args.popularity_penalty * float(pop_penalty[index])
            )
            if value > best_value:
                best_value = value
                best_index = index
        selected.append(best_index)
        mmr_scores.append(best_value)
        remaining.remove(best_index)

    return (
        np.asarray([candidates[index] for index in selected], dtype=np.int64),
        np.asarray(mmr_scores, dtype=np.float32),
    )


def main():
    args = parse_args()
    if not 0 <= args.mmr_lambda <= 1:
        raise ValueError("--mmr-lambda 必须在 [0,1]")

    data = np.load(args.ranked)
    if "din_candidates" not in data.files:
        raise ValueError("ranked NPZ 缺少 din_candidates，请用新版 rank_eval.py 生成")

    din = data["din_candidates"].astype(np.int64)
    din_scores = data["din_scores"].astype(np.float32)
    targets = data["targets"].astype(np.int64)
    popularity = data["item_popularity"].astype(np.int64)
    similarity, n_items = genre_similarity()

    mixed = np.full((len(targets), args.top_k), -1, dtype=np.int64)
    mixed_scores = np.zeros((len(targets), args.top_k), dtype=np.float32)
    for row in range(len(targets)):
        items, scores = rerank_row(
            din[row],
            din_scores[row],
            similarity,
            popularity,
            args,
        )
        mixed[row, : len(items)] = items
        mixed_scores[row, : len(scores)] = scores

    base_hit, base_ndcg, base_mrr = rank_metric_vectors(
        din[:, : args.top_k], targets, args.top_k
    )
    mixed_hit, mixed_ndcg, mixed_mrr = rank_metric_vectors(
        mixed, targets, args.top_k
    )
    result = {
        "top_k": args.top_k,
        "mmr_lambda": args.mmr_lambda,
        "popularity_penalty": args.popularity_penalty,
        "din": {
            f"HR@{args.top_k}": float(base_hit.mean()),
            f"NDCG@{args.top_k}": float(base_ndcg.mean()),
            "MRR": float(base_mrr.mean()),
        },
        "mixed": {
            f"HR@{args.top_k}": float(mixed_hit.mean()),
            f"NDCG@{args.top_k}": float(mixed_ndcg.mean()),
            "MRR": float(mixed_mrr.mean()),
        },
    }

    print("=" * 66)
    print(f"{'排序':<20}{'HR':>12}{'NDCG':>12}{'MRR':>12}")
    print(f"{'DIN':<20}{base_hit.mean():>12.6f}{base_ndcg.mean():>12.6f}{base_mrr.mean():>12.6f}")
    print(
        f"{'DIN + MMR/混排':<20}{mixed_hit.mean():>12.6f}"
        f"{mixed_ndcg.mean():>12.6f}{mixed_mrr.mean():>12.6f}"
    )
    print("=" * 66)

    if args.output_npz:
        output_path = os.path.abspath(args.output_npz)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez(
            output_path,
            user_ids=data["user_ids"] if "user_ids" in data.files else np.arange(len(targets)),
            targets=targets,
            mixed_candidates=mixed,
            mixed_scores=mixed_scores,
            din_candidates=din,
            din_scores=din_scores,
        )
        print(f"混排结果已保存：{output_path}")

    if args.output_json:
        output_path = os.path.abspath(args.output_json)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"指标已保存：{output_path}")


if __name__ == "__main__":
    main()
