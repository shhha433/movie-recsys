"""Evaluate each recall channel, their union and RRF-fused candidates."""

import argparse
import json
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="multi_recall/valid_candidates.npz")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--cold-threshold", type=int, default=5)
    parser.add_argument("--popular-ratio", type=float, default=0.10)
    return parser.parse_args()


def recall_at_k(candidates, targets, k):
    values = candidates[:, :k]
    return np.any(values == targets[:, None], axis=1)


def main():
    args = parse_args()
    data = np.load(args.candidates)
    targets = data["targets"].astype(np.int64)
    fused = data["fused_candidates"].astype(np.int64)
    channels = {
        "popular": data["popular"].astype(np.int64),
        "itemcf": data["itemcf"].astype(np.int64),
        "two_tower": data["two_tower"].astype(np.int64),
    }
    item_popularity = data["item_popularity"].astype(np.int64)
    popular_items = data["popular_items"].astype(np.int64)

    print(f"rows={len(targets)} k={args.k}")
    hits = {}
    for name, candidates in {**channels, "fused": fused}.items():
        hit = recall_at_k(candidates, targets, args.k)
        hits[name] = hit
        print(f"{name:<12} Recall@{args.k}={hit.mean():.6f}  hits={int(hit.sum())}")

    union = np.concatenate(list(channels.values()), axis=1)
    union_hit = np.any(union == targets[:, None], axis=1)
    print(
        f"{'union':<12} coverage={union_hit.mean():.6f}  "
        f"hits={int(union_hit.sum())} channels={len(channels)}"
    )

    print("\n通道独立贡献:")
    for name, hit in hits.items():
        if name == "fused":
            continue
        other_hit = np.zeros_like(hit, dtype=bool)
        for other, other_values in channels.items():
            if other == name:
                continue
            other_hit |= recall_at_k(other_values, targets, args.k)
        unique = hit & ~other_hit
        print(f"{name:<12} unique_hits={int(unique.sum())}")

    print("\n通道平均重叠率:")
    names = list(channels)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlaps = []
            for a, b in zip(channels[left], channels[right]):
                a = set(int(x) for x in a if x > 0)
                b = set(int(x) for x in b if x > 0)
                if a or b:
                    overlaps.append(len(a & b) / len(a | b))
            print(f"{left}/{right:<12} {np.mean(overlaps):.4f}")

    top_popular = popular_items[:max(1, int(len(popular_items) * args.popular_ratio))]
    pop_mask = np.zeros_like(item_popularity, dtype=bool)
    pop_mask[top_popular] = True
    valid_candidates = fused[fused > 0]
    popular_share = float(pop_mask[valid_candidates].mean()) if len(valid_candidates) else 0.0
    print(f"\n热门物品候选占比（训练期 top {args.popular_ratio:.0%}）: {popular_share:.4f}")

    target_pop = item_popularity[targets]
    cold = target_pop <= args.cold_threshold
    if cold.any():
        print(
            f"冷启动物品 Recall@{args.k}（训练期曝光 <= {args.cold_threshold}）: "
            f"{hits['fused'][cold].mean():.6f}，样本 {int(cold.sum())}"
        )
    else:
        print("没有满足冷启动阈值的验证目标。")

    print(f"平均融合候选数: {float((fused > 0).sum(axis=1).mean()):.2f}")

    payload = {
        "rows": int(len(targets)),
        "k": args.k,
        "recall": {name: float(hit.mean()) for name, hit in hits.items()},
        "union_coverage": float(union_hit.mean()),
        "popular_share": popular_share,
    }
    out_path = os.path.splitext(args.candidates)[0] + "_metrics.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"指标已保存：{out_path}")


if __name__ == "__main__":
    main()
