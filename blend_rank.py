"""Blend RRF/learned-fusion scores with DIN scores."""

import argparse
import json
import os

import numpy as np

from rank_eval import paired_bootstrap, rank_metric_vectors


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranked", required=True)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output-npz", default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    return (values - values.min()) / (values.max() - values.min() + 1e-9)


def blend_candidates(base_items, base_scores, din_items, din_scores, alpha):
    base_items = np.asarray(base_items, dtype=np.int64)
    din_items = np.asarray(din_items, dtype=np.int64)
    base_norm = normalize(base_scores[: len(base_items)])
    din_norm = normalize(din_scores[: len(din_items)])
    din_map = {
        int(item): float(score)
        for item, score in zip(din_items, din_norm)
        if int(item) > 0
    }
    aligned_din = np.asarray(
        [din_map.get(int(item), 0.0) for item in base_items],
        dtype=np.float32,
    )
    blended = alpha * base_norm + (1.0 - alpha) * aligned_din
    order = np.argsort(-blended)
    return base_items[order], blended[order]


def evaluate(ranked, alpha, run_bootstrap=True):
    base = ranked["base_candidates"].astype(np.int64)
    base_scores = ranked["base_scores"].astype(np.float32)
    din = ranked["din_candidates"].astype(np.int64)
    din_scores = ranked["din_scores"].astype(np.float32)
    targets = ranked["targets"].astype(np.int64)

    base_out = np.empty_like(base)
    din_out = np.empty_like(din)
    blend_out = np.empty_like(base)
    blend_scores = np.empty(base.shape, dtype=np.float32)
    for row in range(len(targets)):
        base_out[row] = base[row, np.argsort(-base_scores[row])]
        din_out[row] = din[row, np.argsort(-din_scores[row])]
        blend_out[row], blend_scores[row] = blend_candidates(
            base[row],
            base_scores[row],
            din[row],
            din_scores[row],
            alpha,
        )

    results = {}
    vectors = {}
    for name, candidates in (
        ("base", base_out),
        ("din", din_out),
        ("blend", blend_out),
    ):
        hit, ndcg, mrr = rank_metric_vectors(candidates, targets, 10)
        vectors[name] = (hit, ndcg, mrr)
        results[name] = {
            "HR@10": float(hit.mean()),
            "NDCG@10": float(ndcg.mean()),
            "MRR": float(mrr.mean()),
        }

    bootstrap = {}
    if run_bootstrap:
        for metric_index, metric_name in enumerate(("HR@10", "NDCG@10", "MRR")):
            bootstrap[f"blend_minus_base_{metric_name}"] = paired_bootstrap(
                vectors["base"][metric_index],
                vectors["blend"][metric_index],
                n_boot=1000,
                seed=42,
            )
            bootstrap[f"blend_minus_din_{metric_name}"] = paired_bootstrap(
                vectors["din"][metric_index],
                vectors["blend"][metric_index],
                n_boot=1000,
                seed=42,
            )
    return blend_out, blend_scores, results, bootstrap


def main():
    args = parse_args()
    ranked = np.load(args.ranked)
    targets = ranked["targets"].astype(np.int64)

    if args.tune:
        best = None
        for alpha in np.arange(0.0, 1.0 + args.step / 2, args.step):
            _, _, metrics, _ = evaluate(ranked, float(alpha), run_bootstrap=False)
            value = metrics["blend"]["HR@10"]
            print(f"alpha={alpha:.2f} HR@10={value:.6f}")
            if best is None or value > best[1]:
                best = (float(alpha), value)
        alpha = best[0]
        print(f"BEST alpha={alpha:.2f} HR@10={best[1]:.6f}")
    else:
        alpha = args.alpha

    candidates, scores, metrics, bootstrap = evaluate(ranked, alpha, run_bootstrap=True)
    print(f"alpha={alpha:.2f}")
    for name in ("base", "din", "blend"):
        print(name, metrics[name])

    if args.output_npz:
        output_path = os.path.abspath(args.output_npz)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez(
            output_path,
            user_ids=ranked["user_ids"] if "user_ids" in ranked.files else np.arange(len(targets)),
            targets=targets,
            blended_candidates=candidates,
            blended_scores=scores,
            base_candidates=ranked["base_candidates"],
            base_scores=ranked["base_scores"],
            din_candidates=ranked["din_candidates"],
            din_scores=ranked["din_scores"],
        )
        print(f"保存融合排序：{output_path}")

    if args.output_json:
        output_path = os.path.abspath(args.output_json)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "alpha_base": alpha,
                    "alpha_din": 1.0 - alpha,
                    "top_k": 10,
                    "metrics": metrics,
                    "paired_bootstrap": bootstrap,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
        print(f"保存指标：{output_path}")


if __name__ == "__main__":
    main()
