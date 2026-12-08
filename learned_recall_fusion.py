"""Train a feature-aware recall fusion model.

This is the learned alternative to a global grid-search RRF weight:

  features = channel ranks + channel agreement + popularity + user context
  labels   = the current positive target versus sampled union negatives

The model is trained on train_candidates.npz and applied unchanged to
valid/test. It never tunes on validation or test.
"""

import argparse
import json
import os

import numpy as np
import joblib
from sklearn.linear_model import SGDClassifier


CHANNELS = ("popular", "itemcf", "two_tower")
FEATURE_NAMES = (
    "inv_rank_popular",
    "inv_rank_itemcf",
    "inv_rank_two_tower",
    "present_popular",
    "present_itemcf",
    "present_two_tower",
    "channel_agreement",
    "best_reciprocal_rank",
    "log_popularity",
    "history_length_scaled",
    "user_activity_scaled",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-candidates", default="multi_recall/train_candidates.npz")
    parser.add_argument("--valid-candidates", default="multi_recall/valid_candidates.npz")
    parser.add_argument("--test-candidates", default="multi_recall/test_candidates.npz")
    parser.add_argument("--output-dir", default="multi_recall_learned")
    parser.add_argument("--final-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--neg-per-positive", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-score-rows", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--load-model",
        default=None,
        help="Reuse a previously saved learned-fusion model and score missing splits.",
    )
    return parser.parse_args()


def require_channels(data, path):
    missing = [name for name in CHANNELS if name not in data.files]
    if missing:
        raise ValueError(
            f"{path} 缺少 {missing}。先运行 "
            "`python recall_channels.py ... --save-train-channels`。"
        )


def row_items_and_features(
    channel_arrays,
    row,
    popularity,
    max_popularity,
    history_len,
    user_activity,
    rrf_k,
):
    """Vectorize candidate features instead of building one Python dict per item."""
    channel_rows = [values[row] for values in channel_arrays]
    items = np.unique(np.concatenate([row_values[row_values > 0] for row_values in channel_rows]))
    if items.size == 0:
        return items, np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

    inv = np.zeros((len(items), len(CHANNELS)), dtype=np.float64)
    present = np.zeros_like(inv)
    for channel_index, row_values in enumerate(channel_rows):
        valid = row_values > 0
        ranked = row_values[valid]
        ranks = np.flatnonzero(valid) + 1
        positions = np.searchsorted(items, ranked)
        inv[positions, channel_index] = 1.0 / (rrf_k + ranks)
        present[positions, channel_index] = 1.0

    agreement = present.mean(axis=1)
    best_rr = inv.max(axis=1)
    pop = popularity[items].astype(np.float64)
    popularity_feature = np.log1p(pop) / max(1.0, np.log1p(max_popularity))
    history_feature = np.full(
        len(items),
        min(float(history_len), 20.0) / 20.0,
        dtype=np.float64,
    )
    activity_feature = np.full(
        len(items),
        min(float(user_activity), 100.0) / 100.0,
        dtype=np.float64,
    )
    features = np.column_stack(
        [
            inv,
            present,
            agreement,
            best_rr,
            popularity_feature,
            history_feature,
            activity_feature,
        ]
    )
    return items, features


def training_rows(data, args, rng):
    channel_arrays = [data[name].astype(np.int64) for name in CHANNELS]
    popularity = data["item_popularity"].astype(np.int64)
    max_popularity = max(1, int(popularity.max()))
    targets = data["targets"].astype(np.int64)
    history_length = data.get("history_length", np.zeros(len(targets), dtype=np.int64))
    user_activity = data.get("user_activity", np.zeros(len(targets), dtype=np.int64))

    limit = min(len(targets), args.max_train_rows) if args.max_train_rows else len(targets)
    for row in range(limit):
        target = int(targets[row])
        items, features = row_items_and_features(
            channel_arrays,
            row,
            popularity,
            max_popularity,
            int(history_length[row]),
            int(user_activity[row]),
            args.rrf_k,
        )
        target_position = int(np.searchsorted(items, target))
        if (
            target <= 0
            or target_position >= len(items)
            or int(items[target_position]) != target
        ):
            continue

        negative_positions = np.flatnonzero(items != target)
        if len(negative_positions) > args.neg_per_positive:
            negative_positions = rng.choice(
                negative_positions,
                size=args.neg_per_positive,
                replace=False,
            )

        yield features[target_position], 1
        for position in negative_positions:
            yield features[position], 0


def fit_model(data, args):
    rng = np.random.default_rng(args.seed)
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=args.alpha,
        random_state=args.seed,
        average=True,
        learning_rate="optimal",
        max_iter=1,
        tol=None,
    )
    classes = np.asarray([0, 1])

    for epoch in range(args.epochs):
        batch_x = []
        batch_y = []
        rows_seen = 0
        for vector, label in training_rows(data, args, rng):
            batch_x.append(vector)
            batch_y.append(label)
            rows_seen += 1
            if len(batch_y) >= args.batch_size:
                model.partial_fit(
                    np.asarray(batch_x),
                    np.asarray(batch_y),
                    classes=classes,
                )
                batch_x.clear()
                batch_y.clear()
        if batch_y:
            model.partial_fit(
                np.asarray(batch_x),
                np.asarray(batch_y),
                classes=classes,
            )
        print(
            f"epoch {epoch + 1}/{args.epochs}: training examples={rows_seen}",
            flush=True,
        )
    return model


def fuse_with_model(data, model, args):
    channel_arrays = [data[name].astype(np.int64) for name in CHANNELS]
    popularity = data["item_popularity"].astype(np.int64)
    max_popularity = max(1, int(popularity.max()))
    targets = data["targets"].astype(np.int64)
    history_length = data.get("history_length", np.zeros(len(targets), dtype=np.int64))
    user_activity = data.get("user_activity", np.zeros(len(targets), dtype=np.int64))
    popular_items = data["popular_items"].astype(np.int64)

    output = np.full((len(targets), args.final_k), -1, dtype=np.int64)
    scores_out = np.zeros((len(targets), args.final_k), dtype=np.float32)

    limit = min(len(targets), args.max_score_rows) if args.max_score_rows else len(targets)
    for row in range(limit):
        items, features = row_items_and_features(
            channel_arrays,
            row,
            popularity,
            max_popularity,
            int(history_length[row]),
            int(user_activity[row]),
            args.rrf_k,
        )
        if not len(items):
            items = popular_items[: args.final_k].astype(np.int64)
            features = np.zeros((len(items), len(FEATURE_NAMES)), dtype=np.float64)

        scores = model.decision_function(features)
        order = np.argsort(-scores)
        ranked = [items[idx] for idx in order[: args.final_k]]
        ranked_scores = [float(scores[idx]) for idx in order[: args.final_k]]

        if len(ranked) < args.final_k:
            used = set(ranked)
            for item in popular_items:
                item = int(item)
                if item not in used:
                    ranked.append(item)
                    ranked_scores.append(float("-inf"))
                    used.add(item)
                if len(ranked) == args.final_k:
                    break

        output[row] = ranked[: args.final_k]
        scores_out[row, : len(ranked_scores[: args.final_k])] = ranked_scores[: args.final_k]

        if (row + 1) % 10000 == 0:
            print(f"  scored {row + 1}/{limit}", flush=True)

    return output, scores_out


def recall_at_k(candidates, targets, k):
    return float(
        np.mean(np.any(candidates[:, :k] == targets[:, None], axis=1))
    )


def process_split(path, output_path, model, args):
    data = np.load(path)
    require_channels(data, path)
    learned, learned_scores = fuse_with_model(data, model, args)
    payload = {key: data[key] for key in data.files}
    if "learned_candidates" not in payload:
        payload["rrf_candidates"] = data["fused_candidates"]
        payload["rrf_scores"] = data["fused_scores"]
    payload["learned_candidates"] = learned
    payload["learned_scores"] = learned_scores
    # Downstream scripts can use the learned output without a separate flag.
    payload["fused_candidates"] = learned
    payload["fused_scores"] = learned_scores
    np.savez(output_path, **payload)
    scored = (
        min(len(learned), args.max_score_rows)
        if args.max_score_rows
        else len(learned)
    )
    return recall_at_k(
        learned[:scored],
        data["targets"].astype(np.int64)[:scored],
        args.final_k,
    )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train = np.load(args.train_candidates)
    require_channels(train, args.train_candidates)

    model_path = os.path.join(args.output_dir, "fusion_model.joblib")
    if args.load_model:
        model = joblib.load(args.load_model)
        print(f"复用融合模型：{args.load_model}", flush=True)
    else:
        print("训练 learned recall fusion ...", flush=True)
        model = fit_model(train, args)
        if not hasattr(model, "coef_"):
            raise RuntimeError("融合模型没有完成训练")
        joblib.dump(model, model_path)
        print(f"融合模型已保存：{model_path}", flush=True)

    results = {}
    for name, path in (
        ("train", args.train_candidates),
        ("valid", args.valid_candidates),
        ("test", args.test_candidates),
    ):
        output_path = os.path.join(args.output_dir, f"{name}_candidates.npz")
        if args.skip_existing and os.path.exists(output_path):
            existing = np.load(output_path)
            scored = (
                min(len(existing["targets"]), args.max_score_rows)
                if args.max_score_rows
                else len(existing["targets"])
            )
            recall = recall_at_k(
                existing["learned_candidates"][:scored],
                existing["targets"].astype(np.int64)[:scored],
                args.final_k,
            )
            results[name] = {"recall": recall, "candidates": output_path}
            print(f"{name}: 复用 {output_path} Recall@{args.final_k}={recall:.6f}", flush=True)
            continue
        print(f"scoring {name} ...", flush=True)
        recall = process_split(path, output_path, model, args)
        results[name] = {"recall": recall, "candidates": output_path}
        print(f"{name}: Recall@{args.final_k}={recall:.6f} -> {output_path}")

    metadata = {
        "model": "SGDClassifier(log_loss)",
        "trained_on": args.train_candidates,
        "final_k": args.final_k,
        "rrf_k": args.rrf_k,
        "epochs": args.epochs,
        "neg_per_positive": args.neg_per_positive,
        "alpha": args.alpha,
        "seed": args.seed,
        "feature_names": FEATURE_NAMES,
        "coefficients": dict(zip(FEATURE_NAMES, model.coef_[0].astype(float).tolist())),
        "intercept": float(model.intercept_[0]),
        "results": results,
        "model_path": model_path,
    }
    with open(
        os.path.join(args.output_dir, "learned_fusion.json"),
        "w",
        encoding="utf-8",
    ) as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
