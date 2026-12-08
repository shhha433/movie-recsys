"""Generate popularity, ItemCF and two-tower recall candidates.

The script deliberately generates candidates with NumPy rather than Faiss.
macOS builds of Faiss and PyTorch can load different OpenMP runtimes and crash
when used in the same process.  For 3,883 items, exact matrix multiplication is
fast enough and keeps model inference and candidate generation reproducible.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from scipy.sparse import csr_matrix

import two_tower as tt


_HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="valid")
    parser.add_argument("--tower-dir", default="emb_mask_genre")
    parser.add_argument("--out-dir", default="multi_recall")
    parser.add_argument("--channel-k", type=int, default=100)
    parser.add_argument("--final-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--popular-pool", type=int, default=500)
    parser.add_argument("--weight-popular", type=float, default=0.5)
    parser.add_argument("--weight-itemcf", type=float, default=1.0)
    parser.add_argument("--weight-two-tower", type=float, default=1.0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-itemcf-train-rows", type=int, default=0)
    parser.add_argument("--save-channels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--save-train-channels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep popular/itemcf/two_tower columns in train_candidates.npz for learned fusion.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def positive_rows(df):
    return df[df["label"] == 1].reset_index(drop=True)


def collect_user_items(df, item2idx):
    """Collect unique liked item indices for each user in this split."""
    pos = positive_rows(df)
    hist = tt.build_history_matrix(pos, item2idx)
    user_items = defaultdict(set)
    for idx, row in enumerate(pos.itertuples(index=False)):
        uid = int(row.user_id)
        user_items[uid].update(int(x) for x in hist[idx] if x)
        target = item2idx.get(int(row.target_item_id))
        if target is not None:
            user_items[uid].add(target)
    return user_items


def build_itemcf_similarity(train_df, item2idx, n_items, max_rows=0):
    """Build a cosine-normalized item-item co-occurrence table from training users."""
    user_items = collect_user_items(train_df, item2idx)
    if max_rows:
        user_items = dict(list(user_items.items())[:max_rows])

    users = sorted(user_items)
    user_to_row = {uid: i for i, uid in enumerate(users)}
    rows, cols = [], []
    for uid in users:
        r = user_to_row[uid]
        for item in user_items[uid]:
            if 0 < item < n_items:
                rows.append(r)
                cols.append(item)

    if not rows:
        return csr_matrix((n_items, n_items), dtype=np.float32)

    x = csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(users), n_items),
    )
    x.sum_duplicates()
    x.data[:] = 1.0

    cooc = (x.T @ x).tocsr()
    diag = np.asarray(cooc.diagonal(), dtype=np.float32)
    inv = np.zeros_like(diag)
    valid = diag > 0
    inv[valid] = 1.0 / np.sqrt(diag[valid])

    coo = cooc.tocoo()
    keep = coo.row != coo.col
    weights = coo.data[keep].astype(np.float32)
    row = coo.row[keep]
    col = coo.col[keep]
    weights *= inv[row] * inv[col]
    sim = csr_matrix((weights, (row, col)), shape=cooc.shape, dtype=np.float32)
    sim.eliminate_zeros()
    return sim


def popularity_statistics(train_df, item2idx, n_items):
    """Count unique user-item likes in the training split."""
    counts = np.zeros(n_items, dtype=np.int64)
    seen_pairs = set()
    for row in positive_rows(train_df).itertuples(index=False):
        item = item2idx.get(int(row.target_item_id))
        if item is None:
            continue
        pair = (int(row.user_id), item)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        counts[item] += 1
    order = np.argsort(-counts, kind="stable")
    return counts, order[order > 0]


@torch.no_grad()
def compute_user_vectors(model, pos, item2idx, device, batch_size=2048):
    hist = tt.build_history_matrix(pos, item2idx)
    chunks = []
    for start in range(0, len(hist), batch_size):
        seq = torch.tensor(hist[start:start + batch_size], dtype=torch.long, device=device)
        dummy_item = torch.ones(seq.shape[0], dtype=torch.long, device=device)
        user_vec, _ = model(seq, dummy_item)
        chunks.append(user_vec.cpu().numpy())
    if not chunks:
        return hist, np.empty((0, tt.EMB_DIM), dtype=np.float32)
    return hist, np.concatenate(chunks).astype(np.float32)


def top_indices(scores, k, blocked, positive_only=False):
    """Return 1-based item indices sorted by descending scores, excluding blocked items."""
    scores = scores.astype(np.float32, copy=True)
    if blocked:
        valid_blocked = [x for x in blocked if 0 < int(x) < len(scores)]
        scores[np.asarray(valid_blocked, dtype=np.int64)] = -np.inf
    finite = np.flatnonzero(np.isfinite(scores))
    if positive_only:
        finite = finite[scores[finite] > 0]
    if finite.size == 0:
        return np.empty(0, dtype=np.int64)
    k = min(k, finite.size)
    part = finite[np.argpartition(-scores[finite], k - 1)[:k]]
    part = part[np.argsort(-scores[part])]
    return part.astype(np.int64) + 1


def pad_candidates(candidates, k):
    result = np.full(k, -1, dtype=np.int64)
    if candidates is not None and len(candidates) > 0:
        values = np.asarray(candidates, dtype=np.int64)[:k]
        result[:len(values)] = values
    return result


def batch_two_tower_candidates(
    user_vectors,
    item_vectors,
    blocked_rows,
    channel_k,
    batch_size=128,
):
    """Compute exact top-K in matrix batches instead of one matrix-vector per row."""
    output = np.full((len(user_vectors), channel_k), -1, dtype=np.int64)
    for start in range(0, len(user_vectors), batch_size):
        end = min(start + batch_size, len(user_vectors))
        scores = user_vectors[start:end] @ item_vectors.T
        for local_row, row in enumerate(range(start, end)):
            row_scores = scores[local_row]
            blocked = blocked_rows[row]
            if blocked:
                blocked_idx = np.asarray(
                    [item - 1 for item in blocked if 0 < item <= len(row_scores)],
                    dtype=np.int64,
                )
                row_scores[blocked_idx] = -np.inf
            finite = np.flatnonzero(np.isfinite(row_scores))
            if finite.size == 0:
                continue
            k = min(channel_k, finite.size)
            part = finite[np.argpartition(-row_scores[finite], k - 1)[:k]]
            part = part[np.argsort(-row_scores[part])]
            output[row, :k] = part + 1
    return output


def rrf_fuse(channels, weights, rrf_k, final_k, blocked, fallback):
    """Blend ranks with weighted reciprocal-rank fusion."""
    scores = defaultdict(float)
    for name, candidates in channels.items():
        weight = weights[name]
        for rank, item in enumerate(candidates, start=1):
            item = int(item)
            if item > 0 and item not in blocked:
                scores[item] += weight / (rrf_k + rank)

    ordered = sorted(scores, key=lambda item: (-scores[item], item))
    if len(ordered) < final_k:
        for item in fallback:
            item = int(item)
            if item > 0 and item not in blocked and item not in scores:
                ordered.append(item)
            if len(ordered) == final_k:
                break
    ordered = ordered[:final_k]
    return np.asarray(ordered, dtype=np.int64), np.asarray(
        [scores.get(item, 0.0) for item in ordered], dtype=np.float32
    )


def build_for_split(
    split,
    model,
    item_vectors,
    item2idx,
    n_items,
    itemcf_sim,
    item_popularity,
    popular_items,
    seed_seen,
    user_activity,
    args,
    device,
):
    df = tt.load_split(split, args.max_rows or None)
    pos = positive_rows(df)
    hist, user_vectors = compute_user_vectors(model, pos, item2idx, device)

    targets = pos["target_item_id"].map(lambda x: item2idx.get(int(x), -1)).to_numpy(np.int64)
    user_ids = pos["user_id"].to_numpy(np.int64)
    seen_by_user = defaultdict(set)
    for uid, items in seed_seen.items():
        seen_by_user[uid].update(items)

    n_rows = len(pos)
    channel_arrays = {
        "popular": np.full((n_rows, args.channel_k), -1, dtype=np.int64),
        "itemcf": np.full((n_rows, args.channel_k), -1, dtype=np.int64),
        "two_tower": np.full((n_rows, args.channel_k), -1, dtype=np.int64),
    }
    fused = np.full((n_rows, args.final_k), -1, dtype=np.int64)
    fused_scores = np.zeros((n_rows, args.final_k), dtype=np.float32)

    blocked_rows = []
    for row in range(n_rows):
        uid = int(user_ids[row])
        blocked = set(seen_by_user[uid])
        blocked.update(int(x) for x in hist[row] if x)
        blocked_rows.append(blocked)
        target = int(targets[row])
        if target > 0:
            seen_by_user[uid].add(target)

    two_tower_matrix = batch_two_tower_candidates(
        user_vectors,
        item_vectors,
        blocked_rows,
        args.channel_k,
    )

    for row in range(n_rows):
        uid = int(user_ids[row])
        blocked = blocked_rows[row]
        target = int(targets[row])

        popular = []
        for item in popular_items[:args.popular_pool]:
            item = int(item)
            if item not in blocked:
                popular.append(item)
            if len(popular) == args.channel_k:
                break

        history = [int(x) for x in hist[row] if x]
        if history:
            itemcf_scores = np.asarray(
                itemcf_sim[history].sum(axis=0)
            ).reshape(-1)
            # ItemCF 的矩阵列号本身就是 item2idx：有效列是 1..n_items-1。
            # top_indices 默认输入的第 0 行对应 item 1，因此这里去掉 padding 列。
            itemcf_scores = itemcf_scores[1:]
            itemcf = top_indices(
                itemcf_scores,
                args.channel_k,
                blocked,
                positive_only=True,
            )
        else:
            itemcf = np.empty(0, dtype=np.int64)

        two_tower = two_tower_matrix[row]
        two_tower = two_tower[two_tower > 0]

        channels = {
            "popular": popular,
            "itemcf": itemcf,
            "two_tower": two_tower,
        }
        padded_channels = {
            name: pad_candidates(values, args.channel_k)
            for name, values in channels.items()
        }
        for name, values in padded_channels.items():
            channel_arrays[name][row] = values

    weights = {
        "popular": args.weight_popular,
        "itemcf": args.weight_itemcf,
        "two_tower": args.weight_two_tower,
    }
    # 从已经落盘的通道候选重新计算融合，保证保存的 fused_candidates
    # 与 popular/itemcf/two_tower 三列严格可复现。
    for row in range(n_rows):
        channel_rows = {
            name: channel_arrays[name][row].tolist()
            for name in ("popular", "itemcf", "two_tower")
        }
        fused_row, fused_score = rrf_fuse(
            channel_rows,
            weights,
            args.rrf_k,
            args.final_k,
            set(),
            popular_items,
        )
        fused[row] = pad_candidates(fused_row, args.final_k)
        fused_scores[row, :len(fused_score)] = fused_score

    return {
        "user_ids": user_ids,
        "targets": targets,
        "history_length": (hist != 0).sum(axis=1).astype(np.int32),
        "user_activity": np.asarray(
            [user_activity.get(int(uid), 0) for uid in user_ids],
            dtype=np.int32,
        ),
        "fused_candidates": fused,
        "fused_scores": fused_scores,
        "item_popularity": item_popularity,
        "popular_items": popular_items,
        **channel_arrays,
    }


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, config = tt.load_trained_two_tower(
        os.path.join(_HERE, args.tower_dir, "model_two_tower.pt"),
        tt.get_device(),
    )
    device = tt.get_device()
    item2idx, n_items = tt.build_vocab()
    item_vectors = np.load(
        os.path.join(_HERE, args.tower_dir, "item_vectors.npy")
    ).astype(np.float32)
    if len(item_vectors) != n_items - 1:
        raise ValueError(
            f"item vector count {len(item_vectors)} != n_items-1 {n_items - 1}"
        )

    train_df = tt.load_split("train")
    item_popularity, popular_items = popularity_statistics(train_df, item2idx, n_items)
    itemcf_sim = build_itemcf_similarity(
        train_df,
        item2idx,
        n_items,
        max_rows=args.max_itemcf_train_rows,
    )

    train_seen = collect_user_items(train_df, item2idx)
    user_activity = (
        positive_rows(train_df).groupby("user_id").size().astype(int).to_dict()
    )
    valid_seen = collect_user_items(tt.load_split("valid"), item2idx)
    test_seed = defaultdict(set)
    for source in (train_seen, valid_seen):
        for uid, items in source.items():
            test_seed[uid].update(items)

    os.makedirs(os.path.join(_HERE, args.out_dir), exist_ok=True)
    splits = ("train", "valid", "test") if args.split == "all" else (args.split,)
    for split in splits:
        if split == "train":
            seed_seen = {}
        elif split == "valid":
            seed_seen = train_seen
        else:
            seed_seen = test_seed

        print(f"生成 {split} 候选 ...")
        data = build_for_split(
            split,
            model,
            item_vectors,
            item2idx,
            n_items,
            itemcf_sim,
            item_popularity,
            popular_items,
            seed_seen,
            user_activity,
            args,
            device,
        )
        save_channels = args.save_channels and (
            split != "train" or args.save_train_channels
        )
        if not save_channels:
            for key in ("popular", "itemcf", "two_tower"):
                data.pop(key, None)

        path = os.path.join(_HERE, args.out_dir, f"{split}_candidates.npz")
        np.savez(path, **data)
        print(f"  写出 {path}")

    metadata = {
        "tower_dir": args.tower_dir,
        "channel_k": args.channel_k,
        "final_k": args.final_k,
        "rrf_k": args.rrf_k,
        "weights": {
            "popular": args.weight_popular,
            "itemcf": args.weight_itemcf,
            "two_tower": args.weight_two_tower,
        },
        "save_train_channels": args.save_train_channels,
        "model_config": config,
    }
    with open(os.path.join(_HERE, args.out_dir, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
