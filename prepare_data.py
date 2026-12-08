"""Build strictly temporal recommendation samples.

Evaluation contract:
1. train/valid/test are split globally by time;
2. each target sees all earlier positive events, including earlier splits;
3. random negatives come from low-rating events available by target time;
4. negative items exclude the user's likes strictly before the target;
5. a target item never appears in its own history.
"""

import argparse
import json
import os
import random
from collections import defaultdict, deque

import pandas as pd


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(_HERE, "data", "ml-1m")
DEFAULT_OUT_DIR = os.path.join(_HERE, "data", "processed")

MIN_RATING = 4
BAD_RATING = 2
MAX_HISTORY = 20
NEG_PER_POS = 4
SPLIT_TRAIN = 0.8
SPLIT_VALID = 0.1
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-history", type=int, default=MAX_HISTORY)
    parser.add_argument("--neg-per-pos", type=int, default=NEG_PER_POS)
    parser.add_argument("--train-ratio", type=float, default=SPLIT_TRAIN)
    parser.add_argument("--valid-ratio", type=float, default=SPLIT_VALID)
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def load_ratings(path, max_users=0):
    """Read all ratings once; rating filters are applied by the caller."""
    rows = []
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("::")
            if len(parts) != 4:
                continue
            rows.append(
                {
                    "user_id": int(parts[0]),
                    "item_id": int(parts[1]),
                    "rating": int(parts[2]),
                    "time": int(parts[3]),
                }
            )
    df = pd.DataFrame(rows)
    if max_users:
        keep = sorted(df["user_id"].unique())[:max_users]
        df = df[df["user_id"].isin(keep)].copy()
    return df


def load_movies(path):
    rows = []
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("::")
            if len(parts) >= 3:
                rows.append(
                    {
                        "item_id": int(parts[0]),
                        "title": parts[1],
                        "genres": parts[2],
                    }
                )
    return pd.DataFrame(rows)


def split_by_time(df, train_ratio, valid_ratio):
    """Split globally sorted positive events without shuffling."""
    test_ratio = 1.0 - train_ratio - valid_ratio
    if train_ratio <= 0 or valid_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train/valid/test 比例必须都大于 0")

    ordered = df.sort_values(["time"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:valid_end].copy(),
        ordered.iloc[valid_end:].copy(),
        (train_end, valid_end),
    )


def pick_negatives(pool, catalog, liked_so_far, target, k, rng):
    """Sample low-rating items available now, excluding prior likes and target."""
    picked = []
    used_fallback = False
    attempts = 0
    while len(picked) < k:
        if pool:
            candidate = int(rng.choice(pool))
            attempts += 1
            if candidate != target and candidate not in liked_so_far and candidate not in picked:
                picked.append(candidate)
        else:
            attempts = max(1000, k * 100) + 1
        if attempts > max(1000, k * 100):
            # A deterministic scan prevents an infinite loop when the pool is
            # small relative to a heavy user's liked-item set.
            if pool:
                start = rng.randrange(len(pool))
                for offset in range(len(pool)):
                    candidate = int(pool[(start + offset) % len(pool)])
                    if candidate != target and candidate not in liked_so_far and candidate not in picked:
                        picked.append(candidate)
                        if len(picked) == k:
                            break
            if len(picked) < k:
                catalog_attempts = 0
                used_fallback = True
                while len(picked) < k:
                    candidate = int(rng.choice(catalog))
                    catalog_attempts += 1
                    if (
                        candidate != target
                        and candidate not in liked_so_far
                        and candidate not in picked
                    ):
                        picked.append(candidate)
                    if catalog_attempts > max(5000, k * 1000):
                        raise RuntimeError(
                            f"全目录也不足以给 target={target} 生成 {k} 个负样本"
                        )
            break
    return picked, used_fallback


def build_temporal_samples(
    liked,
    bad,
    split_points,
    *,
    max_history,
    neg_per_pos,
    seed,
    catalog,
):
    """Build train/valid/test in one global pass with shared user state."""
    liked = liked.sort_values(["time"], kind="mergesort").reset_index(drop=True)
    bad = bad.sort_values(["time"], kind="mergesort").reset_index(drop=True)
    bad_items = bad["item_id"].astype(int).tolist()
    bad_times = bad["time"].astype(int).tolist()

    train_end, valid_end = split_points
    rng = random.Random(seed)
    history_by_user = defaultdict(lambda: deque(maxlen=max_history))
    liked_by_user = defaultdict(set)
    negative_pool = []
    bad_pointer = 0
    groups = {"train": [], "valid": [], "test": []}

    skipped_no_history = 0
    fallback_groups = 0
    negative_future_like_leaks = 0
    target_in_history = 0

    for row_idx, row in enumerate(liked.itertuples(index=False)):
        if row_idx < train_end:
            split = "train"
        elif row_idx < valid_end:
            split = "valid"
        else:
            split = "test"

        target = int(row.item_id)
        uid = int(row.user_id)
        event_time = int(row.time)

        # Only negative feedback available by this point in time can influence
        # the random negative distribution.
        while bad_pointer < len(bad_times) and bad_times[bad_pointer] <= event_time:
            negative_pool.append(bad_items[bad_pointer])
            bad_pointer += 1

        history = list(history_by_user[uid])
        if not history:
            skipped_no_history += 1
        else:
            history_str = " ".join(str(x) for x in history)
            if target in history:
                target_in_history += 1

            groups[split].append((uid, history_str, target, 1))
            prior_likes = liked_by_user[uid]
            negatives, used_fallback = pick_negatives(
                negative_pool,
                catalog,
                prior_likes,
                target,
                neg_per_pos,
                rng,
            )
            if used_fallback:
                fallback_groups += 1
            negative_future_like_leaks += sum(
                int(item in prior_likes) for item in negatives
            )
            groups[split].extend(
                (uid, history_str, int(item), 0) for item in negatives
            )

        # The current target is visible only to subsequent events.
        liked_by_user[uid].add(target)
        history_by_user[uid].append(target)

    frames = {
        name: pd.DataFrame(
            rows,
            columns=["user_id", "history", "target_item_id", "label"],
        )
        for name, rows in groups.items()
    }
    audit = {
        "skipped_no_history": skipped_no_history,
        "catalog_fallback_groups": fallback_groups,
        "negative_future_like_leaks": negative_future_like_leaks,
        "target_in_history": target_in_history,
    }
    return frames, audit


def describe(name, samples):
    n = len(samples)
    pos = int((samples["label"] == 1).sum())
    history_lengths = samples.loc[samples["label"] == 1, "history"].str.split().str.len()
    print(
        f"  {name:<5} {n:>8} 条   正样本 {pos:>8}   负样本 {n - pos:>8}   "
        f"history 均值 {history_lengths.mean():.2f} / 最长 {history_lengths.max()}"
    )


def validate_samples(frames, train_df, valid_df, test_df, audit, max_history):
    problems = []
    if train_df["time"].max() > valid_df["time"].min():
        problems.append("train 出现了晚于 valid 的交互")
    if valid_df["time"].max() > test_df["time"].min():
        problems.append("valid 出现了晚于 test 的交互")
    if audit["negative_future_like_leaks"]:
        problems.append(
            f"有 {audit['negative_future_like_leaks']} 个负样本命中历史喜欢物品"
        )
    if audit["target_in_history"]:
        problems.append(
            f"有 {audit['target_in_history']} 个目标物品出现在自己的 history 中"
        )

    for name, frame in frames.items():
        if frame.empty:
            problems.append(f"{name} 样本为空")
            continue
        if list(frame.columns) != ["user_id", "history", "target_item_id", "label"]:
            problems.append(f"{name} 列名不符合契约")
        if not set(frame["label"].unique()) <= {0, 1}:
            problems.append(f"{name} label 不是 0/1")
        too_long = int((frame["history"].str.split().str.len() > max_history).sum())
        if too_long:
            problems.append(f"{name} 有 {too_long} 条 history 超过 {max_history}")

    if problems:
        print("自检结果：")
        for problem in problems:
            print("  [问题] " + problem)
        return False
    print("自检结果：全部通过")
    return True


def main():
    args = parse_args()
    if args.train_ratio + args.valid_ratio >= 1:
        raise ValueError("train_ratio + valid_ratio 必须小于 1")

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.out_dir)
    ratings_path = os.path.join(data_dir, "ratings.dat")
    movies_path = os.path.join(data_dir, "movies.dat")
    if not os.path.exists(ratings_path) or not os.path.exists(movies_path):
        raise FileNotFoundError(f"找不到 MovieLens 数据：{data_dir}")

    print("读数据 ...")
    ratings = load_ratings(ratings_path, args.max_users)
    movies = load_movies(movies_path)
    liked = ratings[ratings["rating"] >= MIN_RATING].copy()
    bad = ratings[ratings["rating"] <= BAD_RATING].copy()
    print(
        f"  用户 {liked['user_id'].nunique()} / 电影 {len(movies)} / "
        f"喜欢事件 {len(liked)} / 低评分事件 {len(bad)}"
    )

    train_df, valid_df, test_df, split_points = split_by_time(
        liked,
        args.train_ratio,
        args.valid_ratio,
    )
    print(
        f"按时间切分：train {len(train_df)} / valid {len(valid_df)} / test {len(test_df)}"
    )
    print(f"  train 时间 {train_df['time'].min()} ~ {train_df['time'].max()}")
    print(f"  valid 时间 {valid_df['time'].min()} ~ {valid_df['time'].max()}")
    print(f"  test  时间 {test_df['time'].min()} ~ {test_df['time'].max()}")
    print()
    print("全局时间顺序构造样本：history 可跨 train -> valid -> test 累积")

    frames, audit = build_temporal_samples(
        liked,
        bad,
        split_points,
        max_history=args.max_history,
        neg_per_pos=args.neg_per_pos,
        seed=args.seed,
        catalog=sorted(movies["item_id"].astype(int).tolist()),
    )
    ok = validate_samples(frames, train_df, valid_df, test_df, audit, args.max_history)

    print()
    print("样本统计：")
    for name in ("train", "valid", "test"):
        describe(name, frames[name])
    if not ok:
        raise RuntimeError("数据自检失败，未写出文件")

    os.makedirs(out_dir, exist_ok=True)
    for name in ("train", "valid", "test"):
        path = os.path.join(out_dir, f"{name}.csv")
        frames[name].to_csv(path, index=False)
        print(f"  已写出 {path}")

    manifest = {
        "history_mode": "cumulative_prior_events_across_splits",
        "negative_pool": "rating<=2 events available at or before target time",
        "negative_filter": "items liked strictly before target time",
        "seed": args.seed,
        "max_history": args.max_history,
        "neg_per_pos": args.neg_per_pos,
        "train_ratio": args.train_ratio,
        "valid_ratio": args.valid_ratio,
        "split_points": list(split_points),
        "counts": {name: len(frame) for name, frame in frames.items()},
        "positive_counts": {
            name: int((frame["label"] == 1).sum()) for name, frame in frames.items()
        },
        "audit": audit,
    }
    manifest_path = os.path.join(out_dir, "data_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(f"  数据契约已写出 {manifest_path}")


if __name__ == "__main__":
    main()
