import os
import sys
import time
import argparse

import numpy as np
import torch

import two_tower as tt
from din import DIN

_HERE = os.path.dirname(os.path.abspath(__file__))

# 必须和 two_tower.py 的 EMB_OUT_DIR 指向同一个目录：
# 召回候选、训练难负样本、端到端评估要来自同一个召回模型，否则又会对不齐。
DEFAULT_EMB_DIR = "emb_mask_genre"
DEFAULT_CKPT = "model_din.pt"
TOPK = 50        # 召回候选数
RANK_K = 10      # 排序后取前几个
CHUNK = 8192     # 检索分块大小
BATCH = 512      # 排序打分时的批大小（每个用户带 50 个候选，别设太大）


def recall_candidates(user_vec, item_vec, topk=TOPK):
    """向量暴力检索 top-k。

    item_vec 的第 i 行对应 item2idx == i+1，所以返回值已经 +1 换回 item2idx 空间。
    返回 (候选索引 [n, topk], 召回分数 [n, topk])，都已按分数从高到低排好——
    这个顺序就是「直接用召回结果排序」的结果。
    """
    n = len(user_vec)
    cand = np.empty((n, topk), dtype=np.int64)
    scores = np.empty((n, topk), dtype=np.float32)
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        sim = user_vec[start:end] @ item_vec.T                     # [b, n_items]
        part = np.argpartition(-sim, topk, axis=1)[:, :topk]
        part_score = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-part_score, axis=1)
        cand[start:end] = np.take_along_axis(part, order, axis=1) + 1
        scores[start:end] = np.take_along_axis(part_score, order, axis=1)
    return cand, scores


def rank_metric_vectors(cand, targets, k=RANK_K):
    """Return per-user HR/NDCG/RR so paired bootstrap can reuse them."""
    n = len(targets)
    hit = np.zeros(n)
    ndcg = np.zeros(n)
    rr = np.zeros(n)
    for i in range(n):
        pos = np.flatnonzero(cand[i] == targets[i])
        if pos.size == 0:
            continue
        rank = int(pos[0]) + 1
        rr[i] = 1.0 / rank
        if rank <= k:
            hit[i] = 1.0
            ndcg[i] = 1.0 / np.log2(rank + 1)      # 只有一个相关物品，所以 IDCG = 1
    return hit, ndcg, rr


def rank_metrics(cand, targets, k=RANK_K):
    """端到端均值；目标没被召回的样本记 0。"""
    hit, ndcg, rr = rank_metric_vectors(cand, targets, k)
    return hit.mean(), ndcg.mean(), rr.mean()


def paired_bootstrap(first, second, n_boot=1000, seed=42):
    """Bootstrap second-first differences on the same users."""
    rng = np.random.default_rng(seed)
    n = len(first)
    diffs = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        sample = rng.integers(0, n, n)
        diffs[index] = second[sample].mean() - first[sample].mean()
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p_value = min(
        1.0,
        2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))),
    )
    return {
        "delta": float(second.mean() - first.mean()),
        "ci95": [float(lo), float(hi)],
        "p_value": float(p_value),
    }


@torch.no_grad()
def score_with_din(model, hist, cand, device, batch=BATCH):
    """用排序模型给每个用户的 topk 个候选逐个打分，返回 [n, topk]。

    关键点：DIN 的用户向量依赖候选，所以每个 (用户, 候选) 对都要重算一次，
    不能像双塔那样把用户向量算一次就复用。
    """
    model.eval()
    n, topk = cand.shape
    length = hist.shape[1]
    out = np.empty((n, topk), dtype=np.float32)
    hist_t = torch.tensor(hist, dtype=torch.long)

    for start in range(0, n, batch):
        end = min(start + batch, n)
        seq = hist_t[start:end].to(device)                          # [b, L]
        items = torch.tensor(cand[start:end], dtype=torch.long,
                             device=device)                         # [b, topk]
        b = seq.shape[0]
        seq_rep = seq.unsqueeze(1).expand(b, topk, length).reshape(b * topk, length)
        score = model(seq_rep, items.reshape(-1))
        out[start:end] = score.reshape(b, topk).cpu().numpy()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", default=DEFAULT_EMB_DIR)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument(
        "--candidates",
        default=None,
        help="Optional multi-recall .npz containing fused_candidates and targets.",
    )
    parser.add_argument("--candidate-key", default="fused_candidates")
    parser.add_argument("--score-key", default="fused_scores")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-npz", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    emb_dir = os.path.join(_HERE, args.emb_dir)
    ckpt = os.path.join(_HERE, args.ckpt)
    candidate_path = os.path.join(_HERE, args.candidates) if args.candidates else None

    vec_path = os.path.join(emb_dir, "item_vectors.npy")
    if candidate_path is None and not os.path.exists(vec_path):
        print(f"找不到召回向量目录：{emb_dir}")
        sys.exit(1)
    if candidate_path is not None and not os.path.exists(candidate_path):
        print(f"找不到融合候选文件：{candidate_path}")
        sys.exit(1)
    if not os.path.exists(ckpt):
        print(f"找不到排序模型：{ckpt}")
        print("先跑 din.py 训练它。")
        sys.exit(1)
    if candidate_path is None and args.split != "valid":
        print("当前向量目录只导出了 valid 向量；test 评估请传入 --candidates。")
        sys.exit(1)

    device = tt.get_device()
    print(f"设备      ：{device}")
    if candidate_path is None:
        print(f"召回向量  ：{os.path.basename(emb_dir)}")
    else:
        print(f"融合候选  ：{os.path.basename(candidate_path)}")
    print(f"排序模型  ：{os.path.basename(ckpt)}")
    print()

    item2idx, n_items = tt.build_vocab()
    candidate_scores = None
    split_df = tt.load_split(args.split)
    pos = split_df[split_df["label"] == 1].reset_index(drop=True)
    if candidate_path is None:
        # ---- 1. 读召回层导出的向量 ----
        item_vec = np.load(os.path.join(emb_dir, "item_vectors.npy")).astype("float32")
        user_vec = np.load(os.path.join(emb_dir, "valid_user_vectors.npy")).astype("float32")
        targets = np.load(os.path.join(emb_dir, "valid_targets.npy"))
        keep = targets > 0                      # 只保留目标物品在词表里的样本
        user_vec, targets = user_vec[keep], targets[keep]
        n_items_all = len(item_vec) + 1         # 含 padding 位的物品总数
        if n_items != n_items_all:
            print(f"物品数对不上：向量文件 {n_items_all}，词表 {n_items}。")
            print("向量可能是在另一份数据上导出的，先重跑 two_tower.py。")
            sys.exit(1)
        hist = tt.build_history_matrix(pos, item2idx)[keep]
    else:
        candidate_data = np.load(candidate_path)
        if args.candidate_key not in candidate_data.files:
            raise ValueError(f"候选文件缺少 {args.candidate_key}")
        cand = candidate_data[args.candidate_key].astype(np.int64)
        if args.score_key in candidate_data.files:
            candidate_scores = candidate_data[args.score_key].astype(np.float32)
        else:
            candidate_scores = np.zeros(cand.shape, dtype=np.float32)
        targets = candidate_data["targets"].astype(np.int64)
        if len(cand) != len(pos) or len(targets) != len(pos):
            raise ValueError(f"融合候选行数与 {args.split} positive rows 不一致")
        max_item = int(cand[cand > 0].max()) if np.any(cand > 0) else 0
        if max_item >= n_items:
            raise ValueError(f"候选最大 item index={max_item} >= n_items={n_items}")
        hist = tt.build_history_matrix(pos, item2idx)
        n_items_all = n_items

    print(f"{args.split} 用户数：{len(targets)}    物品数：{n_items_all}")
    print()

    # ---- 2. 召回 ----
    if candidate_path is None:
        t0 = time.time()
        cand, _ = recall_candidates(user_vec, item_vec)
        print(f"召回 top-{TOPK} 完成（{time.time() - t0:.1f}s）")
    else:
        print(f"加载融合候选：{cand.shape[0]} 行 × {cand.shape[1]} 列")
    in_cand = (cand == targets[:, None]).any(axis=1)
    ceiling = in_cand.mean()
    candidate_k = cand.shape[1]
    print(f"  召回天花板 Recall@{candidate_k}  = {ceiling:.4f}    ← 目标物品进候选集的比例")
    print()

    # ---- 3A. 直接用召回分数排序 ----
    hit_a, ndcg_a_values, mrr_a_values = rank_metric_vectors(cand, targets)
    hr_a, ndcg_a, mrr_a = (
        hit_a.mean(),
        ndcg_a_values.mean(),
        mrr_a_values.mean(),
    )

    # ---- 3B. 用 DIN 重新排序 ----
    print("加载排序模型并对候选打分 ...")
    model = DIN(n_items).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    t0 = time.time()
    score_b = score_with_din(model, hist, cand, device)
    print(f"  打分完成（{time.time() - t0:.1f}s）")
    order = np.argsort(-score_b, axis=1)
    cand_b = np.take_along_axis(cand, order, axis=1)
    hit_b, ndcg_b_values, mrr_b_values = rank_metric_vectors(cand_b, targets)
    hr_b, ndcg_b, mrr_b = (
        hit_b.mean(),
        ndcg_b_values.mean(),
        mrr_b_values.mean(),
    )
    print()

    # ---- 4. 对比 ----
    print("=" * 72)
    print(f"{'排序方式':<26}{'HR@10':>10}{'NDCG@10':>12}{'MRR':>10}")
    print("-" * 72)
    print(f"{'A. 直接用召回分数':<26}{hr_a:>10.4f}{ndcg_a:>12.4f}{mrr_a:>10.4f}")
    print(f"{'B. DIN 重新排序':<26}{hr_b:>10.4f}{ndcg_b:>12.4f}{mrr_b:>10.4f}")
    print("=" * 72)
    print(f"{'差值（B - A）':<26}{hr_b - hr_a:>+10.4f}"
          f"{ndcg_b - ndcg_a:>+12.4f}{mrr_b - mrr_a:>+10.4f}")
    print()
    print(f"口径：分母是全部 {args.split} 目标，目标没被召回的记 0 分。")
    print()
    bootstrap = {
        "HR@10": paired_bootstrap(hit_a, hit_b, args.bootstrap, args.seed),
        "NDCG@10": paired_bootstrap(
            ndcg_a_values, ndcg_b_values, args.bootstrap, args.seed
        ),
        "MRR": paired_bootstrap(mrr_a_values, mrr_b_values, args.bootstrap, args.seed),
    }
    print(f"配对 bootstrap（DIN - 基线，{args.bootstrap} 次）：")
    for name, result in bootstrap.items():
        print(
            f"  {name}: delta={result['delta']:+.4f}, "
            f"95% CI=[{result['ci95'][0]:+.4f}, {result['ci95'][1]:+.4f}], "
            f"p={result['p_value']:.4f}"
        )
    print()

    if in_cand.any():
        print(f"只看被召回的 {int(in_cand.sum())} 个样本（条件口径）：")
        hr_a_c, ndcg_a_c, mrr_a_c = rank_metrics(cand[in_cand], targets[in_cand])
        hr_b_c, ndcg_b_c, mrr_b_c = rank_metrics(cand_b[in_cand], targets[in_cand])
        print(f"  A. 直接用召回分数   HR@10 = {hr_a_c:.4f}   NDCG@10 = {ndcg_a_c:.4f}"
              f"   MRR = {mrr_a_c:.4f}")
        print(f"  B. DIN 重新排序     HR@10 = {hr_b_c:.4f}   NDCG@10 = {ndcg_b_c:.4f}"
              f"   MRR = {mrr_b_c:.4f}")

    grouped_metrics = {}
    if candidate_path is not None:
        masks = {}
        if "item_popularity" in candidate_data.files:
            item_popularity = candidate_data["item_popularity"].astype(np.int64)
            popular_items = candidate_data["popular_items"].astype(np.int64)
            top_n = max(1, int(len(popular_items) * 0.10))
            head = np.isin(targets, popular_items[:top_n])
            masks["target_popular_head"] = head
            masks["target_popular_tail"] = ~head
        if "history_length" in candidate_data.files:
            history_length = candidate_data["history_length"].astype(np.int64)
            masks["history_len_le_5"] = history_length <= 5
            masks["history_len_gt_5"] = history_length > 5
        if "user_activity" in candidate_data.files:
            activity = candidate_data["user_activity"].astype(np.int64)
            masks["user_activity_le_5"] = activity <= 5
            masks["user_activity_gt_5"] = activity > 5

        if masks:
            print("分组端到端指标：")
            for name, mask in masks.items():
                if not mask.any():
                    continue
                grouped_metrics[name] = {
                    "samples": int(mask.sum()),
                    "baseline": {
                        "HR@10": float(hit_a[mask].mean()),
                        "NDCG@10": float(ndcg_a_values[mask].mean()),
                        "MRR": float(mrr_a_values[mask].mean()),
                    },
                    "DIN": {
                        "HR@10": float(hit_b[mask].mean()),
                        "NDCG@10": float(ndcg_b_values[mask].mean()),
                        "MRR": float(mrr_b_values[mask].mean()),
                    },
                }
                print(
                    f"  {name:<28} n={int(mask.sum())} "
                    f"base_HR={hit_a[mask].mean():.4f} DIN_HR={hit_b[mask].mean():.4f}"
                )
            print()

    if args.output_npz:
        output_path = os.path.abspath(args.output_npz)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez(
            output_path,
            user_ids=(
                candidate_data["user_ids"]
                if candidate_path is not None and "user_ids" in candidate_data.files
                else np.arange(len(targets), dtype=np.int64)
            ),
            targets=targets,
            base_candidates=cand,
            base_scores=(
                candidate_scores
                if candidate_scores is not None
                else np.zeros(cand.shape, dtype=np.float32)
            ),
            din_candidates=cand_b,
            din_scores=np.take_along_axis(score_b, order, axis=1),
            item_popularity=(
                candidate_data["item_popularity"]
                if candidate_path is not None and "item_popularity" in candidate_data.files
                else np.zeros(n_items, dtype=np.int64)
            ),
            history_length=(
                candidate_data["history_length"]
                if candidate_path is not None and "history_length" in candidate_data.files
                else np.zeros(len(targets), dtype=np.int32)
            ),
        )
        print(f"精排结果已保存：{output_path}")

    if args.output_json:
        import json

        output_path = os.path.abspath(args.output_json)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "split": args.split,
                    "candidate_key": args.candidate_key,
                    "baseline": {"HR@10": hr_a, "NDCG@10": ndcg_a, "MRR": mrr_a},
                    "DIN": {"HR@10": hr_b, "NDCG@10": ndcg_b, "MRR": mrr_b},
                    "paired_bootstrap": bootstrap,
                    "groups": grouped_metrics,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
        print(f"指标已保存：{output_path}")


if __name__ == "__main__":
    main()
