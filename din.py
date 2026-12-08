"""Candidate-aware DIN fine-ranking model."""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader


_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import two_tower as tt  # noqa: E402
from two_tower import (  # noqa: E402
    MAX_LEN,
    EMB_DIM,
    build_vocab,
    build_history_matrix,
    TwoTowerDataset,
    set_seed,
    get_device,
    load_split,
)


BATCH_SIZE = 2048
EPOCHS = 10
LR = 1e-3
SEED = 42
MAX_ROWS = 0


class DIN(nn.Module):
    """DIN-style attention followed by a paper-style interaction MLP."""

    def __init__(self, n_items, emb_dim=EMB_DIM, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.item_emb = nn.Embedding(n_items, emb_dim, padding_idx=pad_idx)
        self.att_mlp = nn.Sequential(
            nn.Linear(emb_dim * 3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.user_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # The final interaction layer receives the attention-pooled user
        # vector, candidate vector, element-wise product and absolute
        # difference. This is closer to the DIN paper than an inner-product head.
        self.final_mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def attention(self, user_seq, item_idx):
        user_emb = self.item_emb(user_seq)
        item_emb = self.item_emb(item_idx).unsqueeze(1).expand(
            -1, user_seq.size(1), -1
        )
        concat = torch.cat([user_emb, item_emb, user_emb - item_emb], dim=-1)
        scores = self.att_mlp(concat).squeeze(-1).float()
        scores = scores.masked_fill(user_seq == 0, float("-inf"))
        attention = torch.softmax(scores, dim=1)
        return torch.nan_to_num(attention, nan=0.0)

    def forward(self, user_seq, item_idx):
        attention = self.attention(user_seq, item_idx).unsqueeze(-1)
        history_emb = self.item_emb(user_seq)
        user_vec = self.user_mlp((history_emb * attention).sum(dim=1))
        item_vec = self.item_mlp(self.item_emb(item_idx))
        interaction = torch.cat(
            [
                user_vec,
                item_vec,
                user_vec * item_vec,
                torch.abs(user_vec - item_vec),
            ],
            dim=-1,
        )
        return self.final_mlp(interaction).squeeze(-1)


def validate_din_attention(model, seq, item):
    problems = []
    try:
        attention = model.attention(seq, item)
    except Exception as exc:
        return [f"attention() 报错：{type(exc).__name__}: {exc}"]

    if tuple(attention.shape) != tuple(seq.shape):
        return [
            f"attention 形状应为 {tuple(seq.shape)}，实际 {tuple(attention.shape)}"
        ]
    pad_pos = seq == 0
    if pad_pos.any() and attention[pad_pos].abs().max().item() > 1e-6:
        problems.append("padding 位置的注意力权重不是 0")
    row_sum = attention.sum(dim=1)
    if (row_sum - 1).abs().max().item() > 1e-4:
        problems.append(
            "attention 每行和应为 1，实际 "
            f"{row_sum.min().item():.4f}~{row_sum.max().item():.4f}"
        )
    if torch.isnan(attention).any():
        problems.append("attention 含 NaN")
    return problems


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total = 0.0
    for seq, item, label in loader:
        seq, item, label = seq.to(device), item.to(device), label.to(device)
        optimizer.zero_grad()
        score = model(seq, item).unsqueeze(-1)
        loss = loss_fn(score, label)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate_din_auc(model, loader, device):
    model.eval()
    labels = []
    scores = []
    for seq, item, label in loader:
        output = model(seq.to(device), item.to(device)).cpu().numpy().ravel()
        scores.append(output)
        labels.append(label.numpy().ravel())
    return roc_auc_score(np.concatenate(labels), np.concatenate(scores))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-split", default=None)
    parser.add_argument("--ckpt-out", default=os.path.join(_HERE, "model_din.pt"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    train_split = args.train_split
    if train_split is None:
        hard_path = os.path.join(tt.DATA_DIR, "train_hard.csv")
        train_split = "train_hard" if os.path.exists(hard_path) else "train"

    train_df = load_split(train_split, args.max_rows)
    valid_df = load_split("valid")
    test_df = load_split("test")
    print(f"设备：{device}")
    print(f"训练数据：{train_split}.csv")
    print(f"train {len(train_df)} / valid {len(valid_df)} / test {len(test_df)}")

    item2idx, n_items = build_vocab()
    train_set = TwoTowerDataset(
        build_history_matrix(train_df, item2idx),
        train_df["target_item_id"].map(lambda x: item2idx.get(int(x), 0)).to_numpy(),
        train_df["label"].to_numpy(dtype=np.float32),
    )
    valid_set = TwoTowerDataset(
        build_history_matrix(valid_df, item2idx),
        valid_df["target_item_id"].map(lambda x: item2idx.get(int(x), 0)).to_numpy(),
        valid_df["label"].to_numpy(dtype=np.float32),
    )
    test_set = TwoTowerDataset(
        build_history_matrix(test_df, item2idx),
        test_df["target_item_id"].map(lambda x: item2idx.get(int(x), 0)).to_numpy(),
        test_df["label"].to_numpy(dtype=np.float32),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=4096)
    test_loader = DataLoader(test_set, batch_size=4096)

    model = DIN(n_items).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")

    seq, item, _ = next(iter(DataLoader(train_set, batch_size=64)))
    problems = validate_din_attention(model, seq.to(device), item.to(device))
    if problems:
        print("自检没通过：")
        for problem in problems:
            print("  [问题] " + problem)
        return
    print("自检通过：padding 权重为 0、每行权重和为 1")

    ckpt_path = os.path.abspath(args.ckpt_out)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    best_auc = -1.0
    best_epoch = -1
    for epoch in range(args.epochs):
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        valid_auc = evaluate_din_auc(model, valid_loader, device)
        print(f"epoch {epoch + 1}  train_loss={loss:.4f}  valid_AUC={valid_auc:.4f}")
        if valid_auc > best_auc:
            best_auc = valid_auc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_auc = evaluate_din_auc(model, test_loader, device)
    print(
        f"best_epoch={best_epoch}  best_valid_AUC={best_auc:.4f}  "
        f"test_AUC={test_auc:.4f}"
    )
    print(f"模型已保存：{ckpt_path}")
    print("接着运行 rank_eval.py；若要多策略混排，再运行 rerank.py。")


if __name__ == "__main__":
    main()
