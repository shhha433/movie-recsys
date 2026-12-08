#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/opt/miniconda3/bin/python}"
TOWER_OUT="${TOWER_OUT:-emb_mask_genre}"
MULTI_OUT="${MULTI_OUT:-multi_recall}"
FINAL_K="${FINAL_K:-50}"
CHANNEL_K="${CHANNEL_K:-100}"
RRF_K="${RRF_K:-60}"
WEIGHT_POPULAR="${WEIGHT_POPULAR:-0.5}"
WEIGHT_ITEMCF="${WEIGHT_ITEMCF:-1.0}"
WEIGHT_TWO_TOWER="${WEIGHT_TWO_TOWER:-1.0}"
TUNE="${TUNE:-0}"

if [ ! -x "$PY" ]; then
  echo "找不到 Python：$PY"
  exit 1
fi

if [ "$TUNE" = "1" ]; then
  echo "0/6 在验证集搜索 RRF 权重"
  "$PY" recall_channels.py \
    --split valid \
    --tower-dir "$TOWER_OUT" \
    --out-dir "$MULTI_OUT" \
    --channel-k "$CHANNEL_K" \
    --final-k "$FINAL_K" \
    --rrf-k "$RRF_K"
  "$PY" recall_fusion.py \
    --candidates "$MULTI_OUT/valid_candidates.npz" \
    --k "$FINAL_K" \
    --rrf-k "$RRF_K" \
    --output-json "$MULTI_OUT/fusion_best.json"
  read -r WEIGHT_POPULAR WEIGHT_ITEMCF WEIGHT_TWO_TOWER < <(
    "$PY" -c "import json; w=json.load(open('$MULTI_OUT/fusion_best.json'))['weights']; print(w['popular'], w['itemcf'], w['two_tower'])"
  )
  echo "验证集选择权重：popular=$WEIGHT_POPULAR itemcf=$WEIGHT_ITEMCF two_tower=$WEIGHT_TWO_TOWER"
fi

echo "1/6 生成 train/valid/test 三路召回候选"
"$PY" recall_channels.py \
  --split all \
  --tower-dir "$TOWER_OUT" \
  --out-dir "$MULTI_OUT" \
  --channel-k "$CHANNEL_K" \
  --final-k "$FINAL_K" \
  --rrf-k "$RRF_K" \
  --weight-popular "$WEIGHT_POPULAR" \
  --weight-itemcf "$WEIGHT_ITEMCF" \
  --weight-two-tower "$WEIGHT_TWO_TOWER"

echo "2/6 评估有效集各路召回与融合"
"$PY" multi_recall_eval.py \
  --candidates "$MULTI_OUT/valid_candidates.npz" \
  --k "$FINAL_K"

echo "3/6 从训练集融合候选生成条件难负样本"
"$PY" build_hard_negatives.py \
  --candidates "$MULTI_OUT/train_candidates.npz" \
  --out "data/processed/train_hard_${MULTI_OUT}.csv"

echo "4/6 校验候选与 hard negatives"
"$PY" validate_multi_recall.py \
  --candidates "$MULTI_OUT/valid_candidates.npz" \
  --hard-negatives "data/processed/train_hard_${MULTI_OUT}.csv"

echo "5/6 重训 DIN"
"$PY" din.py \
  --train-split "train_hard_${MULTI_OUT}" \
  --ckpt-out "$MULTI_OUT/model_din.pt"

echo "6/6 评估融合召回 + DIN 端到端结果"
"$PY" rank_eval.py \
  --candidates "$MULTI_OUT/valid_candidates.npz" \
  --ckpt "$MULTI_OUT/model_din.pt"

echo "全部完成"
echo "验证集候选：$MULTI_OUT/valid_candidates.npz"
echo "测试集候选：$MULTI_OUT/test_candidates.npz"
