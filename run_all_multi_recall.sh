#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/opt/miniconda3/bin/python}"
TOWER_OUT="${TOWER_OUT:-emb_mask_genre}"
MULTI_OUT="${MULTI_OUT:-multi_recall}"
LEARNED_OUT="${LEARNED_OUT:-multi_recall_learned}"
FINAL_K="${FINAL_K:-50}"
CHANNEL_K="${CHANNEL_K:-100}"
RRF_K="${RRF_K:-60}"
WEIGHT_POPULAR="${WEIGHT_POPULAR:-0.5}"
WEIGHT_ITEMCF="${WEIGHT_ITEMCF:-1.0}"
WEIGHT_TWO_TOWER="${WEIGHT_TWO_TOWER:-1.0}"
SEED="${SEED:-42}"
TUNE="${TUNE:-0}"
LEARNED="${LEARNED:-0}"
RERANK="${RERANK:-0}"
BLEND="${BLEND:-0}"
SKIP_CANDIDATES="${SKIP_CANDIDATES:-0}"
RECSYS_DATA_DIR="${RECSYS_DATA_DIR:-$PWD/data/processed}"
export RECSYS_DATA_DIR

if [ ! -x "$PY" ]; then
  echo "找不到 Python：$PY"
  exit 1
fi

if [ "$TUNE" = "1" ]; then
  echo "0/9 在验证集搜索全局 RRF 权重"
  "$PY" recall_channels.py \
    --split valid \
    --tower-dir "$TOWER_OUT" \
    --out-dir "$MULTI_OUT" \
    --channel-k "$CHANNEL_K" \
    --final-k "$FINAL_K" \
    --rrf-k "$RRF_K" \
    --seed "$SEED"
  "$PY" recall_fusion.py \
    --candidates "$MULTI_OUT/valid_candidates.npz" \
    --k "$FINAL_K" \
    --rrf-k "$RRF_K" \
    --output-json "$MULTI_OUT/fusion_best.json"
  read -r WEIGHT_POPULAR WEIGHT_ITEMCF WEIGHT_TWO_TOWER < <(
    "$PY" -c "import json; w=json.load(open('$MULTI_OUT/fusion_best.json'))['weights']; print(w['popular'], w['itemcf'], w['two_tower'])"
  )
  echo "验证集选择 RRF 权重：popular=$WEIGHT_POPULAR itemcf=$WEIGHT_ITEMCF two_tower=$WEIGHT_TWO_TOWER"
fi

if [ "$SKIP_CANDIDATES" = "1" ]; then
  echo "1/9 复用已有三路召回候选"
  for split in train valid test; do
    if [ ! -f "$MULTI_OUT/${split}_candidates.npz" ]; then
      echo "缺少 $MULTI_OUT/${split}_candidates.npz，不能跳过候选生成"
      exit 1
    fi
  done
else
  echo "1/9 生成 train/valid/test 三路召回候选"
  RECALL_ARGS=(
    --split all
    --tower-dir "$TOWER_OUT"
    --out-dir "$MULTI_OUT"
    --channel-k "$CHANNEL_K"
    --final-k "$FINAL_K"
    --rrf-k "$RRF_K"
    --weight-popular "$WEIGHT_POPULAR"
    --weight-itemcf "$WEIGHT_ITEMCF"
    --weight-two-tower "$WEIGHT_TWO_TOWER"
    --seed "$SEED"
  )
  if [ "$LEARNED" = "1" ]; then
    RECALL_ARGS+=(--save-train-channels)
  fi
  "$PY" recall_channels.py \
    "${RECALL_ARGS[@]}"
fi

ACTIVE_DIR="$MULTI_OUT"
if [ "$LEARNED" = "1" ]; then
  echo "2/9 训练特征感知的 learned fusion"
  LEARNED_ARGS=(--skip-existing)
  if [ -f "$LEARNED_OUT/fusion_model.joblib" ]; then
    LEARNED_ARGS+=(--load-model "$LEARNED_OUT/fusion_model.joblib")
  fi
  "$PY" learned_recall_fusion.py \
    --train-candidates "$MULTI_OUT/train_candidates.npz" \
    --valid-candidates "$MULTI_OUT/valid_candidates.npz" \
    --test-candidates "$MULTI_OUT/test_candidates.npz" \
    --output-dir "$LEARNED_OUT" \
    --final-k "$FINAL_K" \
    --rrf-k "$RRF_K" \
    --seed "$SEED" \
    "${LEARNED_ARGS[@]}"
  ACTIVE_DIR="$LEARNED_OUT"
else
  echo "2/9 跳过 learned fusion（LEARNED=${LEARNED}）"
fi

echo "3/9 评估有效集各路召回、Union 与融合"
"$PY" multi_recall_eval.py \
  --candidates "$ACTIVE_DIR/valid_candidates.npz" \
  --k "$FINAL_K"

SPLIT_NAME="train_hard_$(basename "$ACTIVE_DIR")"
echo "4/9 从训练集融合候选生成条件难负样本"
"$PY" build_hard_negatives.py \
  --candidates "$ACTIVE_DIR/train_candidates.npz" \
  --out "$RECSYS_DATA_DIR/${SPLIT_NAME}.csv" \
  --seed "$SEED"

echo "5/9 校验候选与 hard negatives"
"$PY" validate_multi_recall.py \
  --candidates "$ACTIVE_DIR/valid_candidates.npz" \
  --hard-negatives "$RECSYS_DATA_DIR/${SPLIT_NAME}.csv"

echo "6/9 重训 DIN 精排"
"$PY" din.py \
  --train-split "$SPLIT_NAME" \
  --ckpt-out "$ACTIVE_DIR/model_din.pt" \
  --seed "$SEED"

echo "7/9 评估 valid/test 的融合候选与 DIN 精排"
for split in valid test; do
  "$PY" rank_eval.py \
    --candidates "$ACTIVE_DIR/${split}_candidates.npz" \
    --ckpt "$ACTIVE_DIR/model_din.pt" \
    --split "$split" \
    --bootstrap 1000 \
    --seed "$SEED" \
    --output-npz "$ACTIVE_DIR/${split}_ranked.npz" \
    --output-json "$ACTIVE_DIR/${split}_rank_eval.json"
done

if [ "$BLEND" = "1" ]; then
  echo "8/9 valid 搜索 RRF-DIN alpha，并固定到 test"
  "$PY" blend_rank.py \
    --ranked "$ACTIVE_DIR/valid_ranked.npz" \
    --tune --step 0.05 \
    --output-npz "$ACTIVE_DIR/valid_blended.npz" \
    --output-json "$ACTIVE_DIR/valid_blend_eval.json"
  BLEND_ALPHA=$(
    "$PY" -c "import json; print(json.load(open('$ACTIVE_DIR/valid_blend_eval.json'))['alpha_base'])"
  )
  "$PY" blend_rank.py \
    --ranked "$ACTIVE_DIR/test_ranked.npz" \
    --alpha "$BLEND_ALPHA" \
    --output-npz "$ACTIVE_DIR/test_blended.npz" \
    --output-json "$ACTIVE_DIR/test_blend_eval.json"
else
  echo "8/9 跳过 RRF-DIN 分数融合（BLEND=${BLEND}）"
fi

if [ "$RERANK" = "1" ]; then
  echo "9/9 DIN 精排后执行 MMR + 热门惩罚混排"
  for split in valid test; do
    "$PY" rerank.py \
      --ranked "$ACTIVE_DIR/${split}_ranked.npz" \
      --top-k 10 \
      --mmr-lambda 0.75 \
      --popularity-penalty 0.05 \
      --output-npz "$ACTIVE_DIR/${split}_mixed.npz" \
      --output-json "$ACTIVE_DIR/${split}_mix_eval.json"
  done
else
  echo "9/9 跳过混排（RERANK=${RERANK}）"
fi

echo "全部完成"
echo "当前链路目录：$ACTIVE_DIR"
echo "候选：$ACTIVE_DIR/{train,valid,test}_candidates.npz"
echo "精排：$ACTIVE_DIR/{valid,test}_ranked.npz"
echo "融合：$ACTIVE_DIR/{valid,test}_blended.npz（BLEND=1 时）"
echo "混排：$ACTIVE_DIR/{valid,test}_mixed.npz（RERANK=1 时）"
