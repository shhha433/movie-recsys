#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"

SEEDS="${SEEDS:-42 43 44}"
WINDOWS="${WINDOWS:-0.8:0.1}"
RUN_MULTI="${RUN_MULTI:-1}"
LEARNED="${LEARNED:-0}"
RERANK="${RERANK:-0}"
BLEND="${BLEND:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"

for window in $WINDOWS; do
  IFS=: read -r train_ratio valid_ratio <<< "$window"
  for seed in $SEEDS; do
    base="stability/train_${train_ratio}_valid_${valid_ratio}/seed_${seed}"
    mkdir -p "$base"
    echo
    echo "============================================================"
    echo "stability run: train=$train_ratio valid=$valid_ratio seed=$seed"
    echo "output: $base"
    echo "============================================================"

    if [ "$SKIP_EXISTING" = "1" ] \
      && [ -f "$base/processed/data_manifest.json" ] \
      && [ -f "$base/emb_mask_genre/model_two_tower.pt" ]; then
      echo "复用已完成的单路实验：$base"
    else
      SEED="$seed" \
      TRAIN_RATIO="$train_ratio" \
      VALID_RATIO="$valid_ratio" \
      RECSYS_DATA_DIR="$base/processed" \
      TOWER_OUT="$base/emb_mask_genre" \
      SPLIT_TAG="seed_${seed}" \
        ./run_all.sh
    fi

    if [ "$RUN_MULTI" = "1" ]; then
      if [ "$BLEND" = "1" ] && [ -f "$base/multi_recall/test_blend_eval.json" ]; then
        echo "复用已完成的最终多路实验：$base"
      else
        SKIP_MULTI_CANDIDATES=0
        if [ -f "$base/multi_recall/train_candidates.npz" ] \
          && [ -f "$base/multi_recall/valid_candidates.npz" ] \
          && [ -f "$base/multi_recall/test_candidates.npz" ]; then
          SKIP_MULTI_CANDIDATES=1
        fi
        SEED="$seed" \
        RECSYS_DATA_DIR="$base/processed" \
        TOWER_OUT="$base/emb_mask_genre" \
        MULTI_OUT="$base/multi_recall" \
        LEARNED_OUT="$base/multi_recall_learned" \
        LEARNED="$LEARNED" \
        RERANK="$RERANK" \
        BLEND="$BLEND" \
        SKIP_CANDIDATES="$SKIP_MULTI_CANDIDATES" \
          ./run_all_multi_recall.sh
      fi
    fi
  done
done

echo "全部稳定性实验结束：$PWD/stability"
