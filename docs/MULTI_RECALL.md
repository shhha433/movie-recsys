# 多路召回升级说明

## 目标

把原来的单路双塔召回升级为：

```text
Popularity recall
ItemCF recall
Two-tower recall
      ↓
union + dedup
      ↓
RRF fusion
      ↓
top-K candidates
      ↓
conditional hard negatives
      ↓
DIN ranking
```

## 为什么是这三路

| 通道 | 解决的信号 | 与其他通道的互补 |
| --- | --- | --- |
| Popularity | 全局稳定偏好、长尾用户兜底 | 双塔和 ItemCF 无法覆盖时仍能返回候选 |
| ItemCF | 物品共现与局部相似性 | 与用户向量召回的全局泛化互补 |
| Two-tower | 用户和物品的稠密表示匹配 | 能泛化到未见组合，并可离线向量检索 |

第一版暂不加入 SASRec/GRU4Rec，避免同时引入序列模型训练、显存和调试复杂度。三路链路稳定后，可以再加入序列召回作为第四路。

## 文件

| 文件 | 作用 |
| --- | --- |
| `recall_channels.py` | 生成三路候选、合并去重、RRF 融合 |
| `multi_recall_eval.py` | 评估单路、union、融合和冷启动 |
| `recall_fusion.py` | 在验证集网格搜索 RRF 权重 |
| `build_hard_negatives.py` | 支持 `--candidates`，从融合候选生成 hard negatives |
| `rank_eval.py` | 支持 `--candidates`，在融合候选上运行 DIN |
| `run_all_multi_recall.sh` | 从模型到端到端的一键升级链路 |

## 数据时间口径

- Popularity 只使用训练集。
- ItemCF 相似度只使用训练集。
- 验证集和测试集候选不会使用对应 split 内的未来交互。
- DIN hard negatives 仍排除 target、当前 history 和历史喜欢物品。

注意：当前 `prepare_data.py` 的 history 是按各 split 内部构造的。更严格的生产式评估应使用“目标事件之前的全部行为”，包括之前的 train/valid 数据。后续升级时应先修正这一点，再重建新 baseline，不能把旧指标和新指标直接混用。

## 生成候选

已有双塔模型 `emb_mask_genre` 时：

```bash
python recall_channels.py \
  --split all \
  --tower-dir emb_mask_genre \
  --out-dir multi_recall \
  --channel-k 100 \
  --final-k 50
```

一键运行：

```bash
./run_all_multi_recall.sh
```

如果先在验证集搜索权重再生成全部候选：

```bash
TUNE=1 ./run_all_multi_recall.sh
```

输出：

```text
multi_recall/train_candidates.npz
multi_recall/valid_candidates.npz
multi_recall/test_candidates.npz
multi_recall/metadata.json
```

验证文件包含每一路候选和融合候选：

```text
popular
itemcf
two_tower
fused_candidates
fused_scores
targets
item_popularity
popular_items
```

## 搜索 RRF 权重

先在验证集搜索，不要使用测试集调参：

```bash
python recall_fusion.py \
  --candidates multi_recall/valid_candidates.npz \
  --k 50 \
  --grid-popular 0,0.25,0.5,1 \
  --grid-itemcf 0.5,1 \
  --grid-two-tower 0.25,0.5,1 \
  --output-json multi_recall/fusion_best.json \
  --output-candidates multi_recall/valid_candidates_tuned.npz
```

选定权重后，重新生成三份候选：

```bash
python recall_channels.py \
  --split all \
  --tower-dir emb_mask_genre \
  --out-dir multi_recall \
  --weight-popular 0 \
  --weight-itemcf 1 \
  --weight-two-tower 0.5
```

权重只是当前验证集上的结果，不代表所有数据分布通用。

## 评估

```bash
python multi_recall_eval.py \
  --candidates multi_recall/valid_candidates.npz \
  --k 50
```

必须同时看：

- 单路 Recall@50；
- Union 覆盖率（所有通道候选合并后的目标覆盖）；
- 融合 Recall@50；
- 每路 unique hits；
- 通道重叠率；
- 热门候选占比；
- 冷启动物品 Recall；
- 平均候选数。

Union coverage 高但 fused Recall 低，说明候选覆盖已经有了，但 RRF 没有把有效候选排到最终 top-K。

## 生成 hard negatives 与 DIN

```bash
python build_hard_negatives.py \
  --candidates multi_recall/train_candidates.npz \
  --out data/processed/train_hard_multi_recall.csv

python din.py \
  --train-split train_hard_multi_recall \
  --ckpt-out multi_recall/model_din.pt

python rank_eval.py \
  --candidates multi_recall/valid_candidates.npz \
  --ckpt multi_recall/model_din.pt
```

## 成功标准

1. 所有用户每路最多 `channel_k` 个候选，且无重复；
2. 每路候选都不含已过滤历史物品；
3. 融合结果严格由三路候选计算，可逐行复现；
4. `target` 只用于评估，不用于候选生成；
5. hard-negative 的 target/history/历史喜欢物品泄漏为 0；
6. 新增融合召回与 DIN 指标必须来自同一份候选文件；
7. 同时记录单路、Union 和 Fused，不只看融合总指标。

## 当前实测结果

默认权重 `popular=0.5, itemcf=1.0, two_tower=1.0`，验证集：

| 指标 | 结果 |
| --- | ---: |
| Popular Recall@50 | 18.88% |
| ItemCF Recall@50 | 25.65% |
| Two-tower Recall@50 | 14.87% |
| RRF Fused Recall@50 | 25.82% |
| 三路 Union 覆盖率（每路 top-100） | 51.14% |
| RRF 直接排序 HR@10 | 8.86% |
| RRF 候选 + 重训 DIN HR@10 | 7.48% |

结论：

- 多路召回显著扩大了候选覆盖；
- 当前 RRF 融合没有把全部 Union 覆盖转化为最终 top-50；
- DIN 在融合候选上没有超过 RRF 直接排序，这是需要继续优化的真实负结果。
- 测试集融合 Recall@50 为 18.82%，RRF 直接排序 HR@10 为 6.28%，DIN 为 5.51%；
  验证集提升没有等比复现，说明还需要检查数据时间口径和冷启动分布。
