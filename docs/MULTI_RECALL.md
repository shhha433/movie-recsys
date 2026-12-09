# 多路召回、DIN 精排和排序融合

## 1. 最终链路

```text
严格时间 train/valid/test
        ↓
Popularity + ItemCF + Two-tower，各 top-100
        ↓
Union + RRF → top-50
        ↓
条件难负样本
        ↓
DIN 精排
        ↓
RRF 分数与 DIN 分数融合
        ↓
最终 top-10
```

MMR 混排和 learned fusion 保留为对照实验，不是当前相关性最优方案。

## 2. 文件职责

| 文件 | 作用 |
| --- | --- |
| `recall_channels.py` | 三路候选、Union、RRF，并保存 train channels |
| `recall_fusion.py` | valid 网格搜索全局 RRF 权重 |
| `learned_recall_fusion.py` | train 上训练特征感知 fusion |
| `multi_recall_eval.py` | 单路、Union、分组、热门和冷启动分析 |
| `build_hard_negatives.py` | 从 train 候选生成条件难负样本 |
| `din.py` | attention + interaction MLP 精排 |
| `rank_eval.py` | valid/test 端到端指标和 bootstrap |
| `blend_rank.py` | valid 选 alpha，融合 RRF 与 DIN |
| `rerank.py` | DIN 后 MMR 多样性混排 |
| `run_all_multi_recall.sh` | 完整流水线 |
| `run_stability.sh` | 多种子、多时间窗口 |

## 3. 数据规则

- history 只使用目标事件之前发生的正反馈；
- valid 可以继承更早 train/valid；
- test 可以继承 train/valid 和更早 test；
- target 永不进入自己的 history；
- 随机负样本使用目标时间前已经出现的低评分事件；
- negative 排除此前喜欢过的全部物品；
- `data_manifest.json` 审计目标泄漏、负样本泄漏和目录兜底。

## 4. 当前召回结果

验证集：

| 通道 | Recall@50 |
| --- | ---: |
| Popular | 18.853% |
| ItemCF | 24.712% |
| Two-tower | 8.579% |
| RRF | 23.613% |
| Union coverage | 48.842% |

测试集：

| 通道 | Recall@50 |
| --- | ---: |
| Popular | 15.969% |
| ItemCF | 16.565% |
| Two-tower | 5.468% |
| RRF | 16.425% |
| Union coverage | 39.263% |

Union coverage 是候选覆盖，不是最终 top-50 Recall。通道重复率另用 Jaccard 计算。

## 5. RRF

```text
RRF(i) = Σ_c w_c / (rrf_k + rank_c(i))
```

RRF 权重是 valid 上的全局超参数，不是神经网络训练参数。

## 6. learned fusion 实验

learned fusion 用 train 候选训练：

```text
target = positive
sampled union candidates = negative
```

特征包括三路 reciprocal rank、是否出现、通道一致数、热度、history 长度和用户活跃度。

结果：

- valid Recall@50：19.429%
- test Recall@50：17.167%

它没有超过原始 RRF 的 23.613%/16.425%，因此不作为最终召回融合。

## 7. 条件难负样本

```text
target 在候选池：从同候选池取 hard negatives
target 不在候选池：从未交互目录随机兜底
```

负样本排除 target、history 和此前喜欢过的全部物品。当前训练 hard-negative 共 1,819,384 条，泄漏为 0。

## 8. DIN

```text
s_t = MLP([h_t, q, h_t-q])
a_t = softmax(mask(s_t))
u(q) = Σ_t a_t h_t
z = concat[u, q, u*q, abs(u-q)]
score = FinalMLP(z)
```

旧版最终层是内积；新版改为 interaction MLP。

## 9. 精排结果

| 数据 | 排序 | HR@10 | NDCG@10 | MRR |
| --- | --- | ---: | ---: | ---: |
| valid | RRF | 8.547% | 4.289% | 3.699% |
| valid | DIN | 7.565% | 3.639% | 3.163% |
| test | RRF | 5.917% | 2.978% | 2.577% |
| test | DIN | 5.140% | 2.499% | 2.209% |

DIN 单独整体低于 RRF，但在热门/长尾等分组上存在互补。

## 10. RRF-DIN 分数融合

在 valid 上网格搜索：

```text
alpha = 0.45
blend = 0.45 * normalize(RRF)
      + 0.55 * normalize(DIN)
```

固定 alpha 后 test：

| 数据 | HR@10 | NDCG@10 | MRR |
| --- | ---: | ---: | ---: |
| valid | **10.492%** | **5.265%** | **4.353%** |
| test | **6.886%** | **3.465%** | **2.916%** |

相对 RRF：

```text
valid HR@10 +1.944pp，95% CI [+1.727, +2.162]pp
test  HR@10 +0.969pp，95% CI [+0.802, +1.131]pp
```

运行：

```bash
python blend_rank.py \
  --ranked multi_recall/valid_ranked.npz \
  --tune --step 0.05 \
  --output-npz multi_recall/valid_blended.npz \
  --output-json multi_recall/valid_blend_eval.json

python blend_rank.py \
  --ranked multi_recall/test_ranked.npz \
  --alpha 0.45 \
  --output-npz multi_recall/test_blended.npz \
  --output-json multi_recall/test_blend_eval.json
```

## 11. MMR 混排负结果

MMR 用 genre similarity 控制重复，并对热门物品加惩罚：

```text
MMR(i) = λ utility(i)
       - (1-λ) max_similarity(i, selected)
       - popularity_penalty * normalized_popularity(i)
```

当前 `λ=0.75`、`popularity_penalty=0.05` 时 HR/NDCG 均下降，因此只保留为多样性实验。

## 12. 两窗口、三种子稳定性

`train_ratio=0.8`：

| seed | alpha | valid blend HR@10 | test blend HR@10 |
| --- | ---: | ---: | ---: |
| 42 | 0.45 | 12.130% | 8.252% |
| 43 | 0.50 | 12.041% | 8.442% |
| 44 | 0.45 | 12.187% | 8.384% |

`train_ratio=0.75`：

| seed | alpha | valid blend HR@10 | test blend HR@10 |
| --- | ---: | ---: | ---: |
| 42 | 0.45 | 12.658% | 9.250% |
| 43 | 0.50 | 12.630% | 9.368% |
| 44 | 0.55 | 13.022% | 9.586% |

两窗口合计平均 HR@10 增益：

```text
valid +1.435pp
test  +0.570pp
```

6/6 个 run 在 valid/test 上均为正。

## 13. 验收

1. `data_manifest.json` 泄漏审计为 0；
2. hard-negative 每组 1 正 + 4 负；
3. DIN attention mask 自检通过；
4. rank eval 同时报告 valid/test；
5. blend 的 alpha 只在 valid 选择；
6. MMR、learned fusion 与最终方案分开报告。
