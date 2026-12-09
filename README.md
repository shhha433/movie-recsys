# MovieLens 多路召回、DIN 精排与排序融合

## 1. 项目目标

在 MovieLens-1M 上构建一条可复现、避免未来信息泄漏的推荐链路：

```text
严格时间数据构造
    ↓
Popularity + ItemCF + Two-tower 三路召回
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

项目同时报告召回 Recall@50、端到端 HR@10、NDCG@10、MRR、冷启动分组和配对 bootstrap。

---

## 2. 数据与时间协议

- 数据：6,040 用户、3,883 电影、约 100 万评分。
- `rating >= 4` 作为正反馈，`rating <= 2` 作为低评分候选池。
- 正反馈按时间排序后全局切分：80% train、10% valid、10% test。
- 每个目标的 history 只包含目标事件之前发生的正反馈。
- valid 可以继承更早的 train/valid 行为；test 可以继承 train/valid 和更早的 test。
- target 永不进入自己的 history。
- 随机负样本只使用目标时间前已经出现的低评分事件，并排除用户此前喜欢过的全部物品。
- 数据审计写入 `data/processed/data_manifest.json`。

当前审计结果：

```text
negative_future_like_leaks = 0
target_in_history = 0
catalog_fallback_groups = 34
```

---

## 3. 当前正式结果

### 3.1 单路双塔：genres 公平对照

固定严格数据、seed=42、历史长度 20、mask 池化、训练轮数和负采样，只切换 genres：

| 指标 | 无 genres | genres |
| --- | ---: | ---: |
| test AUC | 0.877 | **0.885** |
| valid Recall@50 | 5.414% | **8.721%** |
| valid DIN HR@10 | 3.78% | **5.20%** |

genres 的 Recall@50 配对提升：

```text
+3.308pp
95% CI: [+3.084, +3.520]pp
p < 0.001
```

### 3.2 三路召回

| 数据 | Popular | ItemCF | Two-tower | RRF | Union coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| valid | 18.853% | **24.712%** | 8.579% | 23.613% | **48.842%** |
| test | 15.969% | 16.565% | 5.468% | 16.425% | **39.263%** |

Union coverage 指三路 top-100 合并去重后的目标覆盖率，不是融合 top-50 Recall。

### 3.3 精排与分数融合

| 数据 | 排序 | HR@10 | NDCG@10 | MRR |
| --- | --- | ---: | ---: | ---: |
| valid | RRF | 8.547% | 4.289% | 3.699% |
| valid | DIN | 7.565% | 3.639% | 3.163% |
| valid | **RRF+DIN blend** | **10.492%** | **5.265%** | **4.353%** |
| test | RRF | 5.917% | 2.978% | 2.577% |
| test | DIN | 5.140% | 2.499% | 2.209% |
| test | **RRF+DIN blend** | **6.886%** | **3.465%** | **2.916%** |

融合方式：

```text
blend_score = 0.45 × normalize(RRF_score)
            + 0.55 × normalize(DIN_score)
```

`alpha=0.45` 只在 valid 上选择，然后原样用于 test。

相对 RRF 直接排序：

```text
valid HR@10: +1.944pp，95% CI [+1.727, +2.162]pp
test  HR@10: +0.969pp，95% CI [+0.802, +1.131]pp
```

这是当前推荐的最终排序方案。

### 3.4 两窗口、三种子稳定性

固定 `valid_ratio=0.1`，分别使用 `train_ratio=0.8/0.75` 和 seed 42/43/44：

| seed | alpha | valid RRF HR@10 | valid blend | test RRF HR@10 | test blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.45 | 10.788% | **12.130%** | 7.850% | **8.252%** |
| 43 | 0.50 | 10.875% | **12.041%** | 7.930% | **8.442%** |
| 44 | 0.45 | 10.944% | **12.187%** | 7.881% | **8.384%** |

`train_ratio=0.75`：

| seed | alpha | valid RRF HR@10 | valid blend | test RRF HR@10 | test blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.45 | 10.898% | **12.658%** | 8.589% | **9.250%** |
| 43 | 0.50 | 11.109% | **12.630%** | 8.754% | **9.368%** |
| 44 | 0.55 | 11.441% | **13.022%** | 8.856% | **9.586%** |

两个窗口的三种子平均增益：

```text
80/10/10: valid +1.250pp，test +0.472pp
75/10/15: valid +1.621pp，test +0.668pp
六个 run 合计: valid +1.435pp，test +0.570pp
```

6/6 个 run 在 valid 和 test 上均为正，最小增益仍为 valid `+1.166pp`、test `+0.402pp`。RRF-DIN 融合不是 seed 或时间窗口的偶然结果。

### 3.5 实验性模块

- **learned fusion**：valid Recall@50 19.429%，test 17.167%，未超过原始 RRF 的 23.613%/16.425%，不作为最终召回融合。
- **MMR 混排**：DIN 后加入 genre diversity 和 popularity penalty，会降低 HR/NDCG，作为多样性实验保留，不进入当前点击率最优链路。

---

## 4. 为什么分召回、精排和融合

- 召回负责从全库快速选出几十到几百个候选，强调覆盖率和低延迟。
- RRF 使用多路 rank 共识，稳定性强，但无法学习复杂特征。
- DIN 使用候选感知历史注意力，可以在小候选池内做细粒度排序。
- RRF 与 DIN 单独使用各有权衡，因此最终在 valid 上学习一个全局融合权重。
- 测试集不参与权重选择，只做最终确认。

---

## 5. 关键实现

### 5.1 热门召回

```text
popularity(i) = 训练集中喜欢 i 的不同用户数
```

过滤用户历史后取 top-100。

### 5.2 ItemCF

```text
X[u, i] = 1 if user u liked item i in train
C = X^T X
S[i, j] = C[i, j] / sqrt(C[i,i] C[j,j])
```

用户历史物品相似度求和后取 top-100。

### 5.3 双塔

```text
item_vec(i) = ID_Embedding(i) + Linear(genre_multi_hot(i))
user_vec = MLP(mask_mean(item_vec(history)))
score(u, i) = user_vec · item_vec(i)
```

历史和候选共用同一个 `_item_vec()`。用户塔不读取候选，因此用户向量可在线计算一次，物品向量与检索索引可提前构建。

### 5.4 RRF

```text
RRF(i) = Σ_c w_c / (60 + rank_c(i))
```

### 5.5 条件难负样本

```text
target 在候选池：从同候选池取 hard negatives
target 不在候选池：从未交互目录随机兜底
```

hard-negative 必须排除 target、history 和用户此前喜欢过的全部物品。

### 5.6 DIN

```text
attention = softmax(MLP([history, candidate, history-candidate])
                    with padding mask)
user_interest = Σ attention × history
interaction = concat[user_interest, candidate,
                     user_interest*candidate,
                     abs(user_interest-candidate)]
score = FinalMLP(interaction)
```

---

## 6. 运行

```bash
# 严格数据 + genres 双塔 + hard negatives + DIN
SEED=42 TRAIN_RATIO=0.8 VALID_RATIO=0.1 \
TOWER_OUT=emb_strict_genre SPLIT_TAG=strict_genre \
./run_all.sh
```

```bash
# RRF 候选、hard negatives、新 DIN、valid/test 评估和分数融合
TOWER_OUT=emb_strict_genre \
SEED=42 SKIP_CANDIDATES=1 LEARNED=0 RERANK=0 BLEND=1 \
./run_all_multi_recall.sh
```

脚本会在 valid 搜索 alpha，再把同一个 alpha 原样用于 test。

---

## 7. 主要文件

| 文件 | 作用 |
| --- | --- |
| `prepare_data.py` | 严格全局时间切分、跨 split history、时间截断负采样 |
| `two_tower.py` | 双塔召回、genres、向量导出 |
| `recall_eval.py` | Recall@50、bootstrap |
| `recall_channels.py` | 三路候选、Union、RRF |
| `recall_fusion.py` | valid 网格搜索 RRF 权重 |
| `learned_recall_fusion.py` | 可学习召回融合 |
| `build_hard_negatives.py` | 条件难负样本 |
| `din.py` | DIN attention + interaction MLP |
| `rank_eval.py` | 端到端评估、bootstrap、分组指标 |
| `blend_rank.py` | RRF 与 DIN 分数融合 |
| `rerank.py` | MMR + 热门惩罚混排 |
| `run_all.sh` | 单路基础链路 |
| `run_all_multi_recall.sh` | 多路召回到精排 |
| `run_stability.sh` | 多种子、多时间窗口 |

---

## 8. 当前局限

- 已完成两套时间窗口 × 三个 seed 的稳定性验证。
- learned fusion 是 pointwise 分类，不是 listwise/LambdaRank。
- MMR 混排降低当前相关性指标，尚未找到同时保持 HR 的多样性参数。
- 未进行线上 A/B 测试。
- 文本、演员、导演、价格、时效等工业特征尚未加入。

---

## 9. 下一步

1. 将 listwise 排序目标加入 learned fusion 和 DIN。
2. 调整 MMR 约束，在可接受 HR 损失内提升多样性和长尾覆盖。
3. 增加文本、类目层级和用户画像特征。
