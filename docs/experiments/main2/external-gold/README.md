# 主实验二（外部人工金标版）· 分区与结构适用域

2026-12-15 · **事后开发集子集分析与可重放性审计** · [原版混合口径报告](../README.md) · [主实验一（外部金标版）](../../main1/external-gold/README.md) · [vNext 计划](../../main3/vnext-optimization-plan.md) · [重整代码](../../../../experiments/main2/external_gold.py)

**本报告严格剔除采用 LLM 参考标签的 9 道 SemCEB 查询，复用 `runs/main2/partitions-v1/`、`runs/main2/questions2/` 与 `runs/main2/audited/` 已有开发产物，在外部人工金标口径下重整 §2.1–§2.2，并完成新 §2.3（受控稀疏可重放性与补采需求）和 §2.4（外部任务付费路由覆盖审计与新对照设计）。** 原版报告、配图、原 §2.3 标尺与闭包案例及运行目录保持原封不动；本轮不重算 BGE-M3、不启动 GPU 补采、不触碰封存确认集。

| 小节 | 外部金标重整内容 | 核心结果与相对原版的变化 |
|---|---|---|
| [2.1 候选有序性与选择率](2.1-partition.md) | 从 `scheme_metrics.parquet` 筛出完整八题（部分标注两题单列），复用 53 套方案重绘分离度、方向、桶数与理想调用节省 | 与参考值精确对账：`Plan_C_bge_bm25_kw_4`（$k=8$）平均最佳方差占比 **16.45%**，理想 S1/S2 额外节省 **7.50% / 6.29%**；剔除总长度与 TF-IDF 的结论更强（边际增量均为精确 **0.00%**），但 B=6/8 在外部八题仍有提升 |
| [2.2 自然分布下的结构收益](2.2-groups.md) | 复核六题、八个已采桶、四档、两种组大小的 **64 个外部配对条件**，比较成本、效用、召回与覆盖率，保留高密度负对照 | **重大变化**：64 格最低成本胜出 S0/S1/S2=**48/14/2**（原 160 格为 92/58/10）；高密度负对照 40/40 全部拒入；S2 仅在 Enron 两题 9B $k=4$ 省 1.7%/2.8%；BioDEX b0 上 S1 全胜 8 格但零真阳性召回 |
| [2.3 受控选择率下的结构适用域](2.3-sparse-replay.md) | 盘点 `development-v1` 冻结整组供给与精确成员匹配 Token 比例，按整数块校验 R1–R4 重放可行性，按共享实体轮询实生成并经实机 New256 分词预检受控清单，按 E17 全量重组精确差集估算补采 | 严格满员组下仅 **4/80** 组合可全额 CPU 重放；Enron 判组实际占成员 S0 **91.3%–97.3%**（几乎无摊销）；已冻结 4 题无重叠受控主组池（全部 $\le 13,388$ 实测 Token、BioDEX $k=8$ `pos3plus` 覆盖 10/10 摘要），补采仅需 **5,136 请求 / 6.78 GPU 卡分** |
| [2.4 付费结构选择](2.4-routing-design.md) | 动态审计外部八题规范 4 桶全量重组有序成员匹配率，汇总 384 次单桶本地探针基线，交付新对照设计与分阶段精确差集补采清单 | 原 2.4 三题均属 SemCEB；**外部八题全域 4 桶覆盖为 0/8**；本地探针高密负对照 0/240 误放行；按 E17 全量重组精确差集，首批 4 道低成本自然题需 **20.94 GPU 卡分**（全部八题 **173,136 请求 / 193.56 卡分**，纯计算估算） |

### 原结论变化与证据边界总览

- **仍成立的原结论**：(1) 语义向量（BGE-M3）与词法匹配（BM25 / 关键词重合）在外部八题上保持清晰互补（5 题语义主导、3 题词法主导）；(2) 互补谓词（FEVER 正反、Movie 锚点切换）导致桶序翻转，控制器不能预设单调方向；(3) 四桶候选集 `{不分桶, BGE-M3, BM25, 关键词重合}` 足以剔除 `total_char_len` 与 `TF-IDF`（外部八题边际增量为精确 `0.00%`）；(4) 高密度负对照桶（阳性率 35.1%–75.6%）在强制执行下 40/40 失败，在付费单桶探针下 240/240 全部正确拒绝。
- **发生显著变化的结论**：(1) 剔除 SemCEB Q068 后，**自然已采外部桶中 S2 几乎没有独立省钱优势**（仅 2/64 胜出且仅省 1.7%–2.8%）；(2) 外部八题上桶数增至 6–8 桶时理论方差占比与 S2 节省并未像原 17 题均值那样回落（Enron BM25 从 4 桶 0.206 升至 8 桶 0.445），锁定 4 桶的主要依据转为小样本任务（Enron 500 项）在 8 桶下的试探组数约束；(3) 极稀疏外部桶（BioDEX b0、Enron b0+b1+b2）上 S1 过线严重依赖关闭非空组抵消低档误报，存在“相对效用过线但真阳性召回归零”的边界风险。
- **当前证据不足（须由后续独立补采验证）**：(1) 现有外部冻结组缺少 `2%–20%` 中等稀疏区与多正例组，无法仅靠 CPU 重放回答“同阳性率下分散 vs 集中分布如何区分 S1 与 S2”；(2) 外部八题尚无一题具备全域四桶 S1/S2 冻结组，无法直接评测“全查询统一选结构 vs 逐桶选结构”的付费净收益。

### 数据口径、版本与复现

- **完整标注外部八题（主表，61,835 项）**：`biodex_reaction`、`esci_exact`、`fever_supports`、`fever_refutes`、`movie_negative`、`movie_positive`、`enron_entity`、`enron_pipeline`。
- **部分标注外部两题（辅助单列）**：`rotowire_points20`（2,367 项 / 2,192 有标）、`enron_nonnews`（500 项 / 45 有标）。
- **输入产物版本与种子**：`runs/main2/partitions-v1/`（`schema_version: main2-partitions-v1`，SHA256SUMS 校验锁定）、`runs/main2/questions2/`、`runs/main2/audited/`、`runs/acquisition/development-v1/`（版本 `576fc85d4f83...`）；E16 `task_segment` 费率；配对 Bootstrap 1,000 次，种子 `20261213`。

```bash
export OPENBLAS_NUM_THREADS=1
out=runs/main2/external-gold
uv run --locked python -m experiments.main2.external_gold "$out" --dest docs/experiments/main2/external-gold/figures
uv run --locked pytest -q tests/test_main2.py tests/test_main2_questions.py tests/test_main2_partitions.py tests/test_main2_external_gold.py
```

全部重整 CSV 与带对账摘要和 SHA-256 校验的 `manifest.json` 保存在本地 `runs/main2/external-gold/`。
