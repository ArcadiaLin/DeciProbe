# 主实验二（外部人工金标版）· 分区、受控选择率与结构适用域

2026-12-15 · **完整外部人工金标开发集实测版（含全量自然补采 + R1–R4b + 0%–50% 选择率扫描）** · [原版混合口径报告](../README.md) · [主实验一（外部金标版）](../../main1/external-gold/README.md) · [vNext 计划](../../main3/vnext-optimization-plan.md)

**本报告严格剔除采用 LLM 参考标签的 9 道 SemCEB 查询，在完整外部人工金标开发集（8 道完整标注任务共 61,835 项 + 2 道部分标注辅助任务）上，完成分区有效性重整（§2.1）、基于方案 A 100% 全覆盖自然补采的 28 桶实测（§2.2）、基于受控主组池与 0%–50% 选择率扫描的 S1/S2 适用域与失效边界刻画（§2.3），以及外部八题全查询与独立构造异质四桶的付费结构路由实测（§2.4）。** 全部历史产物（`development-v1`、原版报告与图）保持原封不动，全程未触碰封存确认集。

| 小节 | 外部人工金标完成内容 | 核心实测结果与结论边界 |
|---|---|---|
| [2.1 候选有序性与选择率](2.1-partition.md) | 外部八题（部分标注两题单列）53 套分区方案复核，对账方差占比与理想调用节省 | `Plan_C_bge_bm25_kw_4`（$k=8$）平均最佳方差占比 **16.45%**，理想 S1/S2 节省 **7.50% / 6.29%**；语义与词法清晰互补（5:3），剔除总长度与 TF-IDF（边际增量精确 `0.00%`） |
| [2.2 自然分布下的结构收益](2.2-groups.md) | 方案 A 双卡实采 173,136 请求发布 `external-natural-v1`，完成 **8 题 28 桶 / 224 桶格与 64 全查询格** 100% 覆盖重放 | 224 桶格胜出 **S0=182 / S1=42 / S2=0**（全部 42 个胜出格均位于阳性率 $\le 7.1\%$ 桶）；全查询仅 `biodex_reaction`（8/8，S1 `0.441×`）胜出；首次揭示低分难样本桶（`Movie− b0`、`ESCI b0`）S1 省钱但错关漏阳未过效用线 |
| [2.3 受控稀疏与选择率扫描](2.3-sparse-replay.md) | (1) `controlled-sparse-v1` R1–R4b 160 格；(2) `selectivity-sweep-v1` 0%–50% 选择率扫描（312 格）；(3) **新增 S2 去复核 × 跨选择率离线校准 2×2 因子零重叠重放** | R1–R4b 胜出 **S0=85/S1=65/S2=10**；原版选择率扫描胜出 **S0=158/S1=151/S2=3**；引入跨选择率离线校准自适应 `S2*` 后样本外胜出跃升至 **S0=161/S1=76/S2*=75**（BioDEX 靠 `Verify_Cal` 60/72 格击败 S1 且自然全查询 `0.412×` 胜 `S1 0.452×`；FEVER+ 靠 `Direct_Cal` 15 格胜 S1 且优势带扩至 5%；ESCI 仍 0/80 阴性） |
| [2.4 付费结构选择](2.4-routing-design.md) | 外部八题 100% 覆盖全查询付费路由（统一评测折算 BGE-M3 费）+ 严格单列的构造异质四桶稀疏路由验证 | `biodex_reaction` 在线实得 **50.5%–54.9%** 净节省（`0.451–0.495×` vs Oracle `0.433×`）；免费 `tok_ratio ≤ 0.90` 预筛将 Enron 试探税从 `+15%` 归零至 `1.000×`（八题总均 `1.009×`）；异质四桶对照暴露出 S0 误报导致零分歧探针误拒 `Movie− b0` 与小桶试探占比过高两大 Layer 3 核心瓶颈 |

**2026-12-16 补充**　[§2.2 第 4 节](2.2-groups.md) 增加同桶长度分层、采集费率敏感性与五折风险预测检验。八题中 6 个桶格对费率口径敏感。长度的主要应用是预测费用，校准增益仍待验证。

### 新增冻结快照与实测 GPU 账本（均严格隔离，未改动 `development-v1`）

| 冻结快照目录 | 用途与覆盖 | 实采新请求数 | 失败 / 未结 | 实测纯计算 GPU 耗时 | 快照版本哈希（前 12 位） |
|---|---|---:|---:|---:|---|
| `runs/acquisition/controlled-sparse-v1` | §2.3 R1–R4b 4 题受控主组池（复用 526 组 + 新采 642 组） | 5,136 | 0 / 0 | **9.41 卡分**（564.85 s） | `7b2ca7e93e26` |
| `runs/acquisition/external-natural-v1` | §2.2 / §2.4 方案 A 外部八题规范全量重组（100% 覆盖 61,835 项） | 173,136 | 0 / 0 | **184.47 卡分**（11,068.21 s） | `575dbc25c5b0` |
| `runs/acquisition/selectivity-sweep-v1` | §2.3 新增 0%–50% 受控选择率扫描（4 题 × 3 种子 × 耦合去重 8,696 组） | 69,568 | 0 / 0 | **67.95 卡分**（4,077.03 s） | `5b71fd7e8a36` |
| **本轮 GPU 补采总计（GPU 0 & GPU 1）** | **全部四档 `T-Decision-1-{0.8B,2B,4B,9B}`，D2 New256 冻结协议** | **247,840** | **0 / 0** | **261.83 卡分**（15,710.08 s） | — |

### 复现入口

```bash
export OPENBLAS_NUM_THREADS=1
# §2.1 & 历史对账基线
uv run --locked python -m experiments.main2.external_gold runs/main2/external-gold --dest docs/experiments/main2/external-gold/figures
# §2.3 R1–R4b 受控稀疏重放（纯 CPU，基于 controlled-sparse-v1）
uv run --locked python -m experiments.main2.eval_controlled_sparse
# §2.3 受控选择率扫描评测（纯 CPU，基于 selectivity-sweep-v1）
uv run --locked python -m experiments.main2.selectivity_sweep evaluate
# §2.3 补充重放：简化 S2（去复核 × 跨选择率离线校准）2×2 因子零重叠验证（纯 CPU）
uv run --locked python -m experiments.main2.eval_s2_direct_cal
# §2.2 全覆盖自然重放与 §2.4 付费结构路由（纯 CPU，基于 external-natural-v1 + selectivity-sweep-v1）
uv run --locked python -m experiments.main2.eval_natural_routing
# 长度补充使用上面的自然分组与选择率扫描结果，已有结果时可单独执行
uv run --locked python -m experiments.main2.length_effects
# 全部单元测试与产物一致性测试
uv run --locked pytest -q tests/test_main1*.py tests/test_main2*.py
```
