# 统一比较与补充核查

[实验首页](../README.md) · [方案与运行入口](../../../experiments/unified/README.md) · [实际求解器](../../../system/optimizer/README.md) · [复原 2026-12-25 工作树](../../../archive/README.md)

先读[统一结果](RESULTS.md)，其中 A 检查菜单变化，B 解释选择与已付反馈，C 比较完整执行。再读[换挡的附加比较](MODEL_CHOICE.md)。同题换契约、事前选程序、事后把最佳程序挑出来，回答的是三个不同的问题。

| 研究问题 | 固定条件 | 原表和复核 |
|---|---|---|
| A　缩小池子损失多少，能否只用一档 | [四种核心目标、五个池、三档预算](../../../experiments/unified/PROTOCOL.md) | [逐题逐格路由](../../../experiments/diagnostics/opportunity/data/routing_by_task.csv) · [档位机会](../../../experiments/diagnostics/opportunity/data/A_value.csv) · [达标情况](../../../experiments/diagnostics/opportunity/data/A_quality.csv) |
| B　到底改变了什么决策 | [完整程序选择](../../../system/optimizer/README.md) · [信息与付费边界](information-proof.md) | [冷启动逐路径路由](tables/routing.csv) · [冷启动配对](paper-cold-pairs.csv) · [讨论时的复算和写作建议](paper-synthesis.md) |
| C　是否赢过同池可部署对手 | [参赛程序和计分](../../../experiments/unified/C.md) · [逐项等价范围](pointwise-equivalence.md) | [汇总](tables/summary.csv) · [逐格](tables/cells.csv) · [池差](tables/pools.csv) · [全程序](tables/arms.csv.gz) · [控制组](tables/controls.csv.gz) |
| C　哪里未达到质量要求 | [对照与信息审计](unified-comparator-audit.md) | [损失去向](tables/loss.csv) · [可行见证](tables/witnesses.csv) · [资格与漏选](../../../experiments/diagnostics/opportunity/data/C_quality.csv) |
| M　先选强单档及停止位置后还有多少换挡机会 | [附加冻结范围](../../../experiments/unified/MODEL_PROTOCOL.md) | [结论和解析边界](MODEL_CHOICE.md) · [原始比较](tables/comparison.csv) · [事后检验](../../../experiments/diagnostics/opportunity/data/model_tests.csv) |

### 三处容易读反的数字

1. 在 30% 帽下，换目标会让 21/27 题改变入选档位集合。这个频率衡量契约敏感性。查询内混档的增量要另与强单档选择比较。
2. 四档均衡对预选对手的 9B 参考胜平负为 18/3/6，外部为 15/3/9。按来源等权，归一化外部增量只有 +0.0009。事后最强对手是另一列。
3. 逻辑和逐项全覆盖各有 8/27、9/27 题达标，预选基线均为 12/27。已知可行的逐项 9B 在该预算下能过 27 题。失败要追到计划资格、选择及实际履约，不能笼统归因于物理不可行。

### 复核边界

这批数据按旧 cal 选策、已阅 test 结算，五个种子在题内配对，9B 与来源标签在冻结后分别计分。A 用 r1，C 用 r2，M 用 r1。保留 [C 的 r1 早期说明](../../../archive/field-notes/C-r1.md)供核对差异。可以直接打开 [A 曲面](surfaces.html)、[C 对照](competition.html)、[M 选档](model-choice.html)或查下方的原始核查文件。重走逐项轨迹还依赖本地输入和锁。

`.csv.gz` 是压缩后的完整汇总表。例如从仓库根目录执行 `gzip -dc docs/experiments/unified/tables/controls.csv.gz | head`。程序的返回数、统计摘要和耗时留在表里，逐候选原始输入、模型读出与真实标签仍在离线数据侧。

### 独立核验文件

| 阶段 | 核对什么 |
|---|---|
| [A](tables/A-audit.json) | cal 与已阅 test 各 51,840 条程序记录，保留未派发项、队列、切分和复算摘要 |
| [C 预选](tables/C-audit-plan.json) | 756 格中 654 格有预选，102 格未决，测试程序 7,706 个 |
| [C 冻结后](tables/C-audit.json) | 38,530 条冻结执行。文件内的 756 对预选与强基线摘要可逐一对回[主表](tables/cells.csv) |
| [M](tables/model-audit.json) | 追加比较的校准候选检查与 2,030 条测试路径 |

[资料回归](../../../tests/test_evidence.py)会核对 C 两次的上游锁、所有格子的程序名、预算、实际达标、两种效用、执行与调优支出。这里使用已有汇总记录，没有再读候选或执行查询。
