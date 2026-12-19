# 语义查询优化设计指南

[论文叙事](../../paper/method-narrative-draft.md)给出研究问题、三项核心主张与对照设计。[优化器系统描述](../../paper/优化器系统描述.md)给出正式版的目标、公式与适用条件。本目录说明原型接口、重放和验证边界。历史编号用于追溯冻结动作，正式版的组合策略仍待端到端验证。

## 从哪里开始

| 要回答的问题 | 阅读入口 |
|---|---|
| 一条查询怎样分工，谁能读取哪些信息？ | [系统架构](system-architecture-overview.md) |
| 从绑定候选到交付结果，每一波做什么？怎样在 CPU 上重放？ | [执行流程与重放](system-execution-workflow.md) |
| 有限预算或效用下限怎样影响选型、录取、复核与停止？ | [优化器设计](optimizer-design.md) |
| V2 用哪些数据比较过滤和两表连接，怎样复用旧观测、控制规模差异？ | [实验工作负载提案](experimental-workloads.md) · [27 个谓词清单](workload-matrix.csv) |
| 怎样按任务选择英文指令、可见字段、共享侧和问题版本？ | [指令配置 YAML](workload-instructions.yaml) · [装配示例](prompt_structure.md#v2-instructions) |
| 哪些动作已有观测，怎样核算一次实际调用或模拟调用？ | [模型与成本目录](model-cost-catalog.md) |
| 如何保持证据口径、模板与概率读出一致？ | [提示词与读出](prompt_structure.md) |
| 为什么同时优化结构、计划和代价？ | [理论背景](three-dimensional-semantic-query-optimization.md) |
| 历史 OP 编号对应什么实现，哪些机制仍待检验？ | [机制索引与证据](operators/README.md) |

## 首版原型的边界

[E16](../experiments/2026-12-11-e16-bucket-criteria-and-five-tier-dm-selection.md) 提供逐项判断与候选特征。[E17](../experiments/2026-12-12-e17-operator-structure-and-replay-action-table.md) 补充分组判断和行级评分，观察到结构改变后最优档位发生换位。两批记录支持在开发集上重放控制决策。依据论文 §3.4，首版采用以下五项要求。

| 已定要求 | 如何检查 |
|---|---|
| 移除短视图 | 候选中不生成 S3 或其他以裁剪原文为依据的判断路径 |
| 核验 S2 见证 | 沿 S2 路径返回的正例都可追溯到逐项 `noul`，包括高置信 `only_i` |
| 联合选型 | 能同时比较结构、档位、组大小、置信度阈值及回退范围，保留逐项对照 |
| 支持三种查询约束 | 能分别报告预算、效用下限以及两者并用时的可行性、成本与达标情况 |
| 按波次重放控制 | 只向策略揭示已派发的观测，可追溯试探、准入、复核、停止及全部费用 |

**证据的适用范围**　[论文 §3](../../paper/method-narrative-draft.md)区分核心、支撑与可选机制。固定路径在某个任务上表现良好之后，还须检验控制器能否识别适用条件，以及识别与纠错费用能否摊销。优先按[论文 §5](../../paper/method-narrative-draft.md)分开检验查询级选型、分区增量空间和在线净收益。

**验证顺序**　阈值在 `cal` 上拟合。SemCEB 的 `D-explore`、`D-confirm` 和已查看的 E16/E17 `test` 均按开发结果报告。先冻结查询、对照、执行、计费和统计协议，再做完整验证。封存确认组仅在实验四启封一次。

## 历史材料

[归档目录](archive/README.md)保留本次调整前的架构、优化器、模型成本、提示词及算子矩阵。追溯旧结果时以相应实验的冻结配置、代码和报告为准。历史准入结论不自动进入首版候选空间。
