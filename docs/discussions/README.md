# 研究讨论

这里保存假设、质疑与取舍。[研究原则](../../RESEARCH.md)定义今天的比较问题，[实验报告](../experiments/README.md)区分已验证内容、条件推演和过往设想。

| 想了解的决策 | 讨论记录 |
|---|---|
| 各数据集该问模型什么，哪些判断可以分解或复用 | [Main4 的 12 个数据集与 27 个谓词](2026-12-26-dataset-predicates-and-plans.md) |
| 同一谓词下，哪些契约条款会改变下一次判断 | [查询契约如何改变 DM 的用法？](2026-12-26-query-contract-and-dm.md) |
| 原语和访问单位为何需要分开 | [三类 DM 原语](2026-11-23-dm-primitives-semantic-join-design.md) · [候选、计划与执行](semantic-join-physical-optimization-design.md) |
| 研究对象怎么从模型调用扩展到物理优化 | [问题和验证边界](2026-11-24-dm-semantic-query-optimization-framework.md) · [基数估计原型](2026-11-26-cardinality-prototype.md) |
| 候选机制如何进入计划空间 | [早期算子提案](2026-11-30-physical-operator-zoo.md) · [效用与成本](2026-12-01-utility-cost-plan-selection.md) |
| 早期方案如何收缩 | [阶段评审](2026-12-02-project-review-and-recommendations.md) · [算子准入与 DAG](2026-12-03-operator-dag-prototype-review-and-recommendations.md) |
| 如何从模型概率算到一笔复核的价值 | [从概率到查询优化：手算与旧原型](2026-12-14-probability-to-query-planning.md) |
| 和 UniBays 相比，还有哪些问题需要实验回答 | [UniBays 与 DeciProbe 的早期对比](2026-12-14-unibays-comparison.md) |
| 能否用查询效用和执行成本来训练模型 | [执行反馈与模型微调的设想](2026-12-18-execution-feedback-training.md) |
| 收束到统一优化器时有哪些保留意见 | [理论与实证交接](../experiments/grounding/README.md) · [论文讨论中的配对分析](../experiments/unified/paper-synthesis.md) · [两项补充研究](../../experiments/diagnostics/README.md) |
