# 早期实验、过程记录与旁支

[全部实验](../README.md) · [从运行目录找回的报告](../../../archive/field-notes/README.md) · [查看原始代码和 notebook](../../../archive/README.md)

这里按问题组织。历史文档的“当前”“下一步”“运行中”均指原文写作时点。[早期总览](experiments.md)记录了最初的编号及设想，后来的实验目录以冻结路径为准。早期 E12 的 Optimizer V3 与本轮统一优化器属于不同开发阶段。

| 阶段 | 原始入口 | 阅读时的边界 |
|---|---|---|
| E00 | [Choice 顺序与键敏感性](2026-11-20-gemini-decision-choice-order-and-key-sensitivity.md) · [Q63 结果](../semceb-dm-small-slice-diagnostic/2026-11-23-semceb-dm-small-slice-diagnostic-results.md) · [参考澄清](../semceb-dm-small-slice-diagnostic/2026-11-24-semceb-task-data-and-reference-clarifications.md) | 早期 Gemini Decision 1 小切片 |
| E01 | [SemStats 复现](semstats-semceb-sf1000/RESULTS_ANALYSIS.md) · [判别提示调整](semstats-semceb-sf1000/PROMPT_DESIGN.md) | 限 SemCEB sf1000 文本过滤 |
| E02 | [89 查询预览](e02-semceb-oracle/dataset_preview.md) | 伪参考来源和切分，不充作自然标签 |
| E03 | [成本框架](e03-physical-cost/FRAMEWORK_NOTES.md) · [执行口径](e03-physical-cost/README.md) · [试点](../../../archive/field-notes/physical-cost/pilot-v1-development/report.md) | 固定逻辑判断，比较调用组织 |
| E04–05 | [原语能力](e04-semantic-capabilities/README.md) · [计划结构](e05-plan-structure/README.md) · [预定问题](e05-plan-structure/PROTOCOL.md) | 多谓词计划与复用的早期设想 |
| E06 | [协议](e06-lexical-strata/PROTOCOL.md) · [分层结果与图](e06-lexical-strata/RESULTS.md) | 词法方向、分桶与取样。原文实例仅留本地 |
| E07–08 | [候选设计](../../../archive/field-notes/operator-zoo-protocol.md) · [独立逆序探索](2026-12-01-operator-zoo-independent.md) | 设计与得到证据的范围分列 |
| E09 | [成本对账与最小闭环](2026-12-02-reconciliation-and-optimizer-minimal-loop.md) | 统一账本之前的可比性检查 |
| E10 | [冻结与重测](2026-12-03-e10-baseline-freeze-and-prototype-v2.md) · [无人值守决策日志](2026-12-03-e10-decision-log.md) | 变更动机、失败与重试都保留 |
| E11–12 | [输入构造](e11-dataset-construction/README.md) · [多模型与三层成本对账](2026-12-03-e12-cost-reconciliation-and-optimizer-v3.md) | 受限 DAG 和阶段性评估 |
| E13–14 | E13 的预览笔记本在归档 `experiments/e13-qwen4-oracle/notebook/` · [天然金标阶梯](../../../archive/field-notes/e14-gold-loss-ladder/REPORT.md) | 区分 DM 参数变化和生成式模型的推理设置 |
| E15 | [特征、分桶和交叉实验](../../../archive/field-notes/e15-feature-regime-analysis/REPORT.md) · [历史数据的效用重算](../../../archive/field-notes/e15-utility-v2/historical/REPORT.md) | 不同数据子集与效用定义分别阅读 |
| E16 | [五档联合选择](2026-12-11-e16-bucket-criteria-and-five-tier-dm-selection.md) · [早期生成表](../../../archive/field-notes/e16-bucket-criteria/active_e02_semceb/REPORT.md) | 包含 27B，不能直接套用四档池结论 |
| E17 | [结构与回退](2026-12-12-e17-operator-structure-and-replay-action-table.md) · [原始自动报告](../../../archive/field-notes/e17-operator-structure/REPORT.md) | 以审阅报告为准。后续的 S3 停用，S4 有单独资格要求 |

## 其他容易遗漏的材料

- [集合重排](setwise-decision-rerank/REPORT.md)、[STaRK-Prime 试跑](stark-prime/README.md)保留检索旁支经验。六个原始 notebook 与独立环境锁见归档，未带入会话或凭据。
- [Main1 执行记录](main1/README.md)、[Main2 阶段总结](2026-12-13-main2-mechanism-admission.md)、[Main2 操作说明](main2/README.md)、[V2 八题冒烟](v2-smoke/README.md)、[Main4 冻结配置说明](main4/configs/README.md)分别对应当时的程序和目的。
- [早期研究讨论](../../discussions/README.md)解释一些假设的来源。执行器现状见[系统说明](../../../system/README.md)。

为方便跨主机阅读，早期五篇材料里的原项目绝对目录改为相对归档根目录的路径，原会话目录使用占位符。历史脚本和独立环境以对应版本为准。旧路径和正文可通过[逐篇清单](../../../archive/evidence.csv)中的原始版本恢复。
