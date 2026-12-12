# 三层原型设计前的文档快照

以下内容来自提交 `2ca90b4` 的 `docs/designs/`。迁移时添加历史标记，调整相对链接并统一行尾。文中的模型池、准入表、预算和验证安排用于解释当时的实验。开发首版原型请从[现行设计指南](../README.md)进入。

| 快照 | 保留的内容 |
|---|---|
| [系统总览](system-architecture-overview.md) · [运行流程](system-execution-workflow.md) | 四层槽位、受限计划模板、探针后冻结 |
| [优化器](optimizer-design.md) | V2/V3 算法、历史评测与当时的后续计划 |
| [模型成本](model-cost-catalog.md) | E12 多模型能力矩阵、引擎对账、吞吐与价格换算 |
| [提示词](prompt_structure.md) | 云端 DM、多问题接口、LLM、Reranker 和 Embedding 模板 |
| [三维框架](three-dimensional-semantic-query-optimization.md) | 原研究范围、通用原语与目标 |
| [算子索引](operators-index.md) | E10 机制矩阵、E12 准入表和旧模板约定 |

编号提案与更早的源规范仍在 [operators/](../operators/README.md) 和 [operators/archive/](../operators/archive/)。
