# 查询与执行规范

[研究问题](../../RESEARCH.md) → [查询契约](query-contracts.md) → [物理优化器](../../system/optimizer/README.md) → [各阶段实验](../experiments/README.md)

| 在确定什么 | 使用哪份材料 |
|---|---|
| 用户的需求、约束、目标与保证 | [契约维度与场景](query-contracts.md) · [契约形式与可编译范围](../../theory/contract.md) |
| 使用哪些数据，候选域和标签覆盖如何 | [负载设计](experimental-workloads.md) · [逐题清单](workload-matrix.csv) · [谓词](workload-predicates.csv) · [覆盖核查](workload-audit.md) |
| 每次 DM 请求到底问了什么 | [提示和读出](prompt_structure.md) · [预览指令表](workload-instructions.yaml) · [实际渲染器](../../system/dm/render/) |
| 如何把计划送去比较 | [负载构建](../../experiments/workloads/README.md) · [统一协议](../../experiments/unified/PROTOCOL.md) · [程序与计分](../../experiments/unified/C.md) |
| 早期机制为何这样设计 | [讨论](../discussions/README.md) · [旧三层模型](../../archive/method/README.md) · [原算子提案](../../archive/field-notes/operator-zoo-protocol.md) |

一个任务可以对应多种契约。稀疏、漂移、共享文本、模型差异和已知统计属于执行环境。工作负载表记录候选任务，实际可回放范围受冻结输入、合法请求与统计支持限制。预览指令与采集配置各自独立。
