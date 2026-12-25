# 逐波比较的意义和计算限额

[运行入口](../run.md) · [约束后的图](../engine/explain.py) · [独立计量](inspection.py) · [外部协议核对](../acceptance/inspection_check.py)

## 看哪个数

T97 已经为小域建立完整有限选择图时，可在 `plan` 和 `run` 增加 `--resolve`。在起点，逐个要求策略采用某个首波，其他选择全部允许重新优化。在后继，固定已走过的动作和当前备选，允许其他可能反馈的分支重新优化。对私有抽签要求每张票都满足这些约束。`stop` 表示在当时的资格内选择最优合法返回集并停止。

**如何解释。** `root_scores` 沿用原始目标的优先级、初始分布和承诺，费用分量取负。某条分支的受限最优值与起点最优相同，说明至少存在一条这样的最优计划。它不能保证把当前策略的这一个后缀换掉仍然可行。在线替换另用 [T97.4](prefixes.md) 的余量。共同最优的请求逐模型记原始目标，并单列 `PRESERVES_COMMON_OPTIMUM` 或 `BREAKS_COMMON_OPTIMUM`。对一般最优混合，强制所有票同选一个动作可能降低价值，即使该动作在某张最优票上出现过。

例如运行 `python3 -B -m engine sample | python3 -B -m engine plan --resolve`，效用优先，其次省费。首波买视图后，两个可能位置各有一半机会。按回执选择命中位置，总览为

| 已经收到的读出 | 强制查第 0 项 | 强制查第 1 项 | 强制买视图 |
|---|---|---|---|
| 无 | $(1/2,-2)$ | $(1/2,-2)$ | $(1,-3)$ |
| 视图为 0 | $(1,-3)$ | $(1/2,-3)$ | 已付 |
| 视图为 1 | $(1/2,-3)$ | $(1,-3)$ | 已付 |

若看到 1 却查第 0 项，该分支的命中是零。另一半视图为 0 的分支仍会查对，所以从起点算是 $1/2$。这也说明不能把表中数字直接解释为下一波的期望边际效用。加到 `run` 后，备选表位置为 `planning.initial`、`execution.steps[i].before` 及存在时的 `execution.terminal`，键为 `if_required_from_start`。命令默认关闭这个额外工作。

## 怎样限额

- `--resolve-steps N` 单独启用并限制受限问题的总数，可为零。每个问题可能需要多个线性规划或动态规划步骤。`--resolve-cpu-ms M` 单独启用并给额外的进程 CPU 毫秒上限。两者可叠加。仅给 `--resolve` 时不设额外上限，适合已知很小的图。
- 诊断在原规划后运行一次，执行完成或中断后按已付历史再运行一次。根结果只算一次，合计用同一额度。没有在等待设备期间开着诊断计时器。计时是与规划器相同的单进程 CPU 软中断，存在系统计时粒度和中断处理开销。`planning.cpu_ns` 与 `resolution.cpu_ns` 分列，后者在执行报告中累计。没有额外 DM、预算预留或后端输入。
- `resolution.status` 为 `COMPLETE` 时只覆盖当前报告中的前缀。`STEP_LIMIT` 或 `CPU_LIMIT` 只交出已完成比较，须同时看本前缀的 `comparisons_complete`。缺行没有排除意义。`started` 和 `completed` 分开计数，单个问题中断可能使前者多一。`completed_prefixes` 是已列全的前缀数。`UNAVAILABLE` 表示没有完整有限图或已固定并可执行的目标。`DIAGNOSTIC_ERROR` 只标记额外重解失败，原报告、账单和已核验计划保持。
- 这个接口只用于求解后的分析，不能从未派发键获取读出。模拟分支来自登记的假设。实际凭据只在通过对账后进入下一报告状态。所有备选遵守原来的契约、强基线保护和全查询约束。

运行 `python3 -B -m acceptance.inspection_check`，以独立子进程核对同两条付费路径，并在计时器工作时中断额外求解。

```text
2 directions x 7 caps, 3 root + 2 paid + 1 terminal, all tickets and ledgers identical
zero and running CPU limits, diagnostic error, foreign decision, two unavailable scopes
corrupt second bill kept, 5 constrained solves, no false successor
```
