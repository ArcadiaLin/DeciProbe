# T97.4 补充　可选改策中断后继续执行

[局部改策](../05-optimizer/prefixes.md)允许有限图的 `decision.execute(observe, propose=...)` 在每个已付前缀尝试替换后缀。提议器 `propose(frame)` 可以返回 `None`，也可以返回逐前缀的纯程序。两者都只能用所给公开状态和预先允许的输入。任何实际派发都要经过执行器。

当提议器或候选程序抛出 `TimeoutError`，或主动抛出 `engine.deploy.ProposalLimit` 声明搜索配额耗尽，[执行器](../engine/deploy.py)放弃本次尝试，继续最近一次已核验的后缀。下一波的 `Record.reason` 记为 `REJECT_PROPOSAL_LIMIT`。若已到终点，冻结账本的 `terminal_revision` 记录同一原因。其后仍可尝试改策。回调负责自己的资源限制，接口无法终止永不返回的代码。

**保证。** 候选调用 `Graph.compile(..., extend=False)`，只遍历原有边。暂存的动作和子树在编译完成前均不写回图。只有整条候选通过合法性和 T97.4 余量检验后才替换当前策略与预留表。中断时原后缀、起点余量和预留表保持不变，此次改策对每个约束行的增量为零。接下来照常核验当波报价、支持和硬预算，并为各子分支分配余量。该论证依赖回调无外部副作用。

**失约边界。** 限额信号只用于可选回调。编译器自身超时、实际报价不可用、账单或回执缺失、已有承诺失效均沿用原处理。若已派发却没有收到回执，总支出未知，前缀已知费用保留。该规则也不涉及起点规划的进程 CPU 定时器。

在 `round5/` 运行 `python3 -B -m acceptance.replan_limit`。默认合成查询的两种视图方向、三个改策位置、两个回调和两种限额信号组成 24 次核验。逐项比较未改策时的派发、预留、已付记录、冻结结果和图结构。另注入四种失约，检查是否保留原故障。

```text
optional limits 24 frozen, both directions, part 1 exec 2, graph unchanged
hard faults retained: compiler, quote, lost receipt, stale guarantee
```
