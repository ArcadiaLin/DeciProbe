# 从查询契约到结果冻结

[最小可运行调用](optimizer/README.md) · [研究原则](../RESEARCH.md) · [契约正本](../docs/designs/query-contracts.md) · [开发集结果](../docs/experiments/unified/RESULTS.md) · [旧系统复现](../archive/README.md)

当前只有一套研究优化器。[Optimizer](optimizer/planner.py) 接收查询契约、可执行菜单和获准使用的统计信息。它把逐项强基线和新增程序放在相同约束下比较。程序可能只做一次静态扫描，也可能在回执到达后切换动作。原报告把这套实现称为 V3。

## 看一条查询

从项目根目录运行 `uv run --locked python -m system unified`。合成菜单含两个候选、一个可执行档和一个可用名额。给定的两份估计支持比较一条排批后的逐项队列与停止。结果选择 `B_opt_batch/lexical_2b`，一波处理两个候选，支出 4 个模拟纳秒，返回 `a`。运行时只在派发回调中读取结果。[例子源码](optimizer/example.py)保留了完整输入。

`uv run --locked python -m system --json` 输出[有限参照](reference/)的 12 个合成案例。`python -m system --html` 可在本地生成这些案例的独立阅读页。有限参照用于核对小规模决策，27 题比较使用上面的统一入口。

## 找代码

| 研究环节 | 关键入口 | 核查重点 |
|---|---|---|
| 查询契约 | [权重、预算、参考](contract/query.py) · [覆盖、资格、质量与风险](contract/compiler.py) | 能声明哪些条款，哪类组合会被拒绝 |
| 优化问题 | [编译](contract/compiler.py) · [共享预算和物理菜单](physical/menu.py) | 硬约束、终局值、配对损失与完成判定 |
| 物理计划空间 | [DM 记录](dm/records.py) · [原语](dm/gates.py) · [候选程序](optimizer/planner.py) · [强队列](execution/pointwise.py) | 原始有序组、支持档位、读出与必需复核 |
| 机制分析 | [条件估计](statistics/estimation.py) · [实体](statistics/entities.py) · [信息购买](statistics/information.py) · [响应估计](statistics/response.py) | 估计依据、缺失统计及先验适用性 |
| 物理优化器 | [前缀排批](physical/prefix_cost.py) · [分块搜索](optimizer/blocks.py) · [计划生成](optimizer/roster.py) · [完整候选选择](optimizer/selection.py) | 固定队列最优与受限搜索的区别，保留可部署基线 |
| 自适应执行 | [预留与结算](execution/session.py) · [逐波路由](execution/adaptive.py) · [已付更新](execution/learning.py) · [竞争](execution/competition.py) | 可见性、共享名额、替补、停止和冻结 |

逻辑层与源码目录承担不同职责。DM、统计和物理资源贯穿多个环节。代码的依赖方向由[边界测试](../tests/test_boundaries.py)检查。运行时代码不导入评测、实验或旧版控制器。冻结后的[评分](../eval/scoring.py)和[路径核查](../experiments/unified/check_path.py)位于外部。

## 哪些行为已有保证

- 完整程序排序在给定预测可行集和估计上进行。经验上入选不保证真实效用不低于基线。最低质量预测与实际是否达标分列。
- 实际可编译范围见[求解器边界](optimizer/README.md)。目前支持无上限及至多 K。最少供给、一般绝对质量、任意账户组合和发证有额外条件。未支持条款应显式拒绝。预测不足与物理不可行不同。
- 硬费用依赖声明的报价或执行上界。固定队列排批的确定性最小值不保证实机时延。统一开发比较在 CPU 上按 A800 v2 价表重放。
- [采集命令](acquisition.py)、[渲染](dm/render/)、[快照](dm/acquisition/snapshot.py)与[后端](dm/backends/)负责固定请求和回执。旧 E16、E17 的模板身份限定在[经过字节核对的迁移版本](dm/render/identity.py)。源码锁始终记录实际文件摘要。只有明确授权的观测才能进入执行器。
- [旧负载构建](../experiments/workloads/README.md)保留 v1 预检，通用价表读取器的历史缺省目录也是 v1。[统一协议](../experiments/unified/protocol.py)明确指向 v2，并核对版本。新比较应显式传入定价目录。
