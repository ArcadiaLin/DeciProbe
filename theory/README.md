# 从理论找回系统选择

[研究问题与六层关系](../RESEARCH.md) · [T0–T169 逐项定位](index.md) · [完整证明与验证脚本](../archive/README.md) · [理论期间的实证核查](../docs/experiments/grounding/README.md)

下面按优化器需要做的决策整理七轮研究。每页给出可以直接检查的条件、条件不足时的风险和当前实现。编号只用于追溯。查一般命题要同时读原文的前提、修订和反例。用到实验时回到对应契约、数据和对手。

| 问题 | 先检查什么 | 代表性依据 |
|---|---|---|
| [契约要求能否一起满足](contract.md) | 资格、覆盖、停止、质量与预算能否同时成立 | T19–20、T65–66、T95、T124–126 |
| [这条结果应该占用名额吗](utility.md) | 当前资格、误报与缺额的代价、被挤出的候选 | T0、T29–34、T125、T134–135 |
| [判组、升级和复用在哪些条件下有用](mechanisms.md) | 条件回退、直接证据、剩余资源与替代路径 | T38–45、T67–68、T78–79、T128–130、T164 |
| [已有统计足以做决定吗](uncertainty.md) | 相容规律是否要求相反动作，是否只缺少一个差值 | T43、T57–64、T84、T93–94、T147–150 |
| [该复用观测、买锚点还是继续执行](information.md) | 同一已付前缀下能否改策，购买后放弃了什么 | T46–54、T76、T96、T131、T155–158 |
| [什么能精确求，何时停止搜索](optimization.md) | 可执行下界、有效上界、可压缩的状态与规划预算 | T69–74、T87–92、T130、T143–146、T159–169 |
| [机会有多大，精度够不够](opportunity.md) | 先分开比较库、决策信息与求解误差 | T37、T86、T147–149、T159–162 和后续诊断 |

## 怎样用这七页

以 BioDEX 的分组为例。先查是否允许关组，随后看组价、同档核验和硬预留。即使在固定成员上省了卡秒，另一候选计划仍可能更省，或者质量不过线。对照[固定 6,900 个成员的结果](../docs/experiments/mechanisms/slice1-report.md)、[放开级联后的整题选择](../docs/experiments/mechanisms/slice2-report.md)和[统一求解的达标率](../docs/experiments/unified/RESULTS.md)，才能分别判断物理节省、计划竞争和系统兑现。

完整证明和脚本按轮次保留在 Git 中。[恢复](../archive/README.md)后可以离线读原文。直接留在当前目录结构里的还有[补充命题与统计精度](../experiments/diagnostics/opportunity/theory.md)、[已付信息的比较](../docs/experiments/unified/information-proof.md)、[逐项程序等价性](../docs/experiments/unified/pointwise-equivalence.md)和[四份随实现核对的短证明](../docs/experiments/mechanisms/README.md)。
