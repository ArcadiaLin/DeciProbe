# 从批宽争议到四次机制对照

[全部实验](../README.md) · [随后统一比较](../unified/README.md) · [复核代码](../../../experiments/mechanisms/README.md)

**每次切片只回答限定问题。** 各片使用已有开发回执与相应价表，候选计划库和对手逐步扩大。字母 A–H、预算、核验门槛及任务集合以本片为准。不能合并胜负数。

| 阶段 | 问题与材料 | 关键观察和边界 |
|---|---|---|
| 先导 | [批宽对照](PILOT.md) · [结果](PILOT_RESULTS.md) | AG News 的均衡参考效用先领先 47.2 分。给原对手相同队列、固定目标宽 64 后，转为落后 13.4 分。仅两题、30% 帽、无名额上限 |
| 1 | [契约与排批](slice1-brief.md) · [短证明](SLICE1.md) · [完整复核](slice1-report.md) | BioDEX A 固定 6,900 个成员和档位，S2 含核验少用 327.65 模拟卡秒，五次返回集相同。比较范围限定于该批成员 |
| 2 | [条件升级与联合可行性](slice2-brief.md) · [短证明](SLICE2.md) · [完整复核](slice2-report.md) | 放开跨档选择后，BioDEX 的逻辑覆盖 A 与逐项覆盖 B 都选逐项级联，1,540.70 卡秒。A 的含组计划 1,611.48 卡秒。预留不足与硬下界排除分开报 |
| 3 | [名额与实体反馈](slice3-brief.md) · [短证明](SLICE3.md) · [完整复核](slice3-report.md) | ESCI Exact 同一调度器切换实体反馈。不限额时参考与外部分别 +797、+449。K=100 时分别为 0、−30。固定程序开关和重选程序须分开解释 |
| 4 | [漂移、实体评分与异构费用](slice4-brief.md) · [短证明](SLICE4.md) · [完整复核](slice4-report.md) | 相对复用回执，5% 锚点路线在 B、D 有增益，在 A、C 净亏。Movie 的 S4 有真实结构与报价，回退数受控。多资源算例检验接口与核算 |

## 表格与复算

- 第二片可查[初版复算](tables/slice2-recompute-r1.json)和[修订版复算](tables/slice2-recompute-r2.json)。使用相应版本的决策表和费用，正文按[报告内注明的条件](slice2-report.md)解释。
- 第三片给出[每格程序、请求、结果和支出](tables/slice3-results.csv)。
- 第四片保留[全表](tables/slice4-results.csv)、[已付回执复用](tables/slice4-reuse.csv)和[购买锚点](tables/slice4-anchors.csv)。本地 S4 的受控回退不能代替实体质量测量。实际云教师记录在[单独研究](../../../experiments/diagnostics/gemini/README.md)中。
- [恢复副本](../../../archive/README.md)中的 `experiments/v3_pilot*.py`、`experiments/v3_slice*.py` 和 `tmps/v3-slice*-recompute.py` 保存当时的独立核验路径。第二片另有 r1、r2 两份复核汇总。原脚本依赖实验时的主仓布局和本地输入。以各报告指明的版本为准。
