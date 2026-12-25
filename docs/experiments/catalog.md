# 逐篇目录

[按研究问题阅读](README.md) · [找原路径和 SHA-256](../../archive/evidence.csv) · [恢复早期仓库](../../archive/README.md)

整理于 2026-12-25。目录含 183 份文字材料与 8 份可直接打开的图表。协议、讨论、任务书和检验记录分别计为文档，同一研究的各个版本不代表额外独立实验。另有 84 张 CSV 表、75 幅配图和 12 份来源或核查文件可按来源清单定位。

左栏是当前可读版本，右栏保留原路径，便于用旧名字搜索。HTML 在本地浏览器中打开。运行中含候选原文的 `ranked_examples.md` 仍限本地，参见 [E06 汇总](history/e06-lexical-strata/RESULTS.md)。

[跨契约比较与模型池 (13)](#unified) · [优化机会与统计精度 (4)](#opportunity) · [外部教师与本地能力 (9)](#gemini) · [先导与四次切片 (14)](#mechanisms)

[理论期间的调研与复核 (39)](#grounding) · [硬件定价 (1)](#calibration) · [Main4 与来源拆解 (12)](#main4) · [Main3 逐波选择与实机核对 (16)](#main3)

[Main2 分区、分组与路由 (10)](#main2) · [Main1 成本、单次判别与升级 (10)](#main1) · [早期实验与复现记录 (36)](#history) · [SemCEB 小切片 (3)](#semceb)

[从运行目录找回的笔记 (16)](#field) · [历次研究讨论 (8)](#discussion)

<a id="unified"></a>

## 跨契约比较与模型池

统一程序的预选、同池对照、追加的选档比较与独立核查。C 的 r1 记录见运行笔记。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [DeciProbe · 跨契约与跨模型池对照](../../experiments/unified/README.md) | 当前运行入口 | `experiments/v3_unified/README.md` |
| [什么时候应该在一个查询里使用两个模型](unified/MODEL_CHOICE.md) | 补充比较 | `experiments/v3_unified/MODEL_CHOICE.md` |
| [V3 能否在同一契约下选到更好的物理计划](unified/RESULTS.md) | 开发比较 | `experiments/v3_unified/RESULTS.md` |
| [V3 有限假设下，何时补买参考锚点或切换路线](unified/information-proof.md) | 方法与推导 | `tmps/v3-information-proof.md` |
| [DeciProbe 论文收束建议](unified/paper-synthesis.md) | 讨论与归因 | `tmps/v3-paper-synthesis.md` |
| [V3 逐项强基线的可比范围](unified/pointwise-equivalence.md) | 方法与推导 | `tmps/v3-pointwise-equivalence.md` |
| [V3 统一比较的强基线与输入审计](unified/unified-comparator-audit.md) | 独立核查 | `tmps/v3-unified-comparator-audit.md` |
| [C 的程序、锁与计分](../../experiments/unified/C.md) | 协议 | `experiments/v3_unified/C.md` |
| [附加诊断 · 换挡与先选一档的比较](../../experiments/unified/MODEL_PROTOCOL.md) | 协议 | `experiments/v3_unified/MODEL_PROTOCOL.md` |
| [跨契约与限档对照](../../experiments/unified/PROTOCOL.md) | 协议 | `experiments/v3_unified/PROTOCOL.md` |
| [DeciProbe V3 · 统一选择与强基线](unified/competition.html) | 交互图表 | `tmps/v3-unified-C.html` |
| [DeciProbe · 何时值得换挡](unified/model-choice.html) | 交互图表 | `tmps/v3-unified-model-choice.html` |
| [DeciProbe V3 · 换契约，换档吗？](unified/surfaces.html) | 交互图表 | `tmps/v3-unified-A.html` |

<a id="opportunity"></a>

## 优化机会与统计精度

用固定计划库判断剩余空间，再区分估计误差和选择损失。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [DeciProbe 什么时候值得继续优化](../../experiments/diagnostics/opportunity/README.md) | 开发比较 | `tmps/v3-opportunity/README.md` |
| [复算说明](../../experiments/diagnostics/opportunity/replication.md) | 复核说明 | `tmps/v3-opportunity/replication.md` |
| [机制机会、决策精度与信息成本](../../experiments/diagnostics/opportunity/theory.md) | 方法与推导 | `tmps/v3-opportunity/theory.md` |
| [DeciProbe · 机制机会与统计精度](../../experiments/diagnostics/opportunity/index.html) | 交互图表 | `tmps/v3-opportunity/index.html` |

<a id="gemini"></a>

## 外部教师与本地能力

历史云端校准研究。等量对照、不同预算对照和事后补测分列。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [Gemini Decision 能给本地模型带来多少提升](../../experiments/diagnostics/gemini/README.md) | 开发比较 | `tmps/v3-gemini/README.md` |
| [Gemini Decision 校准核对 · 完整数表](../../experiments/diagnostics/gemini/appendix.md) | 完整数表 | `tmps/v3-gemini/appendix.md` |
| [估计量与对照（采集进行中、评估前冻结）](../../experiments/diagnostics/gemini/estimands.md) | 方法与推导 | `tmps/v3-gemini/estimands.md` |
| [外部判断能给本地执行器带来多少收益](../../experiments/diagnostics/gemini/method.md) | 方法与推导 | `tmps/v3-gemini/method.md` |
| [补充控制（读金标前声明）](../../experiments/diagnostics/gemini/no9.md) | 补充比较 | `tmps/v3-gemini/no9.md` |
| [小样本开发核对（采集前锁定）](../../experiments/diagnostics/gemini/protocol.md) | 协议 | `tmps/v3-gemini/protocol.md` |
| [如何复核](../../experiments/diagnostics/gemini/replication.md) | 复核说明 | `tmps/v3-gemini/replication.md` |
| [用冻结结果检查异族模型的增量空间](../../experiments/diagnostics/gemini/secondary.md) | 补充比较 | `tmps/v3-gemini/secondary.md` |
| [DeciProbe · 离线教师与本地效用](../../experiments/diagnostics/gemini/local-effect.html) | 交互图表 | `tmps/v3-gemini/gemini-local-effect.html` |

<a id="mechanisms"></a>

## 先导与四次切片

区分每次的任务书、短证明和执行报告。每次都有各自的比较范围。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [四档排批与原组约简的配对回放](mechanisms/PILOT.md) | 先导设计 | `system/v3/PILOT.md` |
| [V3 开发回放 · 谁在同一笔预算下找到了更有价值的结果？](mechanisms/PILOT_RESULTS.md) | 开发报告 | `system/v3/PILOT_RESULTS.md` |
| [V3 第一片　把覆盖、目标和证据资格编译进计划](mechanisms/SLICE1.md) | 方法与证明 | `system/v3/SLICE1.md` |
| [V3 第二片　跨档条件复核、组合分组与联合可行性](mechanisms/SLICE2.md) | 方法与证明 | `system/v3/SLICE2.md` |
| [V3 第三片　共享名额、复核与 Join 实体反馈](mechanisms/SLICE3.md) | 方法与证明 | `system/v3/SLICE3.md` |
| [V3 第四片　先验失配、实体评分和异构费用](mechanisms/SLICE4.md) | 方法与证明 | `system/v3/SLICE4.md` |
| [V3 垂直切片推进指令 · Slice 1：统一契约编译核 + 公平最优排批基线 + 同题跨契约实证](mechanisms/slice1-brief.md) | 阶段任务书 | `tmps/v3-slice1-brief.md` |
| [DeciProbe V3 第一片交付与复核](mechanisms/slice1-report.md) | 开发报告 | `tmps/v3-slice1-report.md` |
| [V3 垂直切片推进指令 · Slice 2：统一跨档选择性升级、组合式 Group→Upgrade 与联合可行性](mechanisms/slice2-brief.md) | 阶段任务书 | `tmps/v3-slice2-brief.md` |
| [DeciProbe V3 第二片交付　条件升级、组合分组和联合可行性](mechanisms/slice2-report.md) | 开发报告 | `tmps/v3-slice2-report.md` |
| [V3 垂直切片推进指令 · Slice 3：真实规模 LIMIT K 名额替换 + Join 共享实体零增购在线反馈](mechanisms/slice3-brief.md) | 阶段任务书 | `tmps/v3-slice3-brief.md` |
| [DeciProbe V3 第三片　名额、满额替换与 Join 实体反馈](mechanisms/slice3-report.md) | 开发报告 | `tmps/v3-slice3-report.md` |
| [V3 垂直切片推进指令 · Slice 4：冷启动与漂移保护 + Score (S4) 与 Gemini / MultiQ 扩展架构](mechanisms/slice4-brief.md) | 阶段任务书 | `tmps/v3-slice4-brief.md` |
| [DeciProbe V3 第四片交付与复核](mechanisms/slice4-report.md) | 开发报告 | `tmps/v3-slice4-report.md` |

<a id="grounding"></a>

## 理论期间的调研与复核

含回放交接、阶段验收、首判档位与协同审稿。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [实际判别和价格能否支持换挡　T163–T164](grounding/round7/README.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round7/grounding/README.md` |
| [V3 M0　怎样检验优化器真的在做选择](grounding/M0.md) | 检验方案 | `tmps/deciprobe-theory-20261223/v3/M0.md` |
| [DeciProbe 真实 DM 回放资料交接单](grounding/deciprobe-real-replay-handoff.md) | 阶段核查 | `tmps/deciprobe-real-replay-handoff.md` |
| [从查询到派发的实现核对](grounding/round1/implementation-map.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/implementation-map.md` |
| [T0–T37 证明核对表](grounding/round1/proof-audit.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/proof-audit.md` |
| [第一轮理论核对与复现](grounding/round1/round1-checks.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round1-checks.md` |
| [T38–T45 复核记录](grounding/round2/audit.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round2/audit.md` |
| [第二轮理论独立有理数递推与穷举核验（checks.md）](grounding/round2/checks.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round2/checks.md` |
| [存在性约简 S1 的成本核算、噪声参数可见性与实证对照（costs.md）](grounding/round2/costs.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round2/costs.md` |
| [执行反馈核验　T46–T49](grounding/round2/feedback-checks.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round2/feedback-checks.md` |
| [直扫方向冲突的核验　T50–T54](grounding/round2/rank-checks.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round2/rank-checks.md` |
| [集成核验记录](grounding/round3/checks.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round3/checks.md` |
| [从现有负载和执行接口到可认证的物理选择](grounding/round4/grounding.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round4/grounding.md` |
| [T93 交叉复核　逐硬行枚举后还缺几个均值](grounding/round4/moment-check.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round4/moment-check.md` |
| [T85　没有先验时，付多少探测费才有机会启用约简](grounding/round4/pilot.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round4/pilot.md` |
| [T94 独立核验　最少还需几个精确均值](grounding/round4/rank-check.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round4/rank-check.md` |
| [三种求解器在同一批价上的交叉核验](grounding/round5/counted.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round5/acceptance/counted.md` |
| [从接手者的入口验收](grounding/round5/handoff.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round5/acceptance/handoff.md` |
| [统一入口的独立交叉核验](grounding/round5/integration-audit.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round5/acceptance/integration-audit.md` |
| [从预测分支到冻结后的质量界](grounding/round5/receipts.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round5/acceptance/receipts.md` |
| [T95 的 V2 逐波对照](grounding/round5/v2-parity.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round5/acceptance/v2-parity.md` |
| [T95 补充 · 用公开前缀重放 V2 选择器](grounding/round5/v2-policy.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round5/acceptance/v2-policy.md` |
| [R6.1　四档逐项判断和升级的条件收益](grounding/round6/behavior.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round6/statistics/behavior.md` |
| [用第五轮精确控制器核验第六轮的计划估值与选择](grounding/round6/oracle.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round6/theory/oracle.md` |
| [27 个谓词的统计支持面](grounding/round6/support.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round6/theory/support.md` |
| [从派发轨迹复核执行承诺](grounding/round6/trace.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round6/theory/trace.md` |
| [第六轮验收　哪些已有证据，哪些还需要补充](grounding/round6/verification.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round6/verification.md` |
| [给 t17 的逐项核验　DeciProbe 物理优化边界与 V3 接口](grounding/round7-codex-reply.md) | 审阅与答复 | `tmps/round7-codex-reply.md` |
| [Round 7 协同核验与 V3 收束建议（来自 t17）](grounding/round7-review-from-t17.md) | 审阅与答复 | `tmps/round7-review-from-t17.md` |
| [T163 补充核对　报价变了，还是判别增量变了](grounding/round7/contrast.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round7/grounding/contrast.md` |
| [T163 四档首判的可复算输入](grounding/round7/estimates.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round7/grounding/estimates.md` |
| [追加的静态换档核查](grounding/round7/prices/scope.md) | 检验方案 | `tmps/deciprobe-theory-20261223/round7/prices/scope.md` |
| [固定八波的离散换档核对](grounding/round7/prices/tables.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round7/prices/tables.md` |
| [本轮开发核查口径](grounding/round7/scope.md) | 检验方案 | `tmps/deciprobe-theory-20261223/round7/grounding/scope.md` |
| [开发核查复算表](grounding/round7/tables.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round7/grounding/tables.md` |
| [第七轮复算和验收记录](grounding/round7/verification.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/round7/verification.md` |
| [面向纯理论推导的决策模型（DM）物理约束与实证事实汇总](grounding/theory-grounding-brief.md) | 阶段核查 | `tmps/deciprobe-theory-20261223/theory-grounding-brief.md` |
| [DeciProbe · 首判档位与费用](grounding/round7/first-decision.html) | 交互图表 | `tmps/deciprobe-theory-round7.html` |
| [DeciProbe · A800 新旧曲面与首判换档](grounding/round7/surfaces.html) | 交互图表 | `tmps/deciprobe-theory-round7-surface-compare.html` |

<a id="calibration"></a>

## 硬件定价

宽度与费用版本会改变同一组模型的排序。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [A800 硬件成本曲面修订报告：hardware-cost-surface-v1 → v2](calibration/hardware-cost-surface-v2.md) | 硬件校准 | `docs/experiments/calibration/hardware-cost-surface-v2.md` |

<a id="main4"></a>

## Main4 与来源拆解

27 个谓词的构建、条件变化和重算，含四种效用的运行报告。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [Main4 实验报告 · Workload A](main4/README.md) | 开发比较 | `docs/experiments/main4/README.md` |
| [Main4 Workload A 结果与复现索引](main4/final/README.md) | 开发比较 | `runs/main4/final-a-v1/README.md` |
| [Main 4 Workload A 离线数据构建（12 来源 · 27 谓词）](../../experiments/workloads/README.md) | 输入构建 | `experiments/main4/dataset-construction/README.md` |
| [Main4 Workload A · U_bal](main4/by-utility/U_bal/primary.md) | 分效用主表 | `runs/main4/replay-a-v2/analysis/U_bal/primary.md` |
| [Main4 Workload A · U_hp](main4/by-utility/U_hp/primary.md) | 分效用主表 | `runs/main4/replay-a-v2/analysis/U_hp/primary.md` |
| [Main4 Workload A · U_hr](main4/by-utility/U_hr/primary.md) | 分效用主表 | `runs/main4/replay-a-v2/analysis/U_hr/primary.md` |
| [Main4 Workload A · U_htp](main4/by-utility/U_htp/primary.md) | 分效用主表 | `runs/main4/replay-a-v2/analysis/U_htp/primary.md` |
| [Main4 全额查询中原有来源与新增来源的表现](main4/cohorts/D-vs-B-cohorts.md) | 事后拆分 | `runs/main4/provenance-a-v1/D-vs-B-cohorts.md` |
| [Main4 · Workload A 最终实验报告](main4/final-report.md) | 开发比较 | `docs/experiments/main4/final-report.md` |
| [Main4 Workload A 离线重放](main4/portable.md) | 输入构建 | `runs/main4/portable-a-v1/README.md` |
| [Main4 论文证据记录 · 均衡主表阶段](main4/primary-evidence.md) | 开发比较 | `docs/experiments/main4/primary-evidence.md` |
| [DeciProbe 与强逐项基线的分来源比较](main4/cohorts/D-vs-B-sources.html) | 交互图表 | `runs/main4/provenance-a-v1/D-vs-B-sources.html` |

<a id="main3"></a>

## Main3 逐波选择与实机核对

同历史估值、闭环回放与实机测量须分别解释。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [主实验三 · 有限预算与定额约束下的在线波次联合优化（Layer 3）](main3/README.md) | 原主实验 | `docs/experiments/main3/README.md` |
| [主实验三（外部人工金标版 · 全阶段实验汇总 §3.0–§3.6）· 三层物理优化机制完整证据库](main3/external-gold/README.md) | 外部标签 | `docs/experiments/main3/external-gold/README.md` |
| [3.1 在线选桶与三态特征物化（Online Partition Selection）](main3/3.1-partition.md) | 原主实验 | `docs/experiments/main3/3.1-partition.md` |
| [3.2 定额替补与有噪跨档复核（3.2a 同历史估值 + 3.2b 五臂闭环）](main3/3.2-quota-voi.md) | 原主实验 | `docs/experiments/main3/3.2-quota-voi.md` |
| [3.3 多结构 × 多档位波次联合控制（Joint Wave Adaptation）](main3/3.3-joint-adaptation.md) | 原主实验 | `docs/experiments/main3/3.3-joint-adaptation.md` |
| [3.4 付费在线校准与选择性质量发证（3.4a + 3.4b）](main3/3.4-calibration-cert.md) | 原主实验 | `docs/experiments/main3/3.4-calibration-cert.md` |
| [3.5 双卡实机核验（GPU 0 + GPU 1，LocalDM）](main3/3.5-live-gpu.md) | 含实机核验 | `docs/experiments/main3/3.5-live-gpu.md` |
| [3.0 前置基建：双卡 A800 长度—批量成本曲面标定与付费特征因果隔离](main3/external-gold/3.0-cost-surface.md) | 外部标签 | `docs/experiments/main3/external-gold/3.0-cost-surface.md` |
| [3.1 Stage A1：新版多档 S0 调度、预算受限探测与早停防护](main3/external-gold/3.1-stage-a1-s0.md) | 外部标签 | `docs/experiments/main3/external-gold/3.1-stage-a1-s0.md` |
| [3.2 Stage A2：长度感知 S1/S2 费用预测、零成本物理预筛与长度风险消融](main3/external-gold/3.2-stage-a2-groups.md) | 外部标签 | `docs/experiments/main3/external-gold/3.2-stage-a2-groups.md` |
| [3.3 Stage A3：双目标边界分箱 Beta 校准、到达流随机 9B 配对与漂移迁移边界](main3/external-gold/3.3-stage-a3-calibration.md) | 外部标签 | `docs/experiments/main3/external-gold/3.3-stage-a3-calibration.md` |
| [3.4 Stage A2.4 / A2.5：同档 S0 先行配对的结构探索、三视角审计与跨种子稳健性](main3/external-gold/3.4-stage-a24-a25-structure-cal.md) | 外部标签 | `docs/experiments/main3/external-gold/3.4-stage-a24-a25-structure-cal.md` |
| [3.5 Stage A4：自适应波次批量 W、反馈延迟、尾波预算保护、CPU 调度开销与双卡实机核验](main3/external-gold/3.5-stage-a4-batch-and-live-gpu.md) | 含实机核验 | `docs/experiments/main3/external-gold/3.5-stage-a4-batch-and-live-gpu.md` |
| [§3.6 Stage B 外部八题全开发集回归与机制消融](main3/external-gold/3.6-stage-b-full-regression.md) | 外部标签 | `docs/experiments/main3/external-gold/3.6-stage-b-full-regression.md` |
| [主实验三实验设计与冻结协议 · 在线成本效用估值、定额替补调度与波次联合自适应](main3/protocol.md) | 方案 | `docs/experiments/main3/protocol.md` |
| [Main 3 后继系统优化与轻量验证计划（vNext 决策纲要）](main3/vnext-optimization-plan.md) | 方案 | `docs/experiments/main3/vnext-optimization-plan.md` |

<a id="main2"></a>

## Main2 分区、分组与路由

真实负载和受控稀疏度有各自的适用范围。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [主实验二 · 哪些查询值得改变判别方式](main2/README.md) | 原主实验 | `docs/experiments/main2/README.md` |
| [主实验二（外部人工金标版）· 分区、受控选择率与结构适用域](main2/external-gold/README.md) | 外部标签 | `docs/experiments/main2/external-gold/README.md` |
| [2.1 分桶能分出有用的差异吗](main2/2.1-partition.md) | 原主实验 | `docs/experiments/main2/2.1-partition.md` |
| [2.2 同一个桶里，S0、S1、S2 谁更省](main2/2.2-groups.md) | 原主实验 | `docs/experiments/main2/2.2-groups.md` |
| [2.3 哪些谓词可以复用判断](main2/2.3-properties.md) | 原主实验 | `docs/experiments/main2/2.3-properties.md` |
| [2.4 计入试探费用，逐桶选结构还能省多少](main2/2.4-routing.md) | 原主实验 | `docs/experiments/main2/2.4-routing.md` |
| [2.1 外部金标下的候选有序性与选择率分离](main2/external-gold/2.1-partition.md) | 外部标签 | `docs/experiments/main2/external-gold/2.1-partition.md` |
| [2.2 外部金标自然分布下的结构收益（全覆盖 8 题 · 28 桶 · 224 格）](main2/external-gold/2.2-groups.md) | 外部标签 | `docs/experiments/main2/external-gold/2.2-groups.md` |
| [2.3 受控稀疏负载与选择率扫描：S1/S2 真实适用域与失效边界](main2/external-gold/2.3-sparse-replay.md) | 外部标签 | `docs/experiments/main2/external-gold/2.3-sparse-replay.md` |
| [2.4 付费结构选择：外部八题全查询实测与异质稀疏路由验证](main2/external-gold/2.4-routing-design.md) | 方案 | `docs/experiments/main2/external-gold/2.4-routing-design.md` |

<a id="main1"></a>

## Main1 成本、单次判别与升级

对照两套监督来源阅读。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [主实验一 · 成本效益核算、noul 基准与回退风险](main1/README.md) | 原主实验 | `docs/experiments/main1/README.md` |
| [主实验一（外部人工金标版）· 成本效益核算、noul 基准与回退风险](main1/external-gold/README.md) | 外部标签 | `docs/experiments/main1/external-gold/README.md` |
| [1.1 怎么算账，校准怎样改变录取](main1/1.1-accounting.md) | 原主实验 | `docs/experiments/main1/1.1-accounting.md` |
| [1.2 逐项 noul 的基础成本效益阶梯](main1/1.2-noul.md) | 原主实验 | `docs/experiments/main1/1.2-noul.md` |
| [1.3 模型之间回退能挽回多少效用，风险在哪](main1/1.3-escalation.md) | 原主实验 | `docs/experiments/main1/1.3-escalation.md` |
| [1.4 不同判别结构朝向 noul 回退的成本与风险](main1/1.4-fallback.md) | 原主实验 | `docs/experiments/main1/1.4-fallback.md` |
| [1.1 外部金标下的成本核算与校准差异](main1/external-gold/1.1-accounting.md) | 外部标签 | `docs/experiments/main1/external-gold/1.1-accounting.md` |
| [1.2 外部金标下的逐项判断（noul）阶梯与高档退化](main1/external-gold/1.2-noul.md) | 外部标签 | `docs/experiments/main1/external-gold/1.2-noul.md` |
| [1.3 外部金标下的跨档复核与非对称效用转移](main1/external-gold/1.3-escalation.md) | 外部标签 | `docs/experiments/main1/external-gold/1.3-escalation.md` |
| [1.4 外部金标下的结构回退成本、误开误关与 S2 核验消融](main1/external-gold/1.4-fallback.md) | 外部标签 | `docs/experiments/main1/external-gold/1.4-fallback.md` |

<a id="history"></a>

## 早期实验与复现记录

从原语、结构和分桶到原型。历史命令在对应的旧工作树中运行。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [Semantic physical execution cost lab](history/e03-physical-cost/README.md) | 原项目说明 | `experiments/e03-physical-cost/README.md` |
| [语义原语与复用能力实验](history/e04-semantic-capabilities/README.md) | 原项目说明 | `experiments/e04-semantic-capabilities/README.md` |
| [多谓词计划结构：DP、子集卷积与判断粒度](history/e05-plan-structure/README.md) | 原项目说明 | `experiments/e05-plan-structure/README.md` |
| [E06：词汇、约束特征与渐进式分桶](history/e06-lexical-strata/README.md) | 原项目说明 | `experiments/e06-lexical-strata/README.md` |
| [E08: independent reverse operator exploration](history/e08-operator-zoo-independent/README.md) | 原项目说明 | `experiments/e08-operator-zoo-independent/README.md` |
| [E10: Unified B0 Baseline Freeze & Cost–Utility Optimizer Prototype v2](history/e10-prototype-v2/README.md) | 原项目说明 | `experiments/e10-prototype-v2/README.md` |
| [E11：数据集构造与格式预览](history/e11-dataset-construction/README.md) | 原项目说明 | `experiments/e11-dataset-construction/README.md` |
| [E15 utility-v2](history/e15-feature-regime-analysis/README.md) | 原项目说明 | `experiments/e15-feature-regime-analysis/README.md` |
| [E16：分桶标准与五档 DM 选型（协议草案）](history/e16-bucket-criteria/README.md) | 原项目说明 | `experiments/e16-bucket-criteria/README.md` |
| [E17：算子结构下的档位差距、回退幅度与重放动作表](history/e17-operator-structure/README.md) | 原项目说明 | `experiments/e17-operator-structure/README.md` |
| [Main1 · 成本效益核算、noul 基准与回退风险](history/main1/README.md) | 原项目说明 | `experiments/main1/README.md` |
| [Main2 · 机制的适用域与准入](history/main2/README.md) | 原项目说明 | `experiments/main2/README.md` |
| [Main 4 冻结实验配置（main4-protocol-v1）](history/main4/configs/README.md) | 原项目说明 | `experiments/main4/configs/README.md` |
| [SemCEB × Gemini Decision 1：最小研究工程](history/semceb-dm/README.md) | 原项目说明 | `experiments/semceb-dm/README.md` |
| [SemStats Reproduction on SemCEB (sf1000, Pure-Text Filters)](history/semstats-semceb-sf1000/README.md) | 原项目说明 | `experiments/semstats-semceb-sf1000/README.md` |
| [Setwise Decision Model Re-ranking (experiments/setwise-decision-rerank)](history/setwise-decision-rerank/README.md) | 原项目说明 | `experiments/setwise-decision-rerank/README.md` |
| [STaRK-Prime：BM25 工具与 pi 试跑](history/stark-prime/README.md) | 原项目说明 | `experiments/stark-prime/README.md` |
| [System V2 八题外部开发集 CPU 冒烟验证](history/v2-smoke/README.md) | 原项目说明 | `experiments/v2-smoke/README.md` |
| [Gemini Decision 1 Choice 模式下的选项顺序、键名机制与随机顺序声明敏感度探测笔记](history/2026-11-20-gemini-decision-choice-order-and-key-sensitivity.md) | 历史记录 | `docs/experiments/2026-11-20-gemini-decision-choice-order-and-key-sensitivity.md` |
| [E08：物理算子逆序探索（独立实验）](history/2026-12-01-operator-zoo-independent.md) | 历史记录 | `docs/experiments/2026-12-01-operator-zoo-independent.md` |
| [对账与优化器最小闭环实验报告（2026-12-02）](history/2026-12-02-reconciliation-and-optimizer-minimal-loop.md) | 历史记录 | `docs/experiments/2026-12-02-reconciliation-and-optimizer-minimal-loop.md` |
| [E10 实验报告：统一 B0 基线冻结、核心算子重测与优化器原型 v2（2026-12-03）](history/2026-12-03-e10-baseline-freeze-and-prototype-v2.md) | 历史记录 | `docs/experiments/2026-12-03-e10-baseline-freeze-and-prototype-v2.md` |
| [E10 无人值守决策日志与探索记录（2026-12-03）](history/2026-12-03-e10-decision-log.md) | 决策过程 | `docs/experiments/2026-12-03-e10-decision-log.md` |
| [E12 实验报告：本地全模型能力与三层成本对账、算子新成本核验与 Optimizer V3 受限 DAG 闭环](history/2026-12-03-e12-cost-reconciliation-and-optimizer-v3.md) | 历史记录 | `docs/experiments/2026-12-03-e12-cost-reconciliation-and-optimizer-v3.md` |
| [E16 实验报告：分桶标准区分度检验与五档 T-Decision-1 模型池联合选型](history/2026-12-11-e16-bucket-criteria-and-five-tier-dm-selection.md) | 历史记录 | `docs/experiments/2026-12-11-e16-bucket-criteria-and-five-tier-dm-selection.md` |
| [E17 实验报告：算子结构下的档位差距、回退幅度与重放动作表](history/2026-12-12-e17-operator-structure-and-replay-action-table.md) | 历史记录 | `docs/experiments/2026-12-12-e17-operator-structure-and-replay-action-table.md` |
| [Main2 开发实验报告 · 判别机制何时省钱，控制器能否识别](history/2026-12-13-main2-mechanism-admission.md) | 历史记录 | `docs/experiments/2026-12-13-main2-mechanism-admission.md` |
| [E2 SemCEB 同源标注数据集概览（Full 89-Query Preview）](history/e02-semceb-oracle/dataset_preview.md) | 方案与预览 | `experiments/e02-semceb-oracle/dataset_preview.md` |
| [语义查询的物理执行优化：从输入复用到可比较的算法](history/e03-physical-cost/FRAMEWORK_NOTES.md) | 历史记录 | `experiments/e03-physical-cost/FRAMEWORK_NOTES.md` |
| [语义计划结构探索：冻结的第一轮问题](history/e05-plan-structure/PROTOCOL.md) | 方案与预览 | `experiments/e05-plan-structure/PROTOCOL.md` |
| [E06：Qwen 重标 SemCEB 的轻量特征与分层探索](history/e06-lexical-strata/PROTOCOL.md) | 方案与预览 | `experiments/e06-lexical-strata/PROTOCOL.md` |
| [从词汇排序到可执行分桶：E06 探索结果](history/e06-lexical-strata/RESULTS.md) | 历史记录 | `experiments/e06-lexical-strata/RESULTS.md` |
| [实验总览与设计文档](history/experiments.md) | 原项目说明 | `docs/experiments/experiments.md` |
| [Scoped LLM Judge Prompt 调整说明（--mode think）](history/semstats-semceb-sf1000/PROMPT_DESIGN.md) | 方案与预览 | `experiments/semstats-semceb-sf1000/PROMPT_DESIGN.md` |
| [SemStats × SemCEB (sf1000 纯文本) 实验结果与过程分析](history/semstats-semceb-sf1000/RESULTS_ANALYSIS.md) | 历史记录 | `experiments/semstats-semceb-sf1000/RESULTS_ANALYSIS.md` |
| [实验报告：Setwise 思想在 System One 决策模型（Decision Models）重排序中的实践与评测](history/setwise-decision-rerank/REPORT.md) | 历史记录 | `experiments/setwise-decision-rerank/REPORT.md` |

<a id="semceb"></a>

## SemCEB 小切片

保留参考定义的澄清，单独解释。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [SemCEB × Gemini Decision 1：Q63 sf10 小切片诊断实验结果（v1）](semceb-dm-small-slice-diagnostic/2026-11-23-semceb-dm-small-slice-diagnostic-results.md) | 小样本探索 | `docs/experiments/semceb-dm-small-slice-diagnostic/2026-11-23-semceb-dm-small-slice-diagnostic-results.md` |
| [SemCEB × Gemini Decision 1：小切片诊断实验推进流程](semceb-dm-small-slice-diagnostic/2026-11-23-semceb-dm-small-slice-diagnostic.md) | 小样本探索 | `docs/experiments/semceb-dm-small-slice-diagnostic/2026-11-23-semceb-dm-small-slice-diagnostic.md` |
| [SemCEB：任务、数据范围、参考答案与 baseline 的认识澄清](semceb-dm-small-slice-diagnostic/2026-11-24-semceb-task-data-and-reference-clarifications.md) | 小样本探索 | `docs/experiments/semceb-dm-small-slice-diagnostic/2026-11-24-semceb-task-data-and-reference-clarifications.md` |

<a id="field"></a>

## 从运行目录找回的笔记

包括原始自动表和后续重算。引用前核对审阅状态。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [C 的程序、锁与计分](../../archive/field-notes/C-r1.md) | 旧协议 r1 | `runs/v3-unified-C-20261225-r1/version/experiments/v3_unified/C.md` |
| [E14 实验报告：天然金标上的 6 档模型（DM 参数缩放 vs LLM 思考缩放）错误损失与三层成本账本](../../archive/field-notes/e14-gold-loss-ladder/REPORT.md) | 运行记录 | `runs/e14-gold-loss-ladder/REPORT.md` |
| [01. Feature Characterization：不同数据特征如何影响模型档位与 Thinking 策略](../../archive/field-notes/e15-feature-regime-analysis/01_FEATURE_CHARACTERIZATION.md) | 运行记录 | `runs/e15-feature-regime-analysis/01_FEATURE_CHARACTERIZATION.md` |
| [02. Binning Report：各特征分桶下的模型表现、成本与质量对比](../../archive/field-notes/e15-feature-regime-analysis/02_BINNING_REPORT.md) | 运行记录 | `runs/e15-feature-regime-analysis/02_BINNING_REPORT.md` |
| [03. Crossover Analysis：控制变量实验下的成本与质量交叉验证](../../archive/field-notes/e15-feature-regime-analysis/03_CROSSOVER_ANALYSIS.md) | 运行记录 | `runs/e15-feature-regime-analysis/03_CROSSOVER_ANALYSIS.md` |
| [04. Performance Heatmaps：二维特征组合下的档位相对优势图谱](../../archive/field-notes/e15-feature-regime-analysis/04_PERFORMANCE_HEATMAPS.md) | 运行记录 | `runs/e15-feature-regime-analysis/04_PERFORMANCE_HEATMAPS.md` |
| [05. Findings & Applicability Regimes：不同模型档位与 Thinking 策略的适用区域总论](../../archive/field-notes/e15-feature-regime-analysis/05_FINDINGS_AND_REGIME_MAP.md) | 运行记录 | `runs/e15-feature-regime-analysis/05_FINDINGS_AND_REGIME_MAP.md` |
| [E15 总报告：不同数据特征下模型档位与 Thinking 策略的性能分布与交叉探索](../../archive/field-notes/e15-feature-regime-analysis/REPORT.md) | 运行记录 | `runs/e15-feature-regime-analysis/REPORT.md` |
| [E15: utility differences across data-feature buckets](../../archive/field-notes/e15-utility-v2/historical/REPORT.md) | 旧口径重算 | `runs/e15-utility-v2/historical/REPORT.md` |
| [E16 Report: Bucket Criteria & 5-Tier T-Decision-1 Selection (active_e02_semceb)](../../archive/field-notes/e16-bucket-criteria/active_e02_semceb/REPORT.md) | 运行记录 | `runs/e16-bucket-criteria/active_e02_semceb/REPORT.md` |
| [E17 评价结果（自动生成，需人工复核后方可写入 docs/）](../../archive/field-notes/e17-operator-structure/REPORT.md) | 自动表待复核 | `runs/e17-operator-structure/REPORT.md` |
| [语义查询物理算子设计提案汇总](../../archive/field-notes/operator-zoo-protocol.md) | 当时方案 | `runs/operator-zoo-independent/v1/preflight/approved-source-protocol.md` |
| [面向 LLM 的语义查询物理执行优化：研究问题与初步框架](../../archive/field-notes/physical-cost/pilot-v1-development/design-before.md) | 当时方案 | `runs/physical-cost/pilot-v1-development/design-before.md` |
| [Physical cost pilot](../../archive/field-notes/physical-cost/pilot-v1-development/report.md) | 运行记录 | `runs/physical-cost/pilot-v1-development/report.md` |
| [Physical cost pilot](../../archive/field-notes/physical-cost/pilot-v1-validation/report.md) | 运行记录 | `runs/physical-cost/pilot-v1-validation/report.md` |
| [Q63 sf10 小切片诊断实验报告（v1）](../../archive/field-notes/semceb-dm/q63-sf10-diagnostic-v1/REPORT.md) | 运行记录 | `runs/semceb-dm/q63-sf10-diagnostic-v1/REPORT.md` |

<a id="discussion"></a>

## 历次研究讨论

用来追溯问题和选择的由来。不可直接当成定量结论。

| 当前阅读入口 | 用途 | 当时路径 |
|---|---|---|
| [围绕 Decision Model 三种 primitive 的语义连接原型](../discussions/2026-11-23-dm-primitives-semantic-join-design.md) | 提议与讨论 | `docs/discussions/2026-11-23-dm-primitives-semantic-join-design.md` |
| [DM 语义查询优化框架：研究方向、数学对象与验证边界](../discussions/2026-11-24-dm-semantic-query-optimization-framework.md) | 提议与讨论 | `docs/discussions/2026-11-24-dm-semantic-query-optimization-framework.md` |
| [低成本语义基数估计原型：catalog、检索统计与预算内抽样](../discussions/2026-11-26-cardinality-prototype.md) | 提议与讨论 | `docs/discussions/2026-11-26-cardinality-prototype.md` |
| [语义查询物理算子设计提案汇总](../discussions/2026-11-30-physical-operator-zoo.md) | 提议与讨论 | `docs/discussions/2026-11-30-physical-operator-zoo.md` |
| [基于期望效用与成本的物理计划选择](../discussions/2026-12-01-utility-cost-plan-selection.md) | 提议与讨论 | `docs/discussions/2026-12-01-utility-cost-plan-selection.md` |
| [项目阶段性评审与建议（2026-12-02）](../discussions/2026-12-02-project-review-and-recommendations.md) | 提议与讨论 | `docs/discussions/2026-12-02-project-review-and-recommendations.md` |
| [算子准入与受限 DAG 原型研究建议](../discussions/2026-12-03-operator-dag-prototype-review-and-recommendations.md) | 提议与讨论 | `docs/discussions/2026-12-03-operator-dag-prototype-review-and-recommendations.md` |
| [语义查询优化：物理算子、执行计划与效用—成本模型](../discussions/semantic-join-physical-optimization-design.md) | 提议与讨论 | `docs/discussions/semantic-join-physical-optimization-design.md` |
