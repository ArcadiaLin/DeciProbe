# 理论推导期间的实证与核对

[实验首页](../README.md) · [按理论问题阅读](../../../theory/README.md) · [恢复原始核验程序](../../../archive/README.md)

这些资料来自推导、接口交接和讨论。许多判断依赖特定的动作库与统计假设，须连同当时的价格口径一起读。

| 当时要确认什么 | 原始材料 | 能支持的用途 |
|---|---|---|
| DM 的哪种输出可观测，调用如何计费 | [经验简报](theory-grounding-brief.md) · [开发回放交接](deciprobe-real-replay-handoff.md) | §1–5 查原语与付费边界。§6–10 留存当时价格、约简与跨模型资料。需要当前 A800 报价时另查[硬件 v2 修订](../calibration/hardware-cost-surface-v2.md) |
| 数据支持哪类证书，何时需要先探测 | [第四轮接口核对](round4/grounding.md) · [T85 探测成本](round4/pilot.md) | 分辨缺乏统计支持与已证明不合算 |
| 原模型能否按已付前缀重现 | [逐波核对](round5/v2-parity.md) · [选择器复现](round5/v2-policy.md) · [交叉审计](round5/integration-audit.md) | 说明可见性、承诺与身份一致性。复现轨迹本身不构成优势比较 |
| 27 题的原始记录足以估哪些机制 | [逐题支持](round6/support.md) · [第六轮验收](round6/verification.md) | 找估值证据的空格、限制可比较的策略 |
| 价格改变还是能力分化 | [第七轮核查](round7/README.md) · [口径](round7/scope.md) · [首判输入](round7/estimates.md) · [十五组拆分](round7/contrast.md) · [原表](round7/tables.md) | T163–T164 的换挡、成本和五段路径核对。多数判断属于有前提的筛选条件 |
| v2 价格和外部 DM 适配会改动什么 | [协同审阅问题](round7-review-from-t17.md) · [逐项回复、反例与核算](round7-codex-reply.md) | 追溯多资源、整单回执、门控前提和版本差异。早期 Gemini 数据与[后来的教师比较](../../../experiments/diagnostics/gemini/README.md)分开使用 |
| 进入系统时本来想检验什么 | [M0 方案](M0.md) · [实际先导结果](../mechanisms/PILOT_RESULTS.md) | 区分计划、实际执行和后来的调整 |

## 从实施细节找到当时的复核

| 轮次 | 先读什么 | 为什么保留 |
|---|---|---|
| 1 | [实现核对](round1/implementation-map.md) · [命题审计](round1/proof-audit.md) · [复算](round1/round1-checks.md) | 看原控制器实际读了哪些值、哪些假设后来补齐 |
| 2 | [S1 实际成本](round2/costs.md) · [修订记录](round2/audit.md) · [小规模枚举](round2/checks.md) · [已付反馈](round2/feedback-checks.md) · [排序冲突](round2/rank-checks.md) | 早期数例和反例都保留。先核对定理修订，再用数例。价格口径早于硬件 v2 |
| 3 | [集成核验](round3/checks.md) | 多组、失败和共享预算怎样进入同一小例 |
| 4 | [完整估值需要的统计量](round4/moment-check.md) · [只为做选择需要多少](round4/rank-check.md) | 识别整张价值表和识别最佳行动是两个问题 |
| 5 | [接手验收](round5/handoff.md) · [三种求解器同价比较](round5/counted.md) · [冻结质量界](round5/receipts.md) | 用合成输入查接口、定价、停止和故障 |
| 6 | [四档与升级](round6/behavior.md) · [与精确控制器对账](round6/oracle.md) · [轨迹复核](round6/trace.md) | 拆开模型行为、计划估值和履约证据 |
| 7 | [追加八波的预设口径](round7/prices/scope.md) · [逐题原表](round7/prices/tables.md) · [验收记录](round7/verification.md) | 静态局部机会、近似和价格筛选的边界 |

### 两个不同的换档问题

追加的静态核查取每题前 32 个校准身份，固定为八个不可合并的四项波。预算人为取 2B 和 4B 两张全扫账单的中点，收益来自冻结目录。27 题里有 26 题的精确混档估值超过该波形下的最佳统一档。只保留边际价格支持的档位会在 16 题漏解或失去可行性。

这次没有读取实际回执或回放策略。[后来对强单档的追加比较](../unified/MODEL_CHOICE.md)允许改变顺序和停止位置，检验的是给定校准资料后能兑现的收益。两个结论可以同时成立。
