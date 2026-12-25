# 第五轮怎样验收

[系统结构](../README.md) · [模块间接口](../interfaces.md) · [判组小例](quota_gate.py) · [第四轮六类场景](../../round4/pipeline.md)

**一条命令复算。** 在 `round5/` 运行 `python3 -B verify.py` 核对 58 组。使用当前 Python 逐组启动独立进程，逐字核对下方链接文档中的输出。`--all` 追加早期四轮的 59 组检查。若与主项目同机，在这里用 `../../../.venv/bin/python -B verify.py --project`，额外要求 PyArrow 并调用原 V2 的两个合成夹具。可以合并两项开关。任何组合都不访问真实回放，不执行 `cal_slice.py`，不启动模型。独立克隆时不要加 `--project`。

**只看一条端到端演示。** 运行 `python3 -B -m acceptance.round_trip`，把同一份统计交给独立优化器进程，在指定票据到达后逐波回复。见[决策过程](../decision-guide.md)与[12 组核对](handoff.md)。

## 1. 先把一条决策走完

有五项 A、B、C、D、E。A、B 可以组成一个 S1 组，任一组员已直查就不能再判该组。S0 精确揭示单项参考，S1 判组和 S0 逐项都花 1，每波一次请求。组门开了必须同档直查两项。各项独立且阳性率 $3/5$。有阳必开，全阴时误开的概率为 $\alpha$。只返直接确认的阳性，允许少返。先最大化期望正确返回数，再最小化期望费，不使用起点抽签。

| 模块 | 预算 4、名额 2 时发生什么 |
|---|---|
| 01 契约 | 允许未决，名额上限 2，开组必核验，预算逐路径守住，目标分两级 |
| 02 计划 | 保留可改序的全体 S0 策略和含 S1 的条件计划。先查组外 C 仍保留 A、B 的判组机会 |
| 03 统计 | 给出合法联合假设。这里由合成模型给定，真实接入时要说明来源和适用区间 |
| 04 适用性 | 先查 C 后余额 3，正好付得起判组和两项核验。再先花 1 就失去这个机会。只剩 2 的分支即使名义开率低也不能冒险 |
| 05 优化 | 比较现在判组、等首项反馈、全程直接。$\alpha=0$ 时选先查组外一项。C、D、E 对称，这里选 C 表示 |
| 06 执行 | C 阳才判组，开组则付清两项核验，关组则用余额查 D、E。C 阴走逐查。满额也须清掉强制核验 |

**为什么同样剩 3，动作不同。** 在首项已经付费后比较额外取得的命中。S1 若关闭，只能用余下 2 次直查搜索另外两个组外项。

| 首项回执 | 余席 | 最优纯 S0 | 现在 S1 | 决定 |
|---|---:|---:|---:|---|
| 阳性 | 1 | $1-0.4^3=0.936$ | $0.84+0.16(1-\alpha)\times0.84$ | $\alpha<2/7$ 时判组，等号时直查期望费更低 |
| 阴性 | 2 | $3\times0.6-0.6^3=1.584$ | $1.2+0.16(1-\alpha)\times1.2$ | 始终直查 |

阈值 $2/7$ 比较的是**是否发起一次 S1** 的价值。它与把 S1 分数解释为开组或关组的读出门限不同。只有表中的统计和物理假设成立时才使用这个界。

**信息不足如何验收。** 允许误开率在 $[0,1/8]$ 内任取时，有共同最优计划。区间放宽到 $[0,1/2]$，相容的两个端点给出冲突决策。控制器应报告缺取舍或信号，不发起未经选择的折中。显式改为最大化最坏期望命中数后，最优纯逐项计划足以达到 $1122/625$。这分别检验 A2、B1 和 A3。点值情形检验 A1。最后取消后端对硬支持完整性的声明，按[支持与账户检查](../../round4/language.md)返回 `Missing`。这是 B2，不能据此判为物理无解。

## 2. 在本目录复算

```bash
python3 -B quota_gate.py
python3 -B ../../round4/cases.py
```

第一条调用已有 T79、T86、T92 内核，增加可控误开率和逐路径复核。没有访问生产服务或真实数据。分别改变四组预算与名额、五个误开率 $0,1/8,2/7,1/2,1$。比较允许判组与禁止判组的最优命中数。每组保留 32 种真值布局和 8 条全阴组误开所需的额外分支，零名义质量仍在硬检查内。规划完成后才为回放后端指定具体行。核对相同已付历史下的动作、实付、终局证据、清偿以及重算的期望值。前四行仅列 $\alpha=0$ 时所选路线的触发概率。

```text
B 3 K 1 TP gain 24/625 now 1 late 0
B 4 K 2 TP gain 72/3125 now 0 late 3/5
B 3 K 2 TP gain 0 now 0 late 0
B 2 K 1 TP gain 0 now 0 late 0
20 comparisons, hard paths replayed 800
narrow COMMON_OPTIMUM wide NEED_PREFERENCE_OR_SIGNAL worst TP 1122/625
hard support not certified: Missing
```

后两组收益都是零，但理由不同。预算 3、名额 2 时判组付得起却不划算，预算 2、名额 1 时连最坏展开也付不起。只记录“没有使用 S1”会丢掉这个区别。

第二条复算 [T81 的六类场景及额外组合](../../round4/pipeline.md)。这些是第五轮的参照案例，不能当作六个新模块都已独立实现的证据。

## 3. 其余契约如何防止走偏

| 契约族 | 优先比较 | 必须能解释的结果 |
|---|---|---|
| 稀疏逻辑全覆盖，达标省费 | 同档全扫、固定低档级联、S1、S2 | 含探测与核验的净省、误关代价和最坏回退。余额降一单位可能排除判组 |
| 逐项全覆盖，达标省费 | 固定档、置信带、交错升级、动态选档 | 关组不能免除逐项留痕。低档直判仍可能满足覆盖而达不到返回资格 |
| 紧预算，尽力执行 | 输入顺序、词法顺序、按反馈改序、带物化费的分区 | 视图和主动探测是否挤占了更有价值的普通执行。单桶和零探索仍可胜出 |
| 预算与质量联合约束 | 同一资格与同一质量口径的合法基线 | 区分硬无解、质量冲突、估计不足和求解中断。未达标的低价方案不得获选 |
| 有限名额，冻结后发证 | 固定顺序填满、允许替换、把发证率列入目标 | 跨分区名额只计一次，缺额与误报分开，抽审不能影响冻结结果 |
| 冷启动或域漂移 | 冻结模型、复用已付配对、新购锚点、保守改进 | 固定总额和额外预算分报。检查无先验可共优、必须取舍和统计未知三种情形 |

还要能组合局部参考覆盖、全域逐项留痕、全局名额和审计。每次给出机制净增益时，保留可执行强基线和可按反馈调整的禁用子类。不能靠一个弱对照、一个数据集或一个门限宣布必要性。

## 4. 证据分层

| 环境 | 能核验什么 | 不能推出什么 |
|---|---|---|
| 精确合成小例 | 对照穷举、检查分支、临界值、退化条件和反例 | 真实查询服从该分布、生产吞吐或节省比例 |
| 真实 DM 回放 | 只用已派发键的原生反馈，比较同一冻结域、分区、组顺序和收费规则。单列静态费与实际批宽下的预测费 | 未采集请求的读出、线上硬时限、外部标签质量 |
| 实机及正式比较 | 按另行确认的协议检查真实执行、费用、延迟和结果 | 跨协议或跨硬件直接沿用数值 |

真实接入时按[第四轮输入核查](../../round4/grounding.md)确认协议、组成员顺序、校准来源、单项与组读出的配对、误差与实际批价。某种组在校准侧缺失时，不能拿测试侧读出来调门控。

## 5. 怎样判断一个机制有没有用

**任何单题都不做全量消融重放。** 先在合成小域改变一个能翻转决策的条件，保留两侧与等号。比较两类问题。

| 问题 | 对照方法 | 能回答什么 |
|---|---|---|
| 多一种合法动作有多少价值 | 允许使用与禁用该动作各自重新优化。两边都可按回执改策，共用契约、信息权限、成本规则、预算和名额 | 机制是否拓宽了可达的结果边界 |
| 实际选择器能否兑现价值 | 在同一合成环境中比较两种具体实现，计入各自的规划开销、探测、误判和回退 | 区分选错、过早启用、算不完等损失。净收益可以为负 |

设两侧都有可达最优解，允许侧可以原样执行禁用侧的任一策略，目标为最大化同一个标量。记两类最优值为 $V_+,V_-$，各有有效界 $[L_+,U_+]$ 和 $[L_-,U_-]$。由策略集合包含关系及两侧界相减，

$$
\max(0,L_+-U_-)\le V_+-V_-\le U_+-L_- .
$$

一条可执行计划的下界超过禁用侧上界，就能证明该环境下每条最优计划都需要这个机制。若 $U_+=L_-$，禁用也能达到同一最优值。其余情形可能仍未决。若启用开关会强制支付启动费，先检查集合包含关系。某侧不可行时直接报告可行性差异。多级目标要在前级最优值相同的前提下再比较下一级。

若两种实际选择器在各自策略类内可行，同口径目标值为 $J_+,J_-$，令 $e_\pm=V_\pm-J_\pm$。代入即得

$$
J_+-J_-=(V_+-V_-)-(e_+-e_-).
$$

当额外的选择损失超过机制带来的最优值增量，实际收益就会转负。若目标是期望效用，式中各量都按同一环境取期望，不能把一条随机轨迹的输赢直接代入。

第 1 节在 $\alpha=0$ 时给出一个例子。只改首项已付回执，剩余预算同为 3，最优动作却会翻转。由此可见，估值接口必须能区分两种剩余名额。

## 6. Main4 资料按需核对什么

以下依据本机 `runs/main4/portable-a-v1/README.md` 的交接说明，尚未做逐表验证。先写下待判定的动作、会改变决定的条件及停止核查的依据。

| 具体疑问 | 优先核对 | 核查边界 |
|---|---|---|
| 02 能否生成可回放的 S1 或 S2 | 冻结组键、原序成员、实际人数、付费依赖和 `has_observation` | 单成员占位组无实测。不能重排或拼组。购买 S1 不解锁同行 S2 |
| 03 能否给某个分桶的判组风险背书 | 冻结 Catalog 的适用域及授权 `cal` 的组构造 | `cal` 只采单桶。外推到其他构组方式需另给依据，缺证据时保留不确定性 |
| 04–06 能否保证展开付得起 | 各波同档请求数、请求类型、长度与计费曲面 | A800 估算可用于约定的模拟结算。真实设备的硬预留还需要独立上界 |

只核对与问题有关的资料。测试分数留在隔离后端，派发结算后仅揭示该请求。金标和全域参考留给冻结后的独立评估。合成例证明的存在性、局部资料支持的假设、实际负载上的收益分别报告。

## 7. 实现验收

- [T95 计划与执行](../02-plans/programs.md) 以闭式预期逐波核验，另有[主仓库 V2 合成夹具](v2-parity.md)。
- [T96 条件统计与逐模型保护](../03-uncertainty/evidence.md) 包括同前缀隔离、零质量硬行与探测后续的纯策略误差。

**T97 选策和履约。** 从本轮目录运行 `python3 -B -m acceptance.select_check` 和 `python3 -B -m acceptance.gates_check`。见[对照结果与证明](../05-optimizer/prefixes.md)。独立穷举覆盖 108 组小域，另有零质量分支、缺偏好、按需解锁和声明过期的回归检查。

**T98 受限求解与执行。** 运行 `python3 -B -m engine.scaling_check --time` 与 `python3 -B -m engine.scaling_bridge_check`。见[独立计数、批型与库存核对](../05-optimizer/scaling.md)。计时是本机合成 CPU，费率由构造输入给定。

**T98.5 可交换候选。** `python3 -B -m engine.exchange_check --time` 核验先验无关的共同最优性、计数界和[按原身份单遍执行](../05-optimizer/exchange.md)。

**T99 定价与局部回放。** `python3 -B -m acceptance.price_check` 核对[分批界](../05-optimizer/reference.md)。`python3 -B -m engine.portable_check` 核对[白名单、计费和故障](../06-runtime/portable.md)。实际包仅核对一个 `cal` 原序组，单波 4 个已付 S0，没有跑全题。

**T100 冻结与发证。** 运行 `python3 -B -m engine.issuance_check`。核对[单项发证率、共池条件展开与单次分层抽审](../05-optimizer/issuance.md)，包括审计失败后保持冻结。

**T101 代表类别与原生结算。** 运行 `python3 -B -m engine.projected_check`。[内存合成适配器](../06-runtime/projected.md)覆盖阈值两侧、失败硬行、同类冲突、类别外中止与粗化损失，无需读真实数据。

**原版选择器。** 使用主项目虚拟环境执行 [V2 七个程序](v2-policy.md)。公共前缀回放只重放已付调用，三个合成支持行共 62 波。只含 S0 和确定批价。组读出逐项对齐另见[早期夹具](v2-parity.md)。

**一条查询走到冻结。** 见[运行说明](../run.md)。`python3 -B -m acceptance.workflow_check` 核对六类契约和组合、失败与中断，`python3 -B -m acceptance.wire_check` 从外部进程和逐行回执核验。`python3 -B -m acceptance.counted_check` 在相同批价下[交叉核验](counted.md)。

**专用算法。** `python3 -B -m engine.uniform_check` 对照[同向计数](../05-optimizer/uniform.md)与一般 T98。`python3 -B -m engine.ancillary_check` 检查[确定性分流与删波](../04-applicability/ancillary.md)。`python3 -B -m engine.blindfold_check` 复算[失败位置固定的最坏遗憾](../05-optimizer/blindfold.md)。

**T102 独立审计。** 见[288 个反事实、126 个中断与遗漏界、反例和修复记录](integration-audit.md)。命令为 `python3 -B -m acceptance.integration_audit --strict`。保留了原提交未通过的实例与实际可行见证。

**T105–T106 异价、失败和名额。** `python3 -B -m engine.coverage_game_check` 核对[单名额](../05-optimizer/coverage-game.md)，`python3 -B -m engine.multi_quota_check` 核对[多名额与反馈门](../05-optimizer/multi-quota.md)。统一入口另运行 `python3 -B -m acceptance.direct_check`。输出如下。

```text
direct compact vs T95 2307 paths, five modes, regrets 1 4/5 3/4
single quota reached all three ids, updated path holds and invalid retention rejected
native mock, no score before dispatch, bought 2 keys in one wave, fee 46875000
two paid JSON branches, rejected four malformed flags and two expanding menus
```

将四项样例的全部有效阴、有效阳、失败排列和两次私有抽签逐一对齐，另对两个圆周算法核对代表路径。每一波的身份、最坏剩余预留、实付、完整冻结集分别对账。T99 使用四项内存表，报价为构造模拟纳秒，授权会话在实际启动时才见两个 `prob_true`。没有读取真实包。

**T107 与 T108。** 运行 `python3 -B -m engine.stages_check` 对照[可拼阶段下的全历史策略](../05-optimizer/stages.md)，`python3 -B -m engine.quoted_check` 对照[公开报价下的最优分批与合规费用下界](../04-applicability/quoted.md)。前者用合成费用分布，后者只用已经记录的报价及外加的合成统计假设。

**T109。** 运行 `python3 -B -m acceptance.serial_check` 对照[逐请求联合域穷举](../05-optimizer/assembly.md)。核验全查询门控、按余额更新、全局身份和最坏预留。大例只运行按阶段分解的求解器，另加 `--time` 可记录本机 CPU 时间。

**T110。** 运行 `python3 -B -m engine.wide_quota_check` 核对[无先验宽波的上下界](../05-optimizer/wide-quota.md)，另运行 `python3 -B -m acceptance.wide_check` 逐波检查合成布局。对可付人数固定的三种小域，把失败和阴、阳布局、名额 0、2 和无上限、确定性与允许随机的所有起点分开核对。含同分次序和原域非连续身份。T99 内存表只在收到派发后读取两项。

```text
wide paths 4536 wave charges 6588 full quota before last wave 162
singletons recovered adaptive 9/4, seven gaps, three invalid draws, two off-price bills
native mock bought positions 3 and 0 after planning, one wave 46875000
wire width two, confirmed 3, paid unresolved 0, exec 3
```

[从预测分支到冻结界](receipts.md) 核对已付读出、缺采集与物理排除、冻结时的已知参考和审计后的界。运行 `python3 -B -m acceptance.receipts_check`。

[T111 价格类别](../05-optimizer/count-game.md) 对比 [带身份的完整树](tiny_game.py)、静态混合、可改批宽的反馈策略和已付执行。运行 `python3 -B -m acceptance.count_game_check`。

[T112 访问次序与候补](../05-optimizer/linked.md) 用 `python3 -B -m acceptance.product_oracle` 独立枚举全域假设，再用 `python3 -B -m acceptance.linked_check` 对照确定性与私有抽签、量化、延后探测、故障账单和原序执行。

[T113](../03-uncertainty/sample-bounds.md) 运行 `python3 -B -m engine.sample_bounds_check` 对照单侧网格界、独立试验与无放回样本。[T114](../05-optimizer/tiling.md) 运行 `python3 -B -m engine.tiling_check` 枚举切点和根抽签。

[T115](../05-optimizer/certified.md) 运行 `python3 -B -m acceptance.certified_check` 核对汇总、分段、同档核验及缺失资料的处理，仅使用合成数据。

[T116](../04-applicability/trigger.md) 运行 `python3 -B -m acceptance.trigger_check`，通过联合分布顶点逐一检查所有首门回执子集，并验证 240 条确认、切换和失败路径。

[T117](../03-uncertainty/coordinates.md) 运行 `python3 -B -m acceptance.coordinates_check` 检查原始先验与约束顶点的对应，以及质量承诺和禁用重解的行为。

[从入口验收](handoff.md) 包含静态依赖、错误回执、文档中的命令与 20 个合成场景的跨模块对账。

[T118](../03-uncertainty/cohorts.md) 运行 `python3 -B -m acceptance.cohort_oracle` 和 `python3 -B -m acceptance.cohorts_check`，对照联合误签、子集线性规划、迁移及共享价格样例。

[T119](../06-runtime/static.md) 运行 `python3 -B -m acceptance.stream_check` 和 `python3 -B -m acceptance.stream_scale`。对照三条执行路径的完整输出、异常账本和压缩快照，在万项合成查询上独立复核 8,750 波。

[T120](../04-applicability/advice.md) 运行 `python3 -B -m acceptance.advice_oracle` 与 `python3 -B -m acceptance.advice_check`，对照独立的最小命中集、原完整子集算法、限步搜索与逐票执行。

[T121](../04-applicability/menu-regret.md) 的 `acceptance.menu_counterexamples` 和 `acceptance.menu_session` 分别核对完整博弈与模拟回放会话。[T122](../05-optimizer/padding.md) 的 `acceptance.menu_oracle` 和 `acceptance.menu_check` 独立枚举可买集合、确定性策略及单名额对偶，复核受限规划、混批执行和大域早停。

[T123](../05-optimizer/mixed-game.md) 的 `acceptance.mixed_tree` 与 `acceptance.mixed_check` 分别枚举逐身份策略和对照价格类求解。含静态与反馈、固定和改变比较者两种口径。

[可选改策超时](../06-runtime/replan-limit.md) 与[具名探测基线](../01-contract/pinned.md) 分别运行 `acceptance.replan_limit` 和 `acceptance.pinned_check`。检查继续执行、超时分类、模板受限和强基线保护。

[自定义查询的备选](../05-optimizer/inspection.md) 使用 `acceptance.inspection_check` 核对单独计量的起点重解、超时、错域和已付回执。

[跨主机配对统计](../03-uncertainty/export.md) 运行 `python3 -B -m acceptance.export_check`。只用合成数据核对完整管道、冻结读出、清单、失败分支与数值协议。
