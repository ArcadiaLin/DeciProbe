# T0–T169 原文定位

[按问题阅读](README.md) · [恢复原件](../archive/README.md) · [各阶段核查](../docs/experiments/grounding/README.md)

编号指研究条目，可能同时含定义、定理、算法、修订或反例。表中给出归档版本的相对文件与起始行数，子命题随主编号定位。多个文件时按正文与补充材料列出。当前执行器的实现范围另见[系统地图](../system/README.md)。

在[恢复副本](../archive/README.md)中以 `tmps/deciprobe-theory-20261223/` 为起点。也可以不恢复，直接从主仓的 Git 历史读取。例如查看 T39，在下列命令中将文件和行号替换为表中对应值。

~~~bash
git show 3a9f7d9:archive/notes/deciprobe-theory-20261223/round2/theorem.md | sed -n '102,170p'
~~~

[T0–T37](#r1) · [T38–T54](#r2) · [T55–T64](#r3) · [T65–T94](#r4) · [T95–T123](#r5) · [T124–T142](#r6) · [T143–T169](#r7)

<a id="r1"></a>

## 第 1 轮　规划目标与执行条件

并读 [第一轮复核](../docs/experiments/grounding/round1/proof-audit.md)，尤其是独立性、排序和统计保护的附加条件。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t0"></a>T0 | 先把目标写成可以比较的差值 | `proofs.md` L5 |
| <a id="t1"></a>T1 | 模型差距和复核 | `proofs.md` L54 |
| <a id="t2"></a>T2 | 约简的成本、损失和可识别性 | `proofs.md` L91 |
| <a id="t3"></a>T3 | 组合多个动作和目标 | `proofs.md` L128 |
| <a id="t4"></a>T4 | 定位错误与保护强基线 | `proofs.md` L151 |
| <a id="t5"></a>T5 | 逐波和探测 | `proofs.md` L171 |
| <a id="t6"></a>T6 | 校准和付费信息 | `proofs.md` L189 |
| <a id="t7"></a>T7 | 反馈与校准如何相互作用 | `proofs.md` L206 |
| <a id="t8"></a>T8 | 影子价格与兑现 | `proofs.md` L222 |
| <a id="t9"></a>T9 | 冻结后审计与发证 | `proofs.md` L240 |
| <a id="t10"></a>T10 | 从可证明到派发前可判定 | `proofs.md` L260 |
| <a id="t11"></a>T11 | 按全扫预算比例划分机制的局限 | `selection-theory.md` L23 |
| <a id="t12"></a>T12 | 不枚举整棵策略树的最优性判据 | `selection-theory.md` L45 |
| <a id="t13"></a>T13 | 排序可信度应落在可支付的前缀上 | `selection-theory.md` L79 |
| <a id="t14"></a>T14 | 何时可以跳过方向探测 | `selection-theory.md` L118 |
| <a id="t15"></a>T15 | 哪些条件分布能用离线经验识别 | `selection-theory.md` L162 |
| <a id="t16"></a>T16 | 从离线样本和在线反馈得到同时有效的判断 | `selection-theory.md` L198 |
| <a id="t17"></a>T17 | 规模增长何时能转化为更好的表现 | `selection-theory.md` L281 |
| <a id="t18"></a>T18 | 把三个区域变成可审核的决策规则 | `selection-theory.md` L301 |
| <a id="t19"></a>T19 | 定义用户到底在购买什么 | `coverage-and-utility.md` L13 |
| <a id="t20"></a>T20 | 覆盖约束下，剩余预算中究竟有多少可自由使用 | `coverage-and-utility.md` L57 |
| <a id="t21"></a>T21 | 同一条强排序什么时候可以同时优化命中和成本 | `coverage-and-utility.md` L125 |
| <a id="t22"></a>T22 | 同时要求逐项覆盖和尽量多的真阳，哪几项应使用高档 | `coverage-and-utility.md` L147 |
| <a id="t23"></a>T23 | 追求尽量多命中，和只要命中一个 | `coverage-and-utility.md` L248 |
| <a id="t24"></a>T24 | 逐项全覆盖时，何时应该根据反馈改计划 | `coverage-and-utility.md` L281 |
| <a id="t25"></a>T25 | 同一约简在两种覆盖契约下的精确交叉点 | `coverage-and-utility.md` L376 |
| <a id="t26"></a>T26 | 覆盖与质量的联合前沿 | `coverage-and-utility.md` L409 |
| <a id="t27"></a>T27 | 把结论放回三个决策区域 | `coverage-and-utility.md` L434 |
| <a id="t28"></a>T28 | 同一类可执行策略 | `unified-model.zh.md` L5 |
| <a id="t29"></a>T29 | 相对理想参考的效用差分解 | `unified-model.zh.md` L21 |
| <a id="t30"></a>T30 | 名额决定多轮参考复核的最优顺序 | `unified-model.zh.md` L56 |
| <a id="t31"></a>T31 | 一个同时允许组内相关、动态批价和多个硬余额的精确模型 | `unified-model.zh.md` L98 |
| <a id="t32"></a>T32 | 同价参考判断下，先扫新项还是复核旧项 | `scan-or-verify.md` L1 |
| <a id="t33"></a>T33 | 参考改进何时能迁移到外部标准 | `contract-synthesis.md` L42 |
| <a id="t34"></a>T34 | 什么时候只需修正效用权重 | `contract-synthesis.md` L58 |
| <a id="t35"></a>T35 | 给基线反求最优契约区域 | `contract-synthesis.md` L80 |
| <a id="t36"></a>T36 | 执行反馈、证据复用与额外采购 | `contract-synthesis.md` L115 |
| <a id="t37"></a>T37 | 将求解误差与统计误差一起纳入基线比较 | `contract-synthesis.md` L137 |

<a id="r2"></a>

## 第 2 轮　分组时机、反馈与排名冲突

以 [第二轮复核](../docs/experiments/grounding/round2/audit.md) 及修订后正文为准。T39 的前移只给充分条件。T40 已撤回任意噪声下的原结论。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t38"></a>T38 | 硬可行性断崖与约简择时的六类完备分类 | `round2/theorem.md` L55 |
| <a id="t39"></a>T39 | 组外检查前移交换定理与适用边界 | `round2/theorem.md` L102 |
| <a id="t40"></a>T40 | 独立候选族的无树解析约简定理与多项式时间判据 | `round2/theorem.md` L171 |
| <a id="t41"></a>T41 | 名额竞争单次穿越定理、同质精确阈值与平均节费双侧悖论 | `round2/theorem.md` L259 |
| <a id="t42"></a>T42 | 有噪门控（误开与误关）、关组后重查契约与三项精确损失分解 | `round2/theorem.md` L360 |
| <a id="t43"></a>T43 | 可见统计量、部分摘要紧上下界与三组不可识别反例 | `round2/theorem.md` L407 |
| <a id="t44"></a>T44 | 长度—批量硬件成本曲面、口径翻转与分波耦合定理 | `round2/theorem.md` L485 |
| <a id="t45"></a>T45 | 未知门控下，能否同时保护强基线 | `round2/selection.md` L1 |
| <a id="t46"></a>T46 | 逐项探测收益的精确分解 | `round2/execution-feedback.md` L25 |
| <a id="t47"></a>T47 | 何时可以安全复用强排序 | `round2/execution-feedback.md` L101 |
| <a id="t48"></a>T48 | 近似排序的损失与多基线保护 | `round2/execution-feedback.md` L217 |
| <a id="t49"></a>T49 | 哪些反馈真的改变动作 | `round2/execution-feedback.md` L298 |
| <a id="t50"></a>T50 | 收益归属与首步选择 | `round2/rank-conflict.md` L23 |
| <a id="t51"></a>T51 | 一个名额时的精确分类 | `round2/rank-conflict.md` L89 |
| <a id="t52"></a>T52 | 即使每个环境中逐项都更好，未知环境仍可能必须立即判组 | `round2/rank-conflict.md` L137 |
| <a id="t53"></a>T53 | 可自适应直扫的上界与达界条件 | `round2/rank-conflict.md` L202 |
| <a id="t54"></a>T54 | 两个名额时，直扫反馈可以消除全部约简增益 | `round2/rank-conflict.md` L290 |

<a id="r3"></a>

## 第 3 轮　多组、多席、可识别性与有限控制

`round3/README.md` 给出各例的可见信息与计算边界。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t55"></a>T55 | 一个名额时的多组精确算法 | `round3/multi.md` L7 |
| <a id="t56"></a>T56 | 两席的反馈与顺序 | `round3/multi.md` L41 |
| <a id="t57"></a>T57 | 无先验的共同解、保护条件与所需的外部信息 | `round3/identify.md` L7 |
| <a id="t58"></a>T58 | 兼有探测价值的首查何时足够 | `round3/identify.md` L84 |
| <a id="t59"></a>T59 | 同质核验、整批派发与有限失败 | `round3/resources.md` L7 |
| <a id="t60"></a>T60 | 哪些支持信息足够决定派发 | `round3/resources.md` L65 |
| <a id="t61"></a>T61 | 有限输入下的闭合条件 | `round3/controller.md` L7 |
| <a id="t62"></a>T62 | 如何把外部选择压缩成有限接口 | `round3/controller.md` L62 |
| <a id="t63"></a>T63 | 完全没有可信统计先验时的极限 | `round3/controller.md` L114 |
| <a id="t64"></a>T64 | 从不完整的 Catalog 摘要得到可执行判定 | `round3/controller.md` L151 |

<a id="r4"></a>

## 第 4 轮　契约编译、物理空间与可扩展求解

先查 `round4/inheritance.md` 与 `round4/README.md`。T91 和 T92 的两个子问题分文保存。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t65"></a>T65 | 契约的有限正规形 | `round4/language.md` L14 |
| <a id="t66"></a>T66 | 由物理能力生成策略 | `round4/language.md` L80 |
| <a id="t67"></a>T67 | 保留后继请求的模拟判据 | `round4/dominance.md` L7 |
| <a id="t68"></a>T68 | 近似时能保留多少保证 | `round4/dominance.md` L76 |
| <a id="t69"></a>T69 | 精确压缩、动作生成与执行 | `round4/blocks.md` L17 |
| <a id="t70"></a>T70 | 库存粗化、可中断的界与行动证书 | `round4/blocks.md` L73 |
| <a id="t71"></a>T71 | 用标量最优响应生成多模型策略混合 | `round4/robust.md` L30 |
| <a id="t72"></a>T72 | 不解线性规划的有限轮近似 | `round4/robust.md` L124 |
| <a id="t73"></a>T73 | 上界如何从真实条件得出 | `round4/optimization.md` L13 |
| <a id="t74"></a>T74 | 多个承诺与任意层级的优化 | `round4/optimization.md` L77 |
| <a id="t75"></a>T75 | 冻结后同时核查误报、漏报与可满足名额 | `round4/certification.md` L1 |
| <a id="t76"></a>T76 | 用已付反馈检验模型，再决定是否改策 | `round4/transfer.md` L1 |
| <a id="t77"></a>T77 | 禁止随机化时的多目标物理选择 | `round4/pure.md` L1 |
| <a id="t78"></a>T78 | 逐项全覆盖下的首判选档与含噪升级 | `round4/vertical.md` L1 |
| <a id="t79"></a>T79 | 机制何时必须用，何时必须等 | `round4/activation.md` L1 |
| <a id="t80"></a>T80 | 未建模机制能否改变最优计划 | `round4/omissions.md` L1 |
| <a id="t81"></a>T81 | 从请求生成到冻结的执行协议 | `round4/pipeline.md` L1 |
| <a id="t82"></a>T82 | 当参照策略也必须达标，区间顶点够不够 | `round4/mesh.md` L1 |
| <a id="t83"></a>T83 | 一维模型混合下，达标省费的最坏遗憾在哪里 | `round4/interior.md` L1 |
| <a id="t84"></a>T84 | 何时可以不选环境权重，何时需要外部信息 | `round4/common.md` L1 |
| <a id="t85"></a>T85 | 没有先验时，付多少探测费才有机会启用约简 | `round4/pilot.md` L1 · `round4/sample_game.md` L1 · `round4/clean_risk.md` L1 |
| <a id="t86"></a>T86 | 从一条强基线到整类机制的增量价值 | `round4/portfolio.md` L1 |
| <a id="t87"></a>T87 | 把判组、逐项、选档与信息购买放进同一个压缩控制器 | `round4/mosaic.md` L1 |
| <a id="t88"></a>T88 | 纯策略可以复用状态表，不能强迫相同计数历史选择同一条续策 | `round4/mosaic-pure.md` L1 |
| <a id="t89"></a>T89 | 组宽和门槛能否由优化器自己选 | `round4/catalogue.md` L1 |
| <a id="t90"></a>T90 | 把冻结后发证要求放进执行前的物理选择 | `round4/review.md` L1 · `round4/pooled.md` L1 |
| <a id="t91"></a>T91 | 从显式联合表识别独立块，检查可交换性 | `round4/factor.md` L1 · `round4/compiler.md` L1 |
| <a id="t92"></a>T92 | 混合规律的共同最优策略与选择入口 | `round4/hull.md` L1 · `round4/optimizer.md` L1 |
| <a id="t93"></a>T93 | 给定契约后，完整估值到底缺几个均值 | `round4/moments-needed.md` L1 · `round4/moment-check.md` L1 |
| <a id="t94"></a>T94 | 只要求选出一条最优计划，最少还需多少信息 | `round4/decision-rank.md` L1 · `round4/rank-check.md` L1 |

<a id="r5"></a>

## 第 5 轮　已付反馈与可执行原型

T99.2 必须同时读[交叉审计](../docs/experiments/grounding/round5/integration-audit.md)。无语义信息的附加请求也可能改变批宽。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t95"></a>T95 | 看不到下一次读出时如何保证能够收尾 | `round5/02-plans/programs.md` L1 · `round5/acceptance/v2-parity.md` L1 · `round5/acceptance/v2-policy.md` L1 |
| <a id="t96"></a>T96 | 同一已付历史下，什么证据足以改策或购买探测 | `round5/03-uncertainty/evidence.md` L1 |
| <a id="t97"></a>T97 | 有界候选图、机制必要性和起点承诺 | `round5/05-optimizer/prefixes.md` L1 · `round5/06-runtime/replan-limit.md` L1 |
| <a id="t98"></a>T98 | 共享未知命中率下，按整波反馈选择分区和探测时机 | `round5/05-optimizer/scaling.md` L1 · `round5/05-optimizer/exchange.md` L1 · `round5/05-optimizer/uniform.md` L1 |
| <a id="t99"></a>T99 | Main4 局部回放与零参考遗憾的最低硬预算 | `round5/06-runtime/portable.md` L1 · `round5/05-optimizer/reference.md` L1 |
| <a id="t100"></a>T100 | 把冻结报告与发证目标分开执行 | `round5/05-optimizer/issuance.md` L1 |
| <a id="t101"></a>T101 | 原生回执何时能执行有限模型上的计划 | `round5/06-runtime/projected.md` L1 |
| <a id="t102"></a>T102 | 不完整的动作统计、规划中断和逐波比较 | `round5/05-optimizer/workflow.md` L1 |
| <a id="t103"></a>T103 | 付费但不指示方向的回执，什么时候可删 | `round5/04-applicability/ancillary.md` L1 |
| <a id="t104"></a>T104 | 参考直查可能失败时的无统计保底 | `round5/05-optimizer/blindfold.md` L1 |
| <a id="t105"></a>T105 | 异价参考直查下的单名额最坏遗憾 | `round5/05-optimizer/coverage-game.md` L1 |
| <a id="t106"></a>T106 | 异价单发下，多个共享名额会让付费反馈严格有用 | `round5/05-optimizer/multi-quota.md` L1 |
| <a id="t107"></a>T107 | 按已付余额选择下一块的分组与升级程序 | `round5/05-optimizer/stages.md` L1 |
| <a id="t108"></a>T108 | 只拿到组价和逐项总价，什么时候能改判 S1 或 S2 | `round5/04-applicability/quoted.md` L1 |
| <a id="t109"></a>T109 | 从分组和升级请求生成整条查询的条件计划 | `round5/05-optimizer/assembly.md` L1 |
| <a id="t110"></a>T110 | 异价宽波与多个名额下的无先验遗憾界 | `round5/05-optimizer/wide-quota.md` L1 |
| <a id="t111"></a>T111 | 无先验时按价表分组，精确求多名额的反馈价值 | `round5/05-optimizer/count-game.md` L1 |
| <a id="t112"></a>T112 | 跨段访问顺序、已付信号与全查询候补 | `round5/05-optimizer/linked.md` L1 |
| <a id="t113"></a>T113 | 固定样本的单侧均值上界 | `round5/03-uncertainty/sample-bounds.md` L1 |
| <a id="t114"></a>T114 | 硬预留之下的区间拼接与根抽签 | `round5/05-optimizer/tiling.md` L1 |
| <a id="t115"></a>T115 | 只给校准汇总时怎样选择参考档的组门 | `round5/05-optimizer/certified.md` L1 |
| <a id="t116"></a>T116 | 哪些回执值得触发下一次约简 | `round5/04-applicability/trigger.md` L1 |
| <a id="t117"></a>T117 | 从原始模型权重到约束顶点 | `round5/03-uncertainty/coordinates.md` L1 |
| <a id="t118"></a>T118 | 同一份校准资料可以支持哪些新价格和名额 | `round5/03-uncertainty/cohorts.md` L1 |
| <a id="t119"></a>T119 | 固定报价下逐波更新剩余预留 | `round5/06-runtime/static.md` L1 |
| <a id="t120"></a>T120 | 达到质量底线和达到知情最优，各需多少信息 | `round5/04-applicability/advice.md` L1 |
| <a id="t121"></a>T121 | 同预算知情比较下，何时可以移除全部辅助请求 | `round5/04-applicability/menu-regret.md` L1 |
| <a id="t122"></a>T122 | 保留一次性辅助请求时的批容量与遗憾界 | `round5/05-optimizer/padding.md` L1 |
| <a id="t123"></a>T123 | 何时应等到第一笔回执后再决定是否混批 | `round5/05-optimizer/mixed-game.md` L1 |

<a id="r6"></a>

## 第 6 轮　资源、资格、名额、支持与质量

[第六轮验收](../docs/experiments/grounding/round6/verification.md)区分受控局部例、旧路径和真实统计支持。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t124"></a>T124 | 冻结时的精确部分识别与保守完工 | `round6/theory/core.md` L19 |
| <a id="t125"></a>T125 | 共用名额时一整波的替补与撤回 | `round6/theory/core.md` L42 |
| <a id="t126"></a>T126 | 带条件核验的可支付完工方案 | `round6/theory/core.md` L62 |
| <a id="t127"></a>T127 | 面对多种统计规律，怎样选一条完整计划 | `round6/theory/portfolio.md` L1 · `round6/theory/panels.md` L1 · `round6/theory/core.md` L80 |
| <a id="t128"></a>T128 | 从整组边际恢复参考门控的紧界 | `round6/theory/core.md` L84 |
| <a id="t129"></a>T129 | 从申请组宽混合统计中恢复实际长度的条件界 | `round6/theory/mixed_groups.md` L1 |
| <a id="t130"></a>T130 | 按实际核验分支保留费用，固定顺序最优排批 | `round6/theory/core.md` L122 |
| <a id="t131"></a>T131 | 前缀已付时的信息价值与整条策略的净值 | `round6/theory/core.md` L134 |
| <a id="t132"></a>T132 | 不依赖先验的充分条件与信息下界 | `round6/theory/core.md` L152 |
| <a id="t133"></a>T133 | 已付的判组结果如何改变下一次选择 | `round6/theory/history.md` L1 |
| <a id="t134"></a>T134 | 保留多种录取排名的波级估值 | `round6/theory/ranked.md` L1 |
| <a id="t135"></a>T135 | 最后一波的机会成本何时为零 | `round6/theory/core.md` L174 |
| <a id="t136"></a>T136 | 付费信号下的期望质量约束 | `round6/theory/conditional_floor.md` L1 |
| <a id="t137"></a>T137 | 覆盖与质量共用直接证据 | `round6/theory/assignment.md` L1 |
| <a id="t138"></a>T138 | 按已付信号判断续策资格并保留遗憾基准 | `round6/theory/cell_quality.md` L1 |
| <a id="t139"></a>T139 | 冻结前给审计计价，冻结后才抽样 | `round6/theory/audit_price.md` L1 |
| <a id="t140"></a>T140 | 有硬质量底线时，末波 S0 应如何计价 | `round6/theory/floor_value.md` L1 |
| <a id="t141"></a>T141 | 把冻结后发证编译成执行前的资金约束 | `round6/theory/issuance.md` L1 |
| <a id="t142"></a>T142 | 决定是否派发时，哪些成本和结果还有机会改变 | `round6/theory/dispatch.md` L1 |

<a id="r7"></a>

## 第 7 轮　计算边界、决策精度与收益上限

并读 [第七轮核查](../docs/experiments/grounding/round7/verification.md)、`round7/mechanisms.md` 与[后续接口核查](../docs/experiments/grounding/round7-codex-reply.md)。

| 编号 | 要查的问题 | 相对文件与起始行 |
|---|---|---|
| <a id="t143"></a>T143 | 一次探测能改善，是否必须立即探测？ | `round7/complexity/explicit.md` L1 |
| <a id="t144"></a>T144 | 端点先验紧凑给出时，固定清单估值与首步选择的下界 | `round7/complexity/counting.md` L1 |
| <a id="t145"></a>T145 | 给定 Join 清单的精确条件分布与截断宽度界 | `round7/complexity/frontier.md` L1 |
| <a id="t146"></a>T146 | 共享实体的 Join 中，何时预编译反馈策略，最多能赢多少？ | `round7/complexity/block.md` L1 |
| <a id="t147"></a>T147 | 可买到的观测能把选路遗憾压到多少 | `round7/statistics/limits.md` L1 |
| <a id="t148"></a>T148 | 直接估计划差，按费用分配样本 | `round7/statistics/allocation.md` L1 |
| <a id="t149"></a>T149 | 先筛后验的最小硬预算与不可达区 | `round7/statistics/screen.md` L1 |
| <a id="t150"></a>T150 | 把缺的统计量编成 DM 请求 | `round7/statistics/panels.md` L1 |
| <a id="t151"></a>T151 | 共享名额下的独立块上界 | `round7/baseline/blocks.md` L7 |
| <a id="t152"></a>T152 | 让批宽、账户与异价进入容量 | `round7/baseline/blocks.md` L85 |
| <a id="t153"></a>T153 | 交错级联接近最优的范围 | `round7/baseline/cascade.md` L22 |
| <a id="t154"></a>T154 | 达标省费的凸折线、整波预留与不达边界 | `round7/baseline/cascade.md` L85 |
| <a id="t155"></a>T155 | 信息、处置和计算的三本账 | `round7/control/README.md` L7 |
| <a id="t156"></a>T156 | 反馈轮次有严格价值，即使只返回一项 | `round7/control/README.md` L46 |
| <a id="t157"></a>T157 | 预编译多少条路线 | `round7/control/README.md` L87 |
| <a id="t158"></a>T158 | 何时用 CPU 搜索，何时沿用计划 | `round7/control/README.md` L129 |
| <a id="t159"></a>T159 | 一次误差会不会重复计到后面 | `round7/guarantees/README.md` L22 |
| <a id="t160"></a>T160 | 共享同一段历史的计划，怎样只扣一次不确定性 | `round7/guarantees/README.md` L60 |
| <a id="t161"></a>T161 | 质量、保护及费用的共同边界 | `round7/guarantees/README.md` L97 |
| <a id="t162"></a>T162 | 允许任意波界停算，怎样维护起点的期望承诺 | `round7/guarantees/README.md` L130 |
| <a id="t163"></a>T163 | 取舍口径、正价翻转和污染临界值 | `round7/grounding/README.md` L21 |
| <a id="t164"></a>T164 | 把便宜的组和便宜的完成路径分开 | `round7/grounding/README.md` L63 |
| <a id="t165"></a>T165 | 硬上限内固定整波的定价、裁剪与近似 | `round7/prices/README.md` L9 |
| <a id="t166"></a>T166 | 多账户、共享名额和在线改价 | `round7/prices/README.md` L71 |
| <a id="t167"></a>T167 | 从一份契约到逐笔执行，两种模型的 Join | `round7/closure/README.md` L1 |
| <a id="t168"></a>T168 | 反馈在何处必要，排序能走多远 | `round7/individual/README.md` L13 |
| <a id="t169"></a>T169 | 一个资源和两个资源、全额和限额 | `round7/individual/README.md` L73 |
