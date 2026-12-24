Title: DeciProbe: Adaptive Physical Optimization under Semantic Uncertainty and Resource Constraints
System: DeciProbe
Target: arXiv preprint (`paper/main.tex`, ACM `sigconf,nonacm`)
Sync Note: 本文档是 `paper/main.tex` 的 Markdown 写作工作稿，结构参照 `references/papers/2026-UniBays/source.md`。可直接在这里起草和修改正文（中英文笔记可用 `> ...` 引用块标出），确认后再同步回 `paper/main.tex` 编译 PDF。已有引用记为 `[citekey]`（对应 `references/refs.bib`），待补文献记为 `[cite: ...]`。

## Contents
- Abstract
- 1. Introduction
- 2. System Overview
- 3. Problem Formulation and Action Valuation
  - 3.1. Reference Protocol and Utility Objective
  - 3.2. Bayes-Optimal Admission and Closed-Form One-Step Action Value
- 4. Physical Plan Space and Cost-Gated Grouping *(TODO)*
  - 4.1. Multi-Tier Direct, Adaptive Cascade, and Grouped Reduction Plans
  - 4.2. Intra-Request Sharing and Break-Even Cost Analysis
  - 4.3. Supplementary Extension: Entity Scoring for Degree Predicates
- 5. Wave-by-Wave Adaptive Optimizer *(TODO)*
  - 5.1. Evidence Views and Full-Coverage Partitions (Layer 1)
  - 5.2. Initial Exploration, Proxy Orientation, and Partition Frontiers
  - 5.3. Shadow-Priced Allocation, Local MAP Calibration, and Stopping
- 6. Evaluation *(TODO)*
  - 6.1. Experimental Setup
  - 6.2. Main Exhaustive Results vs. Calibration-Selected Pointwise Plans
  - 6.3. Tight-Budget Mechanics, Mechanism Usage, and Ablations
  - 6.4. Plan-Space Headroom ($U_0, U_S, U_P$) and Supplementary Regimes (incl. Degree-Predicate Scoring)
  - 6.5. Boundaries, Runtime Overhead, and Why Quota-Bounded (`LIMIT K`) Queries Differ
- 7. Related Work *(in progress)*
- 8. Conclusion *(TODO)*
- Appendix A. External Premise Validation: Decision Models vs. Generative LLMs
- References

## Abstract

> **【段意与写作参考｜摘要两段式：问题 → 框架与核心发现】**
> - **第 1 段**：固定谓词和候选域，说明语义不确定性与硬预算如何把扫描、判组与复核变成相互竞争的选择。
> - **第 2 段**：引出基于 DM 的条件计划。用「判组值得用，却不该先用」说明机制价值与执行时机的区别，再交代决定时机需要什么信息。

Even with a fixed predicate and candidate set, the physical execution of a semantic filter or join can change both the cost of a query and the answers it returns. Model judgments are uncertain, and a compute budget may rule out even the cheapest full scan. Verifying an earlier judgment competes with inspecting new candidates for the same limited budget. Testing several candidates together can save work, but the outcome may commit the operator to verifying every member of the group.

We present **DeciProbe**, a framework for adaptive physical optimization of semantic filters and joins using non-generative decision models. We model a physical plan as a policy that chooses which candidates to inspect, at what granularity, and with which model tier, using only prior information and observations already paid for. We compare policies by the expected utility of their final result sets while requiring that every execution path respect the budget and complete all mandatory checks. We show that a group test can strictly improve on the best policy restricted to individual judgments, yet be strictly suboptimal as a first step. Even when candidate match probabilities and group error rates are identical, the optimal first action can differ because the test outcome may also reveal where to look for matches outside the group.

## 1. Introduction

> **【写作定位｜四层栈背景注释（仅供作者定位，不在正文中机械复述）】**
> 我们在语义数据库栈中处于**单算子物理执行层**（等价于关系数据库里的 Hash Join / Adaptive Index Scan）：
> ```
> [应用/程序层]     Palimpzest / LOTUS / DocETL / SEMA（声明式多算子流水线）
>        │
> [跨算子规划层]    Abacus / Stretto / CADENZA / UniBays（跨算子规划、关系约简、跨查询索引、全局质量控制）
>        ▼
> [单算子物理执行层] ◀── DeciProbe 的位置（给定单个语义谓词 P 与候选域 Ω，在显式预算下把算子内部执行做到极致）
>        ▼
> [模型推理层]      T-Decision-1 (0.8B / 2B / 4B / 9B) + GPU 批处理后端
> ```
>
> **【引言七段式节奏】**
> 1. **物理执行层**：固定逻辑谓词和候选域，区分「答案按项定义」与「模型按什么粒度调用」。
> 2. **Semantic Uncertainty**：用文档与断言的 Join 说明匹配分布、访问方向和复核效果都可能未知。
> 3. **Resource Constraints**：沿用同一例子，区分平均省算与最坏分支可支付。
> 4. **Decision Models**：从原语能提供的证据与不能提供的证据，引出可行性、择时和信息需求。
> 5. **计算困难**：分别说明观测估值、条件规划、有限前瞻和黑箱近似的边界，不将文献结论直接移植为本文的复杂度下界。
> 6. **可利用的结构**：回到 Join，说明契约和原语如何限定分支，再说明什么统计与费用条件允许压缩历史。
> 7. **DeciProbe**：区分可行性、最优择时、统计可识别性与可执行近似。

Semantic filters ($\sigma_{\text{sem}}$) and joins ($\bowtie_{\text{sem}}$) let database users express predicates over text in natural language ([2025-LOTUS]; [cite: Palimpzest, DocETL, SEMA]). Recent work has studied how to choose plans and control output quality across operators ([2026-Abacus]; [2026-Stretto]; [2026-CADENZA]; [2026-CostAccuracy]), and how to reduce inference costs through batching, cascades, and feature-based pruning ([2025-LOTUS]; [2026-ACTIS]; [2026-FDJ]). Even after the predicate and candidate set are fixed, a physical optimization problem remains *within a single operator*. A filter defines a Boolean decision for each row and a join for each pair, but neither dictates the unit of a model call. Two factors shape which candidates to inspect first, whether to judge them individually or in groups, and when to revisit a judgment with a different model: **semantic uncertainty** and **resource constraints**.

First, **semantic uncertainty** affects both where to look for matches and how to interpret the evidence we find. Consider a join that pairs each document with the claims it supports. High word overlap may help locate relevant claims, but a document can repeat a claim in order to refute it. The optimizer may not know which region of the candidate set contains the most matches, or whether a score calibrated on previous queries remains reliable there. Even a model that is more accurate on average can overturn a correct judgment. The value of revisiting a pair thus depends on how likely a second judgment is to correct an error or introduce one, given the evidence already available for that pair.

Second, **resource constraints** determine which of these choices the operator can afford. Joining just 200 documents with 500 claims produces 100,000 candidate pairs. If the cheapest model cannot score them all within the GPU budget, a cascade that first scores every pair is infeasible. Alternatively, the operator can present a long document once and ask whether it supports *any* of several short claims. A negative answer lets the operator skip the group at the risk of missing a match. A positive answer does not identify the matching pairs. If the plan requires checking every pair in that case, the operator must be able to pay for both the group test and those checks before it issues the test. A plan that saves work on average can therefore be infeasible under a hard budget.

Recent systems have brought compact, non-generative *decision models* (DMs) to semantic query processing ([2026-JEVDB]; [cite: UniBays]). The DMs we study ([cite: T-Decision-1]) return a distribution over a fixed set of outcomes in a single forward pass. Across the 0.8B–9B tiers, average direct judgment costs range from 9 to 55 GPU card-milliseconds in our six-task study (Appendix A). In our example, the operator can ask about one claim, test whether any claim matches, or ask the model to identify a unique match for direct confirmation. After calibration, a score can help estimate the value of returning a particular pair. It does not, on its own, tell us whether to test a group now or first inspect another pair. If the query requests at most two matches, finding one elsewhere leaves only one slot to fill and can change which action is best. This distinction between the value of an action and the value of taking it *now* raises a broader question: *What must an optimizer know to decide when to scan, group, or verify?*

Even an exact probabilistic model can leave the optimizer with a difficult planning problem. In graphical models, computing the decision-theoretic value of a set of observations is $\#\mathrm{P}$-complete even for naive Bayes models, and finding an optimal conditional observation plan is $\mathrm{NP}^{\mathrm{PP}}$-hard on discrete polytrees ([2009-OptimalVOI]). Limiting how far ahead the optimizer looks can be costly. In Bayesian active search, for any two fixed lookahead horizons, the ratio of expected discoveries under the longer horizon to those under the shorter one can be arbitrarily large ([2012-ActiveSearch]). With access to the model only through a unit-cost oracle for conditional marginal probabilities, no polynomial-time active-search policy guarantees a constant fraction of optimal expected discoveries in general ([2017-NonmyopicActiveSearch]).

What structure can a semantic operator exploit? In the document–claim join, the **query contract** specifies how many pairs may be returned and what evidence qualifies a pair. The **DM primitive** determines what the operator learns and which checks it must perform next. Suppose the query seeks as many directly confirmed matches as possible up to a quota, with no coverage requirement. A single group admits an exact existence test that requires checking every member on a positive answer. Reserving the cost of the test and all those checks tells us how many other pairs we can inspect first. When matches are independent and direct checks have equal, additive costs, an optimal policy can use that spare budget to inspect outside pairs in decreasing order of match probability, stopping if the quota fills. At the last opportunity to test, histories that leave the same number of slots open require just one comparison: test the group or continue scanning directly. If the test also reveals where matches are likely *outside* the group, that simplification can fail.

We present **DeciProbe**, a framework for adaptive physical optimization within a semantic filter or join. Given a fixed predicate and candidate set, we ask which policies can fulfill the query contract, when a more expressive plan improves the final result, and whether the available statistics suffice to select it. We make four contributions:

- **Physical plans as conditional policies.** We specify what each call costs, what evidence it supplies, and what verification it requires. A policy may branch only on information available at that point. We maximize expected result-set utility relative to a fixed reference protocol subject to budget and verification constraints on every required path.
- **Mechanism value and timing.** We distinguish the gain from allowing a group test from the gain from issuing it immediately. For a single group we give conditions under which an optimal policy can defer the test to its last affordable opportunity, and show how a change in the return quota alone can make deferral strictly necessary.
- **Information needed for plan selection.** We construct two environments with the same joint distribution of candidate matches and the same group-test behavior conditional on the group’s labels, yet opposite optimal first actions. The missing information is how the test outcome relates to matches outside the group.
- **An executable optimizer.** We check small instances with an exact finite-policy solver and use a wave-by-wave approximation for larger ones. Synthetic executions isolate decision boundaries, while frozen calibration statistics and GPU cost estimates show how batch width can change the preferred model tier.

> **【论证索引｜供正文展开】** 计算边界见 Krause & Guestrin 的 Theorem 3 / Corollary 6 和两篇 Active Search 的 Theorem 1。单组择时见 Round 2 T38–T41；相同统计下的反选见 T52.1–2。前者限定为无强制覆盖、仅返直接确认阳性、未查询组、同价可加费用和一次可选判组；后者改变组反馈与组外候选的依赖。精确求解与逐波估值的对照见 Round 6 `theory/oracle.md`。

## 2. System Overview

> **【段意与写作参考｜§2 System Overview（半页到一页，架构图 + 运行示例 + Table 1）】**
> - Figure 1 展示 DeciProbe 在单算子物理执行层的定位及内部三层（Layer 1 视图与全覆盖分区 / Layer 2 DM 多原语执行 / Layer 3 估值与在线调度）。

> **TODO（Figure 1）**：在此处插入三层执行框架图（Catalog + 查询契约 → Layer 1 视图与全覆盖分区 / Layer 2 无状态多原语 DM 执行 / Layer 3 估值、选档、选结构、录取与停止 → 冻结返回集与资源账本 + 可选抽审）。

DeciProbe sits at the single-operator physical execution layer: given a fixed semantic predicate $P$, candidate domain $\Omega$, explicit resource budgets, and an exhaustive or `LIMIT K` contract, it separates execution into three layers. **Layer 1** exposes evidence views and full-coverage partitions over $\Omega$ without discarding candidates by proxy scores; paid features remain hidden for unsampled items until their materialization balance is paid. **Layer 2** executes stateless DM requests across permitted model tiers and judgment primitives, returning probability distributions, dependency metadata, and actual usage. **Layer 3** translates each candidate action's effect on all touched items into expected marginal gain in the final result set, solves global budget shadow prices across per-partition frontiers, reserves budget and verification obligations before dispatch, updates local statistics and MAP calibration mappings wave by wave, and stops once obligations are settled and no affordable action yields positive net value.

Table 1 summarizes the composable execution granularities within DeciProbe. Throughout Sections 3–5, we contrast a *long-shared-side join* (matching one long document against multiple short candidates) with a *long-document filter* (scanning independent long texts) under both exhaustive and `LIMIT K` contracts to illustrate how granularity, tier, and quota choices interact across workloads.

**Table 1. Composable execution granularities for evaluating $N$ candidates within a single semantic filter or join operator.**

| Granularity | Primitive (Code) | Calls | Primary Trade-off |
| --- | --- | :---: | --- |
| Direct | `Noul` (S0) | $N$ | Independent tiering and upgrades; also serves as fallback verification. |
| Existence reduction | `Noul` (S1) | $g + d$ | Discards empty groups in one call; falls back to direct checks when flagged positive. |
| Unique-witness reduction | `Choice` (S2) | $g + d$ | Narrows single-match groups to one targeted confirmation; falls back on multi-match. |
| Entity scoring (opt.) | `Score` (S4) | $e + r$ | Reuses $e$ per-entity scores across pairs; only $r$ ambiguous pairs inspect raw text. |

## 3. Problem Formulation and Action Valuation

> **【段意与写作参考｜§3 怎么写好问题定义与核心公式（参照 UniBays §5.2–§5.4）】**
> - **§3.1 先定参考语义与目标函数**：像 UniBays §5.2 `Current and reference results` 一样，先一句话把参考协议（9B 逐项 $Y_i$）与优化目标 Eq. (1) 钉死，再点出配对差消去未知供给 $M^*$ 的关键性质。
> - **§3.2 用「公式 → 物理含义 → 具体算例」三步法**：Eq. (2) 后立刻分点解释首扫、有噪复核、分组共享三种动作如何被同一式统一；后续补一个 $K=1$ 的纯数字算例（就像 UniBays §5.4 的 `0.31 × 0.70 = 0.22`），读者立刻豁然开朗。

### 3.1. Reference Protocol and Utility Objective

A change of physical plan can change the answer, so we fix the reference independently of the plan being evaluated ([2026-CostAccuracy]). Each query specifies a direct judgment protocol: a model checkpoint (by default the largest local DM tier, e.g., 9B), prompt, readout, threshold, and tie rule. Fidelity to this protocol and agreement with external labels are separate evaluation questions. Let $Y_i \in \{0, 1\}$ denote the reference judgment on candidate $i$, and let $H$ denote the paid observation history visible to the optimizer. Every probability $p_i$ used for ranking or admission estimates $\Pr(Y_i = 1 \mid H)$ under this common reference. Given true-positive reward $R_{\mathrm{TP}}$, false-negative loss $L_{\mathrm{FN}}$, and false-positive loss $L_{\mathrm{FP}}$, define $A = R_{\mathrm{TP}} + L_{\mathrm{FN}}$, $F = L_{\mathrm{FP}}$, $M^* = \sum_i Y_i$, and the per-item expected gain $g(p) = A p - F(1 - p)$. For a returned set $R$ with $|R| \le K$ (taking $K = +\infty$ for exhaustive queries), the result-set utility is

$$
U(R, Y; K) = \sum_{i \in R} g(Y_i) - L_{\mathrm{FN}} \min(K, M^*). \tag{1}
$$

The optimizer chooses a policy $\pi$ to maximize $\mathbb{E}[U(R_\pi, Y; K)]$ subject to explicit caps on materialization ($B_{\mathrm{part}}$), execution ($B_{\mathrm{exec}}$), tuning ($B_{\mathrm{tune}}$), and optional post-freeze audit ($B_{\mathrm{audit}}$). Notice that when comparing two result sets on the same query, the unknown-supply term $L_{\mathrm{FN}} \min(K, M^*)$ cancels out exactly, allowing paired realized utility differences to be computed without knowing $M^*$.

### 3.2. Admission, Displacement, and One-Step Action Value

Among candidates that have obtained valid individual evidence (or a deterministic decision), the Bayes-optimal return set under current history $H$ admits up to $K$ candidates with positive expected gain $g(p_i) > 0$ in descending order. Let $V_K(H)$ denote the sum of their expected gains, and let $\mu_{-i}$ be the $K$-th largest positive expected gain excluding candidate $i$ (with $\mu_{-i} = 0$ if fewer than $K$ positive candidates exist or when $K = +\infty$). Admitting $i$ then contributes marginal value $[g(p_i) - \mu_{-i}]_+$. Accordingly, the one-step value of an action $a$ that produces observation $Z_a$ is

$$
\Delta_K(a \mid H) = \mathbb{E}\big[V_K(H, Z_a) \mid H, a\big] - V_K(H). \tag{2}
$$

Equation (2) compares the best eligible sets immediately before and after an observation. A direct judgment can make a new candidate eligible. An upgrade can change which candidate occupies the last slot. A group test alone grants no individual eligibility, so its immediate gain can be zero even when it is worth buying. To value a complete plan, we must account for the checks triggered by the observation and the alternatives still affordable afterward. In particular, $V_K$ is a hypothetical stopping value, not permission to stop with outstanding obligations.

**Example: when to test a group.** Consider five independent document–claim pairs. Three have match probability $1/2$ each. The other two, each with probability $1/4$, form a group. A direct check reveals the reference label. An exact existence test is available once, before either group member is checked. A negative test closes the group; a positive test requires both direct checks. Every call costs one unit, the budget is four, and the query may return at most two directly confirmed matches, with no coverage requirement. Since none of these policies returns a false positive, maximizing expected utility in Eq. (1) is equivalent to maximizing the expected number of returned matches.

The test and its possible follow-up cost three units, leaving room to check one outside pair first. After that check, the three remaining units suffice either to test the group or to inspect the two remaining outside pairs and one group member directly. The probability that the group is empty is $9/16$.

| First outside check | Slots left | Test the group | Continue directly | Better action |
| --- | ---: | ---: | ---: | --- |
| Match | 1 | $1-(9/16)(1/4)=55/64$ | $1-(1/4)(3/4)=52/64$ | Test |
| No match | 2 | $1/2+(9/16)\cdot 1=17/16$ | $1+1/4-1/16=19/16$ | Scan |

The entries give the expected number of **additional** matches returned. With one slot left, the test strategy fails only if the group is empty and both outside pairs fail. With two slots left, testing yields all group matches but allows further scanning only if the group is empty. Direct scanning loses one match to the quota only when all three checks succeed.

Checking one outside pair first yields a match with probability $1/2$. Choosing the better column in each row therefore gives $(1+55/64+19/16)/2=195/128$ expected matches overall. The best direct scan takes the direct column in both rows and obtains $192/128$. Testing immediately yields $187/128$: this is the test column in both rows, since even after a positive test and both required checks there is budget for one outside pair. The first outside check tells us nothing about the group. Its value for planning comes from learning whether we still need two matches or just one.

## 4. Physical Plan Space and Grouping Trade-offs

> **TODO（§4 起草要点，对应 `paper/method-narrative-draft.md` 与 `paper/优化器系统描述.md`）**：
> - **4.1 Multi-Tier Direct, Existence, and Unique-Witness Reductions**：写清 S0 (`Noul` 直接判别)、S1 (`Noul` 同档存在性约简)、S2 (`Choice` 唯一见证约简，含 `none / only_1..only_m / multi` 读出及“返回前必须同档直接确认”的规则，以及关组时保留已有成员直判)。
> - **4.2 Intra-Request Sharing and Break-Even Cost Analysis**：写出双向注意力下共享侧长度占比 $\sigma$、物理成本比 $\rho_{\mathrm{phys}}$、组大小 $k$、回退率与误关风险共同决定的成本权衡公式（仿照 UniBays Eq. 6），以及分组准入判据 $\Delta_b(s; d) > 0$。
> - **4.3 Optional Extension: Entity Scoring**：简短说明可按共同标尺比较的连接如何用 `Score` (S4) 复用实体评分，并明确它与主路径的边界。

## 5. Wave-by-Wave Adaptive Optimizer

> **TODO（§5 起草要点，可仿照 UniBays §5 画带 `①–⑩` 圈号的流程示例图）**：
> - **5.1 Evidence Views and Full-Coverage Partitions (Layer 1)**：不据代理分数删候选、保留单桶选项、付费特征对未采样候选的可见性隔离与 `B_part` 记账。
> - **5.2 Initial Exploration, Proxy Orientation, and Partition Frontiers**：初始单桶在全域剩余工作量下选档采样、同时用于录取和判断代理方向/分区选择率、构造分区计划前沿。
> - **5.3 Shadow-Priced Allocation, Local MAP Calibration, and Stopping**：分数松弛估计预算影子价格 $\lambda$、比较 $\widehat{G}_b(s) - \lambda \widehat{C}_b(s)$、预留-派发-结算、同档配对试探（受 `probe_alpha` 约束）与运行时退出（`struct_exit`）、复用执行配对与跨分数段补采锚点的局部分桶 MAP 校准、尾波护栏、核验义务结清与停止条件、可选冻结后抽审（`B_audit`）。

## 6. Evaluation

> **TODO（§6 起草要点，按 UniBays §7 的「四段式配置 + 逐条主张验证」展开）**：
> - **6.1 Experimental Setup**：Workloads（12 来源 27 谓词主负载 A + 受控负载 B + 规模负载 C）/ Systems & Configurations（`main_optimizer` 默认冻结开关 + 14 个可部署对照臂）/ Protocol & Metrics（统一 9B 参考保真度与外部人工标注双口径、来源聚簇重采样 + BH 校正）/ Environment & Cost Model（四本账分账、波次成本曲面 / 漂移压测 / 实机 GPU 核验）。
> - **6.2 Physical Plan Space & Headroom Decomposition**：先摘要引出外部前提验证（指向 Appendix A），再汇报 $U_0 / U_S / U_P$ 空间拆解（$H_{\mathrm{query}}, H_{\mathrm{part}}$）与同档分组省算/回退边界。
> - **6.3 Exhaustive vs. `LIMIT K` Valuation Ablations**：改变 $K$ 与阳性供给，关闭 $\mu$、跨档升级、分组及开启截断 DP / 多分支复核的消融。
> - **6.4 Online Adaptive Gains vs. Deployable Baselines ($U_A$)**：对比固定单档、词法排序、两阶段/交错置信带级联、试探后冻结，报告配对差、置信区间与负收益条件。
> - **6.5 Supporting Mechanisms, Regimes, and Live Serving**：MAP 校准复用与更新、留一来源迁移目录、付费视图 BGE-M3、效用下限/双约束、冻结后发证、实机 GPU 尾波保护与负收益边界分析。

## 7. Related Work

**Semantic query engines and model cascades.** LOTUS ([2025-LOTUS]) uses batched execution and proxy filtering, while ACTIS ([2026-ACTIS]) tunes two-threshold cascades with statistical guarantees. Abacus ([2026-Abacus]), Stretto ([2026-Stretto]), and CADENZA ([2026-CADENZA]) study plan search, uncertainty bounds, and intent-dependent plan spaces across operators. FDJ ([2026-FDJ]) prunes candidate pairs using structured features, JoinML ([2026-JoinML]) samples under a budget for analytical joins, and SemStats ([2026-SemStats]) estimates semantic cardinalities. JEVDB ([2026-JEVDB]) and UniBays ([cite: UniBays]) use decision models in semantic query execution. We hold the candidate domain fixed and study how the operator organizes the model calls that remain.

**Output quality and action pricing.** Kim ([2026-CostAccuracy]) relates errors in individual judgments to query outputs through lineage. For a fixed plan with additive costs and fixed output contributions, Proposition 8.2 gives sufficient conditions for two prices to decompose predicted recall and precision constraints into per-instance choices: the resulting policy must be feasible and satisfy complementary slackness. Proposition 8.4 bounds the contribution of unscored instances to certify when skipping them preserves the predicted targets. Our join example couples decisions within one operator: a single test can incur several mandatory checks, batch width changes their cost, and candidates compete for the same return slots. A budget shadow price can help rank waves, but cannot certify that a fallback is affordable or that a discrete wave is globally optimal.

**Value of information and active search.** Krause and Guestrin ([2009-OptimalVOI]) distinguish evaluating a set of observations from selecting a conditional observation plan, and give exact dynamic programs for chains. Bayesian active search maximizes the expected number of targets discovered under a labeling budget ([2012-ActiveSearch]). Jiang et al. ([2017-NonmyopicActiveSearch]) account for the remaining budget by approximating the continuation as a single batch. In our setting a group test can consume budget without identifying any returnable pair, and its outcome can commit the operator to further purchases. Our single-group analysis exploits the cost of that commitment to determine how long the choice can be deferred. The cited hardness results concern their respective observation and access models; they do not establish a complexity classification for every DM primitive or query contract.

> **TODO（§7 其余主题段）**：
> - **Group Testing and Multi-Item Screening**：对比经典等成本无噪分组检测与我们双向注意力下变成本+条件回退+有噪小模型的差异。
> - **Online Calibration and Selective Verification**：对比 PPI ([2023-PPI])、ACTIS ([2026-ACTIS]) 与在线贝叶斯校准，说明无偏锚点复用、局部分桶 MAP 校准与冻结后可选抽审的分账边界。

## 8. Conclusion

> **TODO（§8）**：一段（4–5 句）收束全文，不引入正文未出现的新主张或新数字。

---

## Appendix A. External Premise Validation: Decision Models vs. Generative LLMs

To validate local decision models as the execution substrate for semantic filters and joins, we run a paired development-set study comparing five `T-Decision-1` tiers (0.8B, 2B, 4B, 9B, and an extended 27B reference) against three execution modes of `Qwen4-35B-A3B` (single-step probability readout, low thinking, and high thinking).

**Workload and Matched-Control Protocol.** The study covers six external human-labeled tasks: four semantic filters (Movie-Positive, $n = 5{,}000$; FEVER-Supports, $n = 6{,}666$; Enron-Entity, $n = 500$; Enron-Pipeline, $n = 500$) and two semantic joins (RotoWire, $n = 2{,}367$ billed / $2{,}192$ labeled; ESCI-Exact slice, $n = 5{,}013$), aligned one-to-one by candidate key across $20{,}046$ fully billed test candidates ($19{,}871$ labeled). Every task uses a source-group-disjoint `cal`/`test` split; Platt calibrators are fit exclusively on `cal` and frozen before scoring `test`. Both model families receive identical candidates, rendered fields, and predicate semantics, and are matched on *single-step probability readout*: single-step `Qwen4-35B-A3B` (`off`) prefills the answer tag and reads the one-token `TRUE`/`FALSE` log-probability distribution, directly matching `T-Decision-1`'s single-step `Noul` readout. Each family uses its own frozen, domain-agnostic prompt protocol (`D2_famB_g5` under `oss-new256-ascii-v1` for all `T-Decision-1` tiers; the shared `e2_v1_4rules` judge template for all `Qwen4-35B-A3B` modes), because cross-family screening showed that forcing one literal template across incompatible architectures artificially degrades one side.

**Serving and Accounting Conditions.** All `T-Decision-1` tiers run on a single A800 80GB GPU ($\mathrm{TP}=1$, SGLang Triton backend) with prefix caching disabled ($0\%$ cache hit rate, as bidirectional attention cannot reuse cross-request KV prefixes) and are billed via measured per-task segment rates times full test prompt tokens. `Qwen4-35B-A3B` runs on two A800 GPUs ($\mathrm{TP}=2$) with RadixCache enabled ($31.9\%$–$32.7\%$ overall input-token hit rate; $9.0\%$–$52.5\%$ across tasks) and speculative decoding, billed by measured task-level GPU card-seconds (including repair calls for truncated thinking traces). We report four utility regimes $(R_{\mathrm{TP}}, L_{\mathrm{FP}}, L_{\mathrm{FN}})$ under Eq. (1) with $K = +\infty$: balanced $U_{\mathrm{bal}}(1,1,1)$, high-precision $U_{\mathrm{hp}}(1,5,1)$, high-recall $U_{\mathrm{hr}}(1,1,5)$, and high-true-positive $U_{\mathrm{htp}}(3,1,1)$. Statistical tests use paired clustered bootstrap ($1{,}000$ resamples by source group or entity, with Benjamini–Hochberg adjustment).

**Table 2. Six-task macro averages on external human-labeled filters and joins (20,046 billed candidates; 19,871 labeled). Uncached `T-Decision-1` models (`TP=1`) are compared against `Qwen4-35B-A3B` (`TP=2`, RadixCache and speculative decoding enabled) in both raw and `cal`-Platt calibrated modes.**

| Model | Readout / Mode | Cache | Card-ms | vs. 9B | AUC | ECE$\downarrow$ | $U_{\mathrm{bal}}$ | $U_{\mathrm{hp}}$ | $U_{\mathrm{hr}}$ | $U_{\mathrm{htp}}$ |
| --- | --- | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `T-Decision-1-0.8B` | `Noul` (raw) | 0% | 9.05 | $0.16\times$ | 0.933 | 0.068 | $+0.205$ | $+0.054$ | $+0.064$ | $+0.846$ |
| `T-Decision-1-0.8B` | `Noul` (calibrated) | 0% | 9.05 | $0.16\times$ | 0.933 | 0.020 | $+0.214$ | $+0.054$ | $+0.148$ | $+0.885$ |
| `T-Decision-1-2B` | `Noul` (raw) | 0% | 14.41 | $0.26\times$ | 0.945 | 0.063 | $+0.219$ | $+0.104$ | $+0.096$ | $+0.867$ |
| `T-Decision-1-2B` | `Noul` (calibrated) | 0% | 14.41 | $0.26\times$ | 0.945 | 0.017 | $+0.235$ | $+0.102$ | $+0.168$ | $+0.912$ |
| `T-Decision-1-4B` | `Noul` (raw) | 0% | 34.65 | $0.63\times$ | 0.946 | 0.041 | $+0.250$ | $+0.134$ | $+0.171$ | $+0.919$ |
| `T-Decision-1-4B` | `Noul` (calibrated) | 0% | 34.65 | $0.63\times$ | 0.946 | 0.016 | $+0.257$ | $+0.151$ | $+0.201$ | $+0.938$ |
| `T-Decision-1-9B` | `Noul` (raw) | 0% | 55.28 | $1.00\times$ | 0.946 | 0.040 | $+0.254$ | $+0.159$ | $+0.175$ | $+0.926$ |
| `T-Decision-1-9B` | `Noul` (calibrated) | 0% | 55.28 | $1.00\times$ | 0.946 | 0.013 | **$+0.265$** | **$+0.169$** | **$+0.212$** | **$+0.948$** |
| `T-Decision-1-27B` | `Noul` (calibrated) | 0% | 185.47 | $3.36\times$ | **0.953** | **0.010** | $+0.268$ | $+0.171$ | $+0.216$ | $+0.953$ |
| `Qwen4-35B-A3B` | 1-step prob (raw) | $\sim$32% | 78.75 | $1.42\times$ | 0.945 | 0.076 | $+0.208$ | $+0.129$ | $-0.004$ | $+0.816$ |
| `Qwen4-35B-A3B` | 1-step prob (calibrated) | $\sim$32% | 78.75 | $1.42\times$ | 0.945 | 0.013 | $+0.250$ | $+0.148$ | $+0.199$ | $+0.931$ |
| `Qwen4-35B-A3B` | Low thinking (hard) | $\sim$33% | 195.27 | $3.53\times$ | — | — | $+0.213$ | $+0.146$ | $-0.046$ | $+0.800$ |
| `Qwen4-35B-A3B` | High thinking (hard) | $\sim$33% | 266.03 | $4.81\times$ | — | — | $+0.214$ | $+0.148$ | $-0.043$ | $+0.802$ |

**Key Findings and Pool Selection.** Table 2 summarizes three main observations:

1. **Pareto dominance before and after calibration.** Even without Platt calibration, uncached 4B ($34.65$ ms) and 9B ($55.28$ ms) beat raw single-step `Qwen4-35B-A3B` ($78.75$ ms) across all four utility regimes with roughly half the calibration error ($\mathrm{ECE} = 0.040$–$0.041$ vs. $0.076$). After identical-split calibration, 9B outperforms calibrated single-step `Qwen4` at $0.70\times$ cost: it wins significantly (BH-adjusted) on 3/6 tasks (FEVER-Supports $+0.0149$, RotoWire $+0.0128$, ESCI-Exact $+0.0407$), ties with positive point estimates on 3/6 (Movie-Positive $+0.0064$, Enron-Entity $+0.0040$, Enron-Pipeline $+0.0100$), and loses on 0/6.
2. **Single-step probabilities vs. hard thinking traces.** Against high-thinking `Qwen4` ($4.81\times$ cost), calibrated 9B wins significantly on 3/6 tasks (Movie-Positive $+0.1698$, FEVER-Supports $+0.0192$, ESCI-Exact $+0.1179$) and ties on 3/6. Under recall-heavy loss ($U_{\mathrm{hr}}$), hard thinking outputs drop to $-0.043$ because discrete labels cannot lower their admission threshold for asymmetric penalties, whereas calibrated single-step DMs achieve $+0.201$–$+0.212$.
3. **Single-task nuance and 27B saturation.** At $0.44\times$ the cost of single-step `Qwen4`, calibrated 4B still leads on six-task macro mean ($+0.257$ vs. $+0.250$, winning significantly on FEVER, RotoWire, and ESCI), but trails significantly on Enron-Entity ($-0.0220$), where 9B is needed to match the LLM. Conversely, scaling from 9B to 27B adds $3.36\times$ compute for only $+0.0028$ macro $U_{\mathrm{bal}}$ (significant only on Movie-Positive, $+0.0134$), motivating our local execution pool $\{\text{0.8B}, \text{2B}, \text{4B}, \text{9B}\}$.

**Scope Boundaries.** We explicitly bound the interpretation of this premise validation: (1) all results come from development splits (the sealed confirmation holdout is untouched); (2) the external baseline covers `Qwen4-35B-A3B` ($\mathrm{TP}=2$) on these six tasks and does not establish a universal hardware advantage over same-parameter ($\mathrm{TP}=1$) causal LLMs with single-step readout or over long shared-prefix join workloads (e.g., long clinical abstracts where causal LLMs benefit from cross-request KV caching whereas bidirectional DMs must rely on intra-request grouping); and (3) although same-distribution calibration brings consistent gains here, transferring a pooled calibrator to unseen queries can still exhibit threshold drift even when ranking AUC is high, which motivates query-local MAP calibration in Layer 3.

## References

- **[2009-OptimalVOI]** Krause and Guestrin (2009). *Optimal Value of Information in Graphical Models*. JAIR 35, 557–591.
- **[2012-ActiveSearch]** Garnett et al. (2012). *Bayesian Optimal Active Search and Surveying*. ICML, 1239–1246.
- **[2017-NonmyopicActiveSearch]** Jiang et al. (2017). *Efficient Nonmyopic Active Search*. PMLR 70, 1714–1723.
- **[2023-PPI]** Angelopoulos et al. (2023). *Prediction-Powered Inference*. arXiv:2301.09633.
- **[2025-LOTUS]** Patel et al. (2025). *Semantic Operators and Their Optimization: Enabling LLM-Based Data Processing with Accuracy Guarantees in LOTUS*. PVLDB 18(11), 4171–4184.
- **[2026-Abacus]** Russo et al. (2026). *Abacus: A Cost-Based Optimizer for Semantic Operator Systems*. PVLDB 19(5), 1060–1073.
- **[2026-ACTIS]** Marchant et al. (2026). *ACTIS: Adaptive Cascade Tuning for Semantic Filters with Statistical Guarantees*. arXiv:2611.35595.
- **[2026-CADENZA]** Ha et al. (2026). *CADENZA in Action: Breaking the Monolith with Intent-Dependent Plan Spaces for Semantic Queries*. arXiv:2607.01468.
- **[2026-CostAccuracy]** Kim (2026). *When Plans Change Answers: Formalizing Cost-Accuracy Optimization for Semantic Queries*. arXiv:2610.08089.
- **[2026-FDJ]** Zeighami et al. (2026). *Featurized-Decomposition Join: Low-Cost Semantic Joins with Guarantees*. PVLDB 19(11), 3048–3061.
- **[2026-JEVDB]** Wang et al. (2026). *Prune First, Decide Fast: Scalable Semantic Query Processing with JEVDB*. arXiv:2610.02046.
- **[2026-JoinML]** Zhu et al. (2026). *Accelerating Approximate Analytical Join Queries over Unstructured Data with Statistical Guarantees*. arXiv:2603.16153.
- **[2026-SemStats]** Xu et al. (2026). *Bridging the Gap: Cardinality Estimation for Semantic Queries on Unstructured Data*. PACMMOD 4(3), Art. 147.
- **[2026-Stretto]** Sanmartino et al. (2026). *The Stretto Execution Engine for Semantic Data Systems*. arXiv:2602.04430.
- *待补入 `references/refs.bib` 的占位引用*：`[cite: UniBays]`、`[cite: T-Decision-1]`、`[cite: Palimpzest]`、`[cite: DocETL]`、`[cite: SEMA]`、`[cite: vLLM]`。
