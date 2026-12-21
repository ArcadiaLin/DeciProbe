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
  - 3.2. Admission, Displacement, and One-Step Action Value
- 4. Physical Plan Space and Grouping Trade-offs *(TODO)*
  - 4.1. Multi-Tier Direct, Existence, and Unique-Witness Reductions
  - 4.2. Intra-Request Sharing and Break-Even Cost Analysis
  - 4.3. Optional Extension: Entity Scoring
- 5. Wave-by-Wave Adaptive Optimizer *(TODO)*
  - 5.1. Evidence Views and Full-Coverage Partitions (Layer 1)
  - 5.2. Initial Exploration, Proxy Orientation, and Partition Frontiers
  - 5.3. Shadow-Priced Allocation, Local MAP Calibration, and Stopping
- 6. Evaluation *(TODO)*
  - 6.1. Experimental Setup
  - 6.2. Physical Plan Space and Headroom Decomposition ($U_0, U_S, U_P$)
  - 6.3. Exhaustive vs. `LIMIT K` Valuation Ablations
  - 6.4. Online Adaptive Gains vs. Deployable Baselines ($U_A$)
  - 6.5. Supporting Mechanisms, Live Serving, and Boundary Cases
- 7. Related Work *(in progress)*
- 8. Conclusion *(TODO)*
- Appendix A. External Premise Validation: Decision Models vs. Generative LLMs
- References

## Abstract

> **【段意与写作参考｜摘要三段式（问题本质 → 三大机制与成效 → 评测范围与结果占位）】**
> - **第 1 段（纯立问题，不提 DM）**：直扣标题的 **Semantic Uncertainty** 与 **Resource Constraints**——概率判别的精度与代价随模型、判别粒度与数据分区变化；有限预算下产生「粒度 × 模型档位 × 访问顺序」的算子内联合优化空间；`LIMIT K` 进一步通过有限输出槽位竞争耦合这些决策。
> - **第 2 段（提出 DeciProbe + 三项核心机制 + 统一成效）**：提出 **DeciProbe**，用三句短促清晰的独立句分别交代：(1) 基于非生成式 DM 原语的可组合计划空间（直判、级联、分组约简）；(2) 面向最终返回集效用与执行成本的统一边际效用估值（覆盖扫描、判组与有噪复核）；(3) 协同逐波探测、在线校准与全局预算影子价格的自适应分区控制器；末尾一句收束到全额与定额查询的效用感知执行。
> - **第 3 段（评测与结果占位）**：锚定 Main 4 冻结负载（12 来源 27 谓词），预留实测提升、参考保真度、外部人工标注质量与适用边界占位。

Semantic filters and joins rely on probabilistic judgments whose accuracy and cost vary across models, judgment granularities, and data partitions. Under limited computational budgets, semantic uncertainty creates opportunities for jointly optimizing judgment granularity, model tier, and data access order within individual operators. Result quotas (`LIMIT K`) further couple these decisions through competition among candidates for limited output slots.

We present **DeciProbe**, an adaptive physical optimizer for semantic filters and joins. DeciProbe integrates three key mechanisms. (1) A composable physical plan space leverages the judgment primitives of non-generative decision models (`Noul`, `Choice`, and `Score`) to support multi-tier direct judgments, cascades, and grouped reductions. (2) A unified marginal-utility formulation weighs the expected contributions of scans, group tests, and noisy judgment upgrades to final result-set utility against their execution costs. (3) An adaptive partition controller coordinates wave-based probing, online calibration, and global budget shadow pricing to allocate resources across partitions. Together, these mechanisms enable utility-aware execution for both exhaustive and quota-bounded queries.

Across 27 filter and join predicates from 12 external sources, DeciProbe **[TODO: quantitative results, reference fidelity, external-label quality, and applicability boundaries]**.

## 1. Introduction

> **【写作定位｜从单算子物理执行层切入，逐步围绕 Semantic Uncertainty 与 Resource Constraints 展开】**
> 我们在语义数据库四层栈中的位置非常聚焦（等价于关系数据库里的 Hash Join / Adaptive Index Scan / Morsel-Driven Execution）：
> ```
> [应用/程序层]     Palimpzest / LOTUS / DocETL（声明式多算子流水线）
>        │
> [跨算子规划层]    Abacus（编译期跨算子预算分配）、UniBays（关系骨架约简、跨查询索引、全局布尔溯源）
>        ▼
> [单算子物理执行层] ◀── DeciProbe 的位置（给定单个谓词 P 与候选域 Ω，把算子内部执行做到极致）
>        ▼
> [模型推理层]      T-Decision-1 (0.8B / 2B / 4B / 9B) + GPU 批处理后端
> ```
> 当前先重点打磨 **第 1 段起手式**，再逐段往后推；**贡献列表暂不锁死**，等引言主线围绕 **Semantic Uncertainty（语义不确定性）** 与 **Resource Constraints（资源约束）** 写透后再提炼定稿。

Semantic operators introduce a new class of computation into database systems, where predicate evaluation relies on probabilistic decisions from language models rather than deterministic relational operations. Recent semantic database stacks have advanced rapidly at the upper layers: declarative frameworks such as LOTUS ([2025-LOTUS]), Palimpzest ([cite: Palimpzest]), DocETL ([cite: DocETL]), and SEMA ([cite: SEMA]) expose semantic filters ($\sigma_{\text{sem}}$) and joins ($\bowtie_{\text{sem}}$) inside analytical pipelines, while cross-operator planners such as Abacus ([2026-Abacus]), Stretto ([2026-Stretto]), CADENZA ([2026-CADENZA]), and UniBays ([cite: UniBays]) coordinate relational candidate reduction, cross-query semantic indexes, and global budget or quality allocation across multi-operator queries ([2026-CostAccuracy]). Yet much as classical relational performance rests not only on join ordering but also on carefully engineered physical operators (e.g., hash joins and adaptive index scans), once an upstream planner fixes a single semantic predicate $P$ and its candidate domain $\Omega$, the *intra-operator physical execution layer* remains largely tied to fixed, per-item model-inference strategies.

> **【段意与写作参考｜第 1 段：开篇即立“概率语义算子 + 四层栈定位”】**
> - 直接采用你写的开篇句（去掉泛泛的“LLM 浪潮”），2 句话完成上两层（声明式流水线 + 跨算子规划）的定位，再用关系数据库物理算子类比切入**单算子物理执行层**。
> - 这一段同时把 DeciProbe 与 LOTUS/Abacus/UniBays 放进正交互补的层次里，避免审稿人误以为我们在重复造跨算子规划器。

Within a single semantic filter or join, however, physical execution faces an acute compute and budget wall. Filtering $n$ product descriptions for stated usage restrictions requires $n$ judgments, whereas joining $m$ search queries with $n$ products exposes up to $mn$ candidate pairs in which the same query or document text is repeatedly re-encoded—often exceeding an explicit compute budget before even the cheapest full scan can complete. Prior single-operator accelerations explore concurrent serving batching ([2025-LOTUS]; [cite: vLLM]), fixed two-threshold model cascades ([2025-LOTUS]; [2026-Abacus]; [2026-ACTIS]), structured feature decomposition and cardinality estimation ([2026-FDJ]; [2026-SemStats]), and budgeted analytical sampling ([2026-JoinML]). Yet these methods either assume generative LLMs whose per-call compute and miscalibration limit throughput, assume enough budget to pre-score the entire domain with a cheap proxy before escalating, or bind filters and joins rigidly to per-item binary evaluation—decoupling model selection from data access order, hard compute caps, and finite result quotas (`LIMIT K`).

> **【段意与写作参考｜第 2 段：单算子内的成本/预算墙 + 已有单算子方法归类 + Yet 收口】**
> - 把问题牢牢聚焦在单个 Filter ($n$) 与 Join ($mn$) 的执行规模和显式资源上限上；一句话归类已有单算子方法，用 `Yet` 点出它们对全表可扫、固定逐项二元粒度与无名额约束的隐含假设。

A promising foundation for rethinking this physical execution layer is the emergence of compact, non-generative *decision models* (DMs) ([2026-JEVDB]; [cite: UniBays, T-Decision-1]). Replacing autoregressive decoding with single-pass typed inference, a DM natively emits probability distributions over three judgment primitives—binary decisions (`Noul`), categorical choices (`Choice`), and ordinal scoring (`Score`)—zero-shot without per-predicate proxy training. In a controlled premise check across six external human-labeled filter and join tasks (20,046 candidates; Appendix A)—holding candidates, rendered fields, and predicate semantics fixed while matching single-step probability readout, frozen domain-agnostic prompt protocols per model family, and identical-split calibration—uncached `T-Decision-1` models (0.8B–9B) form a stronger cost–utility Pareto frontier than `Qwen4-35B-A3B` under both single-step readout and thinking modes, even with RadixCache prefix caching and speculative decoding enabled for the LLM. Both 4B and 9B outperform the single-step LLM on six-task macro mean with or without Platt calibration, and calibrated 9B wins significantly on 3/6 tasks, ties on 3/6, and loses on none (0/6) at $0.70\times$ the cost of single-step and $0.21\times$ that of high-thinking LLM execution. This premise check is scoped to these six external tasks and `Qwen4-35B-A3B`; we do not extrapolate it as a universal hardware advantage over same-parameter causal LLMs or long shared-prefix workloads. Crucially, even existing DM-based systems ([2026-JEVDB]; [cite: UniBays]) treat `Noul`, `Choice`, and `Score` as fixed one-to-one mappings from logical operators (binding filters and joins strictly to per-item `Noul`). Instead, exposing these primitives as composable physical building blocks for the same Boolean predicate unlocks a richer execution space: in the query–product join above, candidates sharing one query can be tested together via a `Noul` existence check (discarding an empty group in one call) or a `Choice` unique-witness check ("none," "only item $i$," or "multiple," reducing many non-empty groups to one targeted confirmation), turning $N$ direct calls into $g + d$ group and verification calls, while `Score` optionally enables reusable per-entity ratings for shared-scale joins.

> **【段意与写作参考｜第 3 段：引入 DM 底座 + 外部前提验证 + 多原语组合空间】**
> - 先用 Appendix A 实证稳住本地多档 DM 底座（严守范围边界），再用 `Crucially, even existing DM-based systems...` 翻开核心观察：同一布尔谓词不必锁死在逐项 `Noul` 上，可以用 `Noul`/`Choice` 改变判别单位（$N \to g+d$）。

Yet richer primitives and multiple DM tiers alone do not guarantee higher query utility; physical execution must jointly navigate **semantic uncertainty** and **resource constraints** across three coupled trade-offs. *First, intra-request text sharing and uncertain fallback behavior couple decision granularity with model tier.* Under bidirectional-attention DMs ([cite: T-Decision-1]), cross-request KV prefix caching does not apply, so grouping pairs that share a long anchor (e.g., one long clinical abstract joined against short reaction terms) amortizes encoding of the shared text within a single forward pass, whereas filtering long independent emails still encodes every document in full. Moreover, a small tier that performs well on direct judgments may frequently trigger false-positive group flags—paying group-test overhead only to fall back to item-level checks—while a false group closure misses multiple matches at once. *Second, resource caps and result quotas (`LIMIT K`) reshape marginal action value and candidate competition.* An exhaustive query ($K = \infty$) balances skipping sparse regions against missed matches under a fixed budget, whereas a `LIMIT K` query returns at most $K$ items: once full, inspecting a new candidate or upgrading a noisy judgment pays off only if it can displace the current $K$-th item, and a group with multiple matches can claim at most the remaining slots. *Third, per-partition selectivity, proxy orientation, and probability calibration are uncertain prior to execution.* The same lexical similarity feature can correlate positively with one predicate (e.g., supporting evidence) and negatively with its complement (e.g., refuting evidence), and pooled offline calibrators can suffer threshold drift on unseen queries. Realizing net gains therefore requires adapting scan order, granularity, model tier, and calibration online strictly from paid observations.

> **【段意与写作参考｜第 4 段：核心挑战转折——直扣 Semantic Uncertainty 与 Resource Constraints】**
> - 把三条权衡直接拧紧到标题的两个核心词：**Semantic Uncertainty**（回退/误关不确定性、有噪跨档复核、未知分区选择率/代理反转/校准漂移）与 **Resource Constraints**（硬预算上限、双向注意力下共享文本成本、全额与 `LIMIT K` 名额竞争）。

> **【待定｜第 5 段：提出 DeciProbe 与贡献列表】**
> 暂不锁死贡献条目的切分方式；等第 1–4 段的逻辑、语气与重点磨合完毕，再紧扣 **Semantic Uncertainty** 与 **Resource Constraints** 的核心考量来提炼最终的 3–4 条贡献。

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

Each query fixes a direct reference judgment protocol (defaulting to the largest local DM tier, e.g., 9B) with fixed prompt, readout, and decision threshold. Let $Y_i \in \{0, 1\}$ denote the reference judgment on candidate $i$, and let $H$ denote the paid observation history visible to the optimizer. Every probability $p_i$ used for ranking or admission estimates $\Pr(Y_i = 1 \mid H)$ under this common reference. Given true-positive reward $R_{\mathrm{TP}}$, false-negative loss $L_{\mathrm{FN}}$, and false-positive loss $L_{\mathrm{FP}}$, define $A = R_{\mathrm{TP}} + L_{\mathrm{FN}}$, $F = L_{\mathrm{FP}}$, $M^* = \sum_i Y_i$, and the per-item expected gain $g(p) = A p - F(1 - p)$. For a returned set $R$ with $|R| \le K$ (taking $K = +\infty$ for exhaustive queries), the result-set utility is

$$
U(R, Y; K) = \sum_{i \in R} g(Y_i) - L_{\mathrm{FN}} \min(K, M^*). \tag{1}
$$

The optimizer chooses a policy $\pi$ to maximize $\mathbb{E}[U(R_\pi, Y; K)]$ subject to explicit caps on materialization ($B_{\mathrm{part}}$), execution ($B_{\mathrm{exec}}$), tuning ($B_{\mathrm{tune}}$), and optional post-freeze audit ($B_{\mathrm{audit}}$). Notice that when comparing two result sets on the same query, the unknown-supply term $L_{\mathrm{FN}} \min(K, M^*)$ cancels out exactly, allowing paired realized utility differences to be computed without knowing $M^*$.

### 3.2. Admission, Displacement, and One-Step Action Value

Among candidates that have obtained valid individual evidence (or a deterministic decision), the Bayes-optimal return set under current history $H$ admits up to $K$ candidates with positive expected gain $g(p_i) > 0$ in descending order. Let $V_K(H)$ denote the sum of their expected gains, and let $\mu_{-i}$ be the $K$-th largest positive expected gain excluding candidate $i$ (with $\mu_{-i} = 0$ if fewer than $K$ positive candidates exist or when $K = +\infty$). Admitting $i$ then contributes marginal value $[g(p_i) - \mu_{-i}]_+$. Accordingly, the one-step value of an action $a$ that produces observation $Z_a$ is

$$
\Delta_K(a \mid H) = \mathbb{E}\big[V_K(H, Z_a) \mid H, a\big] - V_K(H). \tag{2}
$$

Equation (2) unifies three distinct operations. First, an initial judgment grants a candidate admission eligibility. Second, upgrading an already judged candidate to a higher tier accounts for both error correction and potential error introduction via cross-tier transition probabilities. Third, for a grouped observation covering multiple candidates, re-selecting the top $K$ jointly prevents double-counting a single remaining slot when $K$ is small.

> **TODO（§3.2 算例）**：在此补一个带具体数字的小算例（仿照 UniBays §5.4），例如 $K=1$ 时满额前后同一复核动作和同一分组动作的 $\Delta_K$ 对比，以及带效用下限 / 双约束扩展契约的说明。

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

**Semantic Query Engines and Model Cascades.** Recent semantic database engines optimize expensive model inference through batched execution and proxy filtering in LOTUS ([2025-LOTUS]), cost-based Pareto plan search in Abacus ([2026-Abacus]), end-to-end uncertainty bounds in Stretto ([2026-Stretto]), intent-dependent DAG routing in CADENZA ([2026-CADENZA]), and adaptive two-threshold cascade tuning with statistical guarantees in ACTIS ([2026-ACTIS]). For semantic joins specifically, FDJ ([2026-FDJ]) extracts structured features to prune candidate pairs, JoinML ([2026-JoinML]) applies budgeted sampling for analytical joins, SemStats ([2026-SemStats]) estimates semantic cardinalities, and JEVDB ([2026-JEVDB]) / UniBays ([cite: UniBays]) combine non-generative decision models with relational reduction, reusable proposition indexes, and global lineage optimization ([2026-CostAccuracy]). In contrast, DeciProbe operates at the orthogonal *intra-operator physical execution layer*: holding the logical predicate and candidate domain fixed, it composes multi-tier DM primitives into direct, cascaded, and cost-gated grouped plans and dynamically controls access order, granularity, and tier under explicit budgets and unified exhaustive/`LIMIT K` utility.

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
