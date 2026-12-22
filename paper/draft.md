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

> **【段意与写作参考｜摘要三段式（问题本质 → 三大机制 → 核心量化结果）】**
> - **第 1 段（纯立问题，不提 DM，不提 `LIMIT K`）**：直扣 **Semantic Uncertainty** 与 **Resource Constraints**——概率判别的精度与代价随模型、判别粒度与数据分区变化；紧预算下无法完成廉价全扫，从而在单个算子内部形成「模型档位 × 判别粒度 × 访问顺序 × 在线复核」的联合优化空间。
> - **第 2 段（提出 DeciProbe + 三大核心机制，不罗列三个原语名）**：(1) 基于非生成式概率决策模型的可组合计划空间（多档直判、自适应级联与成本门控的分组约简）；(2) 基于原生校准概率的统一解析边际效用估值（同一货币下权衡首扫、有噪跨档复核与判组的期望效用和成本）；(3) 协同逐波探测、方向识别、查询内局部校准与全局预算影子价格的自适应分区控制器。
> - **第 3 段（量化结果｜只回答三个问题，只留三个核心数字：`20.6%` / `37.6%` / `10.4%`）**：
>   - **三问原则**（一句一问，不把实验章节的全部数字塞进摘要）：
>     1. *自适应优化是否有效？* → 全部 6 档 GPU 预算上优于 13 种固定及级联逐项基线；
>     2. *究竟能节省多少资源？* → 对比按谓词、按预算校准预选的强逐项方案，同效用最高节省 **20.6%** 估算 GPU 时间；
>     3. *资源紧张时表现如何？* → 同等预算下直接判断覆盖率提升 **37.6%**、参考召回率提升 **10.4%**（并保留外部人工标签上同样观察到效用提升的可信度锚点）。
>   - **三个记忆数字构成完整叙事**：`20.6%`（计算成本）→ `37.6%`（执行覆盖）→ `10.4%`（查询质量）。若后续消融实验出现更有力结果，采用**替换**而非继续追加。
>   - **下沉到 §6 正文的详细指标与边界**（不塞摘要）：未引入效用定义前难直观理解的 `0.312 → 0.373`、`+0.269 to +0.673`、`+0.094 / +0.072`，与相对增幅重复的原始覆盖/召回值（`23.4% → 32.2%`、`48.5% → 53.6%`），跨来源胜率（`9/12` 来源、`21/27` 题 @ `0.15×`），预算曲线 AUC（线性 `+2.8%` / 对数 `+4.8%`），以及单格 BH-FDR 检验、CPU 调度开销与 `LIMIT K` 边界分析。
>   - **范围与严谨性备忘**：摘要不提 `for exhaustive queries`（查询范围在 §3 Problem Formulation 明确）；覆盖率、召回率与等效用省卡时均具备真实零点，使用相对百分比完全严谨（不对 `u ∈ (-∞, +1]` 写相对百分比）。

Semantic filters and joins rely on probabilistic judgments whose accuracy and cost vary across models, evaluation granularities, and data partitions. Under explicit compute budgets—where even a cheap full scan is often infeasible—this semantic uncertainty creates a coupled intra-operator optimization problem over model tier, judgment granularity, data access order, and selective verification.

We present **DeciProbe**, an adaptive physical optimizer for budget-constrained semantic filters and joins. DeciProbe integrates three mechanisms built on compact, probability-emitting decision models. (1) A composable physical plan space combines multi-tier direct judgments, adaptive cascades, and cost-gated grouped reductions without binding Boolean predicates to fixed per-item execution. (2) A unified, closed-form marginal-utility formulation leverages native calibrated probabilities to weigh the expected result-set value of scans, noisy cross-tier upgrades, and group tests directly against execution cost. (3) A wave-by-wave adaptive partition controller coordinates online exploration, proxy-direction detection, query-local MAP calibration, and global budget shadow pricing across per-partition plan frontiers.

Across 27 filter and join predicates from 12 sources, cost-surface replay shows that DeciProbe outperforms all 13 fixed and cascaded pointwise baselines in mean 9B-reference utility across six GPU-time budgets. Against pointwise plans selected through per-predicate, per-budget calibration, DeciProbe saves up to 20.6% in estimated GPU time at matched utility. Under tight budgets, DeciProbe increases direct judgment coverage by 37.6% and reference recall by 10.4% at matched spend, with utility gains also observed against external human labels. **[TODO: refine iso-utility / AUC / ablation headline once pending runs complete.]**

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
> **【引言五段式节奏（聚焦紧预算全额查询；剔除 `LIMIT K` 主张；突出概率驱动的解析规划）】**
> 1. **第 1 段（快速点题）**：语义算子被引入数据库后，已有研究在流水线、跨算子规划、级联/特征剪枝/抽样等方向做了大量优化；但在物理执行层，Filter 与 Join 仍大多锁死在逐项二元判断上。与确定性关系算子不同，它们的物理执行受**语义不确定性**与**资源约束**两大因素共同支配。
> 2. **第 2 段（因素一：Semantic Uncertainty）**：独立展开语义不确定性（跨档/跨粒度判别噪声、未知分区选择率、代理方向反转、离线校准漂移），说明它本身就打开了模型档位、判别粒度、分区与方向选择、在线校准与复核的优化空间。
> 3. **第 3 段（因素二：Resource Constraints）**：独立展开资源约束——用「µs 关系谓词 vs. 数十 ms–秒神经判别」落脚到 **`per-operator scalability wall`**，说明在显式 GPU 预算下廉价全表预打分往往不可行，必须联合决定查哪些分区、用哪档模型/粒度、何时升级、跳过什么。
> 4. **第 4 段（引出 Decision Model 底座 + 概率驱动的解析规划）**：DM 的原生概率输出 + 低成本 + 结构化原语恰好契合上述两股力量——**直接基于校准概率做闭式边际效用-成本规划**（取代启发式置信带阈值或昂贵的试错/蒙特卡洛搜索），并在满足成本门控条件时组合分组约简原语（同时保留 `Score` 作为面向程度谓词的可扩展抽象）。
> 5. **第 5 段（提出 DeciProbe 与四条贡献）**：紧扣紧预算全额查询下的 **Semantic Uncertainty** 与 **Resource Constraints**，严格匹配 Main 4 已冻结实证，并诚实预告边界分析（含 `LIMIT K` 为何表现不同）。

Semantic operators introduce natural-language predicate evaluation over unstructured text into database systems, enabling SQL-like analytical queries to filter documents ($\sigma_{\text{sem}}$) and join text collections ($\bowtie_{\text{sem}}$) using learned language models ([2025-LOTUS]; [cite: Palimpzest, DocETL, SEMA]). Recent work has rapidly advanced semantic query processing through cross-operator plan optimization and global quality control ([2026-Abacus]; [2026-Stretto]; [2026-CADENZA]; [2026-CostAccuracy]; [cite: UniBays]), as well as operator-level batching, two-threshold cascades, feature pruning, cardinality estimation, and analytical sampling ([2025-LOTUS]; [2026-ACTIS]; [2026-FDJ]; [2026-SemStats]; [2026-JoinML]). Yet at the physical execution level, semantic filters and joins remain largely bound to fixed per-item binary judgments. *Unlike* deterministic relational operators—where a predicate's truth value is exact and invariant to how tuples are processed—physical execution of a semantic filter or join is governed by two distinct forces, **semantic uncertainty** and **resource constraints**, that together open a rich intra-operator optimization space.

> **【段意与写作参考｜第 1 段：3–4 句快速点题，直指 per-item 瓶颈与两大驱动力】**
> - 参照 UniBays 的节奏，用 2 句简洁归拢现有文献，第 3 句直接切到物理执行层仍停留在 per-item binary judgment 的现实，第 4 句用 `Unlike` 引出 **semantic uncertainty** 与 **resource constraints** 两个独立但互补的核心因素。

First, **semantic uncertainty** fundamentally alters what a physical operator must decide. Learned predicates yield noisy, probabilistic judgments whose accuracy and error structure vary across model tiers and evaluation granularities; candidate partitions exhibit unknown selectivities; lexical or embedding proxies used to order candidates can even flip orientation across predicates (e.g., high overlap predicting support for one predicate but refutation for its complement); and offline calibrators often suffer threshold drift on unseen queries. Because truth values are uncertain rather than exact, evaluating every candidate uniformly is suboptimal: an operator can choose *which model tier* to trust in each region, *what judgment granularity* balances call reduction against fallback verification and false-closure risk, *which partitions and scan direction* to prioritize, and *when to calibrate or escalate* uncertain judgments from query-local observations.

> **【段意与写作参考｜第 2 段：单独讲透 Semantic Uncertainty 带来的优化空间】**
> - 纯粹从「概率与不确定性」出发：模型噪声、未知分区选择率、代理反转、校准漂移 → 打开档位、粒度、顺序/方向、在线校准与复核四个自由度。

Second, **resource constraints** impose an independent axis that both restricts feasible plans and reshapes the value of each judgment. While relational predicates run in nanoseconds to microseconds, neural predicate evaluation—taking tens of milliseconds of GPU time per judgment even with compact models, and hundreds of milliseconds to seconds with generative LLMs—creates a severe *per-operator scalability wall*. Filtering tens of thousands of documents or joining even a few hundred anchor texts against hundreds of candidates exposes tens of thousands of pairs (repeatedly re-encoding shared text), exhausting explicit compute budgets before even the cheapest full scan can finish. This rules out static cascades that assume full-domain pre-scoring before escalation and forces the operator to decide *what to inspect*, *how much compute to spend on verification*, and *what to skip* under hard caps. Together with semantic uncertainty, explicit budgets turn single-operator execution into a coupled optimization problem over **model tier**, **judgment granularity**, **data access order**, and **selective escalation**.

> **【段意与写作参考｜第 3 段：单独讲透 Resource Constraints，用“时间尺度鸿沟 + per-operator scalability wall”落脚】**
> - 已剔除 `LIMIT K` 主张，全部笔墨聚焦在紧算力预算下的全额过滤/连接：为什么全表廉价预打分往往不可行，以及硬预算如何与语义不确定性耦合出「档位 × 粒度 × 访问顺序 × 选择性升级」四维联合优化。

Compact, non-generative *decision models* (DMs) ([2026-JEVDB]; [cite: UniBays, T-Decision-1]) provide a natural execution substrate for addressing both forces simultaneously. Executing typed judgments in a single bidirectional forward pass across multiple tiers (e.g., 0.8B–9B), DMs natively emit probability distributions over structured decision primitives at low per-call cost: in a controlled premise check on six external human-labeled tasks (Appendix A), uncached `T-Decision-1` tiers run at $9$–$55$ card-ms per judgment (a $\sim 6\times$ intra-pool cost spread) and form a stronger cost–utility frontier than `Qwen4-35B-A3B` under both single-step and thinking modes (scoped to these tasks and baseline). Crucially, these properties serve both halves of our problem. Native probability outputs let the optimizer *measure and propagate semantic uncertainty analytically*—valuing initial scans, adaptive cascades, noisy cross-tier upgrades, and online calibration in closed form via expected utility per unit cost, rather than relying on hand-tuned threshold heuristics or expensive trial-and-error search over plan combinations. At the same time, low-cost typed primitives make *execution cost and structure explicitly plannable*: because each DM call remains orders of magnitude slower than a relational predicate and bidirectional attention precludes cross-request KV prefix caching, composing binary existence checks and categorical unique-witness checks alongside per-item judgments (rather than locking filters and joins statically to per-item binary calls as in [2026-JEVDB] and [cite: UniBays]) lets an optimizer selectively amortize shared text when group savings outweigh fallback and false-closure risks, while ordinal scoring extends the same abstraction to degree predicates.

> **【段意与写作参考｜第 4 段：Decision Model 作为自然桥梁（解析概率规划 + 可规划的结构原语）】**
> - 落入实测锚点（`9–55 card-ms`、`~6×` 池内档位价差，指向 Appendix A 并保留范围限定）。
> - **核心强化点**：明确点出 DM 原生概率使系统能做 **闭式解析边际效用-成本规划（analytical expected utility per unit cost）**，避免手工阈值启发式或昂贵的试错/采样搜索；同时把分组约简准确定位为“满足省算与低回退门控时按需启用”，把 `Score` 优雅定位为“同一抽象对程度谓词的自然扩展”。

In this paper, we present **DeciProbe**, an adaptive physical optimizer that maximizes expected final-result utility against a query-specified direct reference protocol (defaulting to the largest local DM tier) under explicit GPU-time budgets, while evaluating fidelity to the reference and external human-label quality separately per task. Specifically, we make four contributions:

- **Unified Probabilistic Action Valuation (§3).** Leveraging calibrated DM probabilities, we formulate first-time evidence acquisition, noisy cross-tier upgrades (accounting for both error correction and error introduction), adaptive cascades, and cost-gated group screening in a single closed-form marginal-utility-per-cost framework.
- **Composable Multi-Tier and Structural Plan Space (§4).** We unify multi-tier direct judgments, adaptive cascades, and same-tier existence or unique-witness reductions over non-generative DMs, derive break-even conditions under bidirectional intra-request text sharing and fallback risk, and demonstrate the generality of this primitive abstraction with an optional entity-scoring extension for degree predicates.
- **Wave-by-Wave Adaptive Partition Optimizer (§5).** Operating strictly on full-coverage partitions and paid observations, DeciProbe combines adaptive initial probing, online proxy-direction detection, query-local MAP calibration from reused execution pairs, per-partition upper convex frontiers, and global budget shadow pricing with pre-dispatch reservation and obligation tracking.
- **Comprehensive Evaluation and Applicability Boundaries (§6).** Across 27 external filter and join predicates from 12 sources, DeciProbe delivers consistent gains across all six GPU-time budget levels—outperforming every single fixed or cascaded pointwise baseline by +0.269 to +0.673 in mean normalized 9B-reference utility, and improving mean utility over per-task calibration-selected pointwise plans from 0.312 to 0.373 (benefiting 9 of 12 sources; under the three tightest budgets, evaluating 37.6% more candidates directly and raising reference recall by 10.4% with +0.094 reference / +0.072 external utility gains). Alongside **[TODO: pending ablations, iso-utility/AUC curves, and headroom decomposition]**, we transparently characterize statistical heterogeneity, scheduling overhead, selective grouping frequency, and boundary regimes—including why quota-bounded (`LIMIT K`) queries behave differently under early stopping.

> **【段意与写作参考｜第 5 段：提出 DeciProbe 与四条紧扣主线的贡献】**
> - 每条贡献严格对应后文一节（§3 / §4 / §5 / §6），完全不再主打 `LIMIT K`，把 `LIMIT K` 作为 §6.5 的诚实边界与负结果分析；把 `Score` 准确放进 §4.3 的程度谓词补充扩展；数字严格对齐 [docs/experiments/main4/README.md](docs/experiments/main4/README.md)。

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
