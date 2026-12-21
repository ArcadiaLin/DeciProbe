Title: Beyond Per-Item Judgments: Adaptive Physical Optimization under Semantic Uncertainty and Resource Constraints
System: Fulcrum (provisional)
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

Semantic filters and joins evaluate natural-language predicates over unstructured text, where exhaustive pair-level evaluation scales poorly in both compute and latency. Recent non-generative decision models (DMs) execute three typed judgment primitives in a single forward pass at a fraction of generative LLM cost: binary decisions (`Noul`), categorical choices (`Choice`), and ordinal scoring (`Score`). Rather than serving only fixed one-to-one operator mappings, these primitives can be composed into alternative physical execution strategies for the same Boolean predicate, forming a much richer algorithmic plan space. While existing semantic query engines largely bind filters and joins to a fixed per-item binary granularity and optimize fixed cascades or exhaustive scans in isolation, this space enables joint optimization of judgment granularity, model tier, access order, and result quotas within a single operator.

We present Fulcrum, an adaptive physical optimizer for single-operator semantic filters and joins under explicit resource budgets. By combining (1) a cost-gated, multi-tier plan space over direct judgments, cascades, and same-tier existence or unique-witness reductions, (2) a unified marginal-utility formulation that prices scans, group tests, and noisy upgrades against final result-set value, and (3) a wave-by-wave partition controller driven by paid observations, local MAP calibration, and global budget shadow prices, Fulcrum achieves stronger cost–utility trade-offs on exhaustive queries and slot-aware, higher-utility execution on quota-bounded (`LIMIT K`) queries. Evaluated across 27 filter and join predicates from 12 external sources against deployable fixed-tier, lexical, cascade, and probe-then-freeze baselines, Fulcrum achieves **[TODO: 冻结正式实验后填入代表性定量提升、相对参考协议保真度、外部人工标注质量与适用边界]**.

## 1. Introduction

Semantic queries allow users to express analytical conditions over unstructured data in natural language. For example, an analyst may filter a product catalog for items whose descriptions explicitly state usage restrictions (a *semantic filter*), or join a table of search queries with products to find pairs that fully satisfy the search intent (a *semantic join*). Although each query evaluates a single semantic predicate, their execution scales differ sharply: filtering $n$ products requires $n$ item judgments, whereas joining $m$ queries against $n$ products may expose $mn$ candidate pairs in which the same query text and product descriptions are repeatedly re-encoded. Recent semantic database systems—such as LOTUS ([2025-LOTUS]), Abacus ([2026-Abacus]), Stretto ([2026-Stretto]), and CADENZA ([2026-CADENZA])—treat these operations as first-class operators with multiple physical implementations and optimize execution under accuracy or cost constraints.

A promising execution substrate for such operators is the emergence of compact, non-generative *decision models* (DMs) ([2026-JEVDB]; [cite: UniBays, T-Decision-1]). Because semantic filters and joins ultimately answer discrete questions rather than generating free-form prose, a DM natively emits a probability distribution over binary propositions (`Noul`), mutually exclusive options (`Choice`), or ordinal ratings (`Score`) in a single forward pass. In a controlled premise check across six external human-labeled filter and join tasks (20,046 candidates; Appendix A)—holding candidates, rendered fields, and predicate semantics fixed while matching single-step probability readout, frozen domain-agnostic prompt protocols per model family, and identical-split calibration—uncached `T-Decision-1` models (0.8B–9B) form a stronger cost–utility Pareto frontier than `Qwen4-35B-A3B` under both single-step readout and thinking modes, even with RadixCache prefix caching and speculative decoding enabled for the LLM. Both 4B and 9B outperform the single-step LLM on six-task macro mean with or without Platt calibration, and calibrated 9B wins significantly on 3/6 tasks, ties on 3/6, and loses on none (0/6) at $0.70\times$ the cost of single-step and $0.21\times$ that of high-thinking LLM execution. This premise check is scoped to these six external tasks and `Qwen4-35B-A3B`; we do not extrapolate it as a universal hardware advantage over same-parameter causal LLMs or long shared-prefix workloads. Prior systems accelerate semantic queries via model cascades ([2025-LOTUS]; [2026-ACTIS]), feature-based pair decomposition ([2026-FDJ]), and cross-operator global planning over Boolean lineage ([2026-CostAccuracy]; [cite: UniBays]). Yet even DM-based engines ([2026-JEVDB]; [cite: UniBays]) map logical operators one-to-one onto fixed primitives—binding filters and joins to per-item binary judgments—leaving the intra-operator multi-primitive plan space unexplored and decoupling model selection from access order and result quotas.

In this paper, we focus on the physical plan space *within* a single semantic filter or join operator. Even when the budget is too tight for the cheapest model to scan the entire candidate domain, an optimizer still controls three coupled choices: which candidates to inspect first, how many candidates to judge per model call, and which model tier to invoke. In the query–product join above, candidates sharing the same search query can be grouped into a single `Noul` call that first tests whether *at least one* product matches (existence reduction), discarding an empty group in one step. Alternatively, a `Choice` call can distinguish among "no match," "only item $i$ matches," and "multiple matches" (unique-witness reduction), reducing many non-empty groups to a single targeted confirmation. Across $N$ candidates, judging $g$ groups and directly verifying $d$ items changes the call count from $N$ to $g + d$.

Yet neither multi-tier DMs nor grouped reductions automatically improve query utility; three fundamental trade-offs govern whether a plan succeeds. *First, intra-request text sharing and fallback behavior couple structure with model tier.* Under bidirectional-attention DMs ([cite: T-Decision-1]), grouping pairs that share a long anchor (e.g., one long clinical abstract joined against short reaction terms) amortizes encoding of the shared text within a single forward pass, whereas filtering long independent emails still requires reading every document in full. Moreover, a small model that performs well on direct judgments may frequently trigger false-positive group flags, paying the group-test overhead only to fall back to item-level checks; a larger tier costs more per call yet can avoid cascading fallbacks, while false group closures miss multiple matches at once. *Second, result quotas (`LIMIT K`) change both action value and candidate competition.* An exhaustive query ($K = \infty$) weighs skipping a sparse region against missed matches, whereas a `LIMIT K` query needs at most $K$ matches: once the result set fills, the value of checking a new candidate or upgrading a noisy item depends on whether it can displace the current $K$-th item, and a group containing multiple matches can fill at most the remaining slots. *Third, selectivity and proxy orientation are unknown before execution.* The same lexical similarity feature can correlate positively with one predicate (e.g., supporting evidence) and negatively with its opposite (e.g., refuting evidence), so scan direction and per-partition plans must adapt from paid query-local observations rather than fixed priors alone.

> **TODO（引言锚点）**：确认正式数据集与可公开数字后，可在第 4 段末尾补一句实测锚点（例如反向选择率示例）。

In this paper, we present Fulcrum, which formulates execution against a query-specified direct reference protocol (defaulting to the largest local DM tier) and maximizes expected final-result utility under explicit resource caps, while evaluating fidelity to the reference and external human-label quality separately per task. Specifically, we make the following contributions:

- **Joint Tier–Structure Plans (§4):** We formalize same-tier existence and unique-witness reductions alongside direct judgments, derive the cost break-even condition governed by shared-text ratio and fallback probability, and characterize when grouped execution helps or hurts across filter and join workloads.
- **Unified Exhaustive and `LIMIT K` Valuation (§3):** We derive admission and displacement thresholds directly from expected final-result utility, unifying first-time evidence acquisition, noisy cross-tier verification (accounting for both error correction and error introduction), and slot competition under shared group observations.
- **Adaptive Partition Optimization (§5):** Using full-coverage partitions and only paid observations, we estimate budget shadow prices from per-partition cost–utility frontiers to jointly select scan order, judgment granularity, and model tier under separated resource accounts.
- **Decomposed Evaluation and Boundaries (§6):** We separate static plan headroom, per-partition headroom, and net online gains against deployable baselines (fixed tiers, cascades, and probe-then-freeze), reporting both positive gains and negative/no-gain regimes. *(TODO: 冻结正式实验后补入代表性定量结论。)*

## 2. System Overview

> **TODO（Figure 1）**：在此处插入三层执行框架图（Catalog 快照 + 查询契约 → Layer 1 视图与全覆盖分区 / Layer 2 无状态 DM 执行原语 / Layer 3 估值、选档、选结构、录取与停止 → 冻结返回集与资源账本 + 可选抽审）。

Fulcrum separates physical execution into three layers. **Layer 1** exposes evidence views and full-coverage partitions over the candidate domain without dropping candidates based on proxy scores; paid features remain hidden for unsampled items until their materialization balance is paid. **Layer 2** executes stateless DM requests across permitted model tiers and judgment structures, returning calibrated probability distributions, dependency metadata, and actual usage. **Layer 3** translates each candidate action's effect on all touched items into expected marginal gain in the final result set, reserves budget before dispatch, updates local statistics and calibration mappings wave by wave, and stops once verification obligations are settled and no affordable action yields positive net value.

Table 1 summarizes the three execution granularities available within a single operator. Throughout Sections 3 and 4, we contrast a *long-shared-side join* (matching one long document against multiple short candidates) with a *long-document filter* (scanning independent long texts) under both exhaustive and `LIMIT K` contracts to illustrate how structure, tier, and quota choices shift across workloads.

**Table 1. Execution granularities for evaluating $N$ candidates within a single semantic filter or join operator.**

| Granularity | Calls | Primary Trade-off |
| --- | :---: | --- |
| Direct (`Noul`, S0) | $N$ | Independent tiering and upgrades; also serves as fallback verification. |
| Grouped (`Noul`/`Choice`, S1/S2) | $g + d$ | Amortizes shared text across $g$ groups; loses if fallback $d$ or false closures are high. |
| Entity scoring (`Score`, S4, opt.) | $e + r$ | Reuses $e$ per-entity scores across pairs; only $r$ ambiguous pairs inspect raw text. |

## 3. Problem Formulation and Action Valuation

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
> - **4.2 Intra-Request Sharing and Break-Even Cost Analysis**：写出双向注意力下共享侧长度占比、组大小 $m$、回退率与误关风险共同决定的成本权衡公式（仿照 UniBays Eq. 6），说明何时分组省算、何时小模型高频假阳性或长正文过滤会导致分组反亏。
> - **4.3 Optional Extension: Entity Scoring**：简短说明可按共同标尺比较的连接如何用 `Score` (S4) 复用实体评分，并明确它与主路径的边界。

## 5. Wave-by-Wave Adaptive Optimizer

> **TODO（§5 起草要点，可仿照 UniBays §5 画带 `①–⑩` 圈号的流程示例图）**：
> - **5.1 Evidence Views and Full-Coverage Partitions (Layer 1)**：不据代理分数删候选、保留单桶选项、付费特征对未采样候选的可见性隔离与 `B_part` 记账。
> - **5.2 Initial Exploration, Proxy Orientation, and Partition Frontiers**：初始单桶在全域剩余工作量下选档采样、同时用于录取和判断代理方向/分区选择率、构造分区计划前沿。
> - **5.3 Shadow-Priced Allocation, Local MAP Calibration, and Stopping**：分数松弛估计预算影子价格 $\lambda$、比较 $\widehat{G}_b(s) - \lambda \widehat{C}_b(s)$、预留-派发-结算、同档配对试探（受 `probe_alpha` 约束）、复用执行配对与跨分数段补采锚点的局部分桶 MAP 校准、核验义务结清与停止条件、可选冻结后抽审（`B_audit`）。

## 6. Evaluation

> **TODO（§6 起草要点，按 UniBays §7 的「四段式配置 + 逐条主张验证」展开）**：
> - **6.1 Experimental Setup**：Workloads / Systems & Configurations / Protocol & Metrics（单独报告相对参考保真度与外部人工标注质量）/ Environment & Cost Model（四本账分账、区分静态重放 / 批成本曲面重放 / 实机 GPU 测量）。
> - **6.2 Physical Plan Space & Headroom Decomposition**：先引出外部前提验证（摘要 + 指向 Appendix A），再汇报 $U_0 / U_S / U_P$ 空间拆解（$H_{\mathrm{query}}, H_{\mathrm{part}}$）与同档分组省算/回退边界（验证 C1）。
> - **6.3 Exhaustive vs. `LIMIT K` Valuation Ablations**：改变 $K$ 与阳性供给，分别关闭替补估计、条件转移、共享名额竞争的消融（验证 C2）。
> - **6.4 Online Adaptive Gains vs. Deployable Baselines**：$U_A$ 对比固定单档、词法排序、两阶段/交错置信带级联、试探后冻结，报告配对差、置信区间与负收益条件（验证 C3）。
> - **6.5 Supporting Mechanisms & Live Serving**：MAP 校准复用与更新、成本曲面预测偏差、自适应批处理与实机 GPU/尾波保护。

## 7. Related Work

**Semantic Query Engines and Model Cascades.** Recent semantic database engines optimize expensive model inference through batched execution and proxy filtering in LOTUS ([2025-LOTUS]), cost-based Pareto plan search in Abacus ([2026-Abacus]), end-to-end uncertainty bounds in Stretto ([2026-Stretto]), intent-dependent DAG routing in CADENZA ([2026-CADENZA]), and adaptive two-threshold cascade tuning with statistical guarantees in ACTIS ([2026-ACTIS]). For semantic joins specifically, FDJ ([2026-FDJ]) extracts structured features to prune candidate pairs, JoinML ([2026-JoinML]) applies budgeted sampling for analytical joins, SemStats ([2026-SemStats]) estimates semantic cardinalities, and JEVDB ([2026-JEVDB]) / UniBays ([cite: UniBays]) combine non-generative decision models with relational reduction, reusable proposition indexes, and global lineage optimization ([2026-CostAccuracy]). In contrast, Fulcrum holds the logical predicate and candidate domain fixed and studies the orthogonal *intra-operator* physical plan space: jointly choosing multi-tier local DMs, intra-request grouped or witness reductions, and partition-level scan orders under hard resource budgets and unified exhaustive/`LIMIT K` utility.

> **TODO（§7 其余主题段）**：
> - **Group Testing and Multi-Item Screening**：对比经典等成本无噪分组检测与我们双向注意力下变成本+条件回退+有噪小模型的差异。
> - **Online Calibration and Selective Verification**：对比 PPI ([2023-PPI])、ACTIS ([2026-ACTIS]) 与在线贝叶斯校准，说明无偏锚点复用、局部分桶 MAP 校准与冻结后可选抽审的分账边界。

## 8. Conclusion

> **TODO（§8）**：一段（4–5 句）收束全文：核心问题 → 三项设计 → 关键实验与适用边界结论，不引入正文未出现的新主张或新数字。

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
- *待补入 `references/refs.bib` 的占位引用*：`[cite: UniBays]`、`[cite: T-Decision-1]`。
