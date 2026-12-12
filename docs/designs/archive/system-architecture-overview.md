# 语义查询成本–效用优化：系统总领架构设计

> **历史版本**　保留提交 `2ca90b4` 时的设计与实验口径，文中的“当前”指原文撰写时。见[现行设计](../README.md)与[对应文档](../system-architecture-overview.md)。

> **文档定位**：本项目的**系统级总领设计文档（Single Source of Truth）**。上承早期三维理论框架，统一收口截至 E10 形成的架构决议（统一模型与成本目录 $\mathcal{M}$、逐模型冻结 B0、受限四层复合计划空间、在线探针淘汰优化器、实验与数据红线），并作为全库设计文档的权威导航入口。
> **状态**：v1.0（同步至 E10 实证与 2026-12-03 架构共识）

---

## 文档权威导航（Documentation Map）

| 层级 | 文档 | 职责 | 状态与权威性 |
|---|---|---|---|
| **系统总纲（本文）** | [system-architecture-overview.md](system-architecture-overview.md) | 端到端系统架构、输入契约、受限复合计划空间、演进路线与红线 | **现行系统总入口** |
| **系统运行流程** | [system-execution-workflow.md](system-execution-workflow.md) | 面向使用者的外部输入、候选导出、在线选型闭环与端到端场景走查 | **现行方法运行过程** |
| **模型与成本目录** | [model-cost-catalog.md](model-cost-catalog.md) | 全研究模型池、开源 DM 选型切换（`T-Decision-1-2B/9B`）、物理吞吐、统一美元与 $\boldsymbol{\kappa}$ 成本对照 | **现行模型与成本权威** |
| **优化器设计** | [optimizer-design.md](optimizer-design.md) | 优化器数学定义、逐模型冻结 B0、声明边界与下一步修复 1/2 计划 | **现行优化器设计** |
| **算子规范与验证矩阵** | [operators/README.md](operators-index.md) | 单算子文档契约、E10 实验约束、**不控模型 / 单模型控制**双口径矩阵 | **现行算子权威**（取代早期 [00-operator-selection-and-hyperparameters.md](../operators/archive/00-operator-selection-and-hyperparameters.md)） |
| **提示词与计费规范** | [prompt_structure.md](prompt_structure.md) | 9 模块前缀布局（`R/E/U/G → P/B/D/O → A`）与可比 Token/缓存核算 | **现行规范** |
| **背景与理论启发** | [three-dimensional-semantic-query-optimization.md](three-dimensional-semantic-query-optimization.md) | 对照传统数据库的三维优化视角、原语对应与期望效用–成本理论来源 | **背景知识启发（已合并精简）** |
| **最新综合实验报告** | [2026-12-03-e10-baseline-freeze-and-prototype-v2.md](../../experiments/2026-12-03-e10-baseline-freeze-and-prototype-v2.md) | E10 逐模型 B0 冻结、算子复测、放大 D 集优化器评测与全部复现证据 | **最新实证基线** |

---

## 一、研究目标与四要素边界

本项目研究如何在大规模语义查询（现阶段聚焦 **Semantic Filter** 与 **Semantic Join**）中，于显式资源约束下最大化**最终查询结果的期望效用**，而非孤立追求局部预测准确率。

### 1.1 优化目标（主 / 次口径）

令查询为 $Q$、语义契约为 $\mathcal{S}$、外部模型目录为 $\mathcal{M}$、合法物理计划与校准决策空间为 $\mathcal{A}(Q, \mathcal{M})$。单条记录在收益与错误代价参数 $\boldsymbol{\ell} = (R_{\mathrm{TP}}, L_{\mathrm{FP}}, L_{\mathrm{FN}})$（强制 $R_{\mathrm{TP}} > 0$，避免全拒绝恒为最优）下的期望效用为：

$$
U_{\boldsymbol{\ell}}(\pi, m) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{E}\!\left[R_{\mathrm{TP}}\cdot \mathrm{TP}_i - L_{\mathrm{FP}}\cdot \mathrm{FP}_i - L_{\mathrm{FN}}\cdot \mathrm{FN}_i\right]
$$

系统支持两类资源目标口径（以及可选召回率底线 $r_{\min}$）：

1. **主口径（硬资源预算 $B$ 约束）**：
   $$\max_{a \in \mathcal{A}(Q, \mathcal{M})}\; U_{\boldsymbol{\ell}}(a) \quad \text{s.t.}\quad C_{\text{total}}(a) = C_{\text{probe}} + C_{\text{exec}}(a) \le B, \quad \mathrm{Recall}(a) \ge r_{\min}$$
2. **次口径（显式单价换算净效用，作为对照模式）**：
   $$\max_{a \in \mathcal{A}(Q, \mathcal{M})}\; \left\{U_{\boldsymbol{\ell}}(a) - \lambda \cdot C_{\text{total}}(a)\right\}$$

> **关键约束**：探针采样、校准拟合、表示构建与回退复核的全部消耗均计入 $C_{\text{total}}$；严禁将“隐藏离线建库成本”或“免费标签”视作零成本。

### 1.2 研究四要素显式分工

| 要素 | 角色定位 | 具体内容 |
|---|---|---|
| **外部给定条件** | 不可由优化器篡改的约束与环境 | 模型集合与版本、接口原语能力、单价/硬件环境、查询语义契约 $(Q,\mathcal{S})$、业务 SLA $(\boldsymbol{\ell}, B/\lambda, r_{\min})$ |
| **待估计统计量** | 需通过零成本元数据或付费探针在线估计 | 正率 $\pi_0$、条件误差与分数校准曲线、两两计划配对效用差、展开率/早退率、基于输入长度的成本回归参数 |
| **优化决策变量** | 优化器可选择的动作空间 | 物理计划模板选择（含算子组合与模型路由）、校准与决策阈值模式 $m$、序贯探针淘汰与早停、复用与兜底策略 |
| **目标与约束** | 唯一评判优劣的标尺 | 最终查询结果期望效用 $U_{\boldsymbol{\ell}}$、预算违约率、可选最低召回约束 $r_{\min}$ 与总资源消耗 $C_{\text{total}}$ |

---

## 二、系统分层架构全景

```mermaid
flowchart TD
    subgraph L_IN["1. 外部输入契约 (User / Caller)"]
        I1["查询与语义契约 (Q, S): Filter/Join, 谓词 P, 可见列, 结构前提"]
        I2["模型与原语目录 M: 可用模型, 支持原语 I_m, 冻结 B0_m, 统一单价 price_m"]
        I3["业务 SLA: 收益/错代 l=(R_TP, L_FP, L_FN), 预算 B 或 lambda, 可选 r_min"]
        I4["数据表静态元数据: 规模 N, 记录/锚点长度 (x_i, x_L), 聚簇键 cluster_id"]
    end

    subgraph L_COMP["2. 静态计划编译层 (Zero-Cost Plan Compiler)"]
        C1["模型目录特化: |M|=1 自动关闭跨模型轴 E; |M|>1 启用异构路由"]
        C2["逻辑/结构/规模门禁裁剪 (小表保护 + 前提校验 + 禁止反模式)"]
        C3["生成受限四层复合模板池 Pi_adm(Q, M) (每层 <= 1 算子)"]
        C4["展开校准与阈值空间 {raw_tau, platt_tau, emp_tau} + 零成本空计划 NULL"]
    end

    subgraph L_OPT["3. 在线探针与决策优化层 (Online Optimizer)"]
        O1["序贯探针采样 (n_0=40, dn=20, n_max=120; v3 含自适应代理门控)"]
        O2["5 折 OOF 校准 + 同样本实体聚簇配对估计 (U_lcb, diff_lcb/ucb, Recall_lcb)"]
        O3["已知静态长度闭式 Ridge 成本回归 -> 预算可行性检验 (留安全余量 delta_B)"]
        O4["连续淘汰被支配计划 (diff_ucb < -0.005) 与早停判定"]
        O5["可行集内选定最优 (pi*, m*) (含 Recall >= r_min 过滤与 INFEASIBLE 兜底)"]
    end

    subgraph L_EXEC["4. 统一执行与资源记账引擎 (Execution & Ledger)"]
        E1["探针已付费输出零重算复用"]
        E2["在剩余 N - n_p 项上按四层受限 DAG 执行 pi* 与校准器 m*"]
        E3["四元资源账本落盘 -> 统一货币/延迟结算 -> 输出最终结果集"]
    end

    I1 & I2 & I3 & I4 --> C1 --> C2 --> C3 --> C4 --> O1
    O1 --> O2 --> O3 --> O4
    O4 -- "继续采样" --> O1
    O4 -- "停止并定案" --> O5 --> E1 --> E2 --> E3
```

---

## 三、外部输入契约与统一模型 / 成本口径

### 3.1 模型选择作为外部目录变量 $\mathcal{M}$（统一“控模型”与“不控模型”）

【已拍板设计决策】系统**不再**把“控制模型”与“不控制模型”写成两套独立算法，而是统一建模为外部传入的**模型与原语目录**：

$$\mathcal{M} = \left\{\, \big(m,\; \mathcal{I}_m,\; \mathrm{B0}_m,\; \mathrm{price}_m\big) \,\right\}$$

- **当 $\lvert\mathcal{M}\rvert = 1$（单模型受控模式）**：例如仅传入 `gemini-decision-1` 或仅传入 `T-Decision-1-9B`，编译器自动关闭跨模型路由/级联轴（矩阵行 E），优化器只在该模型支持的原生原语与单模型算子中择优。
- **当 $\lvert\mathcal{M}\rvert > 1$（开放多模型池）**：编译器自动开启异构路由与多模型级联（行 E，如 `OP-19 / OP-20 / 混合 OP-06`），并将各模型各自的冻结 B0 协议纳入同一候选池统一比较。

> **研究验证的双口径原则**：在系统架构上两者由 $\mathcal{M}$ 统一；在**论文与算子归因实验**中，仍需分别报告**单模型受控对照（行 E 关闭）**与**多模型开放对照（行 E 打开）**（见 [operators/README.md §三](operators-index.md#三机制--原语枚举矩阵双口径分列)），以严格分离“机制优化收益”与“换模收益”。

### 3.2 闭源 API 与本地模型的统一成本核算法

不同模型（如闭源云端 `gemini-decision-1` 与本地 GPU 部署的 `T-Decision-1-2B / 9B`、`Qwen3.5-9B`、`Qwen3.8-27B`、`BGE`、`Qwen3-Embedding-8B`）不能直接用原始 Token 数混比（全模型实测吞吐、美元单价与 $\boldsymbol{\kappa}$ 完整对照见 [模型与成本目录](model-cost-catalog.md)）。系统采用**两层解耦记账**：

1. **底层物理资源账本（客观实测、不可丢弃）**：每次执行统一记录 `(calls, input_tokens, cached_tokens, output_tokens, gpu_wall_sec, cpu_wall_sec)`。
2. **上层可比统一代价（由外部配置选定一种通用货币 / Numeraire）**：
   - **主口径（统一美元成本 `$`）**：云端 API 按官方公开单价计费（如 `$/1M input/output tokens`）；本地模型按**实测有效 GPU 墙钟秒 × 目标规格云 GPU 租赁单价**（如 A100/H100 按秒折算，且已真实反映批大小、前缀缓存与 Mamba/KV 架构吞吐差异）。
   - **墙钟延迟口径（秒 `s`）**：当业务瓶颈是端到端 SLA 延迟而非资金时，直接以实测墙钟时间作为成本。
   - **论文稳健性口径（参数化相对价格表 $\boldsymbol{\kappa}$）**：当闭源模型尚无公开定价或需检验价格敏感性时，设 $\kappa_{\text{cloud}} / \kappa_{\text{local}} \in \{0.2, 0.5, 1, 2, 5, 10\}$ 扫描成本–效用前沿，展示最优策略如何随相对价格连续迁移。

### 3.3 逐模型冻结 B0 基线协议

E10 Phase 1 实证表明，跨模型强行复用同一提示词或输出格式会导致系统性掉点（如 `<answer>TRUE/FALSE</answer>` 在 `Qwen3.5-9B` 上使 `Q064` 塌缩至 `0.431`，`Y/N` 在 `Qwen3.8-27B` 上使 F1 跌至 `0.486`）。因此系统强制要求：**每个纳入 $\mathcal{M}$ 的模型在入库前必须完成一次冻结 B0 协议选型**（遵守 [prompt_structure.md](prompt_structure.md) 的 9 模块约定），并固化在目录中（E10 冻结清单见 `experiments/e10-prototype-v2/frozen_b0_protocol.json`）。所有优化算子必须与对应模型的冻结 `B0` 及 `B0-Cal`（查询内 1D Platt 校准）同口径比较。

---

## 四、受限执行计划空间：四层复合模板（受限 DAG）

### 4.1 架构决议：为何采用“分层复合模板”而非自由 DAG 搜索？

【已拍板设计决策】单条查询**允许组合多种机制正交的物理算子**（例如先规则短路、再结构推理或批处理），但系统**现阶段不做任意自由 DAG 搜索**，而是将合法组合约束为**四层槽位、每层至多 1 个算子（允许跳过）的有限复合模板池（受限 DAG）**。理由有三：

1. **探针样本预算约束**：在线探针总量受限于 $n_{\max} \le 120$（且须计入总预算 $B$）；若允许任意自由 DAG，候选组合爆炸将使探针费迅速耗尽预算并破坏统计分离能力。
2. **串联误差可估性**：固定分层接口使整体端到端效用与成本可直接在探针样本上做**整计划配对 LCB/UCB 估计**，无需强行假设多阶段独立误差传播。
3. **机制正交覆盖**：E10 实证表明，真正产生乘法级加速的组合均发生在正交层级之间（规则短路 × 图推理、轻量粗筛 × 群组测试、视图早退 × 强模型复核），四层槽位已覆盖全部高收益组合。

### 4.2 四层标准槽位定义

```mermaid
flowchart LR
    IN["输入候选集 (N 项)"] --> L0["L0 确定性预处理与短路: B0-ShortCircuit (0 模型成本)"]
    L0 -- "已确定子集" --> OUT["最终决策输出"]
    L0 -- "未决残差子集" --> L1["L1 轻量粗筛与剪枝: OP-14 BGE / OP-15b Embed"]
    L1 -- "高置信拒绝" --> OUT
    L1 -- "存活候选" --> L2["L2 主语义执行: OP-03 / OP-01 / OP-10 / OP-06 / OP-08 / OP-19-20 / B0"]
    L2 --> L3["L3 全局推理与校准: OP-17 传递闭包 + Platt / emp_tau"]
    L3 --> OUT
```

| 槽位层级 | 职责与核心优化来源 | 每层上限 | 允许填入的典型算子 | 静态门禁与约束 |
|---|---|---|---|---|
| **L0：确定性短路** | 用 CPU 规则/结构化字段解析直接截断可确定项，零模型调用 | ≤ 1（可空） | `B0-ShortCircuit` | 仅当可见列含可解析结构字段或显式否定时启用，必须带原模型一致率探针校验 |
| **L1：轻量粗筛** | 用低成本非主模型代理剔除大概率阴性项，缩小后续规模 | ≤ 1（可空） | `OP-14`（Reranker）、`OP-15b`（Embedding） | 要求 $\mathcal{M}$ 含对应代理且 $N \ge 1,000$；**禁止双代理堆叠**；须经首轮探针代理有效性门控 |
| **L2：主语义执行** | 核心语义判定：单次调用批处理、短视图早退、1D 评分分解或异构路由 | **必选 1 个**（或全计划退化为 `NULL`） | `B0`、`OP-03`（`CW-8`）、`OP-01`（`Shared-4B`）、`OP-10`（`DM-MultiQ`）、`OP-06`（跨表 `BinCascade`）、`OP-08`（`Score` 卷积）、`OP-19/20`（仅 $\lvert\mathcal{M}\rvert > 1$） | 严格遵守单算子结构/任务前提（如单表高展开禁用 `OP-06`；非 1D 比较禁用 `OP-08`；本地 Mamba 禁用 `OP-10`） |
| **L3：全局推理与校准** | 利用图关系免查剩余对，并将原始分数校准至目标 $\boldsymbol{\ell}$ 的最优决策阈值 | ≤ 1 图推理 + 1 校准器 | `OP-17`（概率传递闭包，带模糊桥守卫）；校准模式 `raw_tau / platt_tau / emp_tau` | `OP-17` 仅限显式声明的等价/严格全序自连接，且不得与 `OP-08` 重复作用于同一目标 |

### 4.3 典型合法模板与显式反模式

- **单算子退化模板**：`[跳过 L0] → [跳过 L1] → B0 / OP-03 / OP-06 / OP-08 → [校准]`，以及零成本空计划 `NULL_ALL_REJECT / NULL_ALL_ACCEPT`。
- **高收益复合模板示例**：
  1. **等价自连接复合**：`L0: B0-ShortCircuit` $\rightarrow$ `L2: B0 (或 OP-01)` $\rightarrow$ `L3: OP-17 传递闭包 + Platt`（在未决残差子图上继续用传递性剪枝，成本可叠加压缩）。
  2. **超大规模稀疏 Filter 复合**：`L1: OP-14/15b` $\rightarrow$ `L2: OP-03 CW-8` $\rightarrow$ `L3: emp_tau`（先低成本砍掉明显阴性，再在稀疏残差上做群组测试）。
  3. **跨表语义 Join 复合**：`L0: B0-ShortCircuit` $\rightarrow$ `L2: OP-06 跨表 BinCascade` $\rightarrow$ `L3: Platt`。
  4. **多谓词同列 Filter 复合**：`L0: B0-ShortCircuit` $\rightarrow$ `L2: OP-10 DM-MultiQ` $\rightarrow$ `L3: 分谓词 Platt`。
- **显式禁止的反模式**：单表高展开率 Filter 启用 `OP-06`（E10 `Q044` 已证伪 `1.00–1.24×`）；同一查询堆叠两个代理（`OP-14 + OP-15b`）；在非多头原生模型（如本地 Mamba `Qwen3.5-9B`）上强用 `OP-10`；在弱结构假设上无守卫启用 `OP-17`（`Q083` 反例）。

### 4.4 完整决策空间

经编译器生成的受限模板池 $\Pi_{\text{adm}}(Q, \mathcal{M})$ 展开为最终候选决策空间：

$$\mathcal{A}(Q, \mathcal{M}) = \Pi_{\text{adm}}(Q, \mathcal{M}) \times \{\texttt{raw\_tau},\; \texttt{platt\_tau},\; \texttt{emp\_tau}\} \;\cup\; \{\texttt{NULL\_ALL\_REJECT},\; \texttt{NULL\_ALL\_ACCEPT}\}$$

> **工程落地状态区分**：
> - 【观测事实（已实现并验证）】E10 `optimizer_v2.py` 已实现受限候选池的静态编译、序贯淘汰、校准展开与扩展池验证（包含单算子模板及内置双级联/短路算子）。
> - 【设计规划（待实现）】将 `L0–L3` 四层显式编排引擎与跨层复合模板（如 `L0 + L3`、`L1 + L2`）的联合探针评估接入 `v3` 代码框架。

---

## 五、物理算子池现状与双口径实证边界（截至 E10）

基于 E10 Phase 3 / 3b 在冻结 B0 下的系统复测（完整双口径枚举矩阵见 [operators/README.md §三](operators-index.md#三机制--原语枚举矩阵双口径分列)），当前主候选池分为四档：

| 梯队 | 算子清单 | 结论摘要（【观测事实】） |
|---|---|---|
| **底座（必选）** | `B0-Cal`、`NULL` | 所有查询默认纳入；`B0-Cal` 为强对照基线，`NULL` 守住极紧预算/极稀疏下界（受 `r_min` 约束时自动过滤） |
| **核心确认（常驻主池）** | `B0-ShortCircuit`、`OP-03 (CW-8)`、`OP-17`、`OP-06 (跨表 BinCascade)`、`OP-08 (Score 卷积)`、`OP-19 / OP-20 (仅多模型池)` | 在各自静态前提下复测稳定成立：如 `OP-03` 6/6 (`0.20–0.69×`)、`OP-17` 60 实体 `0.17×` 零损、`OP-06` 跨表 `0.28–0.40×`、`OP-08` GPU 实测加速 **`17.51×`** |
| **动态门控（探针开关）** | `OP-01 (Shared-4B)`、`OP-10 (仅云端 DM-MultiQ)`、`OP-14 (BGE)`、`OP-15b (Embed)` | 存在明确任务/架构边界（如 `OP-01` 在 `Q068` 成立但在 `Q064` 掉点；`OP-10` 仅原生多头云端有效），**禁止默认全开，须经在线探针门控与淘汰** |
| **已裁除（移出主池）** | `OP-02a J3_antisym`、本地 `Tacit J4_strict`、`OP-05`、摘要版 `OP-13a`、单表 `OP-06` | E10 实证掉点、反贵或被 `OP-08/OP-17` 严格支配 |

---

## 六、在线选型闭环与优化器演进路线（v2 → v3）

### 6.1 在线选型核心机制（Optimizer Prototype v2）

1. **序贯小批探针**：默认首轮 $n_0 = 40$、步长 $\Delta n = 20$、上限 $n_{\max} = 120$（硬顶不超过预算的 `50%`）。
2. **5 折 OOF 校准 + 同样本实体聚簇配对估计**：在完全相同的探针集上按实体聚簇重抽样，同时输出每个候选的 $\mathrm{LCB}_\alpha(U)$、$\mathrm{LCB}_\alpha(\mathrm{Recall})$ 及两两配对差 $(\mathrm{diff\_lcb}, \mathrm{diff\_ucb})$。
3. **静态长度闭式 Ridge 成本回归**：利用零成本扫描得到的 $(x_i, x_{L,i})$ 预测剩余 $N - n_p$ 项执行成本，要求 $C_{\text{probe}}^{\text{spent}} + \widehat{C}_{\text{exec}}(\pi) \le (1 - \delta_B) B$（默认 $\delta_B = 0.02$）。
4. **连续淘汰（Successive Elimination）与早停**：凡相对当前可行最优满足 $\mathrm{diff\_ucb} < -0.005$ 且成本不更低者，从下一轮探针中永久剔除，避免算子池扩大拖垮探针预算（E10 Phase 4c 实证：加入 5 个新算子后，我们的 `penReg` 从 `0.1325` **反降至 `0.1261`**，而固定探针基线 `Stretto_Style` 与 `Point_Est` 均反恶化）。
5. **零重算答案复用与安全兜底**：探针阶段已付费生成的输出直接复用；若无候选显著优于 `B0-Cal` 且 `B0-Cal` 可行则安全回退 `B0-Cal`；若全不可行则显式返回 `INFEASIBLE`。

### 6.2 已知短板与 v3 演进清单

| 优先级 | 演进项 | 解决的问题（源于 E10 实证诊断） |
|---|---|---|
| **P0（算法修复）** | **HT 加权成本 Ridge 回归** | 修复分层抽样下长文本样本过采样引起的成本高估与误判不可行（Phase 4b 中 `Abl_NoStrat_Uniform` 违规率 `3.0%` 优于 `OptV2` 的 `8.6%`） |
| **P0（算法修复）** | **两阶段自适应代理门控** | 仅当首轮均匀探针 $n_0=20$ 实测 $\widehat{\mathrm{AUC}}_{\text{proxy}} \ge 0.65$ 且 $\hat{\pi}_0 < 0.15$ 且 $N \ge 1,000$ 时才激活代理分层，杜绝弱代理放大方差 |
| **P1（复合计划落地）** | **四层受限复合模板编排器** | 将 §4 的 `L0–L3` 显式复合模板注册、联合静态门禁与探针评估纳入 `optimizer_v3` |
| **P1（单模型闭环补测）** | **纯云端 `gemini-decision-1` 4 缺口补测** | 补齐单模型受控矩阵中 `OP-03 (CW-8)`、`OP-06 (跨表 BinCascade)`、`OP-08 (Score 卷积)`、`OP-17 (60 实体)` 实测（详见 [operators/README.md §3.2](operators-index.md#32-矩阵-b控制模型变量单一主模型同后端口径关闭行-e)） |
| **P2（独立真值验证）** | **C3 独立人工真值子集 & Fresh Holdout V 一次性评测** | 在上述门禁全部冻结后，再启封 `sealed_fresh_holdout_manifest.json` 做严格一次性零泄漏评测 |

---

## 七、实验治理、不可逾越红线与声明边界

1. **严格零泄漏数据红线**：
   - 旧验证集 `V`（`frozen_splits.json["val_queries"]`）与全新封存保留集 `runs/e10-prototype-v2/sealed_fresh_holdout_manifest.json` 在冻结 v3 全部代码与门禁前**严禁读取标签或发起任何模型调用**。
   - 任何单查询开发调参均限于开发集 `D`（`D-explore` / `D-confirm` 内部划分）。
2. **真值隔离红线**：
   - `Qwen3.8-27B` thinking 模式是 E2 协议真值来源，**严禁**参与任何针对 E2 金标的准确率评估（仅允许无真值成本/一致性审计）。
   - 必须明确区分**协议标注真值（E2 protocol gold）**与**人类语义真值（C3 manual gold）**，不可混为一谈。
3. **公平基线与诚实报告红线**：
   - 所有对比实验必须保持相同数据切片、缓存策略、预算口径与探针计费；严禁事后修改任务、剔除负样本查询或调整评价指标以获取更好数字。
   - 所有跨文档与论文表述必须显式区分 **【观测事实】**、**【设计假说】** 与 **【待验证项】**；在 Fresh Holdout V 启封与 C3 人工标注完成前，不得宣称“泛化验证完成”或“人类语义准确率提升”。
