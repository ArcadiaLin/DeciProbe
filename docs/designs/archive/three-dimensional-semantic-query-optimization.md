# 背景与理论启发：从传统数据库到语义查询优化

> **历史版本**　保留提交 `2ca90b4` 时的设计与实验口径，文中的“当前”指原文撰写时。见[现行设计](../README.md)与[对应文档](../three-dimensional-semantic-query-optimization.md)。

> **文档定位**：本项目的**背景知识与理论启发文档**（由原“三维语义查询优化框架”与“优化层次与执行原语对应”合并精简而成），说明为何借鉴传统关系数据库的三维优化视角，以及语义查询如何在错误代价下建立期望效用–成本目标。
> **现行系统落地**：当前系统架构、受限复合计划空间、模型与成本目录 $\mathcal{M}$、以及优化器算法均已收口至 [系统总领架构设计](system-architecture-overview.md)、[系统运行流程](system-execution-workflow.md) 与 [优化器设计](optimizer-design.md)。

---

## 一、核心启发：传统数据库 vs. 语义查询的三个维度

传统关系数据库（如 PostgreSQL）在**确定性谓词与固定查询语义**下，围绕“物理算子空间、物理计划空间、执行成本模型”三个维度，选择满足语义且估计成本最低的执行计划：$\pi^* = \arg\min_{\pi \in \Pi_{\mathrm{exact}}(Q)} \widehat{C}(\pi)$。

语义查询同样需要回答三个问题——**有哪些实现可用、它们如何组合、依据什么做选择**——但核心差异在于：**不同模型、原语与预筛会同时改变结果质量与资源消耗，且不同错误类型（FP / FN）代价不同**。因此优化目标从“保语义最小化成本”转向**“在资源约束下最大化最终查询结果的期望效用”**：

| 研究维度 | 传统关系数据库 | 语义查询优化（本项目启发） |
|---|---|---|
| **第一维：物理算子空间** | 按 Scan / Filter / Join / Sort / Aggregate 分类，为同类操作选择物理算法（如 Hash/Merge Join） | 按 Semantic Filter / Join / Map / Score / Group By / Aggregate 分类，由模型、底层原语与任务契约构造物理算子 |
| **第二维：物理计划空间** | 访问路径、连接顺序、算子组合与物理性质（有序性、物化复用） | 原语替代、批处理共享输入、视图级联、代理粗筛、物化复用与条件执行 |
| **第三维：选择依据** | 固定语义前提下比较工作量 × 单位代价 | 在共同契约与资源约束下，结合概率估计与非对称错误代价最大化最终期望效用 |

> **文献对照定位**：模型集合与接口能力是给定外部条件；任务内概率、条件错误与资源统计是待估对象；模型/算子选择、组合、停止与复核是优化变量；最终效用与资源支出是目标或约束（理论与文献参照见 [Abacus 精读](../../../references/papers/2026-Abacus/analysis.md) 与 [CostAccuracy 精读](../../../references/papers/2026-CostAccuracy/analysis.md)）。

---

## 二、第一维：算子类别、底层执行原语与任务契约

### 2.1 逻辑 / 物理优化与传统数据库的对应

| 优化层 | 传统数据库概念 | 语义查询对应问题 |
|---|---|---|
| **逻辑与统计层** | 基数/选择率估计、属性统计（NDV/直方图）、谓词蕴含与等价规则、公共子表达式消除 | 估计语义过滤/连接选择率与扇出、文本长度与属性分布、谓词蕴含/传递关系、共享语义计算识别 |
| **物理执行层** | Scan / Filter / Join / Map / Aggregate / Sort+Limit / Materialize / 批处理与短路 | Semantic Filter / Join / Map / Score / Aggregate / Group By、属性与向量物化、共享前缀批处理、代理级联与提前终止 |

> 注：逐项评分定义的 Top-K 可组合为 `Semantic Score → Sort → Limit`；固定类别分组可组合为 `Semantic Map → Group By`。当前项目原型聚焦 **Semantic Filter** 与 **Semantic Join**。

### 2.2 底层执行原语（Execution Primitives）

原语提供底层计算能力，同一类算子可由不同原语实现，同一原语也可服务多类算子（接口与 9 模块提示词规范见 [prompt_structure.md](prompt_structure.md)）：

| 执行原语 | 模型接口 | 直接输出 | 典型用途 |
|---|---|---|---|
| **命题判断** | DM `noul` | 命题成立概率/分数 | Semantic Filter / Join 逐项判断、fan-out 多项判断 |
| **互斥事件选择** | DM `Choice` | 互斥选项上的概率分布 | 分类、组内比较、带完整状态定义的联合判断 |
| **有序标准评分** | DM `Score` | 有序 rubric 分布及标量分 | 程度评价、Top-K 排序、1D 比较分解（如 Score 卷积） |
| **标签读出** | LLM 单步标签读出 | 离散标签及首 token 概率 | 语义条件判断、有限域分类 |
| **结构化/文本生成** | LLM Generation | 文本、属性或 JSON | Semantic Map 属性提取、摘要与表示物化、集合聚合 |
| **条件相关性评分** | Reranker | 查询–候选相关性分数 | 候选预筛、精排 |
| **向量表示构造** | Embedding | 稠密文本向量 | 语义召回、相似度粗筛与表示复用 |

### 2.3 任务契约与物理算子实例

每次语义计算固定任务契约与物理算子实例：

$$
\mathcal{S} = (T,\; \text{bindings},\; \text{fields},\; \text{evidence policy},\; \text{unknown policy},\; \text{output contract}),
\qquad
o = (M,\; \nu,\; \mathcal{S}_{\mathrm{in/out}},\; \rho,\; \theta,\; \eta)
$$

其中 $M$ 为模型及版本，$\nu$ 为原语，$\rho$ 为符合 [prompt_structure.md](prompt_structure.md) 的提示词布局，$\theta$ 为推理/解码/读出配置，$\eta$ 为批大小、并发与共享输入配置。

---

## 三、第二维：物理计划空间与复用性质

同一逻辑语义任务存在多种物理执行结构，其核心差异在于如何权衡遗漏风险、复核开销与复用摊销：

| 结构模式 | 典型路径 | 主要优化来源与需评估风险 |
|---|---|---|
| **直接判断** | 原文字段 → `noul` / LLM 读出 | 基线；受协议格式、共享前缀与批处理效率影响 |
| **批处理与原语重构** | 多候选项共享锚点 / 群组测试 / Score 卷积 | 摊薄重复输入传输与前向次数；需检验批内干扰与结构前提 |
| **代理与视图级联** | Embedding / Reranker / 短视图早退 → 强模型复核 | 裁剪明显阴性项；前置遗漏必须计入完整查询的 FN 损失 |
| **物化与关系复用** | 缓存事实、属性、向量或图传递闭包 | 跨对/跨查询摊销建设成本；复用仅在契约与版本有效时成立 |

对应传统数据库中的“有趣顺序（interesting orders）”与中间结果物化，语义计划同样需追踪可复用性质（已有真假事实与分数、候选支持集、物化表示及契约版本）。同时，由于模型分数在执行前未知，静态执行树自然扩展为**带条件分支、复核与早停的执行策略 $\pi$**（本项目在系统落地中将其受限为四层复合模板，见 [系统总领架构设计 §四](system-architecture-overview.md#四受限执行计划空间四层复合模板受限-dag)）。

> **文献对照要点**：`CostAccuracy v2` 指出纯重排在固定逐点策略下不改变输出，但下推会改变候选分布从而影响后续重校准权重；`Abacus` 采用 Pareto-Cascades 前沿搜索但依赖算子独立性假设。真实语义计划中错误存在相关性，需通过同一样本探针检验端到端效用。

---

## 四、第三维：概率、期望效用与统一资源成本

### 4.1 概率模型与错误相关性

设 $Z$ 为真实语义状态、$I_t$ 为已有观测，概率模型需刻画 $\Pr(Z \mid I_t)$ 及候选动作带来的观测更新。局部模型分数须在目标域检验校准；多个算子或模型之间的错误相关、预筛后的条件分布偏移，不能简单将各自准确率相乘（`Abacus` / `CostAccuracy v2` 均指出该独立性近似的局限）。

### 4.2 最终结果期望效用与最优决策阈值

固定查询 $Q$、输入与收益/错误代价参数 $\boldsymbol{\ell} = (R_{\mathrm{TP}}, L_{\mathrm{FP}}, L_{\mathrm{FN}})$（要求 $R_{\mathrm{TP}} > 0$），Filter/Join 最终输出的效用定义为：

$$
U_{\boldsymbol{\ell}}(Y, Y^*) = R_{\mathrm{TP}}\,\mathrm{TP} - L_{\mathrm{FP}}\,\mathrm{FP} - L_{\mathrm{FN}}\,\mathrm{FN},
\qquad
\mathcal{U}_{\boldsymbol{\ell}}(\pi) = \mathbb{E}\!\left[U_{\boldsymbol{\ell}}(Y_\pi, Y^*(Z)) \mid Q, D, I_0, \pi\right]
$$

在逐项可加效用下，给定后验成立概率 $p$，纳入与排除的期望效用分别为 $p R_{\mathrm{TP}} - (1-p) L_{\mathrm{FP}}$ 与 $-p L_{\mathrm{FN}}$，由此导出精确的贝叶斯决策阈值：

$$
\tau^* = \frac{L_{\mathrm{FP}}}{R_{\mathrm{TP}} + L_{\mathrm{FP}} + L_{\mathrm{FN}}}
$$

相同总体准确率（如均为 99%）的两个策略，在“漏检代价高”与“误报代价高”场景下最优选择会完全反转——这就是为什么本项目不以局部准确率/AUC 替代最终效用。

### 4.3 资源账本与最终优化问题

执行成本先按**不重叠的物理资源账本**记录（新输入/缓存输入/输出 Token、请求次数、GPU/CPU 墙钟时间、探针/校准/物化建设开销），再映射至统一可比单位（美元 `$`、延迟秒或相对价格表 $\boldsymbol{\kappa}$），避免重复计费或漏算建设与复核成本。

令 $\Pi_{\mathrm{adm}}(Q, \mathcal{S}, I_0)$ 为契约允许的合法策略集合，最终决策形式化为：

- **主目标（预算约束）**：
  $$\pi^*_{\boldsymbol{\ell}, B} = \arg\max_{\pi \in \Pi_{\mathrm{adm}}} \mathcal{U}_{\boldsymbol{\ell}}(\pi) \quad \text{s.t.}\quad \mathcal{C}(\pi) \le B$$
- **次目标（显式单价换算净效用，作为对照）**：
  $$\pi^*_{\boldsymbol{\ell}, \lambda} = \arg\max_{\pi \in \Pi_{\mathrm{adm}}} \left\{\mathcal{U}_{\boldsymbol{\ell}}(\pi) - \lambda\,\mathcal{C}(\pi)\right\}$$

---

## 五、向现行系统与工程实现的映射

上述三维理论启发在本项目中落地为四份现行核心文档：

1. **系统架构与受限复合计划空间**：[system-architecture-overview.md](system-architecture-overview.md)
2. **使用者输入、候选导出与在线运行过程**：[system-execution-workflow.md](system-execution-workflow.md)
3. **优化器算法规格与演进计划**：[optimizer-design.md](optimizer-design.md)
4. **物理算子规范与双口径实证矩阵**：[operators/README.md](operators-index.md)
