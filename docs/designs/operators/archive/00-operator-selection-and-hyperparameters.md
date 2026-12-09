# 物理算子选型策略、执行条件与超参数获取总纲（OP-01 → OP-22）

> **定位**：面向后续**语义查询优化器与成本–效用计划选择**的总控参考手册，汇总全部 **22/22** 个候选物理算子（`01-*.md` ~ `22-*.md`，基点 `main@9cd8773`）经开发集 `D` 探索与冻结前瞻验证集 `V`（`V-record` + `V-query`，覆盖本地 `Qwen3.5-9B`/`Tacit-9B`/`Qwen3.8-27B`/`bge-reranker-v2-m3`/`Qwen3-Embedding-8B` 与云端 `gemini-decision-1`）核算后的**分级选型策略、执行前提、完整超参数谱系、参数获取渠道与实证失效边界**。
> **关联框架**：[三维语义查询优化框架](../../three-dimensional-semantic-query-optimization.md) · [优化层次与执行原语对应](../../query-optimization-correspondence.md) · [提示词基本结构规范](../../prompt_structure.md) · [单算子文档规范](../README.md)

---

## 1. 核心视角：为什么物理算子必须与“执行条件 + 超参数 + 获取渠道”绑定

在[三维语义查询优化框架](../../three-dimensional-semantic-query-optimization.md)中，语义查询计划选择的目标不是单纯最小化 Token，而是在任务契约 $\mathcal{S}$ 下**于资源预算 $B$ 内最大化最终结果期望效用**，或经显式成本折算系数 $\lambda$ **最大化期望净效用**：

$$
\pi^*_{\boldsymbol{\ell}, B} = \arg\max_{\pi \in \Pi_{\mathrm{adm}}(Q,\mathcal{S},I_0)} \mathcal{U}_{\boldsymbol{\ell}}(\pi) \quad \text{s.t.} \quad \mathcal{C}(\pi) \le B,
\qquad
\pi^*_{\boldsymbol{\ell}, \lambda} = \arg\max_{\pi \in \Pi_{\mathrm{adm}}} \Bigl\{\mathcal{U}_{\boldsymbol{\ell}}(\pi) - \lambda\,\mathcal{C}(\pi)\Bigr\},
$$

其中逐项可加 Filter / Join 的效用（或负损失）由收益与错误代价向量 $\boldsymbol{\ell} = (R_{\mathrm{TP}}, L_{\mathrm{FP}}, L_{\mathrm{FN}})$ 决定：

$$
U_{\boldsymbol{\ell}}(Y, Y^*) = R_{\mathrm{TP}}\,\mathrm{TP} - L_{\mathrm{FP}}\,\mathrm{FP} - L_{\mathrm{FN}}\,\mathrm{FN}.
$$

22 个算子的实证核算表明：**一个物理算子只有把“机制本体 + 准入前提 + 外部目标预设 + 内部超参数 + 参数获取方式（含获取成本）”合在一起，才构成可执行、可计费、可优化的完整算子规格。** 脱离这一闭环直接谈“某算子省了多少 Token”必然失真：

### 典型剖析：以 `OP-01`（自连接联合状态 Choice）为例，什么是“完整的算子参数闭环”

仅声明“用 `OP-01a J4_strict` 替代逐对 `B0`”**并不完整**。要让优化器真正执行 `OP-01`，必须同时闭合以下四类参数：

1. **外部目标预设（用户 / 优化器输入，缺一不可）**：错误权重 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$（必要时含 $R_{\mathrm{TP}}$）与资源折算系数 $\lambda$（或预算 $B$）及单次复核代价 $c_v$。它们直接决定：
   - 单边直接提交的 Bayes 决策边界 $\tau^* = \frac{L_{\mathrm{FP}}}{R_{\mathrm{TP}} + L_{\mathrm{FP}} + L_{\mathrm{FN}}}$（取 $R_{\mathrm{TP}}=0$ 时简化为 $\frac{L_{\mathrm{FP}}}{L_{\mathrm{FP}} + L_{\mathrm{FN}}}$）；
   - 局部单边复核触发判据：$R_{\mathrm{commit}}(\hat{p}_e) - R_{\mathrm{ver}}(\hat{p}_e) > \lambda c_v$。不给 $(L_{\mathrm{FP}}, L_{\mathrm{FN}}, \lambda)$，`OP-01` 根本无法确定哪条边直接提交、哪条边触发局部复核。
2. **结构 / 接口超参**：二路 `OP-01a` 是否允许裁剪 `11` 态（`J4_strict` vs `J3_antisym`）；多路 `OP-01b` 的块大小 $k$（实证默认 $k=4$）、复核触发门限 $s$（实证 $s=0.70$）、单块最多复核槽位 `top_m`（实证稀疏 `top2` 优于 `top1`）。
3. **统计 / 校准超参**：边缘概率 Platt 校准器 $(a, b)$，将原始联合分布边缘和 $\tilde{p}_e = q_{10}+q_{11}$ 映射为校准后验 $\hat{p}_e = \sigma(a\operatorname{logit}(\tilde{p}_e)+b)$；以及跨谓词在线阳性率偏移告警门限。
4. **参数获取渠道与实证约束**：
   - 同谓词复用（`V-record`）时，$(a, b)$ 从历史校准目录 `D_train` 零开销加载；
   - 未见新谓词（`V-query`）时，**禁止复用静态跨题校准器 `D-pool-cal`**（实证在 `Q069` 上导致 `J4` 阳性率严重偏离 `B0`），必须用小样本付费在线探针比对 `J4` 与 `B0` 阳性率，一旦偏离超限立即熔断回退 `Shared-2B / B0`；
   - 是否允许裁剪 `11` 态严禁猜测，只能依赖已声明或已探针验证的严格反对称性（对称题 `Q081` 上误用 `J3_antisym` 导致 `F1 = 0.000`）。

---

## 2. 全族 22 算子四级分级决策总览

下表汇总全部 22 个算子经严格同模型效率核算（同模型 `B0 = 1.00×`，异构模型按算力加权等效 Token `EqTok` 核算，含全额建设/探针/校准/回退开销）后的最终优化器定位。

| 分级 | 算子清单 | 典型主场景 | 实证核心成本与质量收益区间 | 优化器默认策略 |
|---|---|---|---|---|
| **Tier 1：核心强推荐**（默认工具箱） | `OP-08`、`OP-05`、`OP-03`、`OP-19`、`OP-20`、`OP-21` | 1D 全序比较、显式结构/角色 Join、极稀疏 Filter、多模型目录替代、稀疏高 FP 单侧级联、多路 Join 扇出预算分配 | `OP-08`: `0.02–0.04×`（跨全模型）；`OP-05`: `0.04–0.22×`；`OP-03`: `0.40–0.53×`（CloudDM）；`OP-19`: `0.09–0.21×` 云端成本；`OP-20`: `0.37–0.58×`；`OP-21`: `0.27–0.44×` 且多元组 FP 降 `73%–100%` | **满足前提即优先进入候选计划搜索** |
| **Tier 2：条件推荐**（强结构前提触发） | `OP-13a`、`OP-14`、`OP-15`、`OP-17`、`OP-02a`、`OP-01`、`OP-10(DM批装)`、`OP-06(BinCascade)` | 键值/日期 CPU 规则编译、稀疏显式缺失 Filter、子方面稀疏 Join、强模型无标尺传递图、CloudDM 强比较自连接、长文批装、重文本多列稀疏 Join | `OP-13a`: `0.16–0.38×`；`OP-14`: `0.03–0.06×`；`OP-15`: `0.67–0.69×`；`OP-17`: `0.15–0.31×`（强模型）；`OP-02a`: `0.32×`（CloudDM）；`OP-01`: `0.48–0.67×`（CloudDM）；`OP-10`: `0.58–0.82×`；`OP-06`: `0.42–0.48×` | **仅当静态检查 + 必要探针全部通过其硬护栏时启用** |
| **Tier 3：极窄受限候选**（默认关闭） | `OP-09`、`OP-11`、`OP-13b`、`OP-16`、`OP-22(CPU+9B)` | `Tacit-9B` 全序质量前沿、高复用 $M \ge 8$ 非数值 Map、弱模型理解修补、后置高重合 `ov≥0.40`+CloudDM、中高基率词法 `V-record` | 各自仅在高度特化象限击败同族强竞争者，离开该象限立即劣化 | **默认 OFF；仅特化规则命中时按显式开关触发** |
| **Tier 4：正式淘汰**（永久剪枝） | `OP-02b`、`OP-04`、`OP-06(3态)`、`OP-07`、`OP-12`、`OP-17(弱模型/Rand-BP)`、`OP-18`、`OP-20(LenBkt)`、`OP-22(BGE+9B/Homo)` | 已被更简公平对照严格支配（`OP-04→OP-03`、`OP-02b→ShortCircuit`、`OP-06(3态)→BinCascade`、`OP-07→B0-Cal`、`OP-12→Shared-kB/OP-20`）或被物理下界证伪（`OP-18`） | 无帕累托占优点；部分引入灾难性偏误（如 `OP-12` 锚定盲从 `20–44%`） | **永久移出计划搜索空间**（仅 `OP-18` 保留超长文档+原生增量 KV 引擎的理论重评条款） |

> **公平对照底座的独立价值**：22 项核算同步证实，有两类最初作为“公平对照（Fair Control）”引入的机制本身就应成为优化器的**一等基础物理算子**：
> 1. **零成本 1D 后处理校准 `B0-Cal`**（击败 `OP-07`，消除原始阈值偏差）；
> 2. **共享输入多头 `Shared-kB` / `DM-MultiQ` 与短路合取 `B0-ShortCircuit`**（在稀疏 Join 上优于 `OP-03`，在所有合取上支配 `OP-02b`，在批改上全面支配 `OP-12`）。

---

## 3. 超参数分类与五类获取机制（超参数从哪里来？）

把 22 个算子需要的所有输入拆解后，可严格归入**三类参数**与**五条获取渠道**。优化器不应把不同性质的参数混在一起手工调参。

### 3.1 三类参数的职责边界

| 参数大类 | 典型代表 | 归属与可变性 | 若缺失会产生什么后果 |
|---|---|---|---|
| **① 外部目标与环境预设**（Objective & Pricing Presets） | $(R_{\mathrm{TP}}, L_{\mathrm{FP}}, L_{\mathrm{FN}})$、成本换算 $\lambda$ 或资源预算 $B$、单价向量 $\boldsymbol{\kappa} = \{\kappa_m\}$、最小召回/真匹配守卫（如 `TP > 0` 或 $\text{FNR}_{\max}$）、单侧误拒上限 $\delta_{\mathrm{rej}}$ | 由**用户 SLA / 系统管理员**在查询前给定；属于优化目标与外生约束，不是算子可自由篡改的调优项 | 风险决策无定义（`OP-01/02a/05/08/14/19/20/22` 无法求阈值或路由动作）；多模型/级联易落入稀疏全判负塌缩 |
| **② 结构与接口配置参数**（Structural & Execution Configs） | 块大小 $k$（`OP-01b/03/10`）、槽位/分桶数 $L$ 或 $m$（`OP-08/09`）、预算比例 $\beta$（`OP-21`）、复用次数 $r$ / $M$（`OP-11/13`）、字段视图切分 $D_{\mathrm{short}}$（`OP-06`）、模型角色分配 $(S, L)$ | 由**优化器根据静态元数据与算子结构法则选择**（离散小集合，如 $k \in \{4,8\}, L=9$） | 破坏回本不等式或诱发结构失效（如 `OP-09` 取 $m \ge 8$ 或 `OP-01a` 误删 `11` 态） |
| **③ 统计、校准与门控参数**（Statistical & Calibration Params） | Platt 校准 $(a,b)$、兼容矩阵 $W$（`OP-05`）、经验混淆矩阵 Beta 后验（`OP-19`）、分支/格子条件风险表（`OP-20/22`）、阈值 $(\tau_{\mathrm{zero}}, \tau_{\mathrm{lo}}, t_{\mathrm{rej}}, \tau_{\mathrm{semi}}, \tau_{\mathrm{pos}}, \tau_{\mathrm{neg}})$、规则编译产物与门控结果（`OP-13a`） | 与**具体查询谓词 $P$、数据分布及目标模型 $M$ 强耦合**，必须通过数据估计并受严格泛化域约束 | 跨谓词盲迁直接崩塌（实证见 `OP-01 Q069`、`OP-14 Q067`、`OP-19 Q065`） |

### 3.2 五类获取渠道与计费/泛化边界

| 渠道 | 名称 | 可获取的参数 | 计费开销 | 适用域与硬限制 |
|---|---|---|---|---|
| **A** | **用户 / 系统 SLA 声明** | $(R_{\mathrm{TP}}, L_{\mathrm{FP}}, L_{\mathrm{FN}})$、$\lambda$ 或 $B$、延迟上限、$\delta_{\mathrm{rej}}$、$\boldsymbol{\kappa}$、召回底线 | `0` | 若用户仅给精度/召回约束而非 $\boldsymbol{\ell}$，可通过拉格朗日对偶或预设档位（均衡 `(1,1)` / 高精度 `(5,1)` / 高召回 `(1,5)`）映射；模型单价 $\kappa_m$ 来自实际 API 账单或本地 GPU 秒实测 |
| **B** | **零成本静态元数据 / CPU 预检** | 逻辑算子类型、表基数 $n$ 与候选对规模 $N$、列长度 $L_D$、短视图压缩比 $c_s/c_0$、CPU 文本重合度 $\rho_{\mathrm{ov}}$、连接拓扑超图、查询计划内共享复用次数 $r$/$M$、规则字段名 AST 审计、对称/传递/存在性语法线索 | 仅微秒级 CPU（记作 `0` 模型费） | **永远是第一道过滤门**：所有能被静态条件否决的算子（如 `OP-06` 中 $c_s/c_0 > 0.45$、`OP-16` 中 $\rho_{\mathrm{ov}} < 0.40$、`OP-08` 中 $n < 6$）必须在此零成本剪枝，绝不浪费探针 |
| **C** | **离线历史目录（`V-record` 同谓词复用）** | Platt 校准 $(a,b)$、兼容矩阵 $W$（`OP-05`）、模型混淆矩阵与 Beta-UCB（`OP-19`）、分支/格子路由表（`OP-20/22`）、历史 `OP-13a` 规则与 `OP-14` 阈值 $t_{\mathrm{rej}}$、TF-IDF 词法代理（`OP-22`） | 查询期 `0`（离线建设已摊销） | **严格限定在同一任务契约 $\mathcal{S}$、同一谓词 $P$、同一模型版本 $M$ 下的新记录批次（`V-record`）**。严禁跨未见谓词（`V-query`）盲迁离线阈值或粗粒度任务族画像 |
| **D** | **在线零金标签付费探针（`V-query` 冷启动）** | 无历史目录时的：估计基率 $\hat{\pi}_0$、双负率（`OP-08`）、标尺/对偶探针 AUC（`OP-08/14`）、在线 $W$ 拟合（`OP-05`, $m=80$）、规则自检门控（`OP-13a`, $m_{\mathrm{ver}}=32$）、模型相对混淆剖析（`OP-19`, $n_p=32$）、零金标签分支级联路由（`OP-20`, $n_p=64$）、Pass-1 全扫扇出权重 $\hat{w}_e$（`OP-21`） | **必须全额计入计划总成本 $H_{\mathrm{probe}}$**（但探针上已由强模型跑出的记录可直接复用最终答案，不重复计费） | 需满足**规模摊销门槛**（如 $N \ge 150$ 或 $N \gg n_p$），且必须防范下文 §3.3 实证发现的三大在线探针陷阱 |
| **E** | **解析闭式推导（Analytical Derivation）** | Bayes 提交阈值 $\tau^* = \frac{L_{\mathrm{FP}}}{R_{\mathrm{TP}}+L_{\mathrm{FP}}+L_{\mathrm{FN}}}$、局部复核边际判据 $R_{\mathrm{commit}} - R_{\mathrm{ver}} > \lambda c_v$、级联回本上限 $r_{\mathrm{esc}} < 1 - c_S/c_L$、预算上限 $\beta < 1 - c_S/c_L$、早退回本 $e > c_s/c_0$、最小复用数 $M^*$、由 $\hat{\pi}_0$ 推导最优群组块大小 $k^* \approx \lfloor c / \hat{\pi}_0 \rfloor$ | `0`（由渠道 A–D 输出直接算出） | **能闭式推导的绝不手调**：把自由超参数压缩到最少，只保留真正依赖数据分布的统计量交给渠道 C/D |

### 3.3 22 算子实证揭示的四大参数获取陷阱与强制护栏

这四条陷阱均在冻结验证集 `V` 上真实复现，必须在优化器参数估计层写死防护：

1. **陷阱一：稀疏查询下的“全判负塌缩”（Sparse-Recall Collapse）**
   - **复现点**：`OP-19` 在 `(1,1)` 权重下选中 `BGE`（`TP=0`）；`OP-20` CloudDM 在高价 $\lambda c_L > \pi_0$ 时对 `Q063/Q066` 将正负双分支均路由为 `C0`（`TP=0`）。
   - **根因**：当基率 $\pi_0$ 极低且单次强模型折算价 $\lambda c_L > \pi_0$ 时，无约束最小化线性期望净损失的数学全局最优解恰恰是“拒绝一切、一分钱不花”。
   - **护栏**：对需要召回真匹配的稀疏查询，渠道 A 必须显式传入高召回权重（如 `L_FN ≫ L_FP` 或增大 $R_{\mathrm{TP}}$）或附加 `TP > 0` / 最小召回可行性约束（并在效率审计中同步检查 `Tok/TP`）。
2. **陷阱二：在线探针的“参考盲区”（Reference Blind Spot）**
   - **复现点**：`OP-19 Probe(32)` 用 `Qwen27B` 或 `CloudDM` 作为无金标签伪真值时，在 `Q065/Q066` 等廉价模型局部优于参考模型的题上，所有偏离参考的正确预测均被计作分歧误差，导致无法识别“小模型反超强模型”。
   - **护栏**：渠道 D 的在线参考探针**仅在参考模型 $L$ 具有领域质量支配前提下使用**；若无支配保证，禁止仅靠在线探针做跨模型替代，需退回稳健默认模型或离线校准目录。
3. **陷阱三：在线探针的“零阳性空真盲区”（Zero-Positive Probe Blindness）**
   - **复现点**：`OP-13a` 在未见极稀疏题 `Q080` 上，编译器幻觉出错误字段（用 `Brand` 字段判原产国），因 $m_{\mathrm{ver}}=32$ 探针切片中强模型参考阳性数 $\tilde{P}_{\mathrm{probe}} = 0$，导致 $e_{\mathrm{FN}} = 0$ 空真通过门控，放行了错误规则。
   - **护栏**：任何依赖伪阳性验证假阴性率的在线门控（`OP-13a`、`OP-14`、`OP-15`），放行拒绝分支除要求 $e_{\mathrm{FN}} \le \tau_{\mathrm{FN}}$ 外，**必须同时满足最小阳性支持数 $\tilde{P}_{\mathrm{probe}} \ge 3$**（否则主动增大/分层补采探针或保守熔断），并在 `OP-13a` 上叠加零成本目标字段名 AST 静态审计。
4. **陷阱四：弱参考引发的“假熔断”（Weak-Reference False Abort）**
   - **复现点**：`OP-13a` 在 `Q036`（2010 年前上市）上，CPU 规则实际零漏检（`F1 = 0.919`），但用自身误报严重的 `Qwen3.5-9B`（`F1 = 0.386`）做探针参考时，参考模型自身错误被当成规则错误，导致正确规则被假熔断。
   - **护栏**：渠道 D 的探针仲裁者 $L_{\mathrm{ref}}$ 必须具备可靠单边精度（优先使用原生 DM 如 `CloudDM` / `Tacit-9B` 或强 LLM `27B`），禁止用低 F1 弱模型充当编译规则或级联路由的伪金标准。

---

## 4. 全部 22 算子执行条件、模型原语、完整超参数清单与获取方式总表

> **记号约定**：
> - **参数获取渠道**：**`[A]`** 用户/系统预设、**`[B]`** 静态元数据/CPU、**`[C]`** 离线 `V-record` 目录、**`[D]`** 在线 `V-query` 付费探针、**`[E]`** 解析闭式推导。
> - **底层执行原语（对齐[优化层次与执行原语 §三](../../query-optimization-correspondence.md)）**：
>   - **DM 原语**：`DM-noul`（单命题二元判断，含 `Tacit yes_no`）、`DM-MultiHead`（单 `input` 多头并行 `noul`，即 `Shared-kB`/`DM-MultiQ`）、`DM-Choice`（互斥有限状态/分类分布）、`DM-Score`（有序 Rubric 分布评分）；
>   - **LLM 原语**：`LLM-Judge(1-tok)`（单 token 二元判别/logprob 读出）、`LLM-Classify(1-tok)`（单 token 多分类/多态分布读出）、`LLM-Score(1-tok)`（单 token 有序档位分布读出）、`LLM-CFG-Extract`（语法约束 JSON Schema 结构化抽取）、`LLM-Gen-Code`（生成只读 Python/正则程序）、`LLM-Gen-Rubric`（生成查询级评分标尺）、`LLM-Gen-Agg`（集合级域签名聚合生成或自由摘要）；
>   - **Reranker / Embedding 原语**：`Reranker-Score`（Cross-Encoder 条件相关性标量打分，如 `bge-reranker-v2-m3`）、`Embed-Encode`（Bi-Encoder 行级向量编码与余弦检索，如 `Qwen3-Embedding-8B`）；
>   - **CPU 确定性辅助**：`CPU-Conv`、`CPU-MatMul`、`CPU-Rule/AST`、`CPU-Graph/TC`、`CPU-Diff`、`CPU-TFIDF`。

### 4.1 Tier 1：核心强推荐算子（优化器默认工具箱）

| 算子 | 模型原语（Primitives） | 适用逻辑算子与硬执行前提 | 完整超参数清单（按 ①预设 / ②结构 / ③统计） | 参数获取方式（`V-record` vs `V-query`） | 实证优势区间与硬禁用边界 |
|---|---|---|---|---|---|
| **`OP-08`**<br>[Score 分布卷积](08-score-distribution-convolution.md) | **主**：`DM-Score` / `LLM-Score(1-tok)` + `CPU-Conv`<br>**回退（可选）**：`DM-noul` / `LLM-Judge(1-tok)`<br>*（Embed/Reranker 不原生支持）* | **逻辑**：比较型自连接（`8b`）<br>**前提**：无条件 1D 全序/弱全预序 $P(a,b)\Leftrightarrow f(a)>f(b)$；去重基数 $n \ge 6$；低双负率 $\le 0.25$ 且标尺恢复探针 `AUC ≥ 0.85` | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、`[A]`<br>② 有序离散档位数 $L=9$（`Rubric`）、零回退开关 $r=0\%$（9B 禁开临界带回退）<br>③ 1D Platt 校准 $(a,b)$、决策阈值 $\tau^*$、可选临界带半宽 $\tau_{\mathrm{gate}}$ | • $n$、谓词比较结构：`[B]`<br>• $\tau^*$：`[E]` $\frac{L_{\mathrm{FP}}}{L_{\mathrm{FP}}+L_{\mathrm{FN}}}$<br>• `V-record`：$(a,b)$ 取 `[C]`<br>• `V-query`：先用小样本 `[D]` 测双负率与标尺 AUC；均衡 `(1,1)` 下可零校准用 `Conv-L9(Raw)`，非对称 `(5,1)/(1,5)` 须 `[D]` 拟合 $(a,b)$ | **优势**：跨全部三类模型 `0.02–0.04×`（CloudDM `F1 0.904, AUC 0.970`），全面压制 `OP-02a`/`OP-09`/`Shared-4B`<br>**硬禁**：任何条件偏序（`Q069`）、对称等价连接；9B 弱模型禁叠 `B0` 回退（回退悖论） |
| **`OP-05`**<br>[因子化软属性矩阵](05-factorized-soft-attr-matrix-choice.md) | **主**：`DM-Choice` / `LLM-Classify(1-tok)`（行级属性）+ `CPU-MatMul`<br>**回退**：`DM-noul` / `LLM-Judge(1-tok)`<br>**对称对照**：`Embed-Encode` | **逻辑**：多对多 Semantic Join / 固定类别 Group By<br>**前提**：关系可经有限属性集 $\mathcal{A},\mathcal{B}$（规模 $K\approx 6\text{–}12$）软因子化；表规模 $n \ge 10$；行级属性抽取后双线性分离度 `AUC` 高 | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、单侧漏检容忍度 `[A]`<br>② 离散属性词表 $\mathcal{A}, \mathcal{B}$（含显式 `Missing` 槽）、平滑先验 $\alpha$<br>③ 兼容矩阵 $W \in \mathbb{R}^{\lvert\mathcal{A}\rvert\times\lvert\mathcal{B}\rvert}$、Platt 校准 $(a,b)$、单侧安全拒真阈值 $\tau_{\mathrm{lo}}$（实证 `0.02–0.05`） | • 显式等价元数据（年份/国家）：`[B]` 构造零成本 $W_{\mathrm{prior}}=\mathrm{diag}(0,1,\dots,1)$<br>• `V-record`：$W, (a,b), \tau_{\mathrm{lo}}$ 取 `[C]`<br>• `V-query` 开放语义：`[D]` 随机抽 $m=80$ 对跑同模型 `B0`（答案直接复用不重复计费）拟合 $W, (a,b)$ | **优势**：显式元数据 `IdPrior+B0` 达 `0.04–0.17×` 零漏检；非对称角色 `Soft+B0` 达 `0.22×`（胜过硬分类与 Embed）<br>**硬禁**：开放细粒度语义（`Q083`/`Q082` 易漏检或退回 `1.03×`）；只做高置信负例早退，疑似正例全送 `B0` |
| **`OP-03`**<br>[概率群组测试](03-probabilistic-group-testing-choice.md) | **主**：`DM-Choice` / `LLM-Classify(1-tok)`（`BinSplit` 4态 / `CW-k` $k+2$态）<br>**拆块回退**：`DM-noul` / `LLM-Judge(1-tok)`<br>**Join 竞品**：`DM-MultiHead` | **逻辑**：极稀疏 Semantic Filter（及部分短锚点稀疏 Join）<br>**前提**：极低阳性基率 $\hat{\pi}_0 \lesssim 2\%$（Filter）；模型具基本群组识别能力 | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、零提交漏检容忍度 `[A]`<br>② 变体选择（CloudDM 首选 `BinSplit-8`；本地 `CW-8`）、块大小 $k \in \{4, 8\}$<br>③ 零块 Platt 校准 $(a_0,b_0)$、零提交阈值 $\tau_{\mathrm{zero}}$（CloudDM `0.90` raw / `0.85` cal；`Tacit 0.85`；`Qwen9B 0.95`）、唯一见证阈值 $\tau_{\mathrm{uniq}}$ | • 块大小 $k$：`[E]` 随 $\hat{\pi}_0$ 取（$\hat{\pi}_0 \le 2\% \Rightarrow k=8$）<br>• `V-record`：$\hat{\pi}_0, (a_0,b_0), \tau_{\mathrm{zero}}$ 取 `[C]`<br>• `V-query`：先 `[D]` 小样本估 $\hat{\pi}_0$；CloudDM `BinSplit-8(raw, 0.90)` 可免校准零损启动；本地模型须 `[C/D]` 校准 | **优势**：极稀疏 Filter 上 CloudDM `0.40–0.53×, fnZ=0`（大幅击败 `Shared-8B 0.76×`），本地 `0.64–0.82×`<br>**硬禁**：稠密查询 $\hat{\pi}_0 \ge 15\%$ 全模型硬禁；稀疏 Join 在 CloudDM 上优先零回退 `Shared-4B/8B`（`0.49–0.62×`）；`Qwen9B` Join 禁 `OP-03` |
| **`OP-19`**<br>[经验混淆矩阵模型替代](19-empirical-confusion-model-substitution.md) | **多模型池调度**：统筹 `Reranker-Score`（`bge-m3`）、`LLM-Judge(1-tok)`（`9B/27B`）、`DM-noul`（`Tacit`/`CloudDM`） | **逻辑**：二元 Filter / Join / Judge（模型池选择层）<br>**前提**：存在异构候选池 $\mathcal{M}$（如 `{BGE, Qwen9B, Tacit9B, Qwen27B, CloudDM}`）；`V-record` 有历史目录，或 `V-query` 满足强参考支配且 $N \ge 150$ | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、折算系数 $\lambda$（或硬预算 $B$）、模型单价向量 $\boldsymbol{\kappa}$、稀疏 `TP > 0` 守卫 `[A]`<br>② 候选池 $\mathcal{M}$、置信分位 $z_{\mathrm{ucb}}$（Beta-UCB 保守度）、在线探针规模 $n_p$（默认 `32`）<br>③ 每模型经验混淆计数 $(n_{\mathrm{TP}}, n_{\mathrm{FP}}, n_{\mathrm{TN}}, n_{\mathrm{FN}})$、估计基率 $\hat{\pi}_0$、BGE 阈值 | • $\boldsymbol{\kappa}, \boldsymbol{\ell}, \lambda$：`[A]`<br>• 最优模型 $o^*$：`[E]` $\arg\min_o [\widehat{\mathcal{L}}_{\mathrm{UCB}}(o)+\lambda\bar{c}_o]$<br>• `V-record`：混淆计数与 $\hat{\pi}_0$ 取 `[C]`（零探针费）<br>• `V-query`：`[D]` 在哈希前缀 $n_p=32$ 条上并行跑强参考与候选池（全额计费 $H_{\mathrm{probe}}$） | **优势**：5 模型云+本地池 `V-record` 仅用 `0.09–0.21×` 云端成本逼近 `Oracle`（比全云降净风险 `0.046–0.159`）<br>**硬禁**：严禁跨谓词迁移 `BGE` 阈值或粗任务族画像；无强参考支配时防**参考盲区**；稀疏题禁无守卫 `(1,1)` 放行 `BGE(TP=0)` |
| **`OP-20`**<br>[无 logit 非对称经验级联](20-logit-free-asymmetric-cascade.md) | **廉价代理 $S$**：黑盒二值 `LLM-Judge(1-tok)`（`9B`）或阈值化 `Reranker-Score`（`bge-m3`）<br>**强复核 $L$**：`DM-noul`（`CloudDM`/`Tacit`）或 `LLM-Judge(1-tok)`（`27B`） | **逻辑**：稀疏高误报（或单侧误差不对称）Filter / Join<br>**前提**：廉价代理 $S$（仅需离散二值输出 $\hat{y}_S \in \{0,1\}$）至少有一侧分支高纯度；强复核器 $L$ 显著更准且 $c_S < c_L$ | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、$\lambda$、$(c_S, c_L)$、稀疏召回守卫（当 $\lambda c_L > \pi_0$ 时强制激活）`[A]`<br>② 仅用 2 分支 `OP20-Branch`（禁用 `LenBkt`）、Beta(1,1) 平滑与收缩权、在线探针量 $n_p=64$<br>③ 分支条件正率 $\hat{p}_z$、升级后联合条件分布 $(q_{z,\ell}, \hat{p}_{z,\ell})$、每分支离散动作 $a_z \in \{\mathrm{C0}, \mathrm{C1}, \mathrm{ESC}\}$ | • 路由动作 $a_z$ 与回本界 $r_{\mathrm{esc}} < 1 - c_S/c_L$：`[E]` 由 $R_{\mathrm{commit}}(z)-R_{\mathrm{esc}}(z) > \lambda c_L$ 闭式求得<br>• `V-record`：分支条件统计取 `[C]`<br>• `V-query`：`[D]` 抽 $n_p=64$ 条跑 $(S, L)$ 配对（零金标签以 $L$ 作参考，答案复用） | **优势**：`Qwen9B→CloudDM` 达 `0.37–0.52×`（`Q065/Q066/Q041` 追平或超 CloudDM），全面击败需 logits 的 `Logit-Uncert`<br>**硬禁**：禁用 `OP20-LenBkt`（留出集过拟合）；禁用双侧都弱的代理；$\lambda c_L > \pi_0$ 时必须加最小召回守卫 |
| **`OP-21`**<br>[拓扑扇出权重感知混合分配](21-topology-fanout-mixed-allocation.md) | **Pass-1**：`LLM-Judge(1-tok)`（`9B`，禁 `Reranker-Score`）+ `CPU-Graph`（扇出估计）<br>**Pass-2**：`DM-noul`（`CloudDM`）或 `LLM-Judge(1-tok)`（`27B`） | **逻辑**：三表及以上多路语义 Join（`Chain`/`Star`/`Mixed`/`Triangle`）<br>**前提**：(a) Pass-1 小模型 $S$ 具备基本语义排序能力（用 `9B`，禁 `BGE`）；(b) 强模型 $L$ 在子谓词有真召回；(c) 成本比 $c_S/c_L < 1-\beta$ | ① 完整多元组错误权重 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、总复核预算比例 $\beta \in (0, 1 - c_S/c_L)$（实证 `10%–25%`）、$(c_S, c_L)$ `[A]`<br>② 优先级打分公式固定为 `OP21-FanPos`：$s(e)=(\hat{w}_e+\epsilon)\cdot\max(\hat{p}_{S,e}, 0.25\,\mathbb{I}[\hat{p}_{S,e}\ge 0.2])$，阻尼 $\epsilon$<br>③ Pass-1 边级校准概率 $\hat{p}_{S,e}$、拓扑扇出权重 $\hat{w}_e$ | • 拓扑连接图结构：`[B]` 从查询 AST 解析<br>• $\beta$ 上界：`[E]` $\beta < 1 - c_S/c_L$<br>• $\hat{p}_{S,e}$ 与 $\hat{w}_e$：**`[D]` 在线自举**——Pass-1 全扫本就是执行第一阶段，由其概率矩阵在 CPU 上免费实时算出每条边的期望扇出 $\hat{w}_e$（`V-record` 仅需复用边级校准器 `[C]`） | **优势**：`Qwen9B→CloudDM` 以 `0.27–0.44×` 成本将 `Star/Mixed` 完整三元组 FP 较 `UncOnly` 砍 `73%–100%`，未见 `V-mixed` 以 `0.41×` 达 `100%` 召回（`UncOnly 0 TP`）<br>**硬禁**：Pass-1 严禁使用在细粒度连接上退化的 `BGE` 估度数 |

---

### 4.2 Tier 2：条件推荐算子（满足硬前置护栏时大省）

| 算子 | 模型原语（Primitives） | 适用逻辑算子与硬执行前提 | 完整超参数清单（①预设 / ②结构 / ③统计） | 参数获取方式（`V-record` vs `V-query`） | 实证优势区间与硬禁用边界 |
|---|---|---|---|---|---|
| **`OP-13a`**<br>[查询级规则编译](13-rule-compilation-scale-building.md) | **编译期**：`LLM-Gen-Code`（生成只读 Python/正则）<br>**执行期**：`CPU-Rule/AST`<br>**门控与残差**：`DM-noul` / `LLM-Judge(1-tok)` | **逻辑**：单行显式键值、日期、数值或精确字段等值 Filter / Join<br>**前提**：目标语义可通过只读确定性 Python/正则从显式字段抽取；存在强参考模型做门控仲裁 | ① 门控严格度 $(\tau_{\mathrm{FN}}, \tau_{\mathrm{FP}})$（推荐 `Strict`: `0, 0`）、编译模型相对单价 $\kappa$ `[A]`<br>② 探针样本数 $m_{\mathrm{ver}}=32$、编译少样本数 $m_{\mathrm{ex}}$、AST 只读白名单、复用次数 $r$、最小阳性支持数 $\tilde{P}_{\min}=3$<br>③ 生成规则代码 $f_{\mathrm{rule}}$、分枝独立解锁标志 `(allow_acc, allow_rej)`、字段名静态一致性检查结果 | • 复用次数 $r$、目标字段集合与 AST 静态检查：`[B]`<br>• 回本判断：`[E]` $\frac{H_{\mathrm{comp}}}{rNc_0}+\frac{m_{\mathrm{ver}}}{N} < 1-r_{\mathrm{abs}}$<br>• `V-record`：复用已验证的 $f_{\mathrm{rule}}$ 与分枝开关 `[C]`<br>• `V-query`：`[D]` LLM 一次编译 + 强参考跑 $m_{\mathrm{ver}}=32$ 探针门控 | **优势**：单次查询即大省（`Q036 0.33–0.38×`, `Q037 0.67–0.82×`, `Q093 0.16–0.18×`），语义边界 `Q088` 安全熔断保费仅 `+0.4%–0.7%`<br>**三条硬红线**：(1) 严禁无门控裸跑；(2) 解锁 `REJECT` 必满足 $e_{\mathrm{FN}}=0 \land \tilde{P}_{\mathrm{probe}} \ge 3 \land$ 字段名一致；(3) 禁用高误报弱模型（`Qwen9B`）当门控参考 |
| **`OP-14`**<br>[极性反转单侧 Reranker](14-polarity-reversed-reranker.md) | **前置早退**：`Reranker-Score`（`bge-reranker-v2-m3` 568M）<br>**下游精判**：`DM-noul` / `LLM-Judge(1-tok)` | **逻辑**：显式属性/实体缺失类否定 Filter（$P_{\mathrm{dual}} \Rightarrow \neg P$ 严格成立）<br>**前提**：低原阳性基率 $\hat{\pi}_0 \le 0.40$；极简去否定改写 `MinDual` 探针 `AUC ≥ 0.90`；预期安全剔除率 $\hat{\alpha} > \max(0.10, 1.5\kappa)$ | ① 单侧误拒风险上限 $\delta_{\mathrm{rej}} \in [0.02, 0.05]$（或 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$）、Reranker 相对单价 $\kappa$（`bge-m3 ≈ 0.06`）`[A]`<br>② 轻模型 `bge-reranker-v2-m3`（禁 8B 配 9B 主模型）、极简去否定对偶文本 $P_{\mathrm{dual}}$<br>③ 单侧早退阈值 $t_{\mathrm{rej}}$、校准映射 $p_{\mathrm{cal}}(s_{\mathrm{dual}})$ | • 否定语法识别与 `MinDual` 改写：`[B]`<br>• 成本回本界：`[E]` $\alpha > \kappa$<br>• `V-record`：$t_{\mathrm{rej}}, p_{\mathrm{cal}}$ 取 `[C]`<br>• `V-query`：`[D]` 小样本跑 `bge + M_main` 验证 $\hat{\pi}_0 \le 0.40$ 与 `AUC ≥ 0.90` 后拟合 $t_{\mathrm{rej}}$（**禁直接跨题迁移全局 logit 阈值**） | **优势**：`Q002 V` 跨三模型安全剔除 `97.0%` 零漏检（CloudDM `EqTk 0.03×, F1 0.957, ΔL=0`）<br>**硬禁**：高基率否定/差异（`Q041/Q067`）、开放语义否定（`Q007/Q040`）、重型 8B Reranker 配 9B 主模型、无校准跨题盲迁阈值 |
| **`OP-15`**<br>[语义签名近似半连接](15-semantic-signature-semijoin.md) | **`15a` 子方面**：`LLM-Gen-Agg`（集合级右表值域签名汇总）+ 探测 `DM-noul` / `LLM-Judge(1-tok)`<br>**`15b` 整文**：`Embed-Encode`（`MaxSim`）<br>**残余精判**：`DM-noul` / `LLM-Judge(1-tok)` | **逻辑**：稀疏双表/多表子方面语义 Join<br>**前提**：$n \ge 20$；预期左表存活率 $\rho^* \le 0.65$；右表值域紧凑可概括；整文向量失效但子方面有区分度 | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、允许的半连接漏检上限 `[A]`<br>② 模式选择（子方面用 `15a LLM-Sig`；整文相似用无生成费 `15b Embed-MaxSim`）、签名批大小 $B$<br>③ 右表域签名 $\Sigma_S$、左表存活阈值 $\tau_{\mathrm{semi}}$（及校准器） | • 表规模 $n_R, n_S$：`[B]`<br>• 回本界：`[E]` $\frac{H_{\mathrm{sig}}+n_R c_{\mathrm{probe}}}{C_{\mathrm{B0}}} + \rho < 1$<br>• $\Sigma_S$：`[D]` 每查询按当前右表 $S$ 在线构建（$O(\lvert S\rvert/B)$）<br>• $\tau_{\mathrm{semi}}$：`[C]` 同谓词复用，或 `[D]` 小样本校准（严禁未校准保守阈值致 $\rho \to 100\%$） | **优势**：整文向量失效的子方面稀疏连接（`Q083`/`Q082`）上行级 `AUC 0.93–1.00`，`Q082 V` 三模型 `0.67–0.69×` 零漏检<br>**硬禁**：整文相似用 `15b Embed-MaxSim`；非对称单侧角色被 `OP-05`（`0.22×`）支配；$n<20$ 或 $\rho^* > 0.65$ 禁用 |
| **`OP-17`**<br>[概率传递闭包自连接](17-probabilistic-transitive-closure.md) | **主动选测边**：复用标准 `DM-noul` / `LLM-Judge(1-tok)`（零新 Prompt）+ `CPU-Graph/TC`（动态等价类 / 二分排序） | **逻辑**：无现成 1D 标尺/属性的等价（`EQ`）或全序（`Ord`）自连接<br>**前提**：关系严格满足对称+传递（`EQ`）或严格全序传递（`Ord`）；**仅限强模型（单边 `AUC ≥ 0.90`）**；`EQ` 需簇数 $K \ll n$ | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$ `[A]`<br>② 关系类型 $T \in \{\mathrm{EQ}, \mathrm{Ord}\}$、算法固定为主动式 `ActOrd-BinSort` / `ActEQ`（禁 `Rand-BP`）<br>③ 桥接确定性阈值 $\tau_{\mathrm{pos}}, \tau_{\mathrm{neg}}$（界定合并/排除/全簇回退） | • 关系代数属性 $T$：`[B]` 谓词声明或小样本传递性审计 `[D]`<br>• 模型能力门槛 `AUC ≥ 0.90`：`[C]` 历史模型档位或 `[D]` 探针<br>• $\tau_{\mathrm{pos}}, \tau_{\mathrm{neg}}$：`[E]` 按 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$ 设对称高置信带（零新 Prompt） | **优势**：CloudDM 零新 Prompt 下 `ActOrd-BinSort` 达 `0.15×`（`F1 0.869 > B0 0.834`）、`ActEQ` 达 `0.31×` 零损；可作 `OP-08`/`OP-05` 不可用时的零提示词兜底<br>**硬禁**：全模型禁 `Rand-BP`；弱 9B 模型禁 `ActOrd/ActEQ`（误差闭包扩散）；非传递兼容关系与稀疏孤点 $K \approx n$ 禁用 |
| **`OP-02a`**<br>[3-way 约束压缩 `T7_absorb`](02-constrained-conjunction-choice.md) | **主**：`DM-Choice`（7态 `T7_absorb`，仅推荐 CloudDM）<br>**回退**：`DM-MultiHead`（`Shared-6B`）或 `DM-noul`<br>*（LLM 可用 `LLM-Classify(1-tok)` 但实证不达标）* | **逻辑**：强比较自连接（三元组 6 条有向边联合）<br>**前提**：**仅限云端原生 DM（`gemini-decision-1`）**；严格全序率 $\ge 85\%$；且 `OP-08` 不可用（无 1D 标尺）时作为次选 | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、`[A]`<br>② 7 态布局 `T7_absorb`（6 个全序排列 + 1 个吸收态 $G$）+ 共享回退 `S6`<br>③ 吸收态回退门限 $\tau_G$（实证 `0.50`）、6 边 Platt 校准 $(a,b)$、决策阈值 $\tau^*$ | • $\tau^*$ 与回本界 $3L+q_{\mathrm{T7}}+rC_{\mathrm{fb}} < 12L+6q_0$：`[E]`<br>• `V-record`：$(a,b)$、严格全序率取 `[C]`<br>• `V-query`：`[D]` 小样本验证严格全序率 $\ge 85\%$ 并拟合校准器 | **优势**：CloudDM 强比较自连接达 `Tok 0.32×`, `Tok/TP 0.29×`, `F1 0.854 > B0 0.839`<br>**硬禁**：本地 9B 禁用；有 1D 标尺时被 `OP-08`（`0.02–0.04×`）严格支配；严格全序率低或存在 `11` 态时禁用 |
| **`OP-01`**<br>[自连接联合状态与选优](01-self-join-joint-choice.md) | **主**：`DM-Choice`（4态 `J4_strict` / 多路选优 `OP-01b`，仅推荐 CloudDM）<br>**局部复核**：`DM-noul`<br>**竞品**：`DM-MultiHead`（`Shared-kB`） | **逻辑**：二路自连接（`01a`）与稀疏固定锚点多路选优（`01b`）<br>**前提**：**仅限云端原生 DM（`gemini-decision-1`）**；`01a` 须保留完整 4 态 `J4_strict`（仅已证严格反对称可用 `J3`） | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}}, \lambda)$、局部复核成本 $c_v$ `[A]`<br>② `01a` 4 态布局 `J4_strict`；`01b` 块大小 $k=4$、复核触发门限 $s=0.70$、单块复核数 `top2`<br>③ 边缘校准 $(a,b)$、单边复核判定、跨谓词阳性率偏移守卫 | • $\tau^*$ 与局部复核条件 $R_{\mathrm{commit}}-R_{\mathrm{ver}}>\lambda c_v$：`[E]`<br>• `V-record`：$(a,b)$ 取 `[C]`<br>• `V-query`：严禁静态 `D-pool-cal`，须 `[D]` 在线阳性率一致性探针（偏离即退 `Shared-2B/B0`） | **优势**：CloudDM 上 `V-record` 与对称多列 `Q081` 达 `0.48–0.67×` 且 F1 持平/反超 `B0`<br>**硬禁**：本地 9B（含 `Tacit-9B`）禁用；对称谓词严禁裁剪 `11` 态；弱基线新谓词（`Q069`）须探针熔断；与 `Shared-kB` 同级竞价 |
| **`OP-10`**<br>[DM 批装与单 token 底座](10-kv-fork-probe.md) | **CloudDM**：`DM-MultiHead`（`DM-MultiQ` / `Shared-kB`）<br>**LLM**：`LLM-Judge(1-tok)` + 引擎级前缀 KV 分叉（RadixCache） | **逻辑**：同文档多谓词 Filter（`DM-MultiQ`）与长左短右固定锚点 Join（`Shared-kB`）；LLM 单 token 读出底座<br>**前提**：CloudDM 共享正文长度 $L_D \ge 150\text{–}200$ tok、批内并发谓词/候选数 $k \ge 3\text{–}4$ | ① 预算/延迟目标 `[A]`<br>② 共享批大小 $k$（`MultiQ` $k \ge 3$；`Shared-kB` $k \in \{4, 8\}$）、LLM `max_tokens=1, logprobs=20`、有效质量守卫 $M_{\mathrm{valid}}$<br>③ 可选同题 `D` 校准器 $(a,b)$ | • $L_D, L_{q,\mathrm{head}}, k$ 与后端架构类型：`[B]`<br>• 压缩比 $\frac{1+k(L_q/L_D)}{k(1+L_q/L_D)}$：`[E]`<br>• 校准器：`[C]`（质量与 `B0` 隔离等价，零校准亦可无损运行） | **优势**：CloudDM 长文 `DM-MultiQ` 达 `0.78–0.82×`（`2.6×` 提速），长左短右 `Shared-4B` 达 `0.58×` 且零回退无损；LLM 单 token 读出为所有 LLM 算子公共底座<br>**受限**：本地 Mamba 混合架构（`Qwen3.5-9B`）KV 分叉在常规文本上仅 `1.04–1.14×` 几乎无加速，需纯 Transformer 长文才有效 |
| **`OP-06(BinCascade)`**<br>[短视图二元渐进级联](06-progressive-tristate-view-choice.md) | **阶段 1（短视图）**：`DM-noul` / `LLM-Judge(1-tok)`<br>**阶段 2（全量）**：`DM-noul` / `LLM-Judge(1-tok)` | **逻辑**：多列重文本稀疏 Join（显式 3 态已淘汰）<br>**前提**：(a) 短视图与全量长度比 $c_s/c_0 \le 0.45$；(b) 短视图高置信拒真早退率 $e > c_s/c_0 + 0.15$ | ① $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$、误拒容忍度 `[A]`<br>② 授权短视图列投影 $D_{\mathrm{short}}$（如仅标题/摘要）<br>③ 短视图拒真阈值 $\tau_{\mathrm{neg}}$（及校准器） | • $c_s/c_0$ 与授权列集：`[B]` 免费计算<br>• 回本条件 $e > c_s/c_0$：`[E]`<br>• $\tau_{\mathrm{neg}}$ 与预期早退率 $e$：`[C]` 同谓词目录，或 `[D]` 小样本试运行估计 | **优势**：4 列重文本稀疏 Join（`Q086`）达 `0.42–0.48×, fn=0`<br>**硬禁**：单表短文本 Filter（$c_s/c_0 > 0.45$）全败禁用；显式 3 态 `TriState-Choice` 永久淘汰 |

---

### 4.3 Tier 3：极窄受限候选（默认关闭，仅特化条件命中时启用）

| 算子 | 模型原语（Primitives） | 唯一合法触发象限 | 关键超参数与获取方式 | 淘汰/禁用边界 |
|---|---|---|---|---|
| **`OP-09`**<br>[真实锚点分箱](09-anchor-binning-choice.md) | **排序**：`DM-noul`（`Tacit-9B`）<br>**分箱**：`DM-Choice`（`m+1` 态，亦支持 `LLM-Classify(1-tok)`）+ `CPU-Conv` | 仅 **`Tacit-9B`** 上的 1D 全序比较自连接质量前沿（`Bin-m4(Cal)`, `0.06×`, `AUC 0.961, dL51=-0.214` 胜 `OP-08`） | 锚点数 $m \in \{2,4\}$（`[B]` 按长度分位无泄漏采样）、锚点自排序费用 $H_{\mathrm{sort}}=m(m-1)c_0$（`[D]`）、Platt 校准（`[C]`）、锚点排序器能力 `AUC ≥ 0.75` | CloudDM 与 `Qwen3.5-9B` 上被 `OP-08` 严格支配；禁 $m \ge 8$、禁同桶回退、禁弱比较器自排序与一切偏序 |
| **`OP-11`**<br>[语法约束证据物化](11-grammar-evidence-map.md) | **建设**：`LLM-CFG-Extract`（JSON Schema 约束生成；对照 `LLM-Gen-Agg` 自由摘要）<br>**下游消费**：`DM-noul` / `LLM-Judge(1-tok)` | (1) 显式 **Semantic Map** 本体；或 (2) **$M \ge 8$ 条共享同列且仅依赖扁平显式非数值标量槽位**的 Filter 复用 | 最小复用数 $M^* = \frac{C_{\mathrm{build}}/C_{\mathrm{raw}}}{1-\rho_{\mathrm{exec}}-r}$（`[E]`）、严格单列 JSON Schema（`[B]`）、小样本抽取静默遗漏审计（`[D]`）、`max_tokens` 上限 | 存在严重**静默 `null` 遗漏陷阱**（`Q010 F1 1.00→0.18` 且临界带回退 `0%` 盲区）与幻觉填槽；Join 上被 `FreeSum`/`OP-05` 压制 |
| **`OP-13b`**<br>[查询级标尺建设](13-rule-compilation-scale-building.md) | **建设**：`LLM-Gen-Rubric`（生成标尺文本）<br>**下游精判**：注入 `[E]` 后跑 `LLM-Judge(1-tok)`（弱 LLM 专用） | 仅当**弱本地模型（`Qwen3.5-9B`）存在显著理解偏差**且目标函数权重极大偏向降错（$-\Delta\mathcal{L} > \lambda(\frac{H_{\mathrm{rub}}}{rNc_0}+\frac{\Delta L_{\mathrm{rub}}}{c_0})$） | 标尺前缀增量 $\Delta L_{\mathrm{rub}}$（`[B]`）、$(L_{\mathrm{FP}}, L_{\mathrm{FN}}, \lambda)$（`[A]`）、复用数 $r$（`[B]`）、小样本质量增益验证（`[D]`） | 必然增加 `17%–44%` Token，**绝不计作免模型执行**；**CloudDM 硬禁用**（无收益且在 `Q037` 显著退化） |
| **`OP-16`**<br>[字段级 Diff 残差裁判](16-field-diff-residual-judge.md) | **前置**：`CPU-Diff`（字段/句级差分视图）<br>**下游**：仅限 `DM-noul`（CloudDM）*（Embed/Reranker 结构不适用）* | 仅当前置 Blocking（如 `OP-15`/向量近邻）后进入**近同模板克隆集合（CPU 实测重合度 $\rho_{\mathrm{ov}} \ge 0.40$）** 且下游为 **CloudDM** | CPU 重合度门限 $\tau_{\mathrm{ov}} \ge 0.40$（`[B]` 零成本逐对计算）、无损 `LosslessDiff` 模式、回本界 $\rho_{\mathrm{ov}} > \frac{2L_{\mathrm{tag}}}{L_a+L_b}$（`[E]`） | 常规 SemCEB 自连接重合度仅 `0.0–9.5%` 全禁用；**所有本地 9B（`Qwen9B`/`Tacit9B`）硬禁用**（分区重组诱发灾难误报 `dL51=+2.51~+3.20`） |
| **`OP-22(CPU+9B)`**<br>[异构词法分歧路由](22-heterogeneous-proxy-disagreement-routing.md) | **双廉价代理**：`CPU-TFIDF` + `LLM-Judge(1-tok)`（`9B`）<br>**强复核**：`DM-noul`（`CloudDM`/`Tacit`）或 `LLM-Judge(1-tok)`（`27B`） | 仅在**中高基率词法/数值矛盾的 `V-record` 离线场景**（如 `Q044`，将云端升级率从 `100%→63.5%`, `0.81×` vs `OP-20 1.16×`） | $(L_{\mathrm{FP}}, L_{\mathrm{FN}}, \lambda, c_L)$（`[A]`）、离线 TF-IDF 词法代理 $S_1$ + `Qwen9B` $S_2$、2×2 格子联合条件风险表与动作 $a_g \in \{\mathrm{C0},\mathrm{C1},\mathrm{ESC}\}$（`[C]+[E]`） | 稀疏与未见 `V-query` 退化回 `OP-20`；付费双神经 `BGE+9B` 与同构多采 `Homo-9B×2` 正式淘汰 |

---

### 4.4 Tier 4：正式淘汰算子（优化器永久剪枝清单）

| 淘汰算子 / 变体 | 所用模型原语（Primitives） | 严格支配者或证伪机制 | 实证致命缺陷摘要 | 是否存在理论重评前提 |
|---|---|---|---|---|
| **`OP-02b`**（`Conj4` / `Conj-Direct`） | `DM-Choice`（4态合取） / `LLM-Classify(1-tok)` / 单头 `DM-noul` | `B0-ShortCircuit` | 全象限（含同列双稠密）被短路合取支配，异列合取产生字段并集膨胀 | 无 |
| **`OP-04`**（`OR-Choice` / `OR-mHead`） | `DM-Choice`（$2^m$ 态） / `DM-MultiHead`（$m$ 头 OR） / `LLM-Classify(1-tok)` | `OP-03 CW-k` | 同输入下重叠子集表额外耗 Token，且多匹配块发生不可逆 OR 碰撞（`0%` 准确） | 无 |
| **`OP-06(TriState)`**（显式三态） | 短视图 3 态 `DM-Choice` / `LLM-Classify(1-tok)` | `OP-06(BinCascade)` | 跨全部 3 模型 × 5 题从未击败更简单的二元短视图级联 | 无 |
| **`OP-07`**（见证/反证双分支 `noul`） | 双分支 `DM-MultiHead` / 2×`LLM-Judge(1-tok)` | 零成本 `B0-Cal` | CloudDM `1.16–1.61×` 反退化，9B `1.98–2.43×` 在 `Q098` 塌缩至 `TP=0` | 无 |
| **`OP-12`**（投机批改校验） | 草稿 `LLM-Judge(1-tok)`/`CPU-Rule` → 批改 `DM-Choice` / `LLM-Classify(1-tok)`（$k+2$ 态）+ 回退 `DM-noul` / `LLM-Judge(1-tok)` | `Shared-kB` & `OP-20` | **锚定盲从–回退挤压死锁**：Argmax 盲从 `20–44%`；安全门控 $\tau=0.70$ 后回退 `40–100%` 致成本飙至 `1.28–2.90×` | 无（非思考直出校验器机制级死锁） |
| **`OP-17(弱模型 / Rand-BP)`** | 弱 9B `LLM-Judge(1-tok)` / `DM-noul` + 随机 2-hop `CPU-Graph` | 强模型 `ActOrd`/`ActEQ` | 9B 单边误差沿传递闭包扩散放大（`dL51=+0.42~+1.07`）；随机 2-hop BP 大规模 FP 爆炸 | 无 |
| **`OP-18`**（按块排序流式早退） | 块重排 `Reranker-Score`（`bge-m3`）+ 逐块局部见证 `LLM-Judge(1-tok)` / `DM-noul` | 全文 `B0`（SemCEB 分布） | 稀疏查询 `93–100%` 阴性必扫全篇，评论中位仅 `30–44 tok`，重读 `1.08–2.22×` 且理想下界仍 `1.00–1.05×`，`ChunkOnly` 割裂上下文 | **仅当未来语料同时满足**：长文档 $\lvert D\rvert\ge 2000$ tok、中高基率 $\pi_0 \ge 0.25$、严格局部存在量词、且运行在支持原生增量 KV 状态复用的引擎上时才可重评 |
| **`OP-20(LenBkt)`** | `LLM-Judge(1-tok)` / `Reranker-Score` → 强 `DM-noul` / `LLM-Judge(1-tok)`（含长度分桶） | `OP-20(Branch)` | 2×2 长度分桶在留出集方差过拟合（云/本地均显著退化） | 无 |
| **`OP-22(BGE+9B / Homo-9B×2)`** | `Reranker-Score`+`LLM-Judge(1-tok)` 或 2×采样 `LLM-Judge(1-tok)` → 强 `DM-noul` / `LLM-Judge(1-tok)` | `OP-20` / `OP-22(CPU+9B)` | 付费第二神经代理或同构多采（`2.00×` 底费 + 高共盲率）全场景无法回本 | 无 |

---

## 5. 优化器选型、参数获取与跨层组合闭环

### 5.1 端到端算子选型与超参数解析流程

以下决策流展示优化器如何在收到查询 $(Q, \mathcal{S})$ 与外部预设后，按“**零成本静态检查 → 历史目录查找 → 最小必要在线探针 → 闭式风险决策与护栏执行**”四步闭环选定物理算子与全部超参数：

```mermaid
flowchart TD
    S0["Stage 0 [A]: 冻结外部预设 (R_TP, L_FP, L_FN), lambda/B, 单价 kappa, 召回守卫"] --> S1["Stage 1 [B]: 零成本静态预检 (逻辑算子/基数n/列长/c_s/c_0/重合度/拓扑/复用r)"]
    S1 --> L0{"逻辑算子与结构快速分流"}

    L0 -->|"单行显式键值或日期"| P13["候选 OP-13a: AST白名单 + 字段一致审计"]
    L0 -->|"显式缺失否定 Filter"| P14["候选 OP-14: 构造 MinDual + bge-m3"]
    L0 -->|"1D 全序比较 Self-Join"| P08["候选 OP-08: 标尺卷积 (Tacit-9B可竞 OP-09)"]
    L0 -->|"有限属性或角色 Join"| P05["候选 OP-05: 软属性矩阵 (子方面稀疏竞 OP-15)"]
    L0 -->|"三表及以上多路 Join"| P21["候选 OP-21: 9B Pass-1 + FanPos 枢纽分配"]
    L0 -->|"通用 Filter 或 Join"| PGEN["通用候选: OP-03 / OP-19 / OP-20 / Shared-kB / OP-01 / OP-06"]

    P13 --> CAT{"Stage 2: 命中 V-record 历史目录?"}
    P14 --> CAT
    P08 --> CAT
    P05 --> CAT
    P21 --> CAT
    PGEN --> CAT

    CAT -->|"是 [C]: 同谓词同模型版本"| LOAD["零开销加载校准器/W矩阵/混淆表/路由表/已验证规则"]
    CAT -->|"否 [D]: V-query 冷启动"| CHK{"表规模 N 满足探针摊销且强参考可用?"}

    CHK -->|"是"| PROBE["执行付费在线探针并计入 H_probe (强参考样本答案复用)"]
    PROBE --> SAFE{"通过三大探针护栏? (P_probe>=3 / 无偏离 / 达回本界)"}
    SAFE -->|"是"| DERIVE["Stage 3 [E]: 闭式推导 tau*, 复核条件, 路由动作与预算 beta"]
    SAFE -->|"否 (熔断)"| FALLBACK["安全退回稳健底座 (B0-Cal / Shared-kB / B0-ShortCircuit)"]
    CHK -->|"否 (小表或无强参考)"| FALLBACK

    LOAD --> DERIVE
    DERIVE --> EXEC["执行计划 + 稀疏 TP>0 守卫 + 局部/异常回退闭合"]
    FALLBACK --> EXEC
```

### 5.2 四层物理算子的合法组合与冲突禁止规则

物理算子并非只能单选，而是分布在四个正交优化层上，优化器可按如下层次自底向上或自顶向下组合（**须注意：组合改变下游输入分布时，下游校准参数必须在预筛后的条件分布上重估，不可直接套用未筛选总体校准器**）：

| 优化层 | 可选算子 | 合法上下游组合方式 | 严禁冲突组合 |
|---|---|---|---|
| **Layer 1：确定性 / 廉价前置缩减层** | `OP-13a`（CPU 规则）、`OP-14`（极性反转 Reranker）、`OP-15`（半连接）、`OP-06(BinCascade)`（短视图） | 将未决残余集 $R_{\mathrm{rem}}$ 交由 Layer 2/3 精判闭合；例如 `OP-14 → OP-20` 或 `OP-15 → OP-16(CloudDM)`（仅当 Blocking 后 $\rho_{\mathrm{ov}} \ge 0.40$） | 禁止把 `OP-11` 静默遗漏视图直接喂给高召回精判；禁止 `OP-13a` 未过门控直接截断下游 |
| **Layer 2：跨模型选择与级联层** | `OP-19`（多模型目录替代）、`OP-20`（单侧 2 分支级联）、`OP-22(CPU+9B)`（词法 `V-record` 增强） | 在单谓词上选定最优执行模型 $M^*$ 或 $(S \to L)$ 级联对；`OP-19` 选定单模型后，其内部执行可再叠 Layer 3 同模型结构算子 | 禁止在 `OP-19` 无守卫 `(1,1)` 下选出 `TP=0` 代理；禁止叠加 `OP-12` 投机批改 |
| **Layer 3：同模型原语与结构压缩层** | `OP-08`、`OP-05`、`OP-03`、`OP-02a`、`OP-01`、`OP-10(DM批装)`、`OP-17(强模型)`、底座 `Shared-kB` / `B0-ShortCircuit` / `B0-Cal` | 同模型内降低 `[D]` 传输与前向次数：例如 `OP-05` 过滤后剩余疑似正例送 `Shared-4B`；多谓词 Filter 合并为 `OP-10 DM-MultiQ`；合取谓词按选择率排序走 `B0-ShortCircuit` | `OP-08` 与 `OP-02a/09/17` 在 1D 全序上互斥（CloudDM/9B 选 `OP-08`，`Tacit` 质量前沿才选 `OP-09`）；`OP-03` 在 CloudDM 稀疏 Join 上不与 `Shared-kB` 叠用 |
| **Layer 4：多表拓扑预算分配层** | `OP-21(FanPos)` | 在三表及以上 Join 中，Pass-1 可用 Layer 2/3 选出的小模型 $S$（`9B`），Pass-2 仅把预算 $\beta$ 精准投给高扇出枢纽边的强模型 $L$（`CloudDM`/`27B`） | Pass-1 禁换用 `BGE`；Pass-2 预算不可超过 $\beta < 1 - c_S/c_L$ |

---

## 6. 面向后续优化器设计的已确认结论与开放问题

为避免把未验证假设混入正式系统设计，以下明确区分**已由 22 算子实证坐实的工程铁律**与**留待优化器建模阶段解决的开放问题**：

### 6.1 已实证坐实的优化器设计铁律
1. **结构化分解 > 异构级联 > 批装共享 > 复杂提示工程**：最大量级收益来自改变计算复杂度（`OP-08` `0.02–0.04×`、`OP-05` `0.04–0.22×`、`OP-14` `0.03–0.06×`、`OP-13a` `0.16–0.38×`）与异构模型路由（`OP-19` `0.09–0.21×`、`OP-20` `0.37–0.52×`、`OP-21` `0.27–0.44×`）；纯靠复杂提示/双分支/投机批改（`OP-07`/`OP-12`/`OP-13b` 云端）不仅不省钱，往往反致质量退化。
2. **`V-record` 与 `V-query` 必须作为两套一等执行模式**：同一算子在有历史目录（零探针费、精度接近 Oracle）与冷启动未见谓词（需付 $H_{\mathrm{probe}}$ 且受三大探针陷阱约束）下的最优计划完全不同，优化器必须在成本模型中显式区分二者。
3. **每模型独立核算与能力分级**：`OP-01`/`OP-02a`/`OP-16`/`OP-17` 在云端原生 DM（`gemini-decision-1`）与本地 9B 模型上的行为出现符号级反转（省钱变亏钱、提质变灾难退化），物理算子准入规则必须显式绑定**模型能力档位**而非仅绑定逻辑算子。

### 6.2 待后续计划选择阶段攻关的开放问题
1. **预算约束 $B$ 与价格系数 $\lambda$ 在多算子组合计划中的联合求解**：当前单算子验证大多在给定 $(L_{\mathrm{FP}}, L_{\mathrm{FN}}, \lambda)$ 或单点预算 $\beta$ 下进行；当一条多表复杂查询同时包含多个 Filter 与 Join 节点时，如何全局分配总预算 $B$（类似 `OP-21` 的跨算子推广）尚待算法设计。
2. **跨层组合后的条件分布漂移与重校准**：当 Layer 1 预筛（如 `OP-14`/`OP-15`）截断大部分阴性样本后，进入 Layer 2/3 的基率 $\pi_0'$ 剧烈抬升，下游校准器与级联阈值应如何低成本在线更新（避免触发文献对照中指出的一般化下推校准失效）尚待验证。
3. **自适应探针规模 $n_p$ 停止准则**：当前 `OP-13a`（$m_{\mathrm{ver}}=32$）、`OP-19`（$n_p=32$）、`OP-20`（$n_p=64$）使用固定探针数；在极稀疏新谓词上如何用序贯采样（例如直至观测到 $\tilde{P}_{\mathrm{probe}} \ge 3$ 或达上限 $n_{\max}$）替代固定探针以兼顾成本与安全，值得进一步形式化。
4. **Filter / Join 之外逻辑算子的独立金标签核算**：`OP-08a/8c`（Top-K 与标尺聚合）、发现式 `Group By` 与生成式 `Aggregate` 的端到端效用度量与超参数获取机制尚未在独立金标签基准上完成同等严格的验证。
