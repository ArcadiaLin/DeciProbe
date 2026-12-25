# 实验总览与设计文档

> [归档说明](../../../archive/README.md)　本地输入及原始运行文件未随报告发布。

本文档汇总本项目的核心实验线、数据规模口径、执行状态与结果入口，区分已完成实验与待启动计划。

## 实验总览

+ E0. 前期 Decision Model 敏感性与小切片诊断（已完成）：experiments/semceb-dm/，文档见 [选择顺序与键敏感性](2026-11-20-gemini-decision-choice-order-and-key-sensitivity.md) 与 [小切片诊断目录](../semceb-dm-small-slice-diagnostic)
+ E1. SemStats × SemCEB (sf1000 纯文本) 基线复现（已完成）：experiments/semstats-semceb-sf1000/，文档见 [RESULTS_ANALYSIS.md](semstats-semceb-sf1000/RESULTS_ANALYSIS.md) 与 [PROMPT_DESIGN.md](semstats-semceb-sf1000/PROMPT_DESIGN.md)
+ E2. SemCEB 同源逐行/逐对自标注 (Qwen3.8-27B)（运行中）：experiments/e02-semceb-oracle/
+ E3. Decision Model 语义连接 Primitive 方案成本与质量对比（规划中）：待建（优先基于 `gemini-decision-1`）
+ E4. Decision Model 全量逐行/逐对打分与标注（待定）：待定（复用 E2 切片主键，见下文 E2 补）

---

## E3. Decision Model 语义连接 Primitive 方案成本与质量对比

用途：在 Semantic Join 场景下，系统对比 Decision Model 各种 primitive 使用与组织方案的实际成本和质量表现，摸清不同任务结构与分组规模下的成本曲线及失效边界，为后续“执行顺序 × 调用组织”的联合优化算法提供实测代价模型与可行性支撑（对应 [框架讨论](../../discussions/2026-11-24-dm-semantic-query-optimization-framework.md) 阶段一与假设 H1）。

模型：优先使用云端 `gemini-decision-1`（`https://generativelanguage.googleapis.com/v1beta/decisions`，已验证支持 `noul`、`choice`（至多 255 选项）与单请求多问题 `questions` 扇出（至多 1,000 题）；`score` 接口契约待核验）；后续视需要横向扩展至本地 `Kev-9B` / `AnyJev (Tacit-9B)`。

实验目录：待建

结果汇报：待完成

### 1. 候选 Primitive 使用方案（待细化）

围绕语义连接 $R \bowtie_P S$，重点规划并对比以下几类调用组织方式（具体提示词布局、分组规模 $k$ 与回退策略待进一步研究后冻结）：

1. **P0. 独立逐对基线（Pointwise `noul`）**：每对 $(r, s)$ 单独构造一次 `noul` 请求，作为成本与内部一致性的基准参照。
2. **P1. 共享上下文扇出（Shared-Left Fan-out `noul`）**：单次请求将左表记录 $r$ 放入共享输入，在 `questions` 中并发挂载 $k$ 个右表候选 $s_1, \ldots, s_k$ 的 `noul` 判断，测算随 $k$ 变化的 token 节省、延迟与精度稳定性。
3. **P2. 联合配置打包（Joint-Configuration `choice`）**：将 $k$ 个配对的二元真假组合编码为 $2^k$ 个互斥选项，通过单次 `choice` 分布边缘化还原各配对概率，验证小 $k$（如 $k \in \{2, 3, 4\}$）下的净收益与选项膨胀拐点。
4. **P3. 块级 / 集合级筛查与路由（Setwise / Block `choice` + 回退 `noul`）**：面向低选择率连接，先对一组候选 $(r, \{s_1, \ldots, s_k\})$ 做块状态判断或粗筛（如是否存在匹配），命中后再以 `noul` 核验；重点度量漏检率（FN）与上下文干扰。
5. **P4. 单侧分解 / 有序标尺（`score` 或单侧 `choice` + 兼容矩阵）**：针对满足特定语义结构的谓词（如可比较的有序关系、可解耦角色的属性适配关系），检验 $O(n+m)$ 行级表示叠加同桶/残余核验的真实端到端成本。

### 2. 查询与数据切片（待冻结）

- **主键与渲染对齐**：严格复用 E2 的数据切片主键 `(query_id, left_doc_id, right_doc_id)` 与字段隔离、去 JSON 外壳渲染规范，确保 E2 Join 真值完成后可直接无缝接入端到端质量评测。
- **代表性查询原型（候选）**：计划从 SemCEB Join 中选取覆盖不同关系结构的少量代表题做可控小切片对比，避免结论绑定单一题型：
  + 有序比较型（如 Q64）
  + 稀疏适配 / 耗材型（如 Q87）
  + 一般语义关系 / 跨表连接型（如 Q63 及 1 道 `products ⋈ reviews`）

### 3. 成本与质量计量口径（草案）

- **成本指标（冷/热缓存严格分列，不混用）**：逻辑判定数 $J_2$、物理 HTTP 请求数 $M$、输入 token（区分共享前缀与独立请求）、端到端墙钟延迟 $T$ 与单对均摊耗时；云端单价未核实前 USD 显式记为 `null`。
- **质量指标（同质量约束下比成本）**：
  + **内部保真度（立即可测）**：以 P0 独立逐对 `noul` 为参照，衡量各重组/打包方案引入的判定漂移（F1、Recall/FN 率、概率 MAE 与相关系数）。
  + **端到端对齐（衔接 E2）**：待 E2 的 Qwen3.8-27B Join 真值落盘后，统一回填计算 Precision / Recall / F1 及基数 Q-error。

### 4. 待研究与冻结的开放问题

- [ ] 确定首轮纳入对比的 primitive 方案清单、各方案的精确输入组织（`input` / `instructions` / `criteria` 分工）以及待扫描的分组参数 $k$。
- [ ] 核验 `gemini-decision-1` 对 `score` 原语及批量 `questions` 计费/延迟的实际接口行为。
- [ ] 冻结查询子集、切片规模（如 `sf10` / `sf20`）、随机种子、并发度与最大请求预算。
- [ ] 明确质量约束阈值（例如允许的最高漏检率或与 P0 的最低一致率），用于界定各方案在联合优化器中的合法适用域。

---

## E2. SemCEB 同源逐行/逐对自标注

用途：构建本项目统一的同源逐行/逐对 0/1 真值库，作为后续基数估计算法精度对比，以及算子与查询计划联合优化（离线快速消融）的权威参照。

模型：本地 Qwen3.8-27B（SGLang 部署，拟使用 3 张空闲 A800 80GB 并行推理）。

实验目录：待建（拟 experiments/e02-semceb-oracle/）

结果汇报：待完成

### 1. 不直接把 SemCEB 官方缓存作为唯一真值的原因

官方 ground_truth_cache_gpt-5.4-nano_sf*.json 本质是 gpt-5.4-nano 经 LOTUS 全表执行的汇总结果，只含总基数，不含逐行/逐对 0/1 标签。在 products sf1000 上用确定性程序核验发现，gpt-5.4-nano 在部分客观结构化题上有明显错标（例如 Q010 畅销榜前 500 实际有 346 条，官方仅标 58 条；Q037 品牌与厂商同时存在的仅 742 条，官方却标了 811 条）。自建同源真值可消除跨模型分布偏移，同时保留官方 gpt-5.4-nano 缓存作为外部 benchmark 参照。

### 2. 判定口径与工程约定

判定格式沿用 E1 验证过的思考模式规范（见 [PROMPT_DESIGN.md](semstats-semceb-sf1000/PROMPT_DESIGN.md)）：

+ 开启思考模式（enable_thinking=true, temperature=0.0），限制简短推理并以 `<answer>TRUE</answer>` 或 `<answer>FALSE</answer>` 正则提取结果。
+ 严格按每道查询引用的列构造输入（字段隔离，避免列泄漏），并对 products 的 JSON 文本列做无损去 JSON 外壳渲染。
+ Join 查询按左右表分块展示各自引用列，保留有方向配对与自连接对角线，与 SemCEB `references/repos/SemCEB/src/semceb/llm_backends/lotus_backend.py` 语义一致。

落盘与复现约定：

+ 统一按 (query_id, left_doc_id[, right_doc_id]) 主键持久化 0/1 结果与元信息，支持按题/按批断点续跑。
+ 冻结并记录数据切片哈希、Prompt 模板版本、模型权重与推理参数；大体积标注产物放本地忽略目录，不提交到 Git。

### 3. 任务范围、规模口径与耗时估算

切片规则对齐 SemCEB `references/repos/SemCEB/src/semceb/data/loader.py`：products 按 random_state=42 打乱取前 SF 行，reviews 取所有关联评论（sf100 对应 961 条，sf1000 对应 10,335 条）。纯文本 Qwen3.8-27B 覆盖全部 89 道纯文本题（13 道含图像的 Filter 暂不纳入）。耗时按 E1 实测单卡开思考吞吐（products 1.05 次/秒、reviews 1.60 次/秒）× 3 卡并行线性估算。

1. Semantic Filter（单表过滤，49 题，采用 sf1000，全量标注，P0 优先）
   + products（30 题）：每题 1,000 行，共 30,000 对，3 卡约 2.5 小时
   + reviews（19 题）：每题 10,335 行，共 196,365 对，3 卡约 11.5 小时
   + 小计：226,365 对，3 卡共约 14 小时

2. Semantic Join（双表连接，40 题）
   + products ⋈ products（20 题，采用原生 sf100，P1 优先）：每题 100 × 100 = 10,000 对，共 200,000 对
   + reviews ⋈ reviews（2 题，采用原生 sf10，P1 优先）：直接使用 SemCEB 原生 sf10 切片（173 条评论，可直接与官方 sf10 缓存对照），每题 173 × 173 = 29,929 对，共 59,858 对
   + products ⋈ reviews（18 题，采用 sf100 商品 + 按 asin 分层抽样 100 条评论，P1 优先）：保证 sf100 中全部 68 件有评论的商品每件至少保留 1 条评论，剩余 32 条按原评论数比例分配（固定种子 42），凑满 100 条评论；每题 100 × 100 = 10,000 对，共 180,000 对
   + 小计：439,858 对

总规模汇总：Filter 49 题（226,365 对）+ Join 40 题（439,858 对）= 全部 89 道纯文本题共 666,223 对，3 卡 A800 并行开思考总耗时约 48–50 小时（约 2 天），全部可控且可分阶段断点推进。

---

## E2 补. 考虑 Decision Model (DM) 全量打分与标注

定位：复用 E2 相同的切片与 (query_id, row_id / pair_id) 主键，对 DM 做一次全量推理，同时保存连续置信度分数 score_DM 与二值判定 pred_DM。

双重用途：

+ 作为 DM 独立执行算子的同源真值，评测基数估计算法对 DM 执行结果的预测精度与计划优化收益。
+ 作为 LLM 的廉价代理与级联加速器，与 E2 的 Qwen3.8-27B 真值表对齐，评测基于 score_DM 的软分层、重要性抽样、控制变量估计，以及 DM 高置信直通 + LLM 低置信回退的算子联合优化。

执行时机：待 DM 模型与调用接口确定后补充；因 DM 推理速度远高于 LLM，可随时在 E2 相同主键上快速补齐。

---

## E1. SemStats × SemCEB (sf1000 纯文本) 基线复现

实验目录：experiments/semstats-semceb-sf1000/

复现范围：未修改 SemStats 上游代码，在 sf1000 全部 49 道纯文本 Filter 上完成 eval_mlp（5-fold MLPJudge）、eval_llm_scoped（无思考 0/1）、eval_llm_scoped_think（开思考 + 去 JSON + TRUE/FALSE）三口径对比。

结果汇报：见 [RESULTS_ANALYSIS.md](semstats-semceb-sf1000/RESULTS_ANALYSIS.md) 与 [PROMPT_DESIGN.md](semstats-semceb-sf1000/PROMPT_DESIGN.md)。
