# E06：词汇、约束特征与渐进式分桶

> [归档说明](../../../../archive/README.md)　本地输入及原始运行文件未随报告发布。

用户授权的持续探索目标：在 Qwen3.8-27B 重标的 SemCEB 上，实际比较词汇和其他轻量信号，检验阳性分布、拟合参数、分层估计与执行路由，找到可以接入 SemStats 的方法。结论见 [RESULTS.md](RESULTS.md)，第一轮约定见 [PROTOCOL.md](PROTOCOL.md)。这是探索性原型，不是正式盲测或已部署系统。

数据入口是 [E2 预览](../e02-semceb-oracle/dataset_preview.md)。本轮覆盖全部 49 道 Filter、226,365 个完整标签，未进入 Join。每个谓词只使用其引用字段。统计与监督实验重放已有标签，没有重新调用逐行 Oracle；实际新增模型工作仅为本地 embedding 对照。

目录独立使用 uv 环境与锁文件，不修改 SemStats/E2 环境。已有本地产物位于 `runs/lexical-strata/v1/`，原文、文本、向量和输出不进入 Git。

```bash
uv sync --project experiments/e06-lexical-strata --frozen
experiments/e06-lexical-strata/.venv/bin/python -m unittest discover -s experiments/e06-lexical-strata -v

# 各实验输出目录拒绝覆盖；完整重做请将 v1 改为新的版本号。
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/prepare.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/fit.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/tricks.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/feedback.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/embedding_control.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/sampling.py runs/lexical-strata/v1 --repetitions 200
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/importance.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/centered.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/stress.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/routing_reuse.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/progressive.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/partition_compare.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/semstats_replay.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/report.py runs/lexical-strata/v1
experiments/e06-lexical-strata/.venv/bin/python experiments/e06-lexical-strata/audit.py runs/lexical-strata/v1
```

实际执行经过多轮：先无监督特征，再少标签拟合，再根据观测添加约束解析、反馈、统计控制和渐进式执行。后续轮沿用原留出划分，是探索性复查，不是新的独立验证。零阳性留出题没有被删去或重新分配；另用五个固定商品组折使每个阳性都至少留出一次。五折各有自己的 64 标签预算，不称为一个只标 64 条的部署模型。

`embedding_control.py` 使用现有 `127.0.0.1:8002` 服务，只编码 `description_json` 和 `review_text` 两种共同字段，覆盖 19 题。串行批次，原始响应 gzip 保存、先记录意图；不自动重发未核对意图。CPU 词汇原型不依赖这个服务。

`sampling.py` 的主估计实验保留所有桶，原子零分桶也不排除。两阶段方法仅用独立第二阶段作估计，避免把同一批自适应标签直接代回原估计式。重要性采样、残差及 SNIS 分别报告设计方差、有限样本偏差和实际标签成本。全标签只用于评价、冻结计划重放和明确标注的 oracle 诊断。

`sampling/routes.json` 是早期整桶路由，未将已知事实从桶动作中分离，保留作历史记录。`routing-reuse/` 改为仅对未决记录路由；`progressive/` 进一步将已确认阳性计入最终输出的 precision 预算。它只在初始随机审计上建立区间，后续任意顺序的确定标签更新计数约束，不把非随机复核误当新 IID 样本。目标为 precision/recall 0.95、初始失败概率 0.05，均相对固定 Qwen 标签。保证按固定配置、单个查询解释；不得宣称全部设置同时 95% 有效。

`semstats_adapter.make_plan(scores, budget, seed)` 返回与上游加权外推兼容的 `groups[{rows,w}]` 和完整候选集合。预算不足时合并分区，不丢掉未命中区域。上游仓库为 [SemanticCardinalityEstimation](https://github.com/TsinghuaDatabaseGroup/SemanticCardinalityEstimation)，核对版本 `0ee9952115d1a3f40eece0df28d8b4b182a9da2b`；原始文件未改动。此接口还未替换上游 CLI 的 selector/plan_query，不能称为完成了集成部署。

主要读物与产物：

- [结果叙述](RESULTS.md)、逐题指标 CSV（`runs/lexical-strata/v1/per_query_metrics.csv`）、总体汇总（`runs/lexical-strata/v1/summary.json`）。
- [召回—保留曲线](figures/recall_curves.png)、[49 题 AUC 热图](figures/auc_heatmap.png)、[桶人口与阳性质量](figures/bucket_mass.png)。同目录有 SVG。
- 排序实例与实际文本（`runs/lexical-strata/v1/ranked_examples.md`）、学习到的词项示例（`runs/lexical-strata/v1/fit/Q000_models.json`）、主动取样轨迹示例（`runs/lexical-strata/v1/feedback/Q034_trace.json`）。
- 分层重放（`runs/lexical-strata/v1/sampling/analysis.json`）、精确重要性方差（`runs/lexical-strata/v1/importance/analysis.json`）、残差/稀少侧估计（`runs/lexical-strata/v1/centered/analysis.json`）。
- 渐进执行（`runs/lexical-strata/v1/progressive/analysis.json`）、分桶粒度控制（`runs/lexical-strata/v1/partition-compare/analysis.json`）、旧 SemStats 计划换 E2 真值的诊断（`runs/lexical-strata/v1/semstats-replay/analysis.json`）。
- 审计（`runs/lexical-strata/v1/audit.json`） 核对输入、源码版本、分组隔离、模型请求与统计目标。每轮源码快照和最终锁文件留在产物目录。
