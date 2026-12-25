# 主实验二 · 哪些查询值得改变判别方式

> [归档说明](../../../archive/README.md)　早期代码与命令以归档版本为准。

2026-12-13 · 开发集报告 · **[外部人工金标版（剔除 SemCEB）](external-gold/README.md)** · [主实验一](../main1/README.md) · [论文 C2](../../../archive/method/main-claims.md#54-实验二机制的适用域支撑-c2) · [第一轮报告存档](../history/2026-12-13-main2-mechanism-admission.md)

**先看哪些候选放在一起，再看怎样判断它们，最后检验付费选择是否值得。** 以 Q068“两个商品是否同年发布”为例，BM25 能分出不同密度的桶。4B 每组 8 项时，前两桶用 S1、后两桶用 S2 最省。控制器用少量样本选结构时，三个种子都没选中这个组合。

| 小节 | 对照与读图重点 | 开发结果 |
|---|---|---|
| [2.1 分桶能分出有用的差异吗](2.1-partition.md) | 覆盖全部 22 个开发任务，比较 53 套一维（2–8 桶）与二维分桶方案的密度分离及真实分组潜力 | 语义与词法互补且四桶足够，高分桶既可最密也可最稀，无阳性观测无法静态定优 |
| [2.2 同一个桶里，S0、S1、S2 谁更省](2.2-groups.md) | 逐桶重放同档 S0，核对返回集、判断次数与总费用 | 160 个配对条件中，按效用过线后最低成本选择，S0、S1、S2 各占 92、58、10 个 |
| [2.3 哪些谓词可以复用判断](2.3-properties.md) | 比较一维标尺、等价闭包、严格偏序及各自反例 | 同年关系的闭包收益明显。标尺在不适用的谓词上也容易被放行 |
| [2.4 付费后还能选对吗](2.4-routing.md) | 用相同试探样本，为全查询选一个结构或为每桶单独选择 | 两种方法相对 S0 平均省 6.94% 和 6.71%，未见逐桶选择的稳定增益 |

**证据范围。** 2.1 完成全开发集 53 套方案的离线分布与分组跳过上限评测，并将无标签切点与桶号持久化于 `runs/main2/partitions-v1`。2.2 和 2.3 从第一轮已审计的路径重新配对。2.4 新增 216 条全查询 CPU 重放路径和 48 个离线参照。各节均用已查看的开发数据，未启封独立确认集。成本效益记账、四档 `noul` 基础阶梯与回退门控风险见[主实验一](../main1/README.md)；本实验聚焦全额查询、同档位下的分桶差异、机制适用域与付费选型代价。

**共同口径。** 逐项原文判断 S0 为基线，四档为 0.8B、2B、4B、9B。均衡效用为 $U=TP-FP-FN$。成本比为本路径估算 GPU 卡秒除以同域同档 S0 卡秒。实跑路径“通过”要求全域标签完整、成本比小于 1，且每候选配对效用差的 95% 区间下界 ≥ −0.01。按配置等权，种子只衡量重复试探的波动。

### 复现

在仓库根目录运行。先按[第一轮步骤](../history/main2/README.md)生成配对输入，或使用已有的 `runs/main2/audited`。第二轮使用补充配置（`experiments/main2/questions.yaml`）和原开发配置（`experiments/main2/development.yaml`）。`out` 需为新目录。

```bash
export OPENBLAS_NUM_THREADS=1
# 2.1 全开发集一维/二维分桶评测与无标签持久化
part_out=runs/main2/partitions-reproduction
uv run --locked python -m experiments.main2.partition_study "$part_out" --bge-mode full --gpus 0,1
uv run --locked python -m experiments.main2.partition_study "$part_out" --report-figures docs/experiments/main2/figures
# 2.2–2.4 配对与重放
out=runs/main2/questions-reproduction
uv run --locked python -m experiments.main2.routing "$out"
uv run --locked python -m experiments.main2.density "$out"
uv run --locked python -m experiments.main2.sections "$out" --previous runs/main2/audited --dest "$out/figures"
uv run --locked pytest -q tests/test_main2.py tests/test_main2_questions.py tests/test_main2_partitions.py
```

本轮本地输出在 `runs/main2/questions2`。按节查看 `direction.csv`、`density.csv`、`potential.csv`，`bucket_choices.csv`，`properties.csv`，`routing.csv` 与 `routes_by_cell.csv`。逐波调用编号对应同任务同档快照动作顺序，保存于 `*.jsonl.gz`。配置、版本、输入与结果摘要见 `manifest.json` 及 `outputs.json`。
