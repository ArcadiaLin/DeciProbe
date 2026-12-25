# Main2 · 机制的适用域与准入

> [归档说明](../../../../archive/README.md)　早期代码与命令以归档版本为准。

[开发实验报告与九张图](../2026-12-13-main2-mechanism-admission.md) · 开发配置（`experiments/main2/development.yaml`） · [论文 §5.4](../../../../archive/method/main-claims.md#54-实验二机制的适用域支撑-c2)

实验使用本地 E16、E17 原始开发产物、四档 `development-v1` 快照及其 4B 补采账本。所有命令均从仓库根目录执行，无需模型服务。图使用 Noto Sans CJK 字体。使用默认开发依赖并保留 Python 断言。

```bash
export OPENBLAS_NUM_THREADS=1
uv run --locked python -m system.acquisition verify system/development.yaml
out=runs/main2/reproduction
uv run --locked python -m experiments.main2.run "$out" --workers 12
uv run --locked python -m experiments.main2.analyze "$out"
uv run --locked python -m experiments.main2.diagnose "$out"
uv run --locked python -m experiments.main2.plot "$out" --dest "$out/figures"
uv run --locked pytest -q tests/test_main2.py
```

首次执行使用新目录。中断后在 `run` 命令末尾加 `--resume`，仅在计划与代码摘要匹配时复用完成的分片。省略 `--dest` 会重新生成报告引用的 PNG。当前报告运行目录为 `runs/main2/audited`，随原始数据留在本地。

| 文件 | 用途 |
|---|---|
| `manifest.json`、`analysis.json`、`diagnostics.json` | 开发配置、快照版本、基础提交、源文件及输入输出摘要 |
| `*.jsonl.gz` | 每个任务与档位一份离线分片。首行含离线标签和聚簇信息，随后每个单元先记录 S0、候选和动作表，再记录各执行路径。波次中的 calls 按该单元 specs 从 0 编号，前 N 项是逐项动作。禁止把该文件作为在线输入 |
| `outcomes.csv` | 配置与运行级结果。键为 task、bucket、tier、kind、k、goal、mode、size、seed、wave、edge。cr 是相对同档 S0 的成本比，du、lo、hi 为每个已标注候选的效用差和区间。passed 需全标签、降成本且区间下界达标。bh_change 单独检验相对零的差异 |
| `thresholds.csv` | 分组门控离线反事实，primary 标明与实际强制执行对齐的行。E17 行仅使用历史存在的 128 个均衡效用配置。单成员尾组计入成本并排除在组错误率之外 |
| `admissions.csv` | 按性质、样本量和机制汇总。prop 为空表示未分型。pilot_ratio 含组探针诱发的 S0，已在总成本中。lost_savings 为拒绝本可过线配置放弃的毛节省。harm 和 excess_cost 按放行后实际损失的正部累加 |
| `timing.csv`、`reuse.csv` | 真实 4B 批次的旧费率回测，Q064 固定实体数下改变扇出和回退范围的补充重放 |

`run.py` 只选择已有分组，调用 `system.runner.run` 与 `RuntimeControls`。强制启用通过声明路径实现，所有强制执行通过 `audit_trace` 校验。关闭机制须逐项还原基线。每条路径独立记账。人工正确声明对照复用性质为真的强制路径及性质为假的拒入路径。训练标签、离线统计及历史见证直接录取都不进入控制器。

`analyze.py` 在路径冻结后单独评分。四种目标在强制执行下共用完全相同的调用，按各自边际收益重新录取。付费准入可能依赖录取阈值，只报告实际重放的均衡目标。阈值扫描使用已经付费的完整同档 S0 及强制分组记录，逐单元核对默认门控的成本和返回集。需要改变模板、分组成员或模型时，先生成新快照并更新版本，不能从现有轨迹推断缺失的模型读数。

`diagnose.py` 的标尺子图使用同一批 30 个实体的循环排列，按种子依次选取后续 1、2、4、8、16、29 个实体作为右端点。带宽试验只在完整 870 对上做。真实批次回测按指纹关联 SQLite 账本与快照，拒绝重复和未结算批次。
