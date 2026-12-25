# 实验入口

读结论从[实验报告](../docs/experiments/README.md)开始。这里保留当前代码、固定口径、可核查的汇总表和复现说明。检查安装与文件完整性不需要启动模型。

| 目录 | 用途 | 授权和输入 |
|---|---|---|
| [workloads](workloads/README.md) | 构建 Workload A 的 27 个谓词，隔离标签，检查上下文和采集计划 | 需要原始来源、分词器和对应配置。沿用 Main4 冻结语义 |
| [calibration](calibration/README.md) | 硬件价表与批宽对比 | 读取历史价格和实际校准运行分开。测量需要单独的 GPU 条件和批准 |
| [mechanisms](mechanisms/README.md) | 批宽容量、反馈顺序与费用检查 | 可用合成数据。整套先导及逐片比较在[历史版本](../archive/README.md) |
| [unified](unified/README.md) | 同一入口下的跨契约、限档和强基线比较 | CPU 回放需要 Main4 便携包、冻结输入和 v2 价格。严格按 cal、选策锁、test、独立审计顺序执行 |
| [diagnostics](diagnostics/README.md) | 机会、估计精度、跨家族教师与负对照 | 读表和验算无需模型。原始云调用只在先前的教师研究中获准 |

在仓库根目录执行 `uv run --locked python -m experiments.unified.audit_competition --self-test` 可检查独立审计器。`uv run --locked python -m pytest -q` 是 CPU 回归。上述命令不运行整套 27 题对照，也不代替端到端胜负实验。

任何新比较使用新输出位置与新锁。历史文件名中的版本、任务、价格、服务与预算一律按其原协议解释。旧 CLI 通过[独立恢复](../archive/README.md)访问。
