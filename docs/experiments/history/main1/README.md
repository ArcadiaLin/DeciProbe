# Main1 · 成本效益核算、`noul` 基准与回退风险

> [归档说明](../../../../archive/README.md)　早期代码与命令以归档版本为准。

[主实验一报告](../../main1/README.md) · 开发配置（`experiments/main1/development.yaml`） · [论文 §5.3](../../../../archive/method/main-claims.md#53-实验一成本效益核算noul-基准与回退风险支撑-c1)

本目录汇总主实验一的纯 CPU 离线对账、校准与二阶段回退风险分析。脚本直接读取本地冻结的 E14、E16/E17、`development-v1` 快照及 `runs/main2/audited` 轨迹，不启动任何模型服务，也不触碰封存确认集。

```bash
export OPENBLAS_NUM_THREADS=1
out=runs/main1/reproduction
uv run --locked python -m experiments.main1.run "$out"
uv run --locked python -m experiments.main1.plot "$out" --main2 runs/main2/audited --dest "$out/figures"
uv run --locked pytest -q tests/test_main1.py
```

省略 `--dest` 时默认刷新 `docs/experiments/main1/figures` 下的四张报告配图。当前本地基准输出保存在 `runs/main1/audited`。

| 输出文件 | 用途 |
|---|---|
| `manifest.json` | 冻结配置、样本与对账校验值以及全部输入、代码与输出 CSV 的 SHA-256 摘要 |
| `accounting_rates.csv`、`timing_reconciliation.csv`、`timing_by_structure.csv` | 五档 DM 分段实测费率，以及 243 个 4B 结构采集批次（`S1 / S2 / S4`）的线性费率回测对账 |
| `noul_gold_ladder.csv`、`noul_gold_contrasts.csv` | 六道天然金标任务（20,046 条全额计费评测候选，19,871 条有标评测项）上五档统一 `D2` 协议 DM 与 `Qwen4-35B-A3B` 三种模式的逐对比较 |
| `noul_dev_tasks.csv` | 全部 19 道开发评测查询（严格区分外部天然金标、实体切分 SemCEB 与跨题迁移 SemCEB）的四档逐项 `noul` 成本、校准误差与四目标效用 |
| `escalation_pairs.csv`、`escalation_curves.csv`、`escalation_captured_summary.csv`、`escalation_cal_policy.csv` | 六个模型对的效用转移拆解（`FN↔TP`、`FP↔TN` 守恒）、成本加权回退盈亏线 $\alpha_C < 1 - C_L/C_H$、任务等权挽回比例与仅用 `cal` 选阈值的迁移表现 |
| `structure_fallback_tiers.csv`、`s2_gate_comparison.csv`、`s4_window_ablation.csv`、`layer3_offline_priors.csv` | 剔除无分母切片后的分组回退统计、同门控 `S2` 核验消融、`S4` 中点窗口与效用阈值窗口对比及移交第三层的实测风险统计表 |
