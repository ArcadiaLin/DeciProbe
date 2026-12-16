# 主实验三（外部人工金标版 · Stage A0–A3 阶段报告）· 长度感知联合控制与在线校准边界

2026-12-16 · **外部人工金标开发集阶段报告（已完成前置标定 + Stage A1–A3；待推进 Stage A4 与 Stage B）** · [vNext 优化计划](../vnext-optimization-plan.md) · [原版混合口径报告](../README.md) · [主实验一（外部金标版）](../../main1/external-gold/README.md) · [主实验二（外部金标版）](../../main2/external-gold/README.md)

**本报告严格剔除全部 9 道采用 LLM 参考标签的 SemCEB 查询及其跨任务先验，仅在外部人工金标开发集与新冻结的全覆盖快照（`external-natural-v1`、`controlled-sparse-v1`、`selectivity-sweep-v1`）上，按 [vNext 轻量验证路线](../vnext-optimization-plan.md) 逐级检验第三层（Layer 3）运行时控制器的物理优化增益与失效边界。** 截至当前进度，已完成硬件成本曲面标定与因果隔离（§3.0）、新版多档 `S0` 调度（§3.1 / Stage A1）、长度感知 `S1/S2` 费用预测与风险消融（§3.2 / Stage A2）以及双目标边界分箱 Beta 校准与随机 `9B` 配对（§3.3 / Stage A3），累计 **3,044 / 3,044 条离线重放轨迹全部通过 `audit_trace`**；全部历史 `development-v1` 产物保持原封不动，封存确认集全程零接触。

---

### 1. 已完成分节与核心实证结论总览

| 小节 | 实验规模与快照口径 | 核心实测结果、物理归因与保留的负面/边界发现 |
|---|---|---|
| [3.0 硬件成本曲面与因果隔离](3.0-cost-surface.md) | 双卡 A800 合成网格 420 波次标定（555.38 卡秒）+ 外部自然补采 1,416 真实批次样本外对账 | 参数化二次曲面 $\hat{c}(\text{tier}, L, W)$ 将 1,416 个真实批次总账加权误差由线性费率的 **15.56% 降至 3.22%**，完整刻画短序列启动开销摊销与长序列 $O(L^2)$ 惩罚；收紧 `bge_q4` 冻结组门控与 `audit_trace` 校验，消除未付费特征分组泄漏。 |
| [3.1 Stage A1：新版多档 S0 调度](3.1-stage-a1-s0.md) | `external-natural-v1` 六题 × 2 计费口径 × 3 预算 × 2 限额 × 2 种子 × 5 臂（**720 轨迹**，0 超支） | `vnext_s0_only` 在 `hardware_surface` 的 **5/6 个预算 × 限额单元击败旧版 `joint_s0_only`**：`0.60× exhaustive` **6/6 全胜、提升 +0.1046**（预算利用率 `86.0% → 99.2%`，修复误早停；`fever_refutes` 反向谓词较静态 BM25 恢复 `+0.4407`），`LIMIT 0.25` 在 `0.60×/2.00×` 提升 **+0.0554 / +0.0525**。诚实边界：$N=500$ 小表 `0.15×` 全额查询上首波 16 项探针固定占比使均值略低于零探测静态 BM25（`-0.4607` vs `-0.4353`）。 |
| [3.2 Stage A2：长度感知分组与风险消融](3.2-stage-a2-groups.md) | 自然六题 **720 轨迹** + 单列受控快照（`R1–R4b` + `0%–30%` 选择率扫描）**740 轨迹**（共 **1,460 轨迹**） | **核心正向归因**：不切碎第一层相关性分区，仅靠 `Catalog` 长度—批量曲面估价与试探摊销预筛（`A2.2`），即将线性费率臂（`A2.1` / `A2.1_tok90`）在 `enron` 上的硬预算超支由 **36/72 与 35/72 彻底清零至 0/72**，并在 `0.60× / 2.00× exhaustive`（**+0.2343 vs +0.2115**、`+0.0228` 5/6 胜；**+0.5187 vs +0.5031**、`+0.0156` 5/6 胜，**零漏真阳**）及 `LIMIT 0.25` 全面胜出；受控扫描在 `1%–10%` 主动放行分组、在 `20%–30%` 与多正例 `R3` **自动 0 组退出**。**明确负面消融**：`A2.3` 叠加长度条件风险无净增益（`-0.0039 ~ +0.0019`）且 `0.60×` 额外漏掉 3.67 个真阳，予以拒绝。 |
| [3.3 Stage A3：双目标分箱校准与随机配对](3.3-stage-a3-calibration.md) | 三套先验口径（`in_domain` / `loto` / `cold_start`）× 六题 × 3 预算 × 2 限额 × 2 种子 × 4 臂（**864 轨迹**，0 超支） | **方法论突破与清晰边界**：(1) 分开维护金标与 9B 的 Beta 先验后，`in_domain` 95.8% 轨迹保留离线表，**彻底消除原版 `3.4a` 的同域纯校准净损（`A3.3 − A3.2 = 0.0000` vs 原版 `-0.017 ~ -0.034`）**，但同域有 `cal` 时连续 `FrozenPlatt`（`A3.0`）仍优于离散分箱 `+0.008 ~ +0.031`；(2) `A3.2` 与 `A3.3` 达成 **98.1% 轨迹（16/18 单元 100%）逐项同锚点配对**，失配域 `≥ 0.60×` 下直接复用 9B 锚点（`A3.2`）稳定增益 `+0.022 ~ +0.043`；(3) `loto 0.60× exhaustive` 纯校准更新增益达 **+0.1054**，但揭示**同模型族共模偏差对金标不可见**与 **`2.00×` 优先扫描流高相关前缀向长尾外推致误报**（`-0.037 ~ -0.045`）两条物理边界。 |

---

### 2. 候选机制当前准入判定与后续阶段（Stage A4 / Stage B）衔接

按 [vNext 计划 §四.2](../vnext-optimization-plan.md) 的证据分级标准，截至 Stage A3 的机制准入状态如下：

| 机制模块 | 所属层级 | 截至 Stage A3 的证据判定 | 依据摘要 |
|---|---|---|---|
| `HardwareCostSurface` `(tier, L, W)` 计费与估价 | `Catalog` / Layer 2–3 | **默认启用（已冻结）** | 1,416 真实批次误差 `15.56% → 3.22%`，彻底消除 `enron` 长成员拼组 $O(L^2)$ 预算超支 |
| `VNextS0Policy` 预算受限探测 + 方向纠偏 + UCB 早停护栏 + $\lambda_t$ 多档调度 | Layer 1 & Layer 3 | **默认启用（已冻结）** | `hardware_surface` 5/6 单元胜旧版 `joint_s0_only`，`0.60×` 全额 6/6 全胜（`+0.1046`） |
| `A2.2` 长度—批量曲面分组估价 + 预算视界试探摊销预筛 + 配对试探退出 | Layer 3 | **默认启用（已冻结）** | 无需切碎 Layer 1 分区，`0.60×/2.00×` 全额与定额全面胜纯 `S0` 及 `tok_ratio ≤ 0.90` 且零漏真阳 |
| `A2.3` 外部校准拟合的长度条件分组回退风险模型 | Layer 3 | **拒绝（保留负面消融）** | 相对 `A2.2` 效用差仅 `-0.0039 ~ +0.0019` 且增加真阳漏检，印证收益来自费用预测而非风险加长度 |
| `A3.2 / A3.3` 双目标分箱 Beta + 到达流随机 9B 配对校准 | Layer 3 | **同域不默认启用；仅限无校准/跨任务条件备选（全局外推暂缓）** | 同域有 `cal` 时 `FrozenPlatt` 更优且免锚点费；无校准 `≥ 0.60×` 时 `A3.2` 探针复用稳健正收益，在线更新须限桶内作用域防长尾外推 |
| **Stage A4**：自适应波次批量 $W \in \{1,4,8,16,32,64\}$ 与双卡实机尾波预算安全 | Layer 3 | **待推进（下一阶段）** | 在冻结 `A2.2 + FrozenPlatt` 上离线筛选动态 $W$ vs 固定 $W=32$，并在 3–4 道代表题双卡实测吞吐与尾波预留护栏 |
| **Stage B**：完整外部八题 × 四组效用权重 × 五种子开发集回归 | 全系统回归 | **待 Stage A4 完成后执行** | 补齐 `esci_exact` 与 `movie_positive`、四组非对称损失及五配对种子，完成最终冻结 |

---

### 3. 产物清单、审计账本与复现命令

| 阶段 | 产物目录与核心文件 | 实测 GPU 消耗 | 离线重放轨迹数 | `audit_trace` 通过 | `hardware_surface` 主线臂超支 |
|---|---|---:|---:|---:|---:|
| §3.0 成本曲面标定 | `runs/calibration/hardware-cost-surface-v1/{surface.json, quadratic_fits.csv, raw_measurements.csv, manifest.json}` | **555.38 卡秒**（双卡 A800，结束后显存 `4 MiB`） | —（420 实测波次） | — | — |
| §3.1 Stage A1 | `runs/main3/vnext-a1/{stage_a1_runs.csv, stage_a1_contrasts.csv, stage_a1_by_task.csv, manifest.json}` | 0（纯 CPU 重放） | 720 | **720 / 720** | **0** |
| §3.2 Stage A2 | `runs/main3/vnext-a2/{stage_a2_natural_*.csv, stage_a2_controlled_sparse.csv, stage_a2_selectivity_sweep.csv, stage_a2_zero_selectivity.csv, manifest.json}` | 0（纯 CPU 重放） | 1,460（720 自然 + 740 受控） | **1,460 / 1,460** | **0**（对照臂 `A2.1` 超支 36/72） |
| §3.3 Stage A3 | `runs/main3/vnext-a3/{stage_a3_runs.csv, stage_a3_contrasts.csv, stage_a3_by_task.csv, manifest.json}` | 0（纯 CPU 重放） | 864 | **864 / 864** | **0** |
| **合计** | **零 SemCEB 任务或先验；零接触封存确认集** | **555.38 卡秒（9.26 卡分）** | **3,044** | **3,044 / 3,044** | **0** |

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Stage A1：新版多档 S0 调度与历史基线对照（纯 CPU，720 轨迹）
uv run python -m experiments.main3.run_a1 --mode stage_a1

# 2. Stage A2：长度感知分组费用预测、物理预筛与长度风险消融（纯 CPU，自然 720 + 受控 740 轨迹）
uv run python -m experiments.main3.run_a2 --mode all --workers 12

# 3. Stage A3：三套先验口径下的双目标分箱 Beta 校准与随机 9B 配对（纯 CPU，864 轨迹）
uv run python -m experiments.main3.run_a3 --mode stage_a3 --workers 20

# 4. 重新渲染本报告全部 4 张配图（严格读取冻结 CSV 产物）
uv run python -m experiments.main3.plot_vnext_external_gold --dest docs/experiments/main3/external-gold/figures

# 5. 契约、统计与轨迹审计回归单测
uv run pytest -q tests/test_statistics.py tests/test_main3_vnext_a1.py tests/test_main3_vnext_a2.py tests/test_main3_vnext_a3.py tests/test_main2_length.py
```
