# 主实验三（外部人工金标版 · Stage A0–A3 & A2.4/A2.5 阶段报告）· 长度感知联合控制与在线校准边界

2026-12-16 · **外部人工金标开发集阶段报告（已完成前置标定 + Stage A1–A3 + Stage A2.4/A2.5；待推进 Stage A4 与 Stage B）** · [vNext 优化计划](../vnext-optimization-plan.md) · [原版混合口径报告](../README.md) · [主实验一（外部金标版）](../../main1/external-gold/README.md) · [主实验二（外部金标版）](../../main2/external-gold/README.md)

**本报告严格剔除全部 9 道采用 LLM 参考标签的 SemCEB 查询及其跨任务先验，仅在外部人工金标开发集与新冻结的全覆盖快照（`external-natural-v1`、`controlled-sparse-v1`、`selectivity-sweep-v1`）上，按 [vNext 轻量验证路线](../vnext-optimization-plan.md) 逐级检验第三层（Layer 3）运行时控制器的物理优化增益与失效边界。** 截至当前进度，已完成硬件成本曲面标定与因果隔离（§3.0）、新版多档 `S0` 调度（§3.1 / Stage A1）、长度感知 `S1/S2` 费用预测与风险消融（§3.2 / Stage A2）、双目标边界分箱 Beta 校准与随机 `9B` 配对（§3.3 / Stage A3）、同档 `S0` 先行配对的在线结构探索与门控校准（§3.4 / Stage A2.4–A2.5），以及 **Pre-A4 归因复核、冻结基线恢复、三视角账本（固定预算 / 固定目标 / 逐组 `Saving(G)`）与跨种子稳健性验证**，累计 **10,460 / 10,460 条离线重放轨迹全部通过 `audit_trace`**；全部历史产物保持原封不动，封存确认集全程零接触。

---

### 1. 已完成分节与核心实证结论总览

| 小节 | 实验规模与快照口径 | 核心实测结果、物理归因与保留的负面/边界发现 |
|---|---|---|
| [3.0 硬件成本曲面与因果隔离](3.0-cost-surface.md) | 双卡 A800 合成网格 420 波次标定（555.38 卡秒）+ 外部自然补采 1,416 真实批次样本外对账 | 参数化二次曲面 $\hat{c}(\text{tier}, L, W)$ 将 1,416 个真实批次总账加权误差由线性费率的 **15.56% 降至 3.22%**，完整刻画短序列启动开销摊销与长序列 $O(L^2)$ 惩罚；收紧 `bge_q4` 冻结组门控与 `audit_trace` 校验，消除未付费特征分组泄漏。 |
| [3.1 Stage A1：新版多档 S0 调度](3.1-stage-a1-s0.md) | `external-natural-v1` 六题 × 2 计费口径 × 3 预算 × 2 限额 × 2 种子 × 5 臂（**720 轨迹**，0 超支） | `vnext_s0_only` 在 `hardware_surface` 的 **5/6 个预算 × 限额单元击败旧版 `joint_s0_only`**：`0.60× exhaustive` **6/6 全胜、提升 +0.1046**（预算利用率 `86.0% → 99.2%`，修复误早停；`fever_refutes` 反向谓词较静态 BM25 恢复 `+0.4407`），`LIMIT 0.25` 在 `0.60×/2.00×` 提升 **+0.0554 / +0.0525**。诚实边界：$N=500$ 小表 `0.15×` 全额查询上首波 16 项探针固定占比使均值略低于零探测静态 BM25（`-0.4607` vs `-0.4353`）。 |
| [3.2 Stage A2：长度感知分组与风险消融](3.2-stage-a2-groups.md) | 自然六题 **720 轨迹** + 受控快照 **740 轨迹**（共 **1,460 轨迹**）+ Pre-A4 统一基座归因修订 | **核心正向归因**：不切碎第一层相关性分区，仅靠 `Catalog` 长度—批量曲面估价与试探摊销预筛（`A2.2`），即将线性费率臂在 `enron` 上的硬预算超支由 **36/72 彻底清零至 0/72**，并在受控稀疏 `1%–10%` 主动放行、高密 `20%–30%` 与 `R3` **自动 0 组退出**；拒绝 `A2.3` 长度条件风险模型。**Pre-A4 归因修订**：剥离 `Window64` `S0` 窗口混杂（`+0.0070`）与 Layer-1 分区耦合（`-0.0041`）后，4 道零判组任务纯判组增益严格归零（`0.0000`），自然 72 单元纯 `S1/S2` 均值 `-0.0017`，`S1/S2` 定位于**条件启用**。 |
| [3.3 Stage A3：双目标分箱校准与随机配对](3.3-stage-a3-calibration.md) | 三套先验口径（`in_domain` / `loto` / `cold_start`）× 六题 × 3 预算 × 2 限额 × 2 种子 × 4 臂（**864 轨迹**，0 超支） | **方法论突破与清晰边界**：(1) 分开维护金标与 9B 的 Beta 先验后，`in_domain` 95.8% 轨迹保留离线表，**彻底消除原版 `3.4a` 的同域纯校准净损（`A3.3 − A3.2 = 0.0000` vs 原版 `-0.017 ~ -0.034`）**，但同域有 `cal` 时连续 `FrozenPlatt`（`A3.0`）仍优于离散分箱 `+0.008 ~ +0.031`；(2) `A3.2` 与 `A3.3` 达成 **98.1% 轨迹（16/18 单元 100%）逐项同锚点配对**，失配域 `≥ 0.60×` 下直接复用 9B 锚点（`A3.2`）稳定增益 `+0.022 ~ +0.043`；(3) `loto 0.60× exhaustive` 纯校准更新增益达 **+0.1054**，但揭示**同模型族共模偏差对金标不可见**与 **`2.00×` 优先扫描流高相关前缀向长尾外推致误报**（`-0.037 ~ -0.045`）两条物理边界。 |
| [3.4 Stage A2.4/A2.5：结构探索、三视角审计与跨种子稳健性](3.4-stage-a24-a25-structure-cal.md) | 首轮 **3,624 轨迹** + Pre-A4 审计 **3,792 轨迹**（自然归因 1,344 + 跨种子扫描 1,008 + 3 种子稀疏 1,440；共 **7,416 轨迹**，0 总/探索超支） | **三问审慎收敛**：(1) 预算与同前缀隔离成立（7,416/7,416 零超支）；(2) **Lens 3 直接证实 `S2` 局部省算价值**：原版 `BioDEX 0.60×` 685 次 `S2` 覆盖候选同档 `S0` 等价 `486.18 s`、实耗 `110.72 s`、**毛省 `+375.46 s`（`+77.2%`）且零漏真阳（$\Delta U_{\mathrm{cf}}=0.0$）**，仅 `S2` 双种子净省 `+285.7 ~ +311.2 s`（`NetSavingRatio = +61.1% ~ +63.5%`）；(3) **端到端效用边界清晰**：自然 72 单元均值偏负、Lens 2 达标受前置探索延迟；跨种子扫描（`20261222/23`，组重叠 $\le 1.5\%$）验证 **`A2.5_pi15`（$\hat{\pi}_{\mathrm{post}} \le 15\%$）**可将高密 `30%–50%` 损失由 `-0.0635` 归零至 `0.0000` 并保护 `R3` 全 4 题归零，受控 `R4b_clustered` 在 `FEVER+`（`+0.125`）与 `Movie−`（`+0.392`）均具多种子正增益。 |

---

### 2. 候选机制收敛定位与后续阶段（Stage A4 / Stage B）衔接

结合 Pre-A4 归因复核与三视角账本，优化器各机制收敛至以下论文地位（暂不推进 Stage A4 与 Stage B）：

| 机制模块 | 所属层级 | 收敛后的论文地位 | 依据摘要 |
|---|---|---|---|
| 离线 `FrozenPlatt` 概率校准 | `Catalog` / Layer 2 | **默认启用** | 同域有 `cal` 时稳定优于离散分箱且免在线锚点费 |
| 在线排序、分区及局部选择率估计（`VNextS0Policy`） | Layer 1 & Layer 3 | **核心机制（默认）** | 预算受限探测 + 方向纠偏 + UCB 早停，`0.60×` 全额 6/6 胜旧版（`+0.1046`） |
| 长度与批量感知硬件成本曲面（`HardwareCostSurface`） | `Catalog` / Layer 2–3 | **核心机制（默认）** | 1,416 真实批次误差 `15.56% → 3.22%`，彻底清零 `enron` 长成员超支（`36/72 → 0/72`） |
| 多档 `S0`、定额替补与有噪复核 | Layer 3 | **核心机制（默认）** | `hardware_surface` 5/6 单元胜旧版 `joint_s0_only`，零超支 |
| `S1` 存在性判组 / `S2` 唯一见证判组（`A2.2` 物理预筛） | Layer 2–3 | **条件启用** | Lens 3 证实稀疏长共享场景高省算且零漏真阳（`+60% ~ +77%`），自然 4 道零判组题安全零损退出；剥离 `Window64` 后非无条件自然效用增益项 |
| 同档 `S0` 配对结构校准（`A2.5` + $\hat{\pi}_{\mathrm{post}} \le 15\%$ 守卫） | Layer 3 | **候选条件扩展** | 解锁 `S2`（仅 `S2` `NetSavingRatio +9.6% → +63.5%`），`A2.5_pi15` 跨种子拦截高密/多阳损失；自然均值偏负且 Lens 2 有探索延迟，不默认开启 |
| `A2.3` 长度条件分组回退风险模型 | Layer 3 | **拒绝（保留负面消融）** | 相对 `A2.2` 无净增益（`-0.0039 ~ +0.0019`）且增加真阳漏检 |
| 跨档在线概率重校准（`A3.2 / A3.3`） | Layer 3 | **暂缓默认启用** | 同域弱于 `FrozenPlatt` 且存在共模偏差与长尾外推风险；仅限无校准/跨任务条件备选 |
| **Stage A4**：自适应波次批量 $W \in \{1,4,8,16,32,64\}$ 与双卡实机尾波预算安全 | Layer 3 | **待推进（下一阶段）** | 在统一基座与冻结 `FrozenPlatt` 上离线筛选动态 $W$ vs 固定 $W=32$，并在双卡实测吞吐与尾波护栏 |
| **Stage B**：完整外部八题 × 四组效用权重 × 五种子开发集回归 | 全系统回归 | **待 Stage A4 完成后执行** | 补齐 `esci_exact` 与 `movie_positive`、四组非对称损失及五配对种子，完成最终冻结 |

---

### 3. 产物清单、审计账本与复现命令

| 阶段 | 产物目录与核心文件 | 实测 GPU 消耗 | 离线重放轨迹数 | `audit_trace` 通过 | `hardware_surface` 主线臂超支 |
|---|---|---:|---:|---:|---:|
| §3.0 成本曲面标定 | `runs/calibration/hardware-cost-surface-v1/{surface.json, quadratic_fits.csv, raw_measurements.csv, manifest.json}` | **555.38 卡秒**（双卡 A800，结束后显存 `4 MiB`） | —（420 实测波次） | — | — |
| §3.1 Stage A1 | `runs/main3/vnext-a1/{stage_a1_runs.csv, stage_a1_contrasts.csv, stage_a1_by_task.csv, manifest.json}` | 0（纯 CPU 重放） | 720 | **720 / 720** | **0** |
| §3.2 Stage A2 | `runs/main3/vnext-a2/{stage_a2_natural_*.csv, stage_a2_controlled_sparse.csv, stage_a2_selectivity_sweep.csv, stage_a2_zero_selectivity.csv, manifest.json}` | 0（纯 CPU 重放） | 1,460（720 自然 + 740 受控） | **1,460 / 1,460** | **0**（对照臂 `A2.1` 超支 36/72） |
| §3.3 Stage A3 | `runs/main3/vnext-a3/{stage_a3_runs.csv, stage_a3_contrasts.csv, stage_a3_by_task.csv, manifest.json}` | 0（纯 CPU 重放） | 864 | **864 / 864** | **0** |
| §3.4 Stage A2.4/A2.5（首轮） | `runs/main3/vnext-a24-a25/{frozen_protocol.json, pilot3_runs.csv, natural_sweep_runs.csv, natural_single_struct_runs.csv, controlled_sparse_runs.csv, selectivity_sweep_runs.csv}` | 0（纯 CPU 重放） | 3,624（24 冒烟 + 1,696 自然 + 1,904 受控） | **3,624 / 3,624** | **0**（探索超支亦为 **0**） |
| §3.2 & §3.4 Pre-A4 三视角审计 | `runs/main3/vnext-a2-audit/{frozen_protocol.json, natural_audit_runs.csv, natural_cost_to_target.csv, robustness_sweep_runs.csv, robustness_sparse_runs.csv, robustness_cost_to_target.csv, sweep_seed_overlap.csv}` | 0（纯 CPU 重放） | 3,792（1,344 自然 + 1,008 跨种子扫描 + 1,440 三种子稀疏） | **3,792 / 3,792** | **0**（72/72 冻结 `A2.2` 无漂移） |
| **合计** | **零 SemCEB 任务或先验；零接触封存确认集** | **555.38 卡秒（9.26 卡分）** | **10,460** | **10,460 / 10,460** | **0** |

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Stage A1：新版多档 S0 调度与历史基线对照（纯 CPU，720 轨迹）
uv run python -m experiments.main3.run_a1 --mode stage_a1

# 2. Stage A2：长度感知分组费用预测、物理预筛与长度风险消融（纯 CPU，自然 720 + 受控 740 轨迹）
uv run python -m experiments.main3.run_a2 --mode all --workers 12

# 3. Stage A3：三套先验口径下的双目标分箱 Beta 校准与随机 9B 配对（纯 CPU，864 轨迹）
uv run python -m experiments.main3.run_a3 --mode stage_a3 --workers 20

# 4. Stage A2.4/A2.5：同档 S0 先行配对结构探索与门控校准（纯 CPU，3,624 轨迹）
uv run python -m experiments.main3.run_a24_a25 --mode all --workers 12

# 5. Pre-A4 归因复核、冻结基线恢复、三视角账本（Saving(G) / Cost-to-Target）与跨种子稳健性（纯 CPU，3,792 轨迹）
uv run python -m experiments.main3.eval_group_savings --mode all --workers 12

# 6. 重新渲染本报告全部 9 张配图（严格读取冻结 CSV 产物）
uv run python -m experiments.main3.plot_vnext_external_gold --dest docs/experiments/main3/external-gold/figures

# 7. 契约、统计、归因等价与冻结防漂移回归单测
uv run pytest -q tests/test_statistics.py tests/test_main3_vnext_a1.py tests/test_main3_vnext_a2.py tests/test_main3_vnext_a3.py tests/test_main3_vnext_a24_a25.py tests/test_main2_length.py
```
