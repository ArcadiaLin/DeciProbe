# 主实验三（外部人工金标版 · 全阶段实验汇总 §3.0–§3.6）· 三层物理优化机制完整证据库

2026-12-17 · **外部人工金标开发集全阶段收官汇总（§3.0 成本曲面标定 + Stage A1–A4 + Pre-A4 三视角审计 + Stage B 外部八题全回归全部完成）** · [vNext 优化计划](../vnext-optimization-plan.md) · [原版混合口径报告](../README.md) · [主实验一（外部金标版）](../../main1/external-gold/README.md) · [主实验二（外部金标版）](../../main2/external-gold/README.md)

**本报告严格剔除全部 9 道采用 LLM 参考标签的 SemCEB 查询及其跨任务先验，仅在外部人工金标开发集（`external-natural-v1` 八题、`controlled-sparse-v1`、`selectivity-sweep-v1`）与冻结硬件成本曲面（`hardware-cost-surface-v1`）上，系统完成了 [vNext 优化计划](../vnext-optimization-plan.md) 的全部 Stage A0–A4 与 Stage B 实验。** 全流程累计完成 **75,599 条正式实验轨迹**（含 75,564 条离线 CPU 重放轨迹与 35 条双卡 A800 实机轨迹；另含 A4.3 48 对 / 96 条增量等价校验轨迹），**100% 通过 `audit_trace` 审计**，实机总计消耗 **2,472.77 卡秒（41.21 卡分）** 且 GPU 0/1 显存均已释放（`4 MiB / 81920 MiB`）；全部历史冻结产物原封保留，**封存确认集全程零接触**。

> **阶段定位声明**：本汇总严格以**收集完整、客观的机制证据与失效边界**为目标，**不提前锁定最终优化器组合**，亦不对单一机制做额外事后调参；所有正面增益、零增益与负面失败边界均逐项披露，供后续与用户共同设计最终方案。

---

## 1. 全部分节报告与核心实证总览（§3.0–§3.6）

| 小节 | 实验规模与快照口径 | 核心实测结果、收益归因与保留的负面/边界发现 |
|---|---|---|
| [3.0 硬件成本曲面与因果隔离](3.0-cost-surface.md) | 双卡 A800 合成网格 420 波次标定（**555.38 卡秒**）+ 1,416 真实批次样本外对账 | 参数化二次曲面 $\hat{c}(\text{tier}, L, W)$ 将 1,416 真实批次总账加权误差由线性费率的 **15.56% 降至 3.22%**，完整刻画短序列固定开销摊销与长序列 $O(L^2)$ 惩罚；收紧 `bge_q4` 冻结组门控与 `audit_trace`，消除未付费特征分组泄漏。 |
| [3.1 Stage A1：新版多档 S0 调度](3.1-stage-a1-s0.md) | `external-natural-v1` 六题 × 2 计费口径 × 3 预算 × 2 限额 × 2 种子 × 5 臂（**720 轨迹**，0 超支） | `vnext_s0_only` 在 `hardware_surface` 的 **5/6 单元胜旧版 `joint_s0_only`**（`0.60×` 全额 6/6 全胜、`+0.1046`，预算利用率 `86.0% → 99.2%`；`fever_refutes` 反向谓词较静态 BM25 恢复 `+0.4407`）。诚实边界：$N=500$ 小表 `0.15×` 全额下 16 项探针固定占比略弱于零探测静态 BM25。 |
| [3.2 Stage A2：长度感知分组与风险消融](3.2-stage-a2-groups.md) | 自然六题 720 + 受控快照 720（共 **1,440 正式轨迹**，另 30 冒烟）+ Pre-A4 归因修订 | `A2.2` 仅凭长度—批量曲面估价与试探摊销预筛即将 `enron` 线性费率超支由 **36/72 清零至 0/72**，受控高密 `20%–30%` 与 `R3` 自动 0 组退出；拒绝 `A2.3` 长度风险模型。**Pre-A4 归因修订**：剥离 `Window64` 混杂（`+0.0070`）与分区耦合（`-0.0041`）后，4 道零判组任务纯分组增益严格为 `0.0000`，自然 72 单元纯 `S1/S2` 均值 `-0.0017`。 |
| [3.3 Stage A3：双目标分箱校准与随机配对](3.3-stage-a3-calibration.md) | 三套先验制度（`in_domain` / `loto` / `cold_start`）× 六题 × 3 预算 × 2 限额 × 2 种子 × 4 臂（**864 轨迹**，0 超支） | 分离金标与 9B 的 Beta 先验后，`in_domain` 95.8% 轨迹保留离线表（消除原版同域纯校准净损，`A3.3 − A3.2 = 0.0000`），但同域 `FrozenPlatt`（`A3.0`）仍优于离散分箱；`loto 0.60× exhaustive` 纯校准增益达 `+0.1054`，但揭示**同模型族共模偏差**与 **`2.00×` 高相关前缀向长尾外推致误报**两条物理边界。 |
| [3.4 Stage A2.4/A2.5：结构探索、三视角审计与跨种子稳健性](3.4-stage-a24-a25-structure-cal.md) | 首轮 **3,624 轨迹** + Pre-A4 审计 **3,792 轨迹**（共 **7,416 轨迹**，0 总/探索超支） | **Lens 3 证实局部省算价值**：原版 `BioDEX 0.60×` 685 次 `S2` 毛省 `+375.46 s`（`+77.2%`）且零漏真阳，仅 `S2` 净省 `+61.1% ~ +63.5%`；跨种子扫描（`20261222/23`，组重叠 $\le 1.5\%$）验证 **`A2.5_pi15`（$\hat{\pi}_{\mathrm{post}} \le 15\%$）** 将高密 `30%–50%` 损失归零至 `0.0000` 并保护 `R3` 全 4 题归零；但自然分布 Lens 1 均值偏负且 Lens 2 受前置探索延迟。 |
| [3.5 Stage A4：自适应波次、尾波护栏、CPU 开销与双卡实机验证](3.5-stage-a4-batch-and-live-gpu.md) | A4.1（756）+ A4.2（720）+ A4.3（48 对增量等价 + `cProfile` + BM25 去重）+ A4.4 双卡 A800 实机（**35 轨迹**，**1,917.39 卡秒**，`cached_tokens == 0`） | (1) **自适应 $W$** 在短文本全额吞吐提升最高 **7.8×**（`0.15×` 较 `W=32` 增益 `+0.0856`，`0.60×` `+0.0942`），但在 `enron_entity` 单种子 `0.60× LIMIT` 暴露小批量滞留低档边界；(2) **尾波护栏**在 `det_surface / empirical_jitter` 将 S0 超支率由 `70.8%–75.0%` 压降至 `0.0%–2.1%`，但持续 `+10%` 漂移下 `static_10pct`（`8.3%`）优于 `adaptive_drift`（`20.8%`）；(3) **A4.3 增量索引** 48/48 比特级一致，加速 **5.5×–22.2×**（ESCI `valuation_voi` 压缩 **116×**），去重 BM25 在 BioDEX 加速 **36.9×**；(4) **A4.4 双卡实机**：`live_adaptive_w_guarded` 实现 **0/6 实测超支（0.0%，vs `W=32/64` 50.0%）**，调度器占比 `0.39%–1.68%`，组执行 `0/4` 超支且 `0` 未兑现承诺。 |
| [3.6 Stage B：外部八题全开发集回归与机制消融](3.6-stage-b-full-regression.md) | B.1 主矩阵（**46,080**）+ B.2 波次账本（**17,280**）+ B.3 A3 补齐两题（**288**），共 **63,648 轨迹**（100% `audit_ok`，1,000 次聚类自助法 + 族级 BH FDR） | (1) **B.1 主回归**：`V0` 在 24 个权重×限额格中显著胜 `B0` **21/24**、胜 `B2` **21/24**、胜 `B1` **13/24**（反向谓词对全胜），CPU 比 `B3` 快 **16.3×**（`esci_exact` 快 **18.3×**）；但暴露**小表极紧预算（`enron` $0.15\times\text{–}0.30\times$ `U_hr / U_htp`）下 `V0` 小探针+UCB 探索落后于 `B3`** 的清晰边界（0/24 显著但点估计系统偏负）。(2) **Lens 3 8 题全账本**：`V2/V3` 在 `biodex_reaction` 净省算 **+24.7% / +57.6%** 且反事实 $\Delta U > 0$，但在 `movie_negative` 出现中阳性率误闭伤效用（$\Delta U = -8.65 / -6.75$），在 Lens 1 8 题均值 `-0.0035 ~ -0.0150`。(3) **B.2 波次账本**：`W2` 在 5,760 轨迹中实现 **0 / 5,760 超支（0.00%，vs `W0` 58.98%）**、吞吐 **+40.0%**、全矩阵均效用 **+0.1099**（4 权重全正）。(4) **B.3 8 题 A3 补齐**：确认 `in_domain` 下 `FrozenPlatt` 仍最强，在线校准仅限跨题漂移条件备选。 |

---

## 2. 全量实验数量、审计与成本账本统一核对

所有数字均直接从磁盘 CSV 与实机清单（`manifest.json`）逐行核对（注：历史早期 README 曾将 Stage A2 受控快照 `400 + 280 + 40 = 720` 误写作 `740`，本总账已按磁盘实存行数为准修订为精确值 `1,440`）：

| 阶段 | 产物目录与核心文件 | 实测 GPU 消耗 | 正式轨迹数 | `audit_trace` 通过 | 预算超支核对 |
|---|---|---:|---:|---:|---|
| §3.0 成本曲面标定 | `runs/calibration/hardware-cost-surface-v1/` | **555.38 卡秒** | —（420 标定波次） | — | — |
| §3.1 Stage A1 | `runs/main3/vnext-a1/stage_a1_runs.csv` | 0 | 720 | **720 / 720** | 离线超支 **0** |
| §3.2 Stage A2 | `runs/main3/vnext-a2/{natural,controlled_sparse,selectivity_sweep,zero_selectivity}.csv` | 0 | 1,440（另 30 冒烟） | **1,440 / 1,440** | `hardware_surface` 主线臂 **0**（对照 `A2.1` 线性费率超支 36/72） |
| §3.3 Stage A3 | `runs/main3/vnext-a3/stage_a3_runs.csv` | 0 | 864 | **864 / 864** | 离线超支 **0** |
| §3.4 Stage A2.4/A2.5 | `runs/main3/vnext-a24-a25/{pilot3,natural_*,controlled_*,selectivity_*}.csv` | 0 | 3,624 | **3,624 / 3,624** | 总超支 **0**，探索超支 **0** |
| §3.2/3.4 Pre-A4 审计 | `runs/main3/vnext-a2-audit/{natural_audit,robustness_sweep,robustness_sparse}_runs.csv` | 0 | 3,792 | **3,792 / 3,792** | 离线超支 **0**（72/72 冻结 `A2.2` 零漂移） |
| §3.5 Stage A4 CPU（A4.1+A4.2） | `runs/main3/vnext-a4/{a4_1_batch_delay,a4_2_tail_guard}_runs.csv` | 0 | 1,476 | **1,476 / 1,476** | 测量波次账本：无护栏超支 70.8%–75.0%；护栏在无漂移/抖动压至 0.0%–2.1%；0 未兑现承诺 |
| §3.5 Stage A4.3 CPU 开销 | `runs/main3/vnext-a4/{a4_3_cpu_overhead,a4_3_cprofile_breakdown,a4_3_bm25_dedup}.csv` | 0 | —（48 对 = 96 条等价对照） | **48 / 48 比特级一致** | `parity_cost_diff = 0.0` |
| §3.5 Stage A4.4 双卡实机 | `runs/main3/vnext-a4/{a4_4_live_gpu.csv, a4_4_live_gpu_manifest.json}` | **1,917.39 卡秒**（1 预热 42.40 + 34 正式 1,874.99） | **35**（含 1 预热 + 34 正式） | **35 / 35** | `live_adaptive_w_guarded` **0 / 6**，组臂 **0 / 4**，0 未兑现承诺，`cached_tokens == 0` |
| §3.6 Stage B.1 主矩阵 | `runs/main3/vnext-b/{stage_b1_runs,lens2,lens3}.csv` | 0 | 46,080 | **46,080 / 46,080** | 离线超支 **0**，未兑现承诺 **0** |
| §3.6 Stage B.2 波次账本 | `runs/main3/vnext-b/stage_b2_wave_runs.csv` | 0 | 17,280 | **17,280 / 17,280** | `W2` **0 / 5,760（0.00%）** vs `W0` 3,397/5,760（58.98%） |
| §3.6 Stage B.3 A3 补齐 | `runs/main3/vnext-b/stage_b3_a3_ext2_runs.csv` | 0 | 288 | **288 / 288** | 离线超支 **0** |
| **Main 3 外部金标总计** | **零 SemCEB；零封存确认集；历史产物完整保留** | **2,472.77 卡秒（41.21 卡分）** | **75,599 正式轨迹**（含 A4.3 共 75,695） | **100% 通过** | GPU 0/1 显存已清零（`4 MiB / 81920 MiB`） |

---

## 3. 候选机制完整证据矩阵（不提前锁定最终组合）

下表将全部已测机制按三层架构汇总其**正向优势区、开销代价与实测负面/失败边界**，作为下一阶段与用户共同设计最终优化器组合的决策输入：

| 机制模块 | 所属层级 | 正向实证证据与优势区 | 开销与系统成本 | 实测负面结果与失败边界 |
|---|---|---|---|---|
| **硬件长度—批量成本曲面 (`HardwareCostSurface`)** | `Catalog` / Layer 2–3 | 1,416 真实批次加权误差由 `15.56% → 3.22%`；`enron` 长成员超支 `36/72 → 0/72`；全阶段零异常 | 一次性离线标定 `555.38` 卡秒；在线 $O(1)$ 查询 | 仍存在实测残差抖动与跨负载漂移，单靠名义 $W=32$ 曲面无法阻止尾波实测超支（需配合波次/尾波机制） |
| **统一 `VNextS0Policy`（在线分区选择 + 方向纠偏 + 多档 S0 + 定额替补）** | Layer 1 & Layer 3 | Stage B.1 24 格中显著胜 `B0`（21/24）、`B2`（21/24）、`B1`（13/24）；反向谓词对全胜无退化；中大表（BioDEX / FEVER / Movie）全面优于 `B3` | 启用 A4.3 增量索引后全 8 题均 CPU 仅 `1.50 s`（较 `B3` 快 **16.3×**，`esci_exact` 快 **18.3×**） | **边界 1**：$N=500$ 小表极紧预算（$0.15\times\text{–}0.30\times$）+ `U_hr / U_htp` 下，小探针（`min_budget_probe=16`）与 `ucb_z=1.645` 导致早期分散探索，点估计落后于 `B3`；**边界 2**：$2.00\times\text{–}3.50\times$ 极充裕预算全额查询略低于两阶段 `UniBays`（`-0.006 ~ -0.020`，不显著） |
| **自适应波次批量 $W \in \{1,4,8,16,32,64\}$** | Layer 3 | Stage B.2 跨 4 权重、6 预算、6 限额均效用提升 **`+0.1120`**（全额 `+0.1841`，`LIMIT K` `+0.0976`），吞吐提升 **+39.6%**；A4.4 双卡实机在短文本全额自动扩批至 $\bar{W}=52.3$、长文本与 `LIMIT K` 自动缩批 | 与 `HardwareCostSurface` 耦合，在线开销可忽略 | **边界**：在 A4.1 `enron_entity` 单个种子 `0.60× LIMIT` 下，过早收缩 $W$ 曾造成滞留低档 0.8B 延迟触发 2B/4B 升级；高预算（$\ge 2.00\times$）下呈中性（$\pm 0.01$） |
| **尾波预算保护（`adaptive_drift` / `static_10pct`）** | Layer 3 | Stage B.2 `det_surface` 实现 **0 / 5,760 超支（0.00%）**；A4.2 `empirical_jitter` 压降至 `0.0%–2.1%`；A4.4 双卡实机实现 **0 / 6 超支（0.0%）**，效用代价仅 `-0.002` | 预算利用率轻微下降约 `0.4–1.6 pct` | **边界**：在持续 `+10%` 延迟漂移（A4.2）下，`adaptive_drift`（S0 `20.8%` / 组 `68.8%`）弱于保守静态缓冲 `static_10pct`（`8.3% / 31.3%`），因 `r_w` 按名义 $W=32$ 归一化在高速大批量阶段可能掩盖正向漂移 |
| **增量估值索引 + 唯一文本去重 BM25（A4.3）** | Layer 1 & Layer 3 | **48/48 比特级等价**（`parity_cost_diff = 0.0`），调度器 CPU 提速 **5.5×–22.2×**（ESCI `valuation_voi` 压缩 **116×**）；去重 BM25 在 BioDEX 提速 **36.9×**（`max_diff = 0.0`） | 仅维护轻量桶/切片索引，内存增量可忽略 | **边界**：组活跃场景（BioDEX `A2.2`）因每波扫描 `grp_index` 残余，加速比仅 `1.08×`；低文本复用率表（ESCI）上去重 BM25 无加速（`0.97×`） |
| **长度感知 `S1/S2` 分组（`A2.2` 物理预筛）** | Layer 2–3 | Lens 3 证实真实极稀疏长文本 `biodex_reaction` 净省算 **+24.7%**（反事实 $\Delta U = +0.065$）；受控高密与 4 道零组任务自动静默退出（0 损失）；A4.4 双卡实机 `0/4` 超支 | `A2.2` 全 8 题均 CPU `4.25 s`（高于 `V0` 的 `1.50 s`） | **边界**：在全 8 题自然分布 Lens 1 固定预算下**无正效用增益**（`V2 − V0b` 全额 `-0.0035`，`LIMIT K` `-0.0084`）；中等阳性率 `movie_negative` 出现误闭真阳（`-3.6%` 净省算，$\Delta U_{\text{cf}} = -8.65$） |
| **在线同档 `S0` 配对结构探索（`A2.5_pi15`）** | Layer 3 | 在 `biodex_reaction` 解锁大规模 `S1/S2` 闭合，Lens 3 净省算达 **+57.6%**（`522.4 s/格`，$\Delta U_{\text{cf}} = +0.069$）；在受控稀疏 `R4b_clustered`（FEVER+ `+0.125`、Movie− `+0.392`）跨种子稳健正向；$\hat{\pi}_{\text{post}} \le 15\%$ 守卫拦截高密 `30%–50%` 误放行 | 引入前置探索预算（可达预算 5% 封顶） | **边界**：自然 8 题 Lens 1 均值 `-0.0059`（全额）/ `-0.0150`（`LIMIT K`）；Lens 2 达标成本因探索延迟升高；在 `biodex_reaction U_hp` 零录取区仍持续消耗 `68.2%` 预算；在 `movie_negative` 虽净省算 `+29.1%` 但误闭 9,224 个 TP（$\Delta U_{\text{cf}} = -6.75$） |
| **长度条件分组风险模型（`A2.3`）** | Layer 3 | 无稳定优势区 | 增加校准参数与拟合复杂度 | Stage A2 明确否定（相对 `A2.2` `-0.0039 ~ +0.0019` 且加重真阳漏检） |
| **双目标分箱 Beta + 在线随机 `9B` 校准（`A3.1–A3.3`）** | Layer 3 | 仅在跨题漂移（`loto` 全额）提供小幅正增益（8 题均值 `-0.3415 → -0.3124`，`+0.0291`；6 题 `0.60×` 纯更新 `+0.1054`） | 占用在线 9B 锚点预算 | **边界**：8 题完整验证确认，同域有 `cal`（`in_domain`）及 `LIMIT 0.25` 下连续 `FrozenPlatt` 一致更优（`+0.018 ~ +0.024`）；存在同模型族共模偏差与高相关前缀向长尾外推误报风险 |

---

## 4. 关键收益归因与跨阶段负面结论汇总

1. **三层优化的真实主收益来源已经清晰分离**：
   - **第一来源（Layer 1 + Layer 3 S0 联合控制）**：在线方向纠偏分区 + `HardwareCostSurface` 长度感知计价 + 多档 `S0` 升级构成了相对静态/两阶段基线的最大端到端效用增量（`+0.13` 至 `+0.76`，最高 21/24 格 BH 显著）。
   - **第二来源（Layer 3 波次批量与尾波控制）**：自适应 $W$ 叠加尾波预算护栏在真实 GPU 波次账本下同时带来 **+40% 吞吐、+0.11 跨权重效用增益**与 **超支率由 59%–75% 降至 0%**（双卡实机亦 0/6 超支），是跨任务、跨权重、跨限额最稳健的系统级增益。
   - **第三来源（Layer 3 工程可扩展性）**：比特级一致增量索引与唯一文本去重 BM25 将 25k 规模查询的 CPU 调度开销压缩至 DM 时间的 `< 1%`（加速 5.5×–36.9×），解除了 `B3` 旧调度器在万级表上高达数百秒的 CPU 瓶颈。
2. **明确排除「无条件普适收益」的三类机制**：
   - **自然分布无条件分组（`V2 / V3`）**：三视角账本证实 `S1/S2` 在极稀疏长文本上确实有真实的局部净省算（Lens 3 `+25% ~ +58%`），但在自然 8 题固定预算端到端效用（Lens 1）上为中性至微负，且在中阳性率任务上存在「省算伤效用」边界——适合作为**强稀疏与长文本门控下的条件机制**，而非无条件开启。
   - **无条件在线 9B 校准（`A3.2 / A3.3`）**：在已有同域 `FrozenPlatt` 时为负增益，仅在跨任务严重失配且全额扫描场景具条件价值。
   - **小表极紧预算的 UCB/小探针交互**：Stage B.1 首次在全 4 权重矩阵上暴露了 `V0` 在 $N=500$ 小表 $0.15\times\text{–}0.30\times$ `U_hr / U_htp` 上落后于 `B3` 的机制根因，是下一阶段共同设计最终优化器时的首要可改进点。

---

## 5. 全流程复现命令与回归测试清单

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Stage A1–A3 & A2.4/A2.5 & Pre-A4 三视角审计（纯 CPU，10,440 正式轨迹）
uv run python -m experiments.main3.run_a1 --mode stage_a1
uv run python -m experiments.main3.run_a2 --mode all --workers 12
uv run python -m experiments.main3.run_a3 --mode stage_a3 --workers 20
uv run python -m experiments.main3.run_a24_a25 --mode all --workers 12
uv run python -m experiments.main3.eval_group_savings --mode all --workers 12

# 2. Stage A4：CPU 重放与开销剖析（A4.1–A4.3，1,476 轨迹 + 48 对等价校验）与双卡 A800 实机（A4.4，35 轨迹）
uv run python -m experiments.main3.run_a4 --mode all_cpu --workers 16
uv run python -m experiments.main3.run_a4 --mode a4_4 --live-port-0p8b 30021 --live-port-4b 30022

# 3. Stage B：外部八题 × 四权重 × 六预算 × 六限额 × 五种子全回归（纯 CPU，63,648 轨迹）
uv run python -m experiments.main3.run_b --mode all --workers 24

# 4. 渲染全部配图（§3.0–§3.4 共 9 张 + §3.5 3 张 + §3.6 3 张 = 15 张）
uv run python -m experiments.main3.plot_vnext_external_gold --dest docs/experiments/main3/external-gold/figures
uv run python -m experiments.main3.plot_vnext_a4_b --stage all --dest docs/experiments/main3/external-gold/figures

# 5. 全量契约、架构依赖方向、统计与 Stage A1–B 回归单测
uv run pytest -q tests/test_statistics.py tests/test_main3_vnext_a1.py tests/test_main3_vnext_a2.py tests/test_main3_vnext_a3.py tests/test_main3_vnext_a24_a25.py tests/test_main3_vnext_a4.py tests/test_main3_vnext_b.py tests/test_main2_length.py
```
