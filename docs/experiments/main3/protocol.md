# 主实验三实验设计与冻结协议 · 在线成本效用估值、定额替补调度与波次联合自适应

> [归档说明](../../../archive/README.md)　早期代码与命令以归档版本为准。

2026-12-13 · 协议预检冻结稿（已纳入验收审查全部 P0 / P1、方法说明与 YAML 完整装配） · [主实验一](../main1/README.md) · [主实验二](../main2/README.md) · [论文叙事草稿](../../../archive/method/main-claims.md#55-实验三条件统计量的成本与决策收益支撑-c3) · 完整冻结配置（`experiments/main3/development.yaml`）

---

## 一、研究动机与问题定位

全篇四个主实验按“**原语经验规律 → 物理机制适用域 → 在线有限观测决策能力 → 端到端负载验证**”逐层递进：

| 主实验 | 回答的核心研究问题 | 研究层次与当前状态 |
|---|---|---|
| **Main 1（支撑 C1）** | 四档 DM `noul` 的成本、校准录取与跨档/跨结构错误转移有什么定量规律？ | 执行原语与记账经验基础（已完成并审计） |
| **Main 2（支撑 C2 & C6 基础）** | 哪些分桶方案与物理机制（`S1 / S2 / S4 / 闭包`）在何种负载下存在可利用空间？ | 物理机制适用域与无标签不可辨识性（已完成开发收敛） |
| **Main 3（本实验，支撑 C3 & C5 决策机制）** | 优化器能否在**硬预算 $B$ 与定额 `LIMIT K`** 下，仅凭付费取得的有限观测识别并兑现上述空间？ | 第三层在线估值、替补调度、联合自适应与实机核验 |
| **Main 4（后续，支撑 C4 & C5 端到端）** | 冻结全部配置后，完整系统在外部集、一次性启封确认集及大规模定额负载上能兑现多少端到端净收益与停止保证？ | 端到端泛化确认与逐层消融（注：完成后同步把论文 §5.5–5.7 从五实验收束为四实验，原实验五的大规模定额负载与停止保证并入 Main 3 机制验证与 Main 4 规模确认） |

与“先对全部存活候选跑完一遍基础 DM、再按全局不确定度挑项交强模型复核”的两阶段范式（如 UniBays）不同，本实验把 `LIMIT K` 与多源异质计费直接纳入第三层控制模型，直面五重竞争：

1. **三态特征物化（未物化 → 样本物化 → 全量物化）与判别预算竞争**：在 E16 单卡实测编码费率按测试集切片摊销的统一重放口径下，`esci_exact`（25,003 测试项）全表 `bge-m3` 编码需 $51.09\text{ s}$（占 `0.8B` 全表 `S0` $165.04\text{ s}$ 的 **$31.0\%$**），`enron_entity` 占 **$25.2\%$**（$2.27\text{ s} / 9.02\text{ s}$），而高文档复用的 `biodex_reaction` 仅占 **$0.12\%$**（$0.92\text{ s} / 771.58\text{ s}$），词法特征 `BM25 / keyword_overlap` 为 $0\text{ s}$ GPU 卡秒。控制器在付费前**物理不可见未物化候选的付费特征值**，只能依据免费元数据或先支付极小比例样本编码费 `feature_sample` 再决定是否支付剩余全量物化费。
2. **可复用首轮抽样的探索收益与机会成本**：首波 `S0` 抽样结果直接进入正式判定与录取（无作废探针调用），但在紧预算下均匀抽样落在稀疏区仍存在相对于直接扫描高密桶的**探索机会成本**，须在预算内效用目标下实测净得失。
3. **定额 `LIMIT K` 替补价值 $\mu_{-i}$ 与模型可识别供给边界**：有限 $K$ 会改变首次取证、待核验确认与已入选复核的边际价值，引发复核焦点从全额阈值 $\tau^*$ 向堆顶竞争边界 $\tau_K^*$ 的**优先级反转**；同时须区分真实阳性供给 $M^*$ 与各档模型可识别供给 $\widehat{M}_{\mathrm{tier}}$。
4. **相关误差、非对称错判转移与动态升级护栏**：真实模型阶梯存在显著同错（如 `4B → 9B`）和非对称损失（`TP→FN` 扣 $A$，`FP→TN` 得 $F$），须同时验证一步价值预测本身的排序准确度（`3.2a`）及其在闭环调度中带来的最终效用收益（`3.2b`）。
5. **校准探针样本量可行边界与实机预测预算语义**：在线 `IPW-Platt` 校准受预算上限约束在短小任务上存在真实样本量截断，且须剥离“多买了若干条 `9B` 直接判定”与“更新校准器改善全局录取”的各自贡献（`3.4a`）；选择性发证单独核算（`3.4b`）；双卡实机执行则在 `measured_predictive` 模式下分开检验账本正确性与真实墙钟预算遵守度（`3.5`）。

```mermaid
flowchart TD
    START["查询契约 (硬预算 B, 定额 K, 权重 R_TP/L_FP/L_FN, allow_prior=False)<br/>初始付费特征处于 unmaterialized (未付费候选特征值物理隐藏)"] --> VER{"存在待核验队列<br/>state.pending ?"}
    VER -->|"是 (runner 优先兑现已承诺核验;<br/>未承诺项按 posterior_gain_per_cost 排序)"| EXEC_VER["执行同档 S0 见证/回看确认<br/>结算卡秒 · 更新正式判定"]
    VER -->|"否"| PROBE{"处于首波在线选桶<br/>或在线校准探针阶段 ?"}
    PROBE -->|"首波可复用 S0 抽样 + 可选样本特征物化"| W0["派发首波 S0 样本 + 结算 feature_sample<br/>(仅解锁已采样项的付费特征值)"]
    W0 --> PART_DEC["按预算内效用目标 ΔÛ_budgeted (对照: ΔĈ_cost)<br/>决策: 免费词法桶 / Single / 提交剩余全量 feature 费重分区"]
    PART_DEC --> POLICY_WAVE
    PROBE -->|"校准探针未完成"| CAL_W["派发 target_tier + 9B 配对探针<br/>(对照 paid_probe_only vs paid_ipw_platt)"]
    CAL_W --> UPD
    PROBE -->|"进入常规波次调度"| POLICY_WAVE["联合候选生成与估值 (FirstTouchVOI + PairedEscalationVOI)<br/>首次取证 S0/S1/S2/S4 (DensityAwareGroupCost + ResidualFrozenGroups)<br/>与已付费低档 S0 跨档升级 (动态边界 τ_K* + 可选 α_C 护栏)"]
    EXEC_VER --> UPD["账本结算 · 更新桶后验 p̂_b 与返回集 R_K · 检查组超支熔断"]
    POLICY_WAVE --> UPD
    UPD -->|"余额可负担且存在正边际收益动作"| VER
    UPD -->|"配额高置信满足 / 无正收益 / 预算耗尽"| END_NODE["输出 R_K · 记录未兑现承诺与组覆盖漏斗<br/>audit_trace 逐波独立验账"]
```

---

## 二、冻结数据源、供给基线与三类隔离契约

### 2.1 19 道评测查询的成本、特征费与“真实供给 vs 模型可识别供给”锚点

所有输入固定为本地 `runs/acquisition/development-v1`、`runs/main2/partitions-v1` 与 `runs/main1/audited`，**严禁读取任何封存确认集**（`sealed_fresh_holdout`、`frozen_splits.json`、`old_V`）。

> [!NOTE]
> **`bge-m3` 特征费计费口径说明**
> 下表中的测试集 `bge-m3` 卡秒（如 `esci_exact` $51.09\text{ s}$、`biodex_reaction` $0.92\text{ s}$）采用 **E16 单卡实测编码费率按各任务测试切片候选/去重实体规模摊销的重放估计值**（与 E16/E17 历史分段费率口径保持一致；`partitions-v1/manifest.json` 另记录了双卡全集去重校验总耗时 $167.01\text{ 卡秒}$，无需重复采集模型读数）。样本物化阶段按已采样候选（或去重实体）占比收取 $c_{\mathrm{sample}}$，全量扩展阶段精确收取剩余差额 $c_{\mathrm{full}} - c_{\mathrm{sample}}$，由 `trace_audit` 校验总额守恒。

针对 `LIMIT K` 评测，主实验一已揭示部分低阳性率或高难任务上**全表 `0.8B / 9B` 通过贝叶斯录取阈值 $\tau^*$ 的合资格项数 $\widehat{M}_{\mathrm{tier}}$ 显著异于真实阳性数 $M^*$**（例如 `biodex_reaction` 真实阳性 $255$ 条，但均衡权重下校准后全表 `0.8B` 仅录取 $25$ 条、`9B` 仅录取 $31$ 条；反之 `semceb_Q083` 因跨题迁移失校准，`9B` 录取达 $1,401$ 条）。此外，在 `rotowire_points20` 与 `enron_nonnews` 两道部分标签任务上，**在线调度器面对的是全候选域 $N$ 的可录取供给，而离线效用评测则受限于有标子域 $N_{\mathrm{known}}$**，下表对这两道任务同时列出全域与有标域两套供给数量。每道定额查询统一记录**三重供给指标**：**真实阳性供给 $M^*$**、**各档全表模型可识别供给 $\widehat{M}_{0.8\mathrm{B}} / \widehat{M}_{9\mathrm{B}}$**（均衡权重校准后，直接从冻结快照 + Platt 校准参数与 `noul_dev_tasks.csv` 双重核对生成）、以及**优化器实际返回数 $|R_K|$**：

| 任务 ID | 评测分组 | $N$（有标 $N_{\mathrm{known}}$） | 真实阳性 $M^*$ | 全表可录取 $\widehat{M}_{0.8\mathrm{B}} / \widehat{M}_{9\mathrm{B}}$ | `0.8B / 2B / 4B / 9B` 全表 `S0` 卡秒 | 测试切片 `bge-m3` 费（占 $C_{0.8\mathrm{B}}$） | 四档结构覆盖 | 整数定额网格 $K$ |
|---|---|---:|---:|---:|---:|---:|---|---|
| `biodex_reaction` | 外部完整金标 | 12,500 (12,500) | 255 (2.04%) | **25 / 31** | 771.58 / 1228.52 / 2954.82 / 4713.59 | 0.92s (**0.1%**) | `S0, S1, S2` | `26, 64, 128, 255, 382` |
| `esci_exact` | 外部完整金标 | 25,003 (25,003) | 11,039 (44.15%) | 14,405 / 14,545 | 165.04 / 262.77 / 632.01 / 1008.20 | 51.09s (**31.0%**) | `S0, S1, S2` | `1104, 2760, 5520, 11039, 16558` |
| `fever_supports` | 外部完整金标 | 6,666 (6,666) | 3,333 (50.00%) | 3,466 / 3,370 | 14.59 / 23.23 / 55.88 / 89.14 | 2.20s (15.1%) | `S0, S1, S2` | `333, 833, 1666, 3333, 5000` |
| `fever_refutes` | 外部完整金标·反向 | 6,666 (6,666) | 3,333 (50.00%) | 3,411 / 3,405 | 14.68 / 23.37 / 56.21 / 89.67 | 2.21s (15.1%) | `S0` | `333, 833, 1666, 3333, 5000` |
| `movie_negative` | 外部完整金标·反向 | 5,000 (5,000) | 1,697 (33.94%) | 2,060 / 1,913 | 7.60 / 12.10 / 29.09 / 46.41 | 1.31s (17.3%) | `S0, S1, S2` | `170, 424, 848, 1697, 2546` |
| `movie_positive` | 外部完整金标·反向 | 5,000 (5,000) | 3,303 (66.06%) | 3,667 / 3,488 | 7.79 / 12.41 / 29.84 / 47.60 | 1.62s (20.8%) | `S0` | `330, 826, 1652, 3303, 4954` |
| `enron_entity` | 外部完整金标 | 500 (500) | 45 (9.00%) | 40 / 39 | 9.02 / 14.36 / 34.54 / 55.10 | 2.27s (**25.2%**) | `S0, S1, S2` | `5, 11, 22, 45, 68` |
| `enron_pipeline` | 外部完整金标 | 500 (500) | 32 (6.40%) | 33 / 32 | 9.15 / 14.57 / 35.04 / 55.89 | 2.28s (**24.9%**) | `S0, S1, S2` | `5, 8, 16, 32, 48` |
| `rotowire_points20` | 外部部分标签 | 2,367 (2,192) | 784 (35.77%) | 852 / 809（有标域 811 / 785） | 17.66 / 28.12 / 67.63 / 107.88 | 0.96s (5.4%) | `S0, S4` | `78, 196, 392, 784, 1176` |
| `enron_nonnews` | 外部部分标签 | 500 (45) | 32 (71.11%) | 413 / 467（有标域 26 / 34） | 8.96 / 14.27 / 34.31 / 54.74 | 2.28s (25.5%) | `S0` | `5, 8, 16, 32, 48` |
| `semceb_Q063` | SemCEB 实体隔离 | 930 (930) | 35 (3.76%) | **0 / 33** | 4.98 / 7.93 / 19.06 / 30.41 | 0.05s (0.9%) | `S0, S4` | `5, 9, 18, 35, 52` |
| `semceb_Q064` | SemCEB 实体隔离 | 870 (870) | 414 (47.59%) | 651 / 465 | 4.90 / 7.81 / 18.78 / 29.95 | 0.04s (0.9%) | `S0, S4` | `41, 104, 207, 414, 621` |
| `semceb_Q010` | SemCEB 跨题迁移 | 600 (600) | 219 (36.50%) | 240 / 200 | 1.86 / 2.97 / 7.13 / 11.38 | 0.42s (22.7%) | `S0` | `22, 55, 110, 219, 328` |
| `semceb_Q023` | SemCEB 跨题迁移 | 3,000 (3,000) | 15 (0.50%) | **14 / 29** | 5.83 / 9.28 / 22.32 / 35.60 | 1.23s (21.0%) | `S0, S1, S2` | `5, 8, 15, 22` |
| `semceb_Q044` | SemCEB 跨题迁移 | 600 (600) | 190 (31.67%) | 369 / 190 | 2.36 / 3.75 / 9.03 / 14.40 | 0.50s (21.3%) | `S0` | `19, 48, 95, 190, 285` |
| `semceb_Q068` | SemCEB 跨题迁移 | 3,540 (3,540) | 192 (5.42%) | 227 / 193 | 20.00 / 31.84 / 76.57 / 122.15 | 0.06s (**0.3%**) | `S0, S1, S2` | `19, 48, 96, 192, 288` |
| `semceb_Q070` | SemCEB 跨题迁移 | 3,540 (3,540) | 1,510 (42.66%) | **398 / 1,070** | 20.04 / 31.91 / 76.75 / 122.43 | 0.18s (0.9%) | `S0` | `151, 378, 755, 1510, 2265` |
| `semceb_Q072` | SemCEB 跨题迁移 | 3,300 (3,300) | 196 (5.94%) | 383 / 346 | 13.24 / 21.07 / 50.69 / 80.86 | 0.19s (1.4%) | `S0` | `20, 49, 98, 196, 294` |
| `semceb_Q083` | SemCEB 跨题迁移 | 3,540 (3,540) | 162 (4.58%) | **368 / 1,401** | 19.99 / 31.84 / 76.57 / 122.15 | 0.18s (0.9%) | `S0, S1, S2` | `16, 40, 81, 162, 243` |

### 2.2 三项 P0 隔离契约与方法边界（已在 `system/` 实现并通过单测）

1. **付费特征三态物理隔离、跨波唯一记账与不可撤销结算（解决 P0-1 & P0-2）**：`eval.load_e16_e17_bundle` 显式接收 `feature_costs` 注入特征费，`system.runner.run` 在初始化 `ControllerState` 时自动将所有 `feature_costs > 0` 的特征从 `state.candidates` 中剥离至运行器内部保险库，并向所有在线组件（包括 `rule_view`、分桶器与波次策略）统一传递可见性过滤后的候选视图：
   - `unmaterialized`（$0\text{ s}$）：控制器与 `rule_view` 仅可见候选文本长度、实体复用拓扑与免费词法特征（`bm25`、`keyword_overlap`）；主配置遵循 Main 2 §2.1 收敛结果，候选分桶空间显式指定特征参数固定为 `{SinglePartition, ZeroBucket(bm25,4), ZeroBucket(keyword_overlap,4), Quantile(bge_m3_cos,4)}`，**不再纳入 `tfidf_cos`**。
   - `sample_materialized`（按波次唯一记账键 `feature_sample:bge_m3_cos:w<wave>` 逐波计费，支持 `sample_size=64, wave_size=32` 等多波首轮抽样）：每波结算后**仅解锁本波新采样候选（按候选或去重实体范围摊销）的 `bge_m3_cos` 值**，并将本次解锁的候选 ID 集合写入 `WaveTrace.feature_reveals`；`audit_trace` 跨波重建累计已解锁范围并独立核对每笔样本扣费与解锁范围精确匹配。
   - `full_materialized`（**不可撤销提交**剩余费用 $c_{\mathrm{full}} - c_{\mathrm{sample}}$）：特征一旦解锁，系统禁止任何后续退款或撤销路径；即便解锁后剩余余额不足以派发后续 DM 动作（如 `always_bge_upfront` 在 $B = c_{\mathrm{full}}$ 时），运行器仍通过**纯辅助费用结算波次（`dispatched == ()`）**完成扣费与 `audit_trace` 验账。
   - **完整特征信息对照（`full_feature_info_control`）**：在 `3.1` 中单列允许免费观测全表特征分布但选中时照常扣 $c_{\mathrm{full}}$ 的对照臂。注意由于桶阳性率 $\hat p_b$ 仍由有限首轮 `S0` 样本估计，该臂可能因密度估计方差选错桶，因此定位为**完整特征信息对照**而非严格事后效用上界（严格事后分桶上界另以离线评测标签在全部合法分桶运行结果中取最大值得出）。
2. **分组风险先验无标签泄露与条件分母精确对齐（解决 P0-2 & P1-2）**：`GroupRiskStats` 严格按**真值空组（$Y_{\mathrm{grp}}=0$）**与**真值非空组（$Y_{\mathrm{grp}}=1$）**分开定义条件概率（`empty_open_rate = empty_single_rate + empty_expand_rate` 与 `nonempty_close_rate`、`nonempty_single_rate`），消除总组数分母混用偏差；`system/` 默认改为无评测集拟合的保守先验 `cold_start`，主实验三对比三种先验来源：
   - `cold_start`：固定保守先验（`S1`: 空组误开 $0.35$、非空误关 $0.15$；`S2`: 空组误开 $0.55$ 含单核验 $0.03$、非空误关 $0.05$、非空单见证 $0.20$），检验零历史经验表现；
   - `cal_loto`（**主实验默认先验**）：仅使用任务自身 `cal` 切分（无同题分组 `cal` 的任务采用排除当前评测任务后的其余任务 `cal` 切分 Leave-One-Task-Out）由代码自动拟合条件速率，**零测试集标签进入先验**；
   - `main1_pooled`：由 Main 1 / Main 2 已审计 160 个有效分母切片自动计算的开发集汇总统计（其中 `S2` 空组/非空组单核验率精确对齐为 `0.8B: 0.005925 / 0.028729`、`2B: 0.017468 / 0.069159`、`4B: 0.050336 / 0.304424`、`9B: 0.042751 / 0.345875`，并由单测锁定一致性），仅作为明确披露的开发对照。
3. **基于发现价值上界的预算内效用驱动选桶启发式（解决 P0-3 & 方法说明）**：`OnlinePartitionSelector` 明确区分两种选桶判据并在 `3.1` 中直接做受控消融（在纯 `S0` 实验与 `joint_s0_only` 中显式固定 `allow_group_pruning=False`，杜绝借用 `Catalog` 中未授权的 `S1/S2` 估算省费）：
   - **成本驱动选桶（`cost_saving`）**：$\Delta\widehat{C} = \widehat{C}_{\mathrm{single}} - (\widehat{C}_{\pi} + c_{\mathrm{rem}}) \ge \tau_{\mathrm{gain}}$；在无分组动作的亚全表全额查询上因全表扫描总成本恒定而退化为 $\Delta\widehat{C} = 0$。
   - **基于发现价值上界的预算内选桶启发式（`budgeted_utility`，默认主目标）**：以完美首次取证下的单位候选发现价值上界 $\hat u_b = A \hat p_b$（尚未计入低档模型误报/漏报有噪信号折损）衡量桶扫描密度，在扣除剩余特征费后的可用预算 $B_{\mathrm{rem}} - c_{\mathrm{rem}}$ 与剩余名额 $K_{\mathrm{rem}}$ 双重上限内按 $\hat u_b / \bar c_b$ 贪心分配预算，比较预算内期望发现价值增量与等效卡秒节省：
     $$
     \Delta\widehat{U}_{\mathrm{bud}}(\pi) = \widehat{U}(\pi,\ B_{\mathrm{rem}} - c_{\mathrm{rem}},\ K_{\mathrm{rem}}) - \widehat{U}(\mathrm{single},\ B_{\mathrm{rem}},\ K_{\mathrm{rem}})
     $$
     并折算为等效卡秒净收益 $\Delta\widehat{U}_{\mathrm{bud}} / \lambda_{\mathrm{base}} + \bigl(\widehat{C}_{\mathrm{bud}}(\mathrm{single}) - \widehat{C}_{\mathrm{bud}}(\pi) - c_{\mathrm{rem}}\bigr)$。

---

## 三、七个受控子实验协议（3.1, 3.2a, 3.2b, 3.3, 3.4a, 3.4b, 3.5）

### 3.1 在线选桶、三态特征物化与亚全表/定额扫描

- **任务、预算与种子**：17 道完整标签任务为主表（8 外部 + 9 SemCEB；2 道部分标签任务单独附表），单档 `tdec_0p8b`，`allow_group_pruning = False`，波次 $W = 32$，预算 $B / C_{0.8\mathrm{B}} \in \{0.15, 0.30, 0.60, 1.00\}$，全额（$K = \infty$）与 5 档整数 $K$，在 **5 个冻结运行种子** `[20261211..20261215]` 上配对运行。
- **6 个受控对照臂**：
  1. `unpartitioned_random`：`SinglePartition` + 随机均匀扫描（基准扫描线，用于同时测量首波抽样的探索机会成本）。
  2. `static_bm25_desc`：零特征费 `BM25` 降序扫描（检验反向谓词对与非单调分布的踩空损失）。
  3. `always_bge_upfront`：Wave 0 强制预付全量 `bge-m3` 费分四桶（若 $c_{\mathrm{full}} > B$ 则按硬预算因余额不足直接终止）。
  4. `online_cost_driven`：三态特征可见 + `OnlinePartitionSelector(selection_objective="cost_saving")` + `CrossPartitionPolicy(mode="global_shift")`。
  5. `online_utility_driven`（**主方案**）：三态特征可见 + `OnlinePartitionSelector(selection_objective="budgeted_utility", allow_group_pruning=False)` + `CrossPartitionPolicy(mode="global_shift")`。
  6. `full_feature_info_control`（**完整特征信息对照**）：允许免费读取全表特征列做候选分区、但仍使用同一首轮有限 `S0` 样本估计桶密度并在选中付费特征时照常扣除 $c_{\mathrm{full}}$（另在离线分析表中附列基于全部合法分桶真实评测效用取最优的 `posthoc_label_partition_oracle` 事后上界）。

---

### 3.2 定额替补价值与有噪跨档复核：同历史估值验证（3.2a）+ 五臂闭环比较（3.2b）

#### 数学适用条件与动作类型边界

1. **替补价值 $\mu_{-i}$ 的定义域**：$\mu_{-i}$ 取自**排除候选 $i$ 后的全部合资格候选**（包含当前返回集 $R_K$ 之外的堆外合资格候补项），确保移除一名堆内入选项时由最佳堆外候补顶上而非留空。不同动作的一步信息价值严格区分四类，绝不混套单项风险公式：

| 动作类别 | 当前资格与前置状态 | 完美信息下的一步收益上界 | 有噪模型下的实际估值器 |
|---|---|---|---|
| 已合资格单项跨档复核 | $d_i.\mathrm{source}=\text{S0},\ \mathrm{eligible}=\text{True}$ | $r_K(p_i; \mu_{-i}) = \min\{p_i(A - \mu_{-i}),\ (1 - p_i)(F + \mu_{-i})\}$ | `PairedEscalationVOI`（保留原始配对样本按 $\tau_K^*$ 动态重算） |
| 尚无资格首次逐项取证 | $d_i.\mathrm{source}=\text{prior},\ \mathrm{eligible}=\text{False}$ | $p_i \max(0, A - \mu_{-i})$ | `FirstTouchVOI`（桶后验 $\hat p_b$ + 档位条件信号率） |
| 尚无资格待核验项确认 | `S1/S2/S4:pending`, $\mathrm{eligible}=\text{False}$ | $p_{\mathrm{hint},i} \max(0, A - \mu_{-i})$ | `runner` 待核验排序 `posterior_gain_per_cost` |
| 多候选共享结构动作 | `S1 / S2` 群组或**已完成配对端点的 `S4` 动作** | 泊松二项卷积精确重算 $\mathbb{E}[\sum \mathrm{Top}\text{-}K_{\mathrm{after}}] - U_{\mathrm{before}} \le K \cdot A$（例如 $K=1$ 独立空堆时为 $A(1 - \prod_j (1-p_j))$，绝不重复计入同一名额） | `FirstTouchVOI`（精确 Top-$K$ 泊松二项 DP + `DensityAwareGroupCost`；未完成任何配对的孤立 `S4` 实体一步价值严格为 $0$，在准入 `S4` 的任务上由 `GlobalWaveJoint.score_seed_tier` 支付 1 次实体启动探针打破冷启动） |

2. **随 $K$ 变化的动态转移边界 $\tau_K^*$**：在替补收益 $\mu_{-i}$ 下，有效录取阈值平移至：
   $$
   \tau_K^*(\mu_{-i}) = \frac{F + \mu_{-i}}{A + F}
   $$
   因此**冻结要求 `EscalationBin` 必须保留 `cal` 集原始配对样本三元组 $(p_L, p_H, y_{\mathrm{cal}})$**（严禁只存固定全额 $\tau^*$ 下的四个汇总标量），在每次估值时按当前 $(A, F, \mu_{-i})$ 实时重算四向条件转移期望：
   $$
   \widehat{\Delta U}_K(i,\ L\!\to\!H) = (A - \mu_{-i})\bigl(P_{\tau_K^*}(\mathrm{FN}\!\to\!\mathrm{TP}) - P_{\tau_K^*}(\mathrm{TP}\!\to\!\mathrm{FN})\bigr) + (F + \mu_{-i})\bigl(P_{\tau_K^*}(\mathrm{FP}\!\to\!\mathrm{TN}) - P_{\tau_K^*}(\mathrm{TN}\!\to\!\mathrm{FP})\bigr)
   $$
3. **全表盈亏护栏 $\alpha_C < 1 - C_L / C_H$ 的适用域**：该不等式仅在“全表执行低档 $L$ + 部分升级高档 $H$”相对“全表直接执行 $H$”时构成严格总成本上界；在亚全表扫描或多结构混合调度中仅作为每对档位 $(L, H)$ 升级支出的**候选经验护栏**，通过下面五臂中的第 4、5 两臂独立检验其开关净效应。

#### 3.2a 同观测历史下的动作价值验证（支撑 C3 直接证据）

- **共同历史生成协议（完整冻结）**：
  1. **基准轨迹生成器与总预算**：在总参考预算 $B_{\mathrm{ref}} = 1.00 \times C_{0.8\mathrm{B}}$、固定运行种子 `20261213` 下，`S0` 跨档复核作用域（17 道完整标签任务）由 `paired_voi_guarded` 生成基准轨迹，多结构作用域（10 道多结构任务）由 `joint_full`（`cal_loto` 先验）生成基准轨迹。
  2. **检查点波次选取规则**：对进度分位点 $f \in \{0.25, 0.50, 0.75\}$，选取**首个累计已结算费用越过 $f \cdot B_{\mathrm{ref}}$ 的波次结算后状态**（即满足 $C_{\mathrm{settled}}(w) \ge f \cdot B_{\mathrm{ref}}$ 的最小波次 $w$）冻结观测历史 $H_t$。
  3. **提前停机运行处理**：若某条定额或低供给轨迹在到达 $f \cdot B_{\mathrm{ref}}$ 前已合法停止（`quota met` 或无正边际动作），将该检查点如实标记为 `early_stopped_unreached` 并单独统计各分位点的活跃检查点覆盖率，不强行伪造后续波次。
  4. **单步收益与条件后续核验完整决策单元**：由于 `S1 / S2` 打开或定位唯一见证时在当前单步只产生 `pending` 状态（需后续同档 `S0` 确认才具备录取资格），离线重放同时汇报两套口径：**① 严格单步即时收益**（仅看本动作自身结算后的 $\Delta U_{\mathrm{imm}} / c_{\mathrm{imm}}$，用于 `S0` 跨档升级与已完成端点的 `S4` 直接落判）；**② 含条件后续确认的完整决策单元收益**（对 `S1 / S2 / S4:pending` 同步重放由该动作触发的同档 `S0` 核验结果并计入总费用 $c_{\mathrm{unit}} = c_{\mathrm{imm}} + \sum c_{\mathrm{verify}}$，与 `FirstTouchVOI` + `DensityAwareGroupCost` 的估值语义严格一一对应）。
- **固定汇报 5 项指标**：① 预测与真实单位成本收益的 Spearman 秩相关系数；② 选中动作的正收益命中率；③ 触发负收益（有害升级）动作比例；④ 相对事后最优合法动作的单位成本遗憾；⑤ 不同估值器选出完全相同首动作的一致比例（检验复杂公式是否真正改变了动作选择）。

#### 3.2b 定额替补与有噪跨档复核的五臂阶梯闭环实验

所有复核臂共享完全一致的首次取证流（`OnlinePartitionSelector` + `FirstTouchVOI`）、候选动作池（四档 `S0`）、待核验顺序（`posterior_gain_per_cost`）与停机规则，逐级叠加单一机制：

| 臂编号与名称 | 替补价值 $\mu_{-i}$ | 有噪配对错误转移 | $\alpha_C$ 盈亏护栏 | 隔离检验的机制贡献 |
|---|:---:|:---:|:---:|---|
| ① `no_review` | — | — | — | 仅低档扫描（凑满或耗尽即停），度量无复核误报损失 |
| ② `global_risk` | × | × | × | UniBays 式全局不确定度 $\min(Ap, F(1-p))/c$ |
| ③ `perfect_voi_k` | ✓ | × | × | **单独隔离 `LIMIT K` 替补价值 $\mu_{-i}$ 优先级反转的贡献** |
| ④ `paired_voi_no_guard` | ✓ | ✓ | × | **单独隔离有噪相关误差与四向非对称转移（规避 `4B→9B` 倒挂）的贡献** |
| ⑤ `paired_voi_guarded` | ✓ | ✓ | ✓ | **单独隔离动态混合执行中 $\alpha_C$ 成本护栏的净损益** |

---

### 3.3 多结构 × 多档位波次联合控制：外部基线比较与同框架联合消融

- **任务与网格**：10 道多结构任务（9 道四档 `S0 + S1 + S2` + `semceb_Q064` 四档 `S0 + S4`），6 档预算 $B / C_{0.8\mathrm{B}} \in \{0.15, 0.30, 0.60, 1.00, 2.00, 3.50\}$，全额（$K = \infty$）与定额 $K / M^* \in \{0.25, 1.00\}$，5 个运行种子。
- **两组对照（外部范式对照 + 同框架联合消融）**：
  - **A. 外部与静态对照**：① 四档固定 `StaticS0(0.8B / 2B / 4B / 9B)`（紧预算硬基线）；② `unibays_two_stage`（先全表 `0.8B S0` 再按全局不确定度升级 `4B / 9B`）；③ `interleaved_band_cascade`（`BandCascade`）；④ `probe_select_freeze`（探针后全局冻结单一配置）。
  - **B. 同框架联合优化消融（共享同一在线选桶、账本与估值底座）**：

| 同框架策略臂 | 在线选桶 | 多档位模型 | 多粒度结构 (`S1/S2/S4`) | 决策耦合方式 | 回答的核心归因问题 |
|---|:---:|:---:|:---:|---|---|
| `joint_s0_only` | ✓ | ✓ | × | 波次联合 | **当扫描位置与模型档位已在线优化后，`S1/S2/S4` 究竟还剩多少额外净价值？** |
| `joint_structure_fixed_0p8b` / `4b` | ✓ | 固定单档 | ✓ | 波次联合 | 固定模型档位时，在线结构路由与熔断能省多少预算？ |
| `joint_tier_first` | ✓ | ✓ | ✓ | 先按 `S0` 定档再选结构 | 档位与结构解耦决策损失多少跨层交互红利？ |
| `joint_full`（默认 `cal_loto` 先验） | ✓ | ✓ | ✓ | **波次全联合** | 完整三层联合控制收益（另附 `cold_start` 与 `main1_pooled` 先验敏感性对照） |

- **强制记录五级冻结组覆盖漏斗与 `S4` 付费启动探针**：
  1. 由于在线重分区可能跨越历史 E17 采集组边界，每次运行必须输出：① 快照原始冻结组总数；② 完整落入新分区内部的组数；③ 首波 `S0` 抽样后仍满足 `ResidualFrozenGroups(min_fresh=2)` 的可用组数；④ 实际派发组数；⑤ 因无可用冻结组而只能回落执行 `S0` 的候选占比，严格区分“物理结构本身无优势”与“重放快照缺组覆盖”。
  2. **`S4` 冷启动破局（`score_seed_tier`）**：在严格一步信息价值定义下，双侧 `S4` 的首个未物化实体没有立即成对收益（$\widehat{\Delta U}_1 = 0$）。因此在唯一准入 `S4` 的 `semceb_Q064` 上，所有含 `S4` 的联合策略均启用系统内置的 `GlobalWaveJoint.score_seed_tier` 机制，正常计费派发 **1 次 `S4` 实体启动探针（`"S4 seed pilot"`）**，使后续共享该端点的配对实体进入一步估值正收益竞争：`joint_full`（及 `3.5` `live_joint_batched_w32`）固定冻结 `score_seed_tier = tdec_4b`；固定单档消融 `joint_structure_fixed_0p8b` 与 `joint_structure_fixed_4b` 各自使用自身档位（`tdec_0p8b` / `tdec_4b`）；`joint_tier_first` 使用其首阶段选定的档位。

---

### 3.4 付费在线校准（3.4a）与选择性质量发证（3.4b）分开检验

#### 3.4a 付费在线校准的经济适用边界与纯校准增益剥离

- **任务与预算**：7 道 `SemCEB` 跨题迁移组 vs 8 道外部同域校准组（分开统计），目标档 `tdec_0p8b` 与 `tdec_2b`，参照档固定 `tdec_9b` **软概率目标**（`target_mode = "soft"`，配对 `max_budget_fraction = 0.20`），预算 $B / C_{0.8\mathrm{B}} \in \{0.60, 1.00, 2.00\}$，四组效用权重，全额与 $K / M^* \in \{0.25, 1.00, 1.50\}$。
- **4 个受控臂（新增 `paid_probe_only` 剥离直接 `9B` 标签效应）**：

| 对照臂 | 付费查询 `9B` 探针 | 保留探针项的 `9B` 直接判定 | 用探针更新全局校准器 | 归因作用 |
|---|:---:|:---:|:---:|---|
| `raw_uncalibrated` | 否 | 否 | 否 | 未校准基线 |
| `frozen_transfer_platt` | 否 | 否 | 否 | 零在线探针费的离线先验基线 |
| `paid_probe_only`（`apply_calibration=False`） | **是** | **是** | **否** | **剥离“花预算多买 $m$ 条 `9B` 直接判定 + 挤占低档预算”的效应** |
| `paid_ipw_platt`（`m ∈ {16, 32}`） | **是** | **是** | **是** | 对比 `paid_probe_only` 得出**纯校准器更新对未探针项录取的净贡献** |

- **强制记录五级样本量可行漏斗**：在 `max_budget_fraction = 0.20` 保守预留（按最长配对调用封顶）及免费词法桶 `bm25_z4` 分层、各对照臂共享同种子基础扫描顺序（`CrossPartitionPolicy(mode="global_shift")`）下，如实记录每一组合（含预算不足未启动情形）的**请求样本量 $m_{\mathrm{req}}$ → 预算允许计划量 $m_{\mathrm{planned}}$ → 实际完成配对量 $m_{\mathrm{paid}}$ → 有效非退化样本量 $m_{\mathrm{valid}}$ → 状态分布（`not_started` / `insufficient_samples` / `single_class` / `probe_only` / `fitted`）**，定量揭示短小任务（如 `Enron` 在紧预算下 $m_{\mathrm{planned}} = 0 \to \text{not\_started}$）与中大任务之间的校准经济适用边界。

#### 3.4b 独立选择性质量发证实验（合法矩阵与全部参数冻结）

在 4 道中大规模外部任务（`esci_exact` 25,003、`biodex_reaction` 12,500、`fever_supports` 6,666、`movie_negative` 5,000）上，绑定总预算档 `calibration_3`（$B / C_{0.8\mathrm{B}} \in \{0.60, 1.00, 2.00\}$，其中执行占 $B_{\mathrm{exec}} = 0.80 B$、审计占 $B_{\mathrm{audit}} = 0.20 B$），固定 `joint_full` 的冻结输出，单独检验 `system.layer3.certification.audit_frozen`：

- **与系统契约严格一致的合法发证矩阵**（`certification.py` 规定软概率证书仅支持有限 `LIMIT K` 的返回集审计，不支持 `full_domain=True` 或无限全额查询）：

| 查询类型 | 返回集硬标签证书 (`return_set_hard`) | 全域硬标签证书 (`full_domain_hard`) | 返回集软概率证书 (`return_set_soft`) | 完整离线 `9B` 真实代理遗憾参照 |
|---|:---:|:---:|:---:|:---:|
| 定额 `K = 25` | ✓ | ✓ | ✓ | ✓ |
| 定额 `K = 100` | ✓ | ✓ | ✓ | ✓ |
| 全额查询 (`limit=None`) | — | ✓ | — | ✓ |

- **不依赖未知真值的数值容限 $\varepsilon$ 与统计解释边界**：① 风险水平 $\delta = 0.05$，参照模型 `tdec_9b`；② 在线可部署主容限完全由查询已知量构造：**定额查询采用 $\varepsilon_K = 0.05 K$**（每名额 $0.05$ 效用单位），**全额查询采用与未知 $M^*$ 无关的每候选容限 $\varepsilon_{\mathrm{all}} = 0.01 N$**（与 Main 2 `epsilon_per_candidate = 0.01` 口径一致；离线另附基于已知负载规模预生成的 $\varepsilon \in \{0.02, 0.05, 0.10\} M_{\mathrm{target}}$ 敏感性表）；③ **10 个独立抽审种子** `[3101..3110]`。报告中**严格区分有限总体置信序列的理论 $1 - \delta = 95\%$ 覆盖保证与 10 种子经验错发证检查**（10 次抽审即便 0 次错发证，单侧 95% 二项上界仍约为 $25.9\%$，故 10 种子用于工程实现核验与返回集 vs 全域审计成本对比，不将经验频率宣称为 5% 尾风险的统计证明），且结论严格限定于 $5\times 10^3\text{–}2.5\times 10^4$ 中等规模切片。

---

### 3.5 双卡实机（`GPU 0` + `GPU 1`）执行核验：预测预算语义与单步/批量波次对比

1. **精确对齐的 24 条主核验轨迹 + 调度粒度专项核验**：
   - `GPU 0` 独占运行 `tdec_0p8b`（端口 `30021`），`GPU 1` 独占运行 `tdec_4b`（端口 `30022`），均禁用前缀缓存（`cached_tokens = 0`），通过 `LocalDM`（`budget_mode = "measured_predictive"`）按**各档批次顺序独占墙钟计时**（明确说明 `LocalDM.execute` 对同波内不同档位按档顺序结算、同档内部以 `concurrency = 32` 并发请求，不虚构跨卡异步重叠吞吐）。
   - **主核验矩阵（4 任务 × 2 查询形态［全额 `null` + 定额 $K$］× 3 明确策略 = 24 条轨迹）**：
     - 任务与定额：`biodex_reaction`（$0.30 C_{0.8\mathrm{B}}$，`limits: [null, 64]`）、`semceb_Q068`（$0.60 C_{0.8\mathrm{B}}$，`limits: [null, 48]`）、`enron_entity`（$1.00 C_{0.8\mathrm{B}}$，`limits: [null, 22]`）、`semceb_Q064`（$1.00 C_{0.8\mathrm{B}}$，`limits: [null, 104]`）。
     - 三条固定实机策略（固定单一运行种子 `20261213` 与均衡效用权重 `U_bal = [1, 1, 1]`，不与五种子离线网格混乘）：① `live_static_s0_0p8b`；② `live_unibays_two_stage_0p8b_4b`；③ `live_joint_batched_w32`（`GlobalWaveJoint(..., max_actions_per_wave=32)`）。
   - **单步重估 vs 批量波次专项对比（+8 条轻量轨迹）**：在 `enron_entity` 与 `semceb_Q064`（全额 + 定额）上直接对比 `max_actions_per_wave = 1`（单动作逐步重估）与 `max_actions_per_wave = 32`（批量波次并发派发），量化逐步重估的决策精度增益与小批次 GPU 启动开销之间的实测权衡。
   - **先跑 1 题计时预检**：实机启动后先在 `enron_entity` 上做单轨迹计时核验，再推算并记录 24+8 条轨迹的真实墙钟总耗时（仅 `biodex_reaction` 单次预算上限即约 $231.5\text{ 卡秒}$，预计全套实机核验约 $18\text{–}28\text{ 分钟}$）。
2. **分开统计 `audit_trace` 账本合法性与 `measured_predictive` 预算遵守度**：
   - `measured_predictive` 按 `Catalog` 预测费用做派发前预留、按实机墙钟做派发后结算，因此实测结算耗时可能因短请求或小波次开销越过预测预算 $B$。
   - 实机表必须**分开汇报五项指标**：① `audit_trace` 账本验账通过率；② 预测成本遵守率（$\widehat{C} \le B$）；③ **实测墙钟超支率与超支卡秒幅度**（$\max(0, C_{\mathrm{measured}} - B)$）；④ 末波引起的超支占比；⑤ 因实测偏贵触发的 `UnfulfilledCommitment` 数量。
   - 结束后在 `finally` 中强制停止并销毁全部自建容器，用 `nvidia-smi` 验证 `GPU 0 / 1` 显存归零后方可结项。

---

## 四、统一统计口径与产物清单

1. **主指标与多重随机性配对**：
   - **唯一主指标**：固定为任务等权平均的**每目标阳性归一化效用差 $\Delta U / M_{\mathrm{target}}$**（其中全额 $M_{\mathrm{target}} = M^*$，定额 $M_{\mathrm{target}} = \min(K, M^*)$）；辅以每候选效用差 $\Delta U / N_{\mathrm{known}}$、总效用差 $\Delta U$、定额召回率 $\mathrm{TP} / M_{\mathrm{target}}$ 与全表召回率 $\mathrm{TP} / M^*$，杜绝事后挑选归一化分母。
   - **双重随机性统计**：控制器随机性在 5 个冻结运行种子 `[20261211..20261215]` 上逐任务逐预算点配对取均值并报告跨种子标准差；数据集抽样不确定性在配对差上做 $1,000$ 次聚簇/双端实体 Bootstrap（种子 `20261213`）及同族 Benjamini–Hochberg 校正；预算耗尽或未启动校准等情形全部保留在分母内如实统计，绝不剔除失败运行。
2. **产物与图表映射**：
   - `3.1` → `part3_1_online_partition.csv` + `figures/online_partition_quota.png`
   - `3.2a / 3.2b` → `part3_2a_same_history_voi.csv`, `part3_2b_quota_escalation.csv` + `figures/quota_replacement_voi.png`
   - `3.3` → `part3_3_joint_adaptation.csv`, `part3_3_group_funnel.csv` + `figures/joint_wave_adaptation.png`
   - `3.4a / 3.4b` → `part3_4a_paid_calibration.csv`, `part3_4b_certification.csv`
   - `3.5` → `part3_5_live_gpu.csv` + `figures/calibration_and_live_gpu.png`
