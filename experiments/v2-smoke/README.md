# System V2 八题外部开发集 CPU 冒烟验证

在外部八题开发切分（`external-natural-v1` 的 `test`，目录仅用 `development-v1` 的 `cal` 且只读 9B 参考判决，未触及封存确认集）上做端到端 CPU 重放验证。每条轨迹均通过独立审计器 `system.v2.audit.audit_result` 核验。离线指标（9B 统一参考口径 `U_ref` 与外部人工标注口径 `U_gold`）由 `eval/v2_eval.py` 在结果冻结后计算，**仅用于诊断与现象记录，不以开发集正收益作为验收条件**，失败案例与边界现象如实保留。

## 复现命令

```bash
PYTHONPATH=. uv run --locked python experiments/v2-smoke/run_smoke.py --out runs/v2-smoke/<tag> --procs 8
PYTHONPATH=. uv run --locked python experiments/v2-smoke/summarize.py runs/v2-smoke/<tag>
```

## 验证覆盖（每题 43 单元 × 8 题 = 344 轨迹）

- **主策略矩阵（24 单元/题）**：6 策略（`optimizer`、`fixed_0p8b`、`fixed_lexical_0p8b`、`band_cascade`、`interleaved_cascade`、`probe_then_freeze`）× 2 预算（`0.3×c08`、`1.0×c08`）× 2 形态（全额 `K=∞`、定额 `K=20`），均在 `wave_surface` 后端、固定种子 `20261211` 下运行。
- **核心机制独立消融（10 单元/题）**：`abl_no_groups`、`abl_no_upgrades`、`abl_single_bucket`、`abl_no_rewave`、`abl_fixed_batch`、`abl_no_tail_guard`、`abl_fixed_init_0p8b`、`abl_no_direction`、`abl_no_probes`（`1.0×c08, K=∞`）与 `abl_no_mu`（`1.0×c08, K=20`）。
- **多预算 / 约束 / 扩展与后端变体（9 单元/题）**：`ext_tune_map`（独立 `B_tune = 0.05×c08` 触发分区 MAP 刷新）、`ext_bge_view`（独立 `B_part` 付费解锁 BGE-M3 视图）、`ext_epsilon_ref`（相对 9B 参照容限 `ε_ref = 5.0`）、`ext_utility_only`（纯效用下限 `U_min = 0`、无执行上限）、`ext_total_pool`（同单位总上限 `0.8×c08` + 调优预算）、`ext_drift_1p3`（1.3× 延迟漂移压力测试）、`ext_static_replay`（静态 `ReplayBackend`）、`ext_weights_hp`（高误报惩罚 `L_FP = 5`）、`ext_certify`（冻结后选择性发证，独立 `B_audit = 0.2×c08`）。

## 审计与汇总结果（`runs/v2-smoke/20261220T042500`，修复后回归；早期基线 `runs/v2-smoke/20261218T151529` 保留备查）

- **完整性与审计**：`344 / 344` 完成、`0` 错误、`344 / 344` 通过增强后的独立轨迹审计（覆盖 `part/exec/tune/audit` 四科目账本、付费视图全量物化前提、`S0/S1/S2` 原生观测与门控复核、概率重算、录取与核验义务）、`0` 笔预算超支、`0` 条未兑现核验义务。
- **专项一致性反查**：`paired_vs_reference > 0` 为 `0` 条（修复前 8 条）；已有高档判决仍进入低档组 `F_G` 为 `0` 次（修复前 152 次）；`ext_utility_only` 在首波未即刻达标的题目（`biodex_reaction`、`enron_entity`、`enron_pipeline`）上均按最低预计成本选出词法/BM25 分区，在首波探索即达 `U_min = 0` 的稠密题目上首波即停以节省成本。
- **审计告警（1 条，属预期）**：`enron_entity__ext_drift_1p3__b0.3__kNone` 在 1.3× 系统正漂移下，已结算的试探实耗略超 `α_probe B_exec` 名义上限 0.026 卡秒（按系统描述 §4.2/§5.1 如实记录，不掩盖）。
- **停止原因分布**：`no_affordable_action` 234、`no_positive_gain` 62、`quota_filled` 30、`domain_exhausted` 10、`floor_reached` 8。
- **分组与在线校准情况**：41 条轨迹触发了同档结构试探或生产分组，其中 `biodex_reaction` 派发生产分组并在实耗达到逐项等价后触发 `struct_exit` 动态退出（2 条）；153 条轨迹由合格执行配对或独立 `B_tune` 锚点触发了分区 MAP 校准刷新。

### 主策略 `U_ref`（9B 统一参考口径）

**budget = 0.3×c08, K = ∞**

| task | optimizer | fixed_0p8b | fixed_lexical_0p8b | band_cascade | interleaved_cascade | probe_then_freeze |
|---|---:|---:|---:|---:|---:|---:|
| biodex_reaction | -248 | -779 | -241 | -779 | -771 | -222 |
| enron_entity | -36 | -9 | 14 | -9 | -9 | -36 |
| enron_pipeline | 12 | -11 | 11 | -11 | -11 | -21 |
| esci_exact | -991 | -4565 | -3046 | -4565 | -6150 | -1442 |
| fever_refutes | 1695 | -1463 | -1884 | -1463 | -1463 | 443 |
| fever_supports | 1667 | -1357 | -979 | -1357 | -1357 | 1184 |
| movie_negative | 261 | -869 | -745 | -869 | -1040 | 261 |
| movie_positive | 1079 | -1462 | -1249 | -1462 | -1937 | 1079 |

**budget = 1.0×c08, K = ∞**

| task | optimizer | fixed_0p8b | fixed_lexical_0p8b | band_cascade | interleaved_cascade | probe_then_freeze |
|---|---:|---:|---:|---:|---:|---:|
| biodex_reaction | 84 | -26 | -26 | -26 | -24 | -59 |
| enron_entity | 29 | 6 | 6 | 6 | 4 | 31 |
| enron_pipeline | 26 | 4 | 4 | 4 | 4 | 14 |
| esci_exact | 3860 | 3484 | 3484 | 3484 | -1407 | 3579 |
| fever_refutes | 3256 | 2814 | 2816 | 2814 | 2814 | 3052 |
| fever_supports | 3232 | 2981 | 2977 | 2981 | 2981 | 3098 |
| movie_negative | 1410 | 877 | 877 | 877 | 176 | 1042 |
| movie_positive | 2993 | 2450 | 2452 | 2450 | 857 | 2744 |

**budget = 0.3×c08 / 1.0×c08, K = 20**

- `optimizer` 在 `biodex_reaction`、`enron_pipeline`、`esci_exact`、`fever_refutes`、`fever_supports`、`movie_negative`、`movie_positive` 的两档预算下均达到参考口径满分 `20`，在 `enron_entity`（`1.0×c08, K=20`）也达到 `20`。
- **如实保留的失败案例**：在 `enron_entity` 的紧预算（`0.3×c08`，`K=∞` 与 `K=20`）上，`N=500` 导致初始探索样本仅 `m0=16`（每桶约 4 项），正例集中的高分 BM25 桶在单一种子下碰巧全抽到阴性，使优化器低估该桶选择率而落后于 `fixed_0p8b` / `fixed_lexical_0p8b`；在 `ext_utility_only`（预测 `E[U | H] ≥ 0` 即停）上，`biodex_reaction` 与 `enron_entity` 因小样本后验乐观而在实际 `U_ref` 仍为负（`-1` 与 `-19`）时触发 `floor_reached`，体现了预测可行性与事后实现效用的区分。此外，在 `biodex_reaction` 和 `esci_exact` 上，9B 参考档自身相对外部人工标注存在系统偏差，因此 `U_ref` 提升不必然带来 `U_gold` 同步提升（32 个主矩阵单元中 `optimizer` vs `fixed_0p8b`：`U_ref` 24 胜 2 负 6 平；`U_gold` 18 胜 6 负 8 平）。

### CPU 调度性能（优化器类运行，每题 27 单元）

| task | N | median waves | median ms/wave | max ms/wave | max cpu s |
|---|---:|---:|---:|---:|---:|
| biodex_reaction | 12,500 | 1,510 | 40.7 | 87.6 | 132.3 |
| enron_entity | 500 | 29 | 11.5 | 15.3 | 1.4 |
| enron_pipeline | 500 | 32 | 10.9 | 14.8 | 0.9 |
| esci_exact | 25,003 | 823 | 119.6 | 323.3 | 182.7 |
| fever_refutes | 6,666 | 166 | 36.9 | 115.2 | 28.0 |
| fever_supports | 6,666 | 168 | 47.4 | 104.9 | 25.6 |
| movie_negative | 5,000 | 157 | 32.7 | 82.9 | 11.0 |
| movie_positive | 5,000 | 143 | 75.6 | 120.8 | 22.6 |

注：默认开启执行配对复用（`16356a1`）后，`esci_exact` 与 `biodex_reaction` 等大表任务在执行过程中自动触发多轮桶级 MAP 概率刷新与受影响候选的复核凸包重算；最高单次运行出现在 `esci_exact__ext_bge_view__b1.0__kNone`（25,003 候选、954 波、182.7 s）。
