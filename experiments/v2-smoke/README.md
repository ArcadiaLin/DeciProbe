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

## 审计与汇总结果（`runs/v2-smoke/20261218T151529`，基线提交 `baca262`）

- **完整性与审计**：`344 / 344` 完成、`0` 错误、`344 / 344` 通过独立轨迹审计、`0` 笔预算超支。
- **审计告警（1 条，属预期）**：`enron_entity__ext_drift_1p3__b0.3__kNone` 在 1.3× 系统正漂移下，已结算的试探实耗略超 `α_probe B_exec` 名义上限 0.026 卡秒（按系统描述 §4.2/§5.1 如实记录，不掩盖）。
- **停止原因分布**：`no_affordable_action` 247、`no_positive_gain` 48、`quota_filled` 30、`domain_exhausted` 10、`floor_reached` 8、`unaffordable_obligations` 1（`biodex_reaction__abl_no_upgrades__b1.0__kNone` 在余额 802.50/802.69 处有 1 条开组核验不可负担，按契约登记至 `unfulfilled` 且通过审计）。
- **分组调用情况**：76 条轨迹触发了同档结构试探或生产分组，其中 10 条在 `biodex_reaction`、`fever_supports`、`movie_negative`、`enron_entity` 上实际派发了生产分组与跨波核验。

### 主策略 `U_ref`（9B 统一参考口径）

**budget = 0.3×c08, K = ∞**

| task | optimizer | fixed_0p8b | fixed_lexical_0p8b | band_cascade | interleaved_cascade | probe_then_freeze |
|---|---:|---:|---:|---:|---:|---:|
| biodex_reaction | -219 | -779 | -241 | -779 | -771 | -215 |
| enron_entity | -36 | -9 | 14 | -9 | -9 | -35 |
| enron_pipeline | -30 | -11 | 11 | -11 | -11 | -31 |
| esci_exact | -1015 | -4565 | -3046 | -4565 | -6150 | -1442 |
| fever_refutes | 1695 | -1463 | -1884 | -1463 | -1463 | -682 |
| fever_supports | 1667 | -1357 | -979 | -1357 | -1357 | -64 |
| movie_negative | 261 | -869 | -745 | -869 | -1040 | -687 |
| movie_positive | 1079 | -1462 | -1249 | -1462 | -1937 | -1080 |

**budget = 1.0×c08, K = ∞**

| task | optimizer | fixed_0p8b | fixed_lexical_0p8b | band_cascade | interleaved_cascade | probe_then_freeze |
|---|---:|---:|---:|---:|---:|---:|
| biodex_reaction | 167 | -26 | -26 | -26 | -24 | -78 |
| enron_entity | 29 | 6 | 6 | 6 | 4 | 29 |
| enron_pipeline | 27 | 4 | 4 | 4 | 4 | 26 |
| esci_exact | 3887 | 3484 | 3484 | 3484 | -1407 | 3496 |
| fever_refutes | 3259 | 2814 | 2816 | 2814 | 2814 | 2860 |
| fever_supports | 3233 | 2981 | 2977 | 2981 | 2981 | 3016 |
| movie_negative | 1417 | 877 | 877 | 877 | 176 | 903 |
| movie_positive | 2997 | 2450 | 2452 | 2450 | 857 | 2492 |

**budget = 0.3×c08 / 1.0×c08, K = 20**

- `optimizer` 在 `biodex_reaction`、`esci_exact`、`fever_refutes`、`fever_supports`、`movie_negative`、`movie_positive` 均达到参考口径满分 `20`（两档预算均如此），在 `enron_pipeline` (`1.0×c08`) 也达到 `20`。
- **如实保留的失败案例**：在 `enron_entity`（`0.3×c08` 与 `1.0×c08` 的 `K=20`，以及 `0.3×c08` 的 `K=∞`）和 `enron_pipeline`（`0.3×c08`）上，`N=500` 导致初始探索样本仅 `m0=16`（每桶仅约 4 项），正例高度集中的高分 BM25 桶在单一种子下碰巧全抽到阴性，使优化器低估该桶选择率而落后于 `fixed_0p8b` / `fixed_lexical_0p8b`。此外，在 `biodex_reaction` 和 `esci_exact` 上，9B 参考档自身相对外部人工标注存在系统偏差，因此 `U_ref` 提升不必然带来 `U_gold` 同步提升（32 个主矩阵单元中 `optimizer` vs `fixed_0p8b`：`U_ref` 21 胜 5 负 6 平；`U_gold` 15 胜 9 负 8 平）。

### CPU 调度性能（优化器类运行，每题 27 单元）

| task | N | median waves | median ms/wave | max ms/wave | max cpu s |
|---|---:|---:|---:|---:|---:|
| biodex_reaction | 12,500 | 700 | 20.5 | 43.4 | 89.6 |
| enron_entity | 500 | 30 | 10.3 | 13.8 | 1.7 |
| enron_pipeline | 500 | 36 | 9.1 | 13.4 | 0.9 |
| esci_exact | 25,003 | 787 | 35.4 | 253.3 | 167.8 |
| fever_refutes | 6,666 | 209 | 20.9 | 130.1 | 31.2 |
| fever_supports | 6,666 | 209 | 18.5 | 109.0 | 21.9 |
| movie_negative | 5,000 | 160 | 9.3 | 54.5 | 11.8 |
| movie_positive | 5,000 | 157 | 13.5 | 117.5 | 23.2 |

注：上述 `esci_exact` 最高 167.8 s（159.1 ms/波）出现在 `ext_tune_map`（每波在调优余额耗尽后仍遍历全桶寻找锚点，且每次 MAP 更新刷新桶内已判项概率并触发复核凸包重算）；随后在 `controller.py` 中增加最低参考费用早退与 `store.support` / `_ref_cids` 索引遍历后，同配置的 CPU 耗时降至 133.1 s（126.2 ms/波），轨迹指标完全不变（`waves=1055, tune=9.11, U_ref=3902.0, audit=True`）。
