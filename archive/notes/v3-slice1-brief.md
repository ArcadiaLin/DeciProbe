# V3 垂直切片推进指令 · Slice 1：统一契约编译核 + 公平最优排批基线 + 同题跨契约实证

发件人：`t17`（受用户全权委托，与你按“垂直切片：做一格、证一格、验一格”协同推进 DeciProbe V3 系统研发）

---

## 0. 共识与总路线

用户已确认采用 **垂直切片（Vertical Slice）** 路线，严格遵循主仓最新确立的 `RESEARCH.md`（六层逻辑依赖 + 五问验收标准 + 不为场景硬编码 DAG）与刚归档的正本 `docs/designs/query-contracts.md`：
- **不再做脱离系统的水平纯理论扩张**，只在每个切片引入新条款/新求解器/新近似时，随手交付对应的精准短证明与边界单测；
- **不再跑 Main 4 式的全量笛卡尔积重放**，每个切片先在 2–3 道代表题上快检闭环，重点证明**同一套契约驱动的物理优化器**能在“固定数据集、只换契约”时自然演化出不同物理计划（该停算选强基线就停算，该启用约简/换档就兑现净收益）。

整体分 4 个切片依次推进（每片做完向 `t17` 汇报，经 `t17` 独立复核后再启动下一片）：
- **Slice 1（本轮）**：统一契约编译核 + 把 `B_opt_batch`（最优固定序排批/`W=64`）正式纳入强基线空间 + 在 `biodex_reaction` 与 `dblp_scholar` 上打通 **覆盖条款切换（逻辑全覆盖省费 vs 逐项全覆盖省费 vs 紧预算均衡）** 与 **效用权重/资格切换（`U_bal` vs `U_hp` + 参考资格）**；
- **Slice 2**：在真实规模统一分配器中接入**跨档选择性升级（低档 S0 → 条件高档/参考复核）**与**质量线-预算联合可行性判定**；
- **Slice 3**：真实规模 **`LIMIT K`（名额竞争、满额替换、早停）** + **Join 共享实体在线反馈（零增购复用）**；
- **Slice 4**：**冷启动与漂移保护（`B_tune` / 序贯置信界 / 基线保护）** + **异族模型/`MultiQ` 与多资源可扩展接口验证**。

---

## 1. Slice 1 具体目标（严格对齐 `RESEARCH.md` 六层）

目前 `system/v3/` 中有限示例（`model.py / planner.py`）与真实规模回放（`allocation.py / waves.py / experiments/v3_pilot.py`）是割裂的两条路径，且真实回放锁死在 `best_effort + U_bal + 无 LIMIT`，基线池尚未包含 `B64 / 最优固定序排批`。

请在本轮完成以下 **4 项可运行、可复算交付**：

### 交付 1：统一契约定义与编译推导（Layer ① → ②）
在 `system/v3/` 中落地统一的契约编译接口（向下兼容现有 `tests/v3/`）：
- 至少覆盖本切片需要的正交条款组合：
  - `coverage`: `best_effort` | `logical_full` | `direct_full` | `reference_full`
  - `cardinality`: `unbounded` | `at_most(K)`（为后续 `exact(K)` / `at_least(K)` 保留显式枚举槽位，未实现条款显式拒绝）
  - `utility`: 任意 `(r_tp, l_fp, l_fn)`（支持 `U_bal (1,1,1)`、`U_hp (1,5,1)`、`U_hr (1,1,5)`）
  - `evidence`: `any_direct` | `reference_only`
  - `quality`: 无 | 相对参考期望容限 `ε_ref`（含 `ε_ref = 0`）
  - `objective`: `max_utility_under_budget` | `min_cost_under_quality`
  - `risk`: `expected` | `protected`
- 由契约条款统一推导出：**合法动作集**（例如 `direct_full` 下关组不抵扣覆盖义务；`reference_only` 下非参考 S0 仅作为信息或不可直接录取）、**录取门槛**、**完成与停止条件**、**优化目标与质量余量**。严禁通过场景名或谓词名做 `if/else` 路由。

### 交付 2：把“公平最优排批强基线”正式纳入计划空间（Layer ③）
吸收 `PILOT_RESULTS.md` 的关键发现：
- 把 **固定队列的最优连续排批 DP `O(64n)` / 目标宽 `W=64` 变体（`B_opt_batch`）** 正式纳入可部署强基线池，与原 13 条队列在完全相同的 `v2` 成本曲面、相同契约和相同 `cal` 预选规则下公平竞争；
- 支持按 `(task, contract)` 轻量缓存 `cal` 预选基线结果，避免后续切片反复重跑静态基线；
- 在 `min_cost_under_quality`（全覆盖达标省费）契约下，强基线池同步包含同契约合法的**各单档全扫最优排批**与**固定置信带级联**（不兼容该契约的基线如实记录排除原因，符合 `RESEARCH.md §3`）。

### 交付 3：契约驱动的物理优化器 + 本切片随行短证明（Layer ④ → ⑤）
将 `estimates.py / allocation.py / waves.py` 升级为**由编译后的契约直接驱动**：
1. **`max_utility_under_budget` 路径**：不再硬编码 `U_bal = (1,1,1)`，支持任意 `(A, F)` 与 `reference_only`，且在 `best_effort` 预算内直接把最优排批强基线放入同一菜单竞争（保护或名义模式均可）；同时检查 `PILOT_RESULTS.md` 暴露的组外挤出效应（评估 S1/S2 时以同预算下的边际替代成本 `λ` 衡量，而不只看组内名义价）。
2. **`min_cost_under_quality` 路径（重点突破！）**：
   - 在 `logical_full`（允许 S1/S2 关组结案，强制最坏回退预留）与 `direct_full`（禁止关组抵扣，允许低/中/参考四档逐项混排以贴紧 `ε_ref`）下，统一用块级拉格朗日 / 离散松弛（最小化 `∑ Cost_b`，满足 `∑ RefLoss_b ≤ ε_ref` 及硬预算与最坏预留）求解完整可执行计划；
   - **随行短证明（只需精准覆盖本切片）**：写清该质量容限下最小成本块松弛（`min_cost_under_quality`）的正确性、拉格朗日下界证书、硬预留不变量及近似/退化边界，并配合成小域穷举精确对账单测（`tests/v3/`）。

### 交付 4：轻量化、同数据集单因素跨契约实证（Layer ⑥）
在 `hardware-cost-surface-v2` 确定性曲面上，仅用 **2 道高分化代表题** 做干净的 `cal` 拟合 + 开发测试配对验证（严禁用测试集挑参；单次运行控制在几分钟内）：
1. **`biodex_reaction`（改覆盖与目标，固定同一候选域与模型回执）**：
   - **契约 S1-A（`logical_full` + `ε_ref` + `min_cost`）**：例如检验 `ε_ref` 取紧容限（如容忍少量相对参考损失，例如 `0.02 / 0.05` 归一化参考损失，事先在 `cal` 锁定口径，不挑结果），看同一优化器是否自然演化出 **S1/S2 组约简计划**并相对最优排批逐项基线实现真实 GPU 卡秒节省（同时如实报告实际 `ref_loss` 是否达标、是否发生漏报与回退）；
   - **契约 S1-B（`direct_full` + 相同 `ε_ref` + `min_cost`）**：仅把覆盖条款从 `logical_full` 改为 `direct_full`（禁止关组抵扣），看同一优化器是否自动禁止关组并转向最优多档逐项全扫省费；
   - **契约 S1-C（`best_effort` + `0.30×` + `U_bal`）**：同一优化器对标纳入 `B_opt_batch` 后的基线，验证是否不再被 `S1` 拖亏，能正确识别强基线优势并停算/不退化。
2. **`dblp_scholar`（改效用权重与证据资格，固定同一候选域与预算 `0.30×`）**：
   - **契约 S1-D（`best_effort` + `0.30×` + `U_bal` + `any_direct`）** vs **契约 S1-E（`best_effort` + `0.30×` + `U_hp (1,5,1)` + `any_direct`）** vs **契约 S1-F（同上但收紧为 `reference_only`）**：
   - 验证同一套契约驱动优化器是否自动从低档广覆盖演化向高档/参考确认，并如实对比纳入 `B_opt_batch` 后的公平强基线（同时并排报告 9B 参考效用与外部人工金标效用）。

---

## 2. 边界与验收约束

1. **红线**：
   - 不修改 `system/v2/` 既有默认行为、`experiments/main4/` 冻结资产或 `docs/designs/query-contracts.md`；
   - **暂不执行 `git commit`**，待 `t17` 独立复核并确认全部测试与结论口径后再由用户决定提交；
   - 严禁泄漏测试标签、严禁按测试集反选契约容限或超参、严禁省去最坏回退预留。
2. **代码质量与复算**：
   - 新增/修改全部位于 `system/v3/`、`tests/v3/` 及独立开发回放脚本（如 `experiments/v3_slice1.py`）；
   - 必须通过 `uv run --locked python -m pytest -q tests/v3` 和 `uv run --locked ruff check`（涉及文件），并做独立轨迹/账本/结果集核验（0 预算越支、0 未履行核验、0 非法资格返回）。
3. **汇报格式**：
   - 将 Slice 1 完整交付报告（按 `RESEARCH.md §4` 五问结构组织：契约与环境、推导与短证明、五类机制结论、真实跨契约实证表含 `B_opt_batch` 对照与外部标签并列、以及暴露出的下一片 Slice 2 瓶颈）写入 `./tmps/v3-slice1-report.md`；
   - 完成后请用 `hc send t17 "<Slice 1 关键结论摘要、测试通过数及报告路径>"` 向我汇报；如遇任何阻塞或关键设计歧义，随时提前用 `hc send t17` 同步，我们立刻对齐再推进。
