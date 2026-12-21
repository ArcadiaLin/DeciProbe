# System V2：正式版语义查询优化器

依据[系统描述](../../paper/优化器系统描述.md)（权威公式）、[论文叙事](../../paper/method-narrative-draft.md)与 `docs/designs/` 设计文档实现。V2 与 `system/` 下的历史原型（`runner.py`、`layer3/vnext.py` 等）并存。复现历史结果请使用对应提交与冻结配置。V2 复用 `contracts.py` 的动作与观测类型、`ReplayBackend`、`WaveSurfaceReplayBackend`、实机 `LocalDM`/`BoundedDM`（同一 `execute(actions)` 接口）、快照读取 `Snapshot`、成本曲面 `HardwareCostSurface` 与超几何区间 `count_interval`。

`system/` 不依赖 `eval/`（有测试强制检查）。控制器只读取查询开始时冻结的 Catalog 与已付费观测；评测标签、未派发动作的输出和事后最优计划只在结果冻结后由 `eval/v2_eval.py` 离线读取。

## 1. 快速开始

```bash
uv sync --locked
uv run --locked pytest -q tests/v2                       # V2 单元与回归测试

# 构建某题的冻结 Catalog（只读 development-v1 的 cal 切分与参考档判决，不读人工标注）
uv run --locked python -m system.v2 build-catalog biodex_reaction
# 运行一次查询，导出完整轨迹并做独立审计
uv run --locked python -m system.v2 run system/v2/configs/optimizer.yaml --out runs/v2/example
# 命令行覆盖任意配置项（YAML 语法）
uv run --locked python -m system.v2 run system/v2/configs/optimizer.yaml \
    --set task=fever_supports --set query.limit=20 --set mechanisms.groups=[] --out runs/v2/abl
# 对已导出的轨迹单独审计
uv run --locked python -m system.v2 audit runs/v2/example/result.json.gz --task biodex_reaction
# 八题 CPU 冒烟（每条轨迹都经独立审计）
PYTHONPATH=. uv run --locked python experiments/v2-smoke/run_smoke.py --out runs/v2-smoke/<tag>
```

Python API：

```python
from system.v2 import api
from eval.v2_eval import evaluate_result          # 仅离线评测侧使用

res = api.run_config("system/v2/configs/optimizer.yaml")     # 或传入 dict
print(res.returned, res.ledger, res.stop_reason, res.by_purpose)
print(evaluate_result(res, "biodex_reaction"))               # 参考档与人工标注两种口径
```

更底层的入口是 `api.run_query(contract, catalog, data, strategy=..., mechanisms=..., params=..., backend=...)`，或直接构造 `controller.Engine(contract, catalog, bundle, backend, policy=...)`。

## 2. 配置

[`configs/optimizer.yaml`](configs/optimizer.yaml) 示范本地总预算分配，[`configs/baselines.yaml`](configs/baselines.yaml) 给出对照策略与消融开关，[`configs/multi_budget.yaml`](configs/multi_budget.yaml) 示范独立调优上限、共享总上限与相对参照容限。

| 段 | 内容 |
|---|---|
| `task`、`split`、`data` | 题目、切分（开发用 `test` = `external-natural-v1`）、可选 `features_dir`（默认自动识别快照同级或父级 `features/` 与 `bucket_definitions.json`，否则回退 E16 目录）、付费视图费用。默认 BGE-M3 费用沿用 Main3 冻结口径（或读取 `features_dir/paid_feature_fees.json`），未知题目为无穷大（永远不可支付，因而依赖 BGE 分桶的冻结组也不会泄漏）。多方案快照按 `task::scheme::bucket` 严格隔离各分区的冻结组，绝不跨方案借用近似组 |
| `catalog` | Catalog 来源快照、切分（默认 `development-v1` 的 `cal`）与可选 `features_dir`。`leave_task_out: true` 时剔除目标任务；`leave_source_out: true` 时按 27 题注册表（或 `tasks_meta.json`）一并剔除同 `source` 的全部互补谓词与同表连接任务（零目标来源信息） |
| `query` | `op`、`limit`（`null` 为全额）、`weights`（R_TP、L_FP、L_FN）、`reference`（档位、阈值、协议、并列规则 `tie_rule`）、`budgets`（`part/exec/tune/audit`，数值或 `{mult, tier}`；`total` 为同单位总上限；`units` 声明异构单位，其中 `tune` 支持 `gpu_s` 或 `anchors` 条数限额）、`utility_floor` 或 `epsilon_ref` |
| `strategy` | `optimizer`、`fixed_tier`、`fixed_lexical`、`band_cascade`、`interleaved_cascade`、`probe_then_freeze` |
| `mechanisms` | 消融开关，见 §4 |
| `params` | 估计器参数（种子、κ、m0 规则、预留方式、批量、尾波护栏等） |
| `backend` | `wave_surface`（按实际子批大小用硬件曲面结算，支持 `drift`、`residual_multipliers` 或 `empirical_residuals`）、`replay`（冻结静态费用）、`local_dm`、`bounded_dm` 或 `instance` |
| `certification` | 可选的冻结后发证：`{epsilon, delta, seed}`，需 `budgets.audit > 0` 且有限 K |

### 2.1 在线校准与额外采购

默认从冻结 Platt 起步。执行中同一候选取得有效低档和参考档逐项判决后，按分区、低档累计配对。执行配对至少达到 `params.reuse_min_pairs`（开发初值 4），且冻结分数在无名额压力的录取线下方和线上或上方均有样本，才用于本桶本档 MAP。样本由策略选择，覆盖条件不能保证无偏。专门分层购买的有效锚点可独立拟合。映射更新会刷新仍用该档的候选、分区统计和返回集，保留已取得的参考判决。

| 设置 | 行为 |
|---|---|
| `budgets: {total: 100}` | 开发默认预留 5 卡秒买锚点，初始执行 95 卡秒。另指定的 `part`、`audit` 从初始执行份额扣除 |
| `budgets: {total: 100, tune_share: 0}` | 全部给执行，仍复用合格配对 |
| `budgets: {exec: 100, tune: 5}` | 额外提供 5 卡秒，两个上限独立。只给 `exec` 时不额外采购 |
| `budgets: {exec: 100, tune: 8, units: {tune: anchors}}` | 按锚点条数独立限额（最多额外采购 8 个参考锚点），实耗按单位分列，不与 `gpu_s` 相加 |
| `mechanisms.reuse_exec_pairs: false` | 只用专门采购的锚点更新映射 |
| `mechanisms.calibration: false` | 保持冻结映射，关闭额外采购和 MAP 更新，已取得的参考判断仍用于个体判决 |

`tune_share` 只适用于本地总额模式，不能与 `exec`、`tune`、`total_accounts` 同时指定。自动份额在采购关闭、低于最低估价或无动作可派发时一次性退回执行，已达标停止时无需再规划。原始契约保留初始上限，`tune_release` 记录释放原因和金额，最终账本列出有效上限。结构试探上限仍按初始执行额度计算。独立限额不退回，异构费用不合并。5% 和 4 对均为开发初值，尚无同总预算最优性结论。

逐波 `map_coverage` 记录执行配对四段计数、进入拟合的执行对数和采购对数。核对 `calibration` 与终局 `stats.map_fits` 可区分直接复核和概率传播。发证默认关闭，按需冻结返回集后只对未知项随机抽样。校准锚点若已在返回集中，按已知项处理。

`RunResult.cost_by_unit` 与离线评测按单位分别汇总实耗。混合单位时 `total_cost` 为 `None`。金额限额不会自动触发外部服务调用，外部校准仍需另行接入并验证协议映射。

## 3. 模块与三层结构

| 文件 | 层 | 职责 |
|---|---|---|
| `contract.py` | 契约 | 查询契约、四项预算与同单位池、统一参考协议 |
| `utility.py` | 公式 | g、U、配对差、τ、V_K 与 μ（增量 top-K 索引）、Ĝ_first、r_K、d±、Ĝ_up、σ、ρ_phys、省算条件、跳过效用差、E[min(K,M*)]、η_K、logit/Platt |
| `budget.py` | 资源 | 每科目 S/I/P/N 四态、同单位池、承诺补足与释放、额外试探标记、超支记录 |
| `catalog.py`、`catalog_build.py` | 目录 | 冻结 Catalog（Platt、信号分布、跨档转移样本、选择率先验、MAP 先验、结构门控条件统计、结构风险 Beta）与离线构建 |
| `costs.py` | 成本 | ĉ_{t,o}(L,w) 与按后端子批计价的波次成本 |
| `data.py` | 输入 | 无标签数据加载、付费视图保险箱、封存集路径守卫 |
| `layer1.py` | 第一层 | m0、分区方案、方向识别、选择率收缩与剩余区域估计、结构在线统计 |
| `gates.py`、`layer2.py` | 第二层 | 存在性与唯一见证门控、无状态执行器 |
| `state.py` | 第三层 | 证据库、校准概率、资格与返回集索引 |
| `valuation.py`、`frontier.py` | 第三层 | 计划估值（直扫、级联、约简、复核单元、可选多分支转移）、上凸包、确定性并列斜率前沿与 λ 分配 |
| `quota.py` | 第三层 | 有限定额联合估值：`MassIndex` 增量线段树、`independent_topk` 截断动态规划、`quota_method` 与 `screen_units` 两阶段筛除 |
| `calibration.py`、`batching.py` | 第三层 | MAP 与锚点选择、自适应批量与尾波护栏 |
| `controller.py` | 第三层 | 波次引擎：核验义务锁定与跨用途隔离、预留（含可选局部重求解、单遍补充与跨计划竞争）、派发、结算、门控、证据更新、停止与冻结 |
| `optimizer.py` | 第三层 | 正式版优化器策略：探索与初始选档、分区选择与不可行回退、逐波计划前沿、分数切点兑现、结构试探 |
| `policies.py` | 对照 | 固定单档/词法排序、置信带级联、交错级联，`fit_band` |
| `trace.py`、`audit.py` | 观测 | 运行记录与独立轨迹审计 |
| `certify.py`、`maintenance.py`、`extensions.py` | 扩展 | 冻结后发证、查询间目录维护、实体评分约简与注册契约、外部计费校准适配 |
| `api.py`、`__main__.py`、`config.py` | 入口 | Python API、YAML 与命令行 |

一次查询：契约 → 冻结 Catalog → 随机探索（逐波以 λ_0 选档）→ 分区方案选择（单桶恒可选）→ 逐波：核验义务优先 → 重估选择率/回退/μ → 计划前沿与 λ → 约简准入（物理预筛 + Δ_b(s;d) > 0）→ 结构试探准入 → 排序与自适应批量 → 尾波护栏下预留派发 → 结算、门控、更新、重选返回集 → 停止 → 冻结 →（可选）发证。

## 4. 对照策略与消融

所有策略共用 `Engine` 的执行、预留、结算、门控和录取规则。

| 名称 | 说明 |
|---|---|
| `fixed_tier` | 固定单档逐项，随机（种子置换）/输入/词法顺序，固定批量。定额时扫描至满额停止 |
| `fixed_lexical` | 固定单档按 BM25 降序 |
| `band_cascade` | 低档先完成全扫，再把冻结置信带内的候选升到参考档。带宽由 `fit_band` 在 cal 目录上按目标一致率事前拟合 |
| `interleaved_cascade` | 低档扫描与带内升级在同一波交错 |
| `probe_then_freeze` | 优化器在前 N 个执行波（默认 3）后冻结每桶计划与 λ，不再重估 |
| `static_reduction` | 全查询单桶固定档位、固定结构（`S1` / `S2`）、固定组长 `k` 与固定顺序（随机 / 词法），用于事后全查询静态上界 `U_S` 诊断（未成组尾项同档 `S0` 兜底，核验义务由 `Engine` 自动优先兑现） |

消融开关（`mechanisms`/`params`）：
- 核心机制开关：`partition`、`groups`、`upgrades`、`cascade_plans`、`mu`、`rewave`、`adaptive_init_tier`/`init_tier`、`direction`、`calibration`、`reuse_exec_pairs`、`probe_alpha`、`struct_exit`、`exploration`、`params.batch.adaptive`、`params.tail_guard`、`params.reservation`。
- 有限定额估值开关（`params.valuation`，默认保持期望数量基线）：`quota_mode`（`"mass"` | `"independent"` | `"auto"`，默认 `"mass"`）、`dp_max_items`（默认 `32`）、`incremental_quota`（`MassIndex` 增量试算，默认 `False`）、`multi_branch`（基于 `cal` 冻结 12 区间转移统计的多分支有噪复核估值，默认 `False`）。
- 离散派发开关（`mechanisms`，默认全部 `False` 以保持冻结基线对照，启用多项时按下列固定顺序生效，冻结策略与 `rewave=False` 下绝不触发）：`fractional_dispatch` → `local_replan` → `refill` → `cross_plan_retry`。

`config.static_pointwise(tier)` 给出一组关闭全部可选机制的设置，测试证明它与 `fixed_tier` 的输出逐项一致，并等于冻结 S0 的逐项录取结果。

## 5. 公式与实现对照

状态：**已实现** = 按系统描述公式实现并有单元测试；**近似** = 系统描述未完全规定，采用下列有依据的实现；**未实现** = 仅保留接口或不在本阶段范围。

| 系统描述 | 公式 / 机制 | 位置 | 状态 |
|---|---|---|---|
| §1.1 | U(R,Y;K)、g(p)、A、F；配对差只算对称差 | `utility.utility/g/paired_difference` | 已实现 |
| §1.1 | 统一参考，取得有效参考判决时 p_i = Y_i | `contract.ReferenceProtocol`、`state.EvidenceStore` | 已实现。参考判决的优先级高于其他所有档位，阈值和并列规则可配置 |
| §1.1 | 绝对下限需 E[min(K,M*)]；相对参照差 E[D] = V_K − A·E[min(K,M*)]（参照为参考协议逐项计划） | `utility.expected_min_K_M`、`controller.predicted_utility/floor_gap` | 近似：拆出已确认参考档阳性 M_det 后对随机余量做正态近似，并施加样本路径下界 max_{\|S\|≤K} Σ p̂_i 与 Jensen 上界 min(K, E[M*])，保证配对差恒 ≤ 0 |
| §1.2 | 四项预算、S/I/P/N、同单位池、只给总额时的预留份额、按锚点条数限额、异构单位不相加 | `budget.Ledger`、`contract.Budgets/Pool/from_total`、`controller._can_buy_anchors` | 已实现，自动预留的调优余额可单向退回执行；支持 `tune` 按 `anchors` 条数计费并保持 `TailGuard` 单位隔离 |
| §1.2 | 预算 / 效用下限 / 双约束三种口径 | `contract.mode`、`frontier.allocate(need=)`、`optimizer._select_scheme/_allocate` | 已实现：纯下限模式优先达标并最小化期望成本（探索或执行达标即停）；双约束模式在预算内最大化期望效用、同效用选低成本并记录达标可行性 |
| §1.3 | 正收益录取、零收益可录、同分按标识；μ_{-i}、τ*_K | `utility.AdmissionIndex`、`tau_K` | 已实现（增量有序结构，不做每波全表排序） |
| §1.4 | 动作冲突与去重、锁定核验成员跨用途隔离、确定性 12 位小数斜率并列规则、局部缓存失效 | `controller._plan_wave/_can_append_normal`、`frontier.allocate`、`optimizer._upgrade_units/_group_window`、`audit.audit_result` | 已实现。待兑现核验成员 `locked_cids` 严禁被同波扫描、复核、分组、试探或锚点占用；重叠冻结组不截断锁定见证成员；部分承诺最便宜子集保留原成员顺序 |
| §2.1 | 冻结 Catalog、版本摘要、跨任务留一隔离、目录与查询内证据分离 | `catalog.Catalog`、`catalog_build`、`api.catalog_for` | 已实现；统计全部以 9B 参考判决为目标，`leave_task_out` 仅使用源任务特征与桶边界 |
| §2.1 | 参考判决复用与协议隔离 | `state.EvidenceStore`（每档首个有效判决）、`api`/`Engine` 协议一致性检查 | 已实现于查询作用域内；跨运行不共享已付费状态 |
| §2.1 | Ĉ(W) = Σ_D Σ_a ĉ(L_a,|D|)，超窗不可派发 | `costs.CostModel.wave` | 已实现（子批键默认按档，与 `WaveSurfaceReplayBackend` 一致） |
| §2.2 | m0 = min{N',64,max(16,⌊0.02N'⌋)}，固定种子均匀无放回，缺失覆盖记录 | `layer1.m0_size`、`optimizer._explore/_select_scheme` | 已实现；超窗或全档读出失败的样本项记入 `sample_coverage` 并向目录先验保守收缩 |
| §2.2 | 初始选档 argmax Ĝ_init − λ_0 Ĉ_init，λ_0 来自全域单桶前沿；无可行档位时缩批 | `optimizer._explore` | 已实现；定额下 Ĝ_init 用联合 top-K |
| §2.2 | π̂_b = (κ p̄ + Σ p̂)/(κ + |S_b|) | `controller.refresh_bucket_stats` | 已实现（p̄ 为样本均值；`params.pbar_prior_weight` 可选地向目录先验收缩，默认 0） |
| §2.2 | 单桶/BM25/关键词分区，按相同余额或下限目标比较方案；不可行回退 | `optimizer._select_scheme`、`controller._mask_tier_cost/_return_to_pool` | 已实现；`part` 全量物化不可支付或选定方案不可行时回退单桶；读出失败档位从桶可用成本剔除，无有效证据项退池并回卷扫描指针 |
| §2.2 | 方向识别，负相关证据充分时反转 | `layer1.direction` | 近似：Spearman ρ，z = ρ√(n−1) < −1.2816 时反转；桶内样本 ≥ 8 时用桶内估计 |
| §2.2 | 局部选择率：近期窗口估计下一段，随机样本估计剩余区域 | `layer1.Bucket.remainder_pi/local_pi`、`controller._on_p_change` | 近似：剩余正例 E[(T−F)_+] / n_rem（F 含样本、已判非样本与关组后验之和），仅非筛选定向 `scan` 进入近期窗口 `recent`（排除 `verify`/`probe_pair`/关组重开） |
| §2.2 | 结构在线统计（关组/单核验/全展开频率、实际核验费用） | `layer1.StructOnline`、`controller._apply_group/_finish_obligation` | 已实现（按已完成核验的完整组对齐累计组调用与全部成员核验实耗及逐项等价成本） |
| §2.2 | BGE-M3：先付样本费只解锁样本值，采用后补差额 | `controller.pay_feature_sample/full` | 已实现（默认关闭）。依赖按冻结特征绑定和桶名前缀解析。付足全费并完成全量物化后才公开对应组，审计逐波核对样本和余额 |
| §2.3 | 逐项、存在性约简、唯一见证约简、关组后验 `p_closed` 与 `b\|closed` 重开 | `gates.existence/witness_gate`、`controller._apply_group`、`optimizer._execute` | 已实现；组结论不覆盖逐项判决，关组成员以 `p_closed` 留在 `b\|closed` 单元独立重开且不计入阳性返回集，已有同档/高档判决及已失败读出均不重派 |
| §2.3 | 已有同档阳性触发开组时省去 S1 | `controller.group_known_positive` | 已实现 |
| §3.1 / §3.4 | Δ_K 一步增益、共享名额联合 top-K、独立结果截断 DP 与两阶段自动触发 | `frontier.allocate`、`quota.MassIndex/independent_topk/quota_method/screen_units`、`optimizer._allocate` | 已实现：`quota_mode="mass"` 保留期望数量近似（可选 `MassIndex` 线段树增量维护，调度轨迹逐波等价）；`"independent"` 与 `"auto"` 对纯 `S0` 独立试验执行截断泊松二项 DP（`replaces` 精确撤回旧录取项），`"auto"` 在超限时先用 `mass` 与 `1.25` 斜率带（含 `λ=0` 早饱和竞争集）筛除，遇 `S1/S2` 或筛后超 `dp_max_items` 回退并记录 `mass:shared` / `mass:limit` / `mass:slack` |
| §3.1 | Ĝ_first（二元信号，各分支取正部） | `utility.G_first`、`valuation.signal_branches` | 已实现；信号阈值取 τ_K(μ)，h/f 来自 cal 上校准分数分布 |
| §3.1 | r_K 乐观界 | `utility.r_K` | 已实现（参考档复核时 Ĝ_up 与 r_K 相等，有测试） |
| §3.1.1 | d±、Ĝ_up = (A−μ)d₊ + (F+μ)d₋ 与可选多分支有噪复核估值 | `utility.transition_deltas/G_up`、`valuation._upgrade_outcomes/upgrade_unit_points` | 已实现：默认二元折叠对照；`multi_branch=True` 时对中间档复核用 `cal` 冻结 Platt 12 区间条件转移频率与当前 `p̂_i` 合成互斥结果分支，不将在线高档 MAP 偏移混入转移表 |
| §3.2 | Ĉ_s(G) = c_s(G) + Σ P(i∈D_G) c_dir,i；ρ_phys 物理预筛 | `valuation.reduced_point`、`optimizer._eval_reduced` | 已实现；回退概率由目录条件统计（按组内参考阳性数 0/1/≥2）在桶选择率下混合，并与在线计数按伪计数融合，取保守上界 |
| §3.2 | σ、ρ_phys = 1 − σ(1 − 1/k)、两种省算条件 | `utility.shared_cost_fraction/rho_phys_affine/saving_condition_*` | 已实现（在线诊断记录隐含 σ） |
| §3.2 | U_s − U_d = F N_FP − A N_TP，期望 k[F(1−p)r₀ − A p r₁] | `utility.skip_utility_delta/expected_skip_delta`、`valuation.reduced_point` | 已实现；定额时以 (A−μ)、(F+μ) 代入，双信号分支均纳入联合 top-K 伪录取 |
| §3.2 | 失去个体证据后放弃的跨档复核机会 | `valuation.cascade_bonus_net` | 近似：跳过概率 × 级联复核在当前 λ 下的净值 |
| §3.3 | 分区非支配计划、上凸包、按斜率分配、λ | `frontier.upper_hull/allocate` | 已实现；直扫计划按最便宜优先的覆盖层级给出多点 |
| §3.3 | 级联计划：以概率 q 升级的条件收益与成本 | `valuation.cascade_points/cascade_bins` | 近似。定额下从首扫两条信号分支中扣除升级区间，再按高档录取的条件概率和收益参与联合前 K 项计算 |
| §3.3 | Δ_b(s;d) > 0 才与其他档位竞争 | `optimizer._eval_reduced` | 已实现；若最终无桶选中约简，λ 与调度回退为不含约简的结果（保证“无分组派发不改变公共调度”） |
| §3.3 | 入选计划下一步按 Ĝ/Ĉ 竞争波位；冻结执行与动态退出 | `optimizer._next_steps/_execute_frozen`、`controller._check_exit` | 已实现（冻结路径保留分组计划、级联附加费与自适应批量；实耗/逐项等价 ≥ `exit_ratio` 停发新组并回退同档直扫，已有核验义务保留） |
| §4.1 | w* = argmax η_K / (ĉ_lead(w)[1 + β_H(w−1)])，n_fill、η_K | `batching.choose_wave_size`、`utility.eta_K` | 已实现；β_H 的上调规则为原型超参数 |
| §4.2 | S+I+P/N ≤ B；组至少锁定 min c_dir；关组释放、开组补足；见证不可支付保持未判 | `budget`、`controller._reserve/_apply_group` | 已实现；同组多成员共享承诺按剩余余额逐条抵扣；`reservation` 支持 lock_min / cover_max / cover_all |
| §4.2 | γ_H(Ĉ(W_new) + P_new) ≤ D_free | `batching.TailGuard`、`controller._reserve` | 已实现；余额不足时优先裁剪额外试探及其孤立配对，再裁正常执行；超支如实记录 |
| §4.3 / §4.3.1 | 义务优先、重估、装波、更新、停止条件、乐观停止保护与分数切点兑现 | `controller.run`、`optimizer._optimistic/_fractional_steps` | 已实现。默认 `prefer_higher`；`fractional_dispatch=True` 时对 `S0` 切点按实际预算额度做 Bresenham 交错或增量装填，对整组 `S1/S2` 不拆组整组装填，对单候选复核不可分切点，预算与双约束模式回退低端点，纯下限模式保留高端点并支付完整费用 |
| §4.4 | 条件局部前沿重求解、裁剪后单遍受限补充、不可支付时合批跨计划竞争 | `optimizer._replan_execute_wave/_cross_plan_pool`、`controller._reserve` | 已实现（独立开关 `local_replan` / `refill` / `cross_plan_retry`）：`local_replan` 在单元无可行步、有效预算缩水 ≥ 20% 或整波裁空时每波至多在 `D_eff` 上局部重算凸包与 `λ'` 一次；`refill` 保留可支付义务并按 `CostModel.wave` 单遍试装与回滚；`cross_plan_retry` 按合批真实增量成本与有限 `K` 联合 `ΔV_K` 贪心补齐且绝不降档锁定核验义务 |
| §5.1 | 配对试探、额外成本集合、C_extra ≤ α_probe B_exec（不预扣）、摊销准入 n_rem[Δ^opt]_+ > λ Ĉ_extra | `optimizer._probes`、`controller._resolve_probes`、`budget.extra_used` | 已实现。先固定正常执行与核验请求，再对试探新增的调用计费。组或成员读出失败时保留费用并记入 `probe_unresolved`，仅完整有效配对更新误关风险 |
| §5.2 | 冻结 Platt、锚点四段分层、桶间轮询、每批 ≤ 4、MAP（1+Δa > 0）、后验刷新 | `calibration.map_fit/AnchorSelector`、`controller._refresh_map` | 已实现；Σ₀ 由 cal 上词法分层的偏移离散度给出（下限 0.05、上限 1.0） |
| §5.2 | 外部按金额计费的校准服务 | `extensions.PricedExternalOracle` | 接口：未验证映射时拒绝替代 Y_i；金额单位时本地锚点自动关闭 |
| §5.3 | 冻结后发证 A(K−|R|) + (A+F)U_n^FP ≤ ε | `certify.certify` | 已实现：超几何上界，检查点风险 6δ/(π²j²)；先前参考档读出失败项按误报保守计入，不重复派发 |
| §5.4 | 结构风险 Beta 更新、MAP 局部高斯近似、去重与父版本 | `maintenance.maintain` | 已实现（多桶按 Laplace 似然增量合并，先验精度只计一次；不在查询内调用） |
| §6.1 | 注册契约四项 | `extensions.REGISTRY` | 已实现（S1、S2、S4） |
| §6.2 | 实体评分 p̃ = Σ_{a≻b}P(a|e₁)P(b|e₂)，不同实体只计一次 | `extensions.pair_score/distinct_entity_actions`、引擎 S4 结算 | 接口与计费已实现；优化器默认计划空间不含 S4（外部八题无 S4 观测） |
| §6.3 | 小包联合状态 | — | 未实现（系统描述只说明接口） |
| 正式版排除 | 常开精确率守卫、短文本截断、关系闭包、复杂 EVSI 校准 | — | 未实现（按任务要求） |

### 5.1 验收项与测试

| 验收项 | 测试（`tests/v2/`） |
|---|---|
| μ、τ、V_K、联合 top-K | `test_v2_formulas.py::test_admission_index_topk_and_mu`、`test_topk_with_pseudo_matches_bruteforce`、`test_joint_quota_counts_shared_slots_once` |
| λ、上凸包、下限模式 | `test_upper_hull_and_slopes`、`test_lambda_*`、`test_floor_mode_lambda` |
| Ĝ_first、r_K、条件复核收益 | `test_G_first_cases`、`test_r_K_and_reference_upgrade_identity`、`test_noisy_upgrade_can_be_negative_and_shares_denominator`、`test_quota_substitute_value_reduces_recheck_value` |
| 结构净价值与回退估计 | `test_shared_cost_identity_and_conditions`、`test_skip_delta`、`test_v2_extensions.py::test_reduced_plan_net_value_matches_formula`、`test_online_counts_shift_fallback_estimate` |
| MAP 与锚点 | `test_v2_units.py::test_map_*`、`test_anchor_segments_and_round_robin` |
| 预算预留与多预算 | `test_reservation_states_and_cap`、`test_independent_accounts_no_borrowing_and_pools`、`test_from_total_reserves_shares`、`test_tuning_budget_is_separate_and_capped` |
| 还原固定逐项基线 | `test_v2_engine.py::test_all_optional_off_reproduces_frozen_pointwise` |
| 启用分组但无派发不改调度 | `test_groups_without_dispatch_do_not_change_schedule` |
| 工作流 §6 九项场景 | `test_all_optional_off_*`、`test_undispatched_scores_do_not_affect_choices`、`test_probe_fee_kept_and_same_tier_s0_not_recharged`、`test_paired_difference_zero_and_absolute_floor`、`test_pointwise_positive_survives_group_close_and_skips_useless_s1`、`test_s2_skipped_when_balance_only_covers_the_group`、`test_costlier_witness_unaffordable_stays_unjudged`、`test_witness_failing_s0_is_not_returned`、`test_entity_score_materialization_is_distinct_sum`、`test_insufficient_budget_records_unjudged_and_stop` |
| 特征隔离、跨波核验、定额替补、结构退出 | `test_paid_feature_hidden_until_paid`、`test_witness_failing_s0_is_not_returned`（承诺跨波）、`test_quota_substitute_value_reduces_recheck_value`、`test_structure_exit_after_realized_cost_exceeds_direct` |
| 发证、目录维护、外部校准、协议隔离、system 不依赖 eval | `test_certification_uses_audit_budget_only`、`test_catalog_maintenance_beta_and_gaussian_update`、`test_external_oracle_requires_validated_mapping`、`test_catalog_reference_must_match_query_protocol`、`test_system_never_imports_eval` |
| CPU 调度 | `test_cpu_scheduling_scales_without_full_table_work`、`test_cost_capped_plan_does_not_starve_scan_order` |
| 审计能发现篡改 | `test_audit_detects_tampering`、`test_v2_audit_fixes.py::test_audit_catches_part_tampering_unpaid_group_and_gate_tampering` |
| 在线配对复用、自动份额释放与审计回归专项 | `test_v2_online_calibration.py`、`test_v2_audit_fixes.py`（覆盖选择率隔离、跨档/失败读出防护、`utility/dual` 选型、`paired_vs_reference ≤ 0`、冻结分组与退出、承诺抵扣与试探裁剪、留一目录隔离、多桶 MAP 维护、锚点条数限额、超窗探索覆盖与实机后端接口） |
| 八类运行语义与跨波冲突审计回归 | `test_v2_evidence_contract.py`（覆盖重叠组锁定核验跨波防重派、部分承诺保留原成员顺序、失败读出剔除与退池回卷指针、`part` 不可支付回退单桶、12 位小数确定性斜率并列、未查询组窗口失效与独立审计违规捕获） |
| 分布精算、增量索引与四项离散派发专项 | `test_v2_planning.py`（覆盖 `independent_topk` 与小规模枚举等价、替补替换 `replaces`、`multi_branch`、`MassIndex` 全轨迹等价、`quota_mode="auto"` 两阶段早饱和筛除、`fractional_dispatch` 同构/异构/整组不可分切点、`local_replan` / `refill` / `cross_plan_retry` 及冻结策略隔离） |

## 6. 运行记录与审计

`RunResult`（`trace.py`）包含：返回集、每个候选的最终决定（状态、最佳档、p、原始分数、证据依赖、校准参数、关组来源、失败读出）、逐波记录、四科目账本、按用途的实耗、超支、停止原因、预测效用与下限状态、未兑现承诺、未核验原因、来源（Catalog 版本、成本曲面版本、Git 状态、配置摘要）。

逐波记录包括：阶段、λ（及不含约简时的 λ）、μ_K、分区方案与方向、每个计划单元的上凸包点（名称、Ĝ、Ĉ）、每桶入选计划与净值、约简评估（Ĝ_s、Ĉ_s、Ĝ_d、Ĉ_d、Δ、回退与风险估计、准入理由）、复核单元数、批量评分、试探准入记录、预留前后账本、派发请求（用途、科目、预测费用、增益、理由）、拒绝理由、观测与门控结果、概率更新、新增义务、关组成员、校准拟合、返回集增删、V_K。

`audit.audit_result` 独立核对：派发唯一且与动作目录一致、逐项与分组（`S0/S1/S2`）原生观测与门控输出未被篡改、付费视图组仅在全量物化后派发、四科目（`part/exec/tune/audit`）实耗与账本一致且冻结时无在途/承诺、超支均已报告、试探费用上限、每个已判候选的证据依赖与概率可由观测和记录的校准参数重算、返回集等于按记录概率重新录取的前 K 项、逐波增删可复现最终返回集、核验义务已兑现或已报告、见证与关组成员不能无逐项证据返回、停止原因存在。离线评测 `eval/v2_eval.py` 按 `reference.tie_rule` 重建参考判决，并同时报告参考档对人工标注的质量（`reference_vs_gold`）、全域阳性数 `M`、可满足名额 `satisfiable_quota`、实际返回数与缺额 `shortfall`。

审计按波次开始时的有效证据、失败读出和成员状态重建核验范围，逐项核对承诺、核验档位、波次及未兑现记录。更高优先级的独立有效判决可以消除对应的核验义务。原有低档判决不能代替所需的高档核验。

离线评测在冻结候选域上分别报告 `predicted_floor_met` 与 `realized_floor_met`。绝对下限的实际缺口为下限减实际效用，参照容限的实际缺口为负容限减返回集配对差 `realized_paired_vs_reference`。缺口为正表示未达标。`reference_coverage` 和 `reference_missing` 分别记录覆盖比例和缺失数。参考判决不完整时，`reference` 仅描述已覆盖子集，全域 `realized_*` 字段留空。

准备新数据集时，`eval.filter_workload_candidates(..., task_id=...)` 读取注册字段与切分键，`eval.validate_workload_context(cfg)` 在冻结前用实际渲染器和各档分词器校验投影文件。两步均在离线侧，无需为此修改采集或优化器配置。冻结后 `evaluate_result(..., bundle=bundle, require_clean_context=True)` 校验候选域、动作、观测和参考覆盖。缺少动作表时无法确认零超窗。

## 7. 假设与原型参数（集中暴露于 `config.Params`）

- 参考协议默认阈值 0.5（`ReferenceProtocol.threshold`）。结构统计中参考档按协议硬判决，其他档位按冻结校准分数 ≥ 0.5 判阳。自动构建只接受 `cal`，按完整快照版本、来源、协议和门控参数缓存，命中时检查来源文件校验和。预建目录必须匹配任务、来源、模型与协议。缺少完整来源版本的旧目录需使用对应历史代码。
- κ = 8（选择率收缩），κ_local = 16（近期窗口），初始乐观停止 z = 1.645，方向检验 z = 1.2816。
- 结构统计伪计数 4、保守 z = 1、风险因子界 [0.25, 4]、物理预筛 ρ_max = 1、结构退出比 1.0（≥ 3 组后）、目录风险有效样本上限 20。
- 门控阈值 θ_open = 0.5、θ₀ = 0.9、θ₁ = 0.95（沿用开发阶段设置）。
- 计划估价的参照批大小 32；直扫覆盖层级 {0.25, 0.5, 0.75, 1}；批量 β₀ = 0.005，三类不确定情形各乘 2；尾波护栏窗口 8、z = 1（`TailGuard` 类默认先验 `(1.0, 0.05)`，运行时由 `Engine` 以 `Catalog.cost_ratio_prior` 覆盖，目录类默认值为 `(1.0, 0.05)`）。分组核验预留 `Params.reservation` 默认 `"lock_min"`（与 `configs/optimizer.yaml` 一致，另支持 `"cover_max"`、`"cover_all"`）。
- 每波最多 2 个试探、配对满 3 组后不再试探；复核单元上限 5000（仅 CPU 保护，超过时按比值保留）。
- 有限定额精算上限 `dp_max_items = 32`，`"auto"` 模式两阶段筛除斜率带宽 `1.25`，前沿斜率按 12 位小数确定性舍入；`local_replan` 有效预算缩水触发阈值为 `20%`；所有新增估值与离散派发开关在示例 YAML 中省略，沿用 `Mechanisms` 与 `ValuationParams` 的关闭状态及 `"mass"` 默认值，不改变既有冻结实验默认行为。

## 8. 已知边界

- 初始样本小（N = 500 时 m0 = 16）时，桶选择率可能被严重低估。例如 enron_entity 的一个种子中，正例集中的 BM25 高分桶在样本中 4 项全阴，优化器之后不再访问该桶，结果显著差于固定词法排序。系统描述不估算探索的信息价值，因此这是设计内的失败模式，冒烟结果如实保留。
- Ĝ_first 的二元信号近似按桶先验判断分支是否录取，而派发后的录取使用逐项校准概率；两者在桶先验与目录先验差异较大时会不一致。
- 定额联合 top-K 默认（`quota_mode="mass"`）使用期望录取数，忽略二项方差，在多候选低概率共享小 K 时可能提早饱和；启用 `quota_mode="auto"`（或 `"independent"`）可在纯 `S0` 活跃竞争规模 ≤ `dp_max_items` 时改用精确泊松二项截断 DP（配合 `multi_branch=True` 保留中间档 12 区间结果分布）。含 `S1/S2` 共享组证据时，因组门控诱导组内相关性且组计划为桶级外推聚合点，系统显式回退至 `mass:shared` 并在轨迹中记录原因。
- 默认 `fractional_dispatch=False` 时分数切点采用偏高档上取整（`θ > 0` 取上端点），且默认关闭局部重求解与跨计划补位时仅在整波裁空且无待兑现义务时触发单请求 `w = 1` 兜底（`policy.fallback`）。启用 `fractional_dispatch`、`local_replan`、`refill`、`cross_plan_retry` 旨在缓解尾波头阻塞与跨档预算断层，但仍受每波局部候选池上界约束，不做跨波非近视动态规划，也不改变冻结对照策略。
- Python 配置中的后端实例和回调以类名或函数的限定名记录，编码请求只保存数量与内容摘要。导出记录不包含实例内部状态或闭包，重放时须重新提供这些运行时对象。
- 静态重放后端费用不随批大小变化，自适应批量按公式会选 w = 1，波次数显著增加。
- 实机硬预算、动态合批和在途取消须另行实机验证；本阶段只做 CPU 重放。

## 9. CPU 调度性能

- 返回集与 μ 使用增量有序索引，不做每波全表排序；复核单元的凸包按候选缓存，只在新证据、校准、派发或名额边界值变化时重算。
- 分桶成本采用可用性掩码上的向量化排序。约简评估按分桶、结构、档位和组大小分别查看接下来的冻结组并外推，每个窗口默认最多 32 组（`Params.group_window`）。分配器使用惰性贪心堆，开启 `params.valuation.incremental_quota=True` 时以 `MassIndex` 线段树增量维护联合试算与回退。两条路径将给定浮点收益与数量按各自的公共二进制分母转成整数，求加权和之差后才转回浮点。微小费用下仅对最终斜率舍入不足以保证等价。
- 开发验证采用同一历史的 100、500、1000 个同分复核单元（后验 0.30、参考费用 8、预算为单元数乘 8、K 为 20 或 100），每组交替运行五次。增量索引与全量重建的分配相同，`allocate()` 进程 CPU 中位数之比约为 1.9–13.9 倍。该测量仅覆盖分配器。
- Enron 实体开发题的一组配对波次曲面回放（种子 20261211，K 为 20，预算比例 0.3）中，增量索引与默认请求序列、返回集和账本一致。同一配置交替执行五次，完整查询的进程 CPU 中位数为全量重建 0.406 秒、增量索引 0.419 秒，未观察到整条查询加速。单开 `fractional_dispatch` 的参考效用由 20 降到 −21。此例保留为负面结果，不能据此选择正式配置或推断实机收益。
- fever_supports（6666 项，1.0 倍预算，327 波）单次运行 CPU 约 11 秒，主要花在逐波计划重建、复核单元分配和下一步候选筛选。冒烟结果中的逐波毫秒数见 `experiments/v2-smoke/README.md`。
