# 从查询到派发的实现核对

> [归档说明](../../../../archive/README.md)　早期代码与命令以归档版本为准。理论文件相对 `tmps/deciprobe-theory-20261223/`。

检查时在 `main`，HEAD `60a708e2d50dd932e48cdec4c1afb69c6e86d012`，工作树已有未提交变更。以工作树为当前实现，源码摘要见 `checks.log`。历史轨迹保留各自版本，均为 CPU 曲面回放。本轮只用现有记录和合成输入，未重跑历史实验。下表源文件路径以 system/v2/（`system/v2`） 为根。

## 契约、证据与费用

| 数学对象与单位 | 实际入口 | 首次可见、来源和费用 | 假设与差异 |
|---|---|---|---|
| $\Omega,N$ 行或配对，谓词、字段、输入标识 | `api.run_config/run_query`、`data.load_task`、`contract.QueryContract` | 查询前固定，输入、模板和指纹还依赖快照，join 可为普通两表或自连接 | 单个 QueryContract 不完整标识输入和模型，不能只比合约对象 |
| $Y_i$ 二元参考 | `contract.ReferenceProtocol.decide`、`state.EvidenceStore.record_s0` | 本项有效参考 S0 结算后，默认 tdec_9b、D2_famB_g5、≥.5。人工标签只在 `eval/v2_eval.py` 离线评价 | 真值需协议固定，失败保留未决，不当负例。历史证据用原快照绑定，未重新核对权重文件 |
| $K$ 项、$A,F$ 效用、$E(H)$ 资格、$\mu$ 效用/名额 | `contract.QueryContract`、`state.EvidenceStore._reindex`、`utility.AdmissionIndex` | 初始给定权重。逐波有效直接判决后按最佳档重排，零增益允许，ID 并列 | 仅 judged 可入，禁先验录取。None 表示全额，K=0 立即冻结。全额没有强制逐项检查，访问/处理/直接判定三种硬覆盖均未做成契约字段 |
| $U_{\min},\varepsilon$ 效用 | `Engine.predicted_utility/floor_gap`、`OptimizerPolicy._allocate/_execute` | 绝对下限与相对容限互斥，可与预算共存。运行中供给估计来自已知参考、个体概率和桶估计 | 纯下限用 need 且预计达标停。有限 exec 加下限走 dual，按预算分配并检查达标。预测和实际分别报告，非精确最低成本解 |
| $B$ 卡秒、金额或次数 | `contract.Budgets`、`budget.Ledger`、`Engine._reserve/_execute` | part 付费视图，exec 初探、扫描、配对试探、升级、回退，tune 专购，audit 冻结后审计 | 各账户及同单位池分别查已付、在途、承诺、新预留，按实际结算。单一总额默认预留 5% tune，符合释放条件才返还。独立余额不借用。CPU 和墙钟另记 |
| $C(w)$ 卡秒/波、残差义务 | `costs.CostModel.call/wave`、`Engine._followup_amount/_obligation_requests` | 历史长度和同档批宽可用于预测，实付波后可见。静态回放单价固定 | lock_min、cover_max、cover_all 分别取所需候选预估单价的最小、最大、和。默认 lock_min 不能证明每条路径足额，即使 cover_all 也要验证尾部价格界 |
| $p_i,q_i$ 概率或分数 | `state.EvidenceStore._calibrate/set_map` | S0 付费后，参考档硬判，其他档取最高优先级的 Platt 加桶档 MAP | 保留分档证据，非完整联合后验。跨档新请求计费。同键已派防重，不能跨指纹拼接 |
| $\pi_b$ 比例、代理方向 | `layer1.m0_size/direction/Bucket.local_pi`、`Engine.pi_bar/refresh_bucket_stats` | 目录先验，初始种子置换样本，后续桶内已付分数。BM25 免费，付费特征经 `pay_feature_sample/full`，组由 `_unlock_groups` 控制 | 目标样本量最小 16、最大 64、比例 .02 且不超过 N。缺失回缩，桶收缩 8，定向近期权重 16。收缩及定向窗口不满足 T10 的简单随机硬标签估计 |
| $G_{\rm first},G_{\rm up}$ 效用 | `valuation.signal_branches/scan_point/cascade_bins/upgrade_unit_points`、`utility.G_first/G_up` | 冻结目录条件信号、跨档分箱及当前桶率和候补 | 首判用二元分支正部，执行按连续分数录取。当前路径未发现独立名为 FirstTouchVOI 的全续策计算 |
| $J,q,q_1,q_a$ 组内计数与频率 | `catalog.group_class_probs/StructureStats.branch_probs`、`valuation.structure_estimate`、`OptimizerPolicy._eval_reduced` | 目录按参考阳性数 0/1/多分类，用二项式类权重混合，再叠加付费分支和配对结果 | 同边际不确定联合分布。窗口默认 32 组外推，保守偏移、Beta 风险因子均非 T2 的真实联合核 |
| 核验、依赖、去重 | `gates.existence/witness_gate`、`Engine._apply_group/_reserve`、`EvidenceStore.close` | S1 分数 ≥.5 开，S2 空类最大且 >.9 关，成员最大且空类加该成员 ≥.95 指认，否则展开。无效门控回退 | 以有序原组及 fresh 位置判定，见证必须同档确认，独立已有更高优先证据可解除相应义务。关组保留已判项，重叠锁定和未履行另记 |
| 结构探测开销 | `OptimizerPolicy._probes`、`Engine._resolve_probes/_check_exit` | 先定正常请求和义务，再为额外组及缺失同档配对记 exec，仅有效完整配对更新风险 | 额外累计上限为初始 exec 的 .05，默认每波至多 2，满 3 对停探。以乐观剩余摊销和 $\lambda C$ 比较，并非 T5a 的信息价值 |
| $\theta$ 校准参数 | `Engine._collect_pairs/_refresh_map`、`calibration.map_fit/AnchorSelector` | 每波结算后按桶档，执行配对至少 4 且覆盖录取线两侧，另购分四段、桶间轮询、每批至多 4 | tune=0 仍可复用。calibration=false 才冻结。MAP 最小斜率 .001。重算仍受该桶档支持的既有项，下一波可见，筛选不保证无偏 |
| 发证与一致性 | `api.run_query`、`certify.certify`、`system/layer3/certification.count_interval`、`audit.audit_result` | 有限 K 冻结后随机查未知返回项，复用已知参考，费用只收 audit。轨迹审计独立 | 发证未通过不等于失实。即使 audit=0 也可以靠已有信息通过零采购界，README 中预算须正只适用于实际新增采购。已知失败计入保守 FP，提前失败时返回的 floor 是不能通过的判据，不能当完整上置信界 |

## 基线与真实调用路径

Main4 arms（`experiments/main4/configs/arms.yaml`） 冻结 13 条主对照。`experiments/main4/replay.py` 的 `selection → pick → preselect` 在同任务、预算、名额、目标的 cal 上依次按五种子参考效用之和最大、exec 实付和最小、列表先后选定。含 3 波自适应的路径另列第 14 条。输出文件中保存了选择，当前没有重新计算 cal 比赛。

| 入口 | 实际行为 | 复用边界 |
|---|---|---|
| `api.make_policy("fixed_lexical")` | `policies._order` 取 BM25 降序并按种子置换破并列。`FixedTierPolicy` 用固定档和批宽 32，下一波前检查满额，尾部由 Engine 裁剪 | 可在第一波之前直接创建。固定逆序未接入，需显式方向参数。当前优化器的方向估计在样本后进行，负相关超过阈值才逆转 |
| `fixed_tier` | 同一类，默认置换或指定 input，四档由配置指定。默认不开 MAP、不花探测费 | 可复用。区分契约禁用档位与离线偏好档位，入口应先核验档位许可 |
| `band_cascade/interleaved_cascade` | `fit_band` 按 cal 信号和目标 0.95 搜带，低档后验在左闭右开区间内按距空槽录取线及 ID 排。两阶段先扫完，交错版下波优先复核，再补新项 | 保留原触发、尾部及停止。不会套用固定档满额停止。低档用尽预算时可零升级 |
| `probe_then_freeze` | `make_policy` 传 3 个执行波，自适应阶段结束后保留价格、桶计划和率，继续实际账本与义务 | 直接构造 OptimizerPolicy 默认参数为 1，接口默认 3。冻结计划不等于固定请求序列，也不等于冻结校准 |
| `optimizer` | `Engine.run` 每波刷新统计、收集义务、提案、可选锚点、预留、整波派发和结算，组义务后续波优先 | `_explore → _select_scheme → _execute`。初探仍是实际请求，事后切回基线仅能用余额。实验扩展 `experiments/main4/adaptive_pointwise.py` 只改原队列的派发长度 |

**配置差异。** 示例（`system/v2/configs/optimizer.yaml`） 是 0.6 倍低档全扫费用的本地总额示例，不同于下述显式 exec。当前 `config.static_pointwise` 保留默认 exploration=True，且 rewave=True。交给固定策略时不会进入优化器探索路径。交给 OptimizerPolicy 时不能保证复现强基线。24 项合成例，seed=3 生成、调度种子 20261211，$K=3,B=18,w=4$，固定随机单档 4 次即停，后者 16 次探索加 2 次扫描耗尽。既有全额测试只验证该例最终返回和费用相同。不能据此推断受限查询上的序列等价。

**复现范围。** `checks.py` 将固定词法、固定置换、两阶段和交错四种 API 构造同直接创建的类做同引擎、同观测对照，逐波比较请求键、用途、预测、账本、结果、逐项状态和停止原因。固定顺序还独立验前缀。级联用显式 [.2,.8) 和预算 42 隔离队列行为。此为入口等价核对，未独立重写执行器。未付费隔离检查固定可见输入，改变隐藏输出，首波同发 4 个参考请求，费用 32。全阳下一波停，全阴继续到 160。另有原测试改变从未派发的分数并比较全轨迹摘要。

## 从估价到派发的检查点

1. `OptimizerPolicy._unit_points` 用成本升序的覆盖 25%、50%、75%、100% 生成计划，不代表实际按此顺序扫描。`_allocate` 使用 exec 可用余额或纯下限 need。`frontier.upper_hull` 加 defer，按费用升序、收益降序、名字排序，移除被支配及不高于弦的点。对零费正收益点的通用模型需另处理，当前仅保留正费正收益点。
2. `frontier.allocate` 按斜率降序，同斜率按 12 位舍入、单元名和段号打破并列，全可付取零。有限 K 默认 mass 联合重估，改用 independent 也依赖独立性。`_execute` 先算不含约简的价格，再按组物理比、同档净增量和可见窗口筛选，重算前沿。初始 `_explore` 单独算全域价格，选可付样本批净值最大档，净值全负也可执行。
3. `_choices` 正分数切点默认上取整，`_scan_req` 还查单项费用上限与价格，`_assemble_execute_wave` 按预期收益/费用和键排序。`_fractional_steps` 可在逐波模式下对 S0 混排、组整组装填、不可拆升级在预算模式退回低点。`local_replan/refill/cross_plan_retry` 及分数派发在 Main4 主臂全部关闭。`Engine._reserve` 再按实际计划批宽和义务裁剪，真实收费发生于结算。
4. 历史开发例首波 $\lambda_0=5.08865033$，0.8B 的 $.768-\lambda_0\times .20485985=-.27446014$，其余三个为 −.70234、−2.75254、−5.29715。第二波余额 2.51393222，b1 从 $(C,G)=(1.104563,2.661789)$ 到 $(1.753721,3.549052)$，斜率 1.36679052，记录 1.36679161，吻合六位舍入误差。入选 b1 净值 1.15208129，实际全波只付 .12256292。分配值代表剩余计划，不能当单波实付。日志未打印所有升级前沿及初探原始点，无法从它独立重建全部堆操作。T8（`proofs.md`） 另列当前代码完整合成切点。

## 复核命令

在仓库根目录执行，另存新日志即可。当前 `checks.log` 记录原脚本的等价 runpy 调用及峰值，新增脚本使用根环境。用已装依赖避免同步改变工作树。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
(cd tmps/appendix && python3 deciprobe_exact.py)
.venv/bin/python tmps/deciprobe-theory-20261223/checks.py
.venv/bin/python -m pytest -q tests/v2/test_v2_{engine,formulas,online_calibration,planning}.py
.venv/bin/ruff check tmps/deciprobe-theory-20261223/checks.py
~~~

依赖本地历史 runs。Main4 只读一份已选单元汇总、选择记录和两条压缩轨迹及其摘要，校对同快照索引、协议、费用版本和摘要中的轨迹哈希，不加载原始观测。开发记录读取一个单元的五条既有轨迹及其结果表。未做新模型调用、全域快照回放、独立重采或实机测试。
