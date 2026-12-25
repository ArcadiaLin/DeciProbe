# R6.2　把 Main4 原有策略作为可执行候选

[实现](baselines.py) · [独立核对](../validation/test_baselines.py) · [本轮目标](../GOAL.md) · [第五轮小域对照](../../round5/acceptance/v2-policy.md)

一次查询只启动一个入选策略。优化器可以先查看其首波，也可以把预算交给这个策略，一直执行至冻结。前者只需公开元数据，后者逐次付费。当前实现支持合成数据和授权的 Main4 `cal` 局部投影。

## 菜单

| 策略 | 名称或数量 | 做法 |
|---|---|---|
| 固定单档与词法队列 | `fixed_0p8b` 至 `fixed_9b`，`lexical_0p8b` 至 `lexical_9b` | 四档各一条种子置换和一条 BM25 降序队列，定额满后停 |
| 置信带级联 | 3 条 `band_cascade_*` | 先低档覆盖，再按冻结校准拟合的带复核到 9B |
| 交错级联 | 2 条 `interleaved_*` | 每波优先复核带内项，再补低档扫描 |
| 自适应批量 | 上述 13 条各加 `adaptive_` 前缀 | 保留队列和选择顺序，改变提议前缀长度 |
| 原版优化器 | `main_optimizer` | 原版 V2 的探索、选桶、门控、升级与逐波重估 |
| 先探后冻结 | `probe_then_freeze_w3` | 继承原版机制，使用原版冻结条件 |

前 13 条组成主对照 A 的备选池。自适应 13 条组成补充对照 B 的备选池。均衡效用下 A 与 B 各自独立预选，不能直接把 A 的胜者加 `adaptive_` 就称为 B。后者在原报告中记作 $B_A$。

保留[原版策略工厂](../../../../system/v2/api.py)、[执行控制器](../../../../system/v2/controller.py)和[独立审计](../../../../system/v2/audit.py)。配置和模板按冻结指纹读取。补充对照的[原文件](../../../../experiments/main4/adaptive_pointwise.py)同时引用了离线评估代码，因此这里只保留其 `AdaptivePointwise` 类，由测试核对源文件摘要、类语法树和批量配置。没有改写原实验代码。

## 和路由器的接口

| 操作 | 返回与约束 |
|---|---|
| `names()` | 冻结顺序下的 28 个名字 |
| `describe(name)` | 字典，含 `name`、`strategy`、`order`、`tiers`、`adaptive_batch`、`widths`、`upgrade`、`target`、`freeze_after_waves`。档位和批宽是元组，级联先低后高。适用时返回目标 0.95 或冻结波数 3 |
| `eligible(bundle, cat, q, costs, *, bucket_specs=None)` | 在给定物理域可启动的名字。要求该策略所需各档的直接动作齐备，词法队列还需 BM25，级联还需校准信号。余额、质量与最坏分支另行检查 |
| `opening(name, bundle, cat, q, costs, ...)` | 预留、裁剪和可能的回退之后，首批实际要派发的 `ActionSpec` 元组。无请求则返回空元组。可由 `costs.wave_total` 报价 |
| `run(name, bundle, cat, q, backend, costs, ...)` | 单次绑定收费后端。返回 V2 `RunResult`，其中 `stats["round6_audit"]` 保存独立轨迹审计，`stats["round6_invalid"]` 保留失败原因，`stats["round6_ns"]` 单列共同比较账 |
| `valid_for_portfolio(result, success=())` | 仅用于下述尽力执行、逐项证据的公共比较。要求已启用整数预检，核对账、审计、失败与待核验义务 |
| `make(name, cat, q, *, seed=20261211)` | 低层工厂，返回全新策略、机制集和参数。自行接入控制器时，调用者负责域检查、付费隔离及审计 |

`opening` 与 `run` 的公共关键字为 `seed`、`bucket_specs`、`enforce_ns`。`run` 还可接收保证 S0 成功的档位元组 `success`。在相同公开输入、冻结参数、确定性排序、相同种子与稳定报价下，两者走过相同的控制器前缀。首次向后端请求时，`opening` 的拦截器只返回动作身份，尚未取得任何模型观测。因此这个前缀与 `run` 的首波相同。两个候选若首波相同，其后续核验、停止和资源分配仍可能完全不同。首波可以共享报价，不能据此合并完整策略。

`q` 是 V2 的 `QueryContract`。将这些候选放入第六轮更广的契约空间时，调用者先检查覆盖、返回资格、物理保证与审计要求。尤其是原版 `lock_min` 可能留下未清义务。若要求无条件清债、每项直接覆盖或仅参考证据可录取，不能只因入选 `eligible` 就放行。原版 V2 使用浮点卡秒和预算容差，第六轮整数纳秒账需要独立检查边界舍入。

## 可复制的小例

从主仓根运行，使用 12 个合成候选，没有读取真实判决。这里由调用者指定候选来验证交接。

```bash
PYTHONPATH=tmps/deciprobe-theory-20261223:. .venv/bin/python -B - <<'PY'
from round6.adapters.baselines import eligible, opening, run
from round6.validation.test_baselines import Backend, inputs

public, cat, q, costs = inputs()
menu = eligible(public, cat, q, costs)
name = "adaptive_lexical_2b"
first = opening(name, public, cat, q, costs)
print(len(menu), name, len(first), costs.wave_total(first))
backend = Backend(costs)
result = run(name, public, cat, q, backend, costs)
assert first == backend.batches[0]
print(result.stop_reason, result.exec_cost, result.stats["round6_audit"]["ok"])
PY
```

接入 [Main4 适配器](portable.py) 时，由宿主持有 `s = open_cal(...)`。对外只交付 `s.bundle`、`s.catalog`、对应的 `q` 与 `CostModel(surface=s.surface)`，两处都传入 `bucket_specs=s.bucket_specs`。选定后才把 `s.backend` 交给 `run`。后端须实现 `claim()` 并拒绝再次绑定，`execute(actions)` 按原序返回含费用的已派发回执。无效读出仍收费。审计仅附回这些回执，绝不回查全量表。此处假设控制器、策略和适配器为可信代码。

## 如何使用已有预选记录

`cal_choice("A", "biodex_reaction", 0.15, None, "U_bal")` 和同格 `"B"` 返回带来源身份的 `CalChoice`。本机该格 A 选了 `lexical_2b`，B 选了 `adaptive_band_cascade_0p8b_9b_lex_t95`。记录只来自预选 JSON，不涉及任何测试结果。

- 作用域固定为 Main4 原谓词、原全域校准切分、冻结 9B 参考、原 A800 按波计费、相同名额及效用。预算倍数以 0.8B 宽 32 全域逐项费用为基准。五个固定种子先比参考效用，再比执行费，再取池内顺序。
- 只允许冻结的 27 个任务、6 档预算和 3 档名额。A 有均衡、高精、高召回和高真阳奖励四表，B 仅有均衡表。后附三张 A 表依赖本机 `runs/main4/replay-a-v2/selection-U_*.json`。文件缺失或摘要不符直接报错。
- 局部投影改变了候选域、尾批与供给。预选对象不能直接交给 `run` 或 `opening`。若显式取其 `.name` 来核对代码，执行记录仍标记 `scope=query_projection`，不具备原查询预选胜者的含义。

## 核验及限制

```bash
PYTHONPATH=tmps/deciprobe-theory-20261223:. .venv/bin/python -B -m pytest -q -p no:cacheprovider tmps/deciprobe-theory-20261223/round6/validation/test_baselines.py
```

基于主仓 `e8b72c1`。在 12 项合成域、执行额 210、种子 20261211 下，对 28 个原名分别核对无限名额和 $K=3$。56 条路径共派发 117 波、831 个请求。首波逐项对齐，独立按档计费对齐，轨迹审计通过。另查手动改价、失效收费、复用后端、首波裁剪、私有分区别名、零预算和零名额等边界。测试不涉及正式回放、实卡或质量收益。

原版 V2 对仅有单一种类分区的组库，在换分区后可能保留整组仍落在同桶的原序组。这里保留这一行为。仅允许公开的合法原组，不能拆组、改序或用另一种模板的读出填补。V2 的在线 MAP、结构试探和名额近似保留原有前提。小域合成 S0 的对账没有验证全部分支，也没有证明强基线在所有契约下可行。

## 与第六轮控制器比较时的统一计费

原有 `opening` 与 `run` 默认 `enforce_ns=False`，保留 V2 浮点派发逻辑。这个模式只做事后核算。进入[完整计划比较](../optimizer/portfolio.py)时，模拟和最终执行都要传 `enforce_ns=True`。这一模式保留原队列、波宽提议、裁剪与停止选择，在每次实际派发前增加共同预算检查。若存在硬性 S0 成功保证，应把 `job.guarantees.success` 传给 `run`。`valid_for_portfolio` 自动核对运行时记录的保证，还可以显式传入需核对的档位。

适用范围为使用同一确定性费率表的 `tariff-replay`，只允许执行账户有正预算，四账单位均为 `gpu_s`。可以有包含执行账户的共享上限。独立的调优、分区或审计费用，异单位和重复池成员均不能由此接口换算。原模式遇到这些条件时返回 `OUTSIDE_NS_SCOPE`，强制模式在接管后端前拒绝。

### 每次舍入的影响

设 $N=10^9$，用 [R6 的整数账](../runtime/ledger.py) 将每个浮点金额先按其十进制字符串解释。取 $B$ 为执行额与包含它的各个共享上限中的最小值，$b=\lfloor NB\rfloor$。对最终派发波 $W$ 中各档 $t$，令 $w_t$ 为该波该档实际请求数。每个请求的报价 $c_i$ 在相应宽度 $w_{t_i}$ 上读取。设 $S$ 为已付整数纳秒总额，派发条件为

$$
S+\sum_{i\in W}\lceil Nc_i\rceil\le b.
$$

每次回执按实耗分别向上取整，包括失败、核验、结构试探及放弃的工作。任何单次超报价均为 `PRICE_BREACH`，即使另一次低收费刚好抵消。确定性费率表下其他差异为 `TARIFF_MISMATCH`。违约波已付款，停止后保留实际金额。若每次结算与报价一致，上式对波数归纳可证每个前缀都付得起。该证明不保证任何特定组判决在任意分支都能清偿后续核验。V2 原有的 `lock_min` 等预留策略仍可留下未核验义务，比较器将这种路径记为无效。

$n$ 次调用的整数总额 $C$ 满足

$$
0\le C-N\sum_i c_i<n \qquad (n>0).
$$

因此若未舍入的十进制和在预算内，仍可能发生不超过 $n$ 纳秒的缺口。在下界恰好可支付处，先把价格相加再取整可能让一个物理不可支付的候选入选。这个界不包括原 V2 的浮点累加误差或容差。

当整数余额不足时，`opening` 若首波被拒绝则返回空元组。`run` 释放未派发的 V2 预留，冻结已有结果，报告 `NS_CAP_REJECTED`。最后一波的 `refused_ns` 保留动作键、余额和所需额。已付前缀单独计价，未派发部分没有读出。拒绝发生后该策略在对应世界无效，不能用空结果的零费用竞争。若希望临时缩短队列重试，应另行登记相应策略。默认原模式若事后发现越界，仅报告 `NS_CAP_EXCEEDED`。

### 比较器读取的字段

| `result.stats["round6_ns"]` | 含义 |
|---|---|
| `ok`、`reason` | 该账是否通过，正常时原因为 `None`。账通过仍须另查物理与证据约束 |
| `enforced` | 是否在派发前执行了整数预算检查 |
| `spent_ns`、`accounts_ns` | 逐调用取整的已付总额及四账字典。范围外均为 `None` |
| `limit_ns`、`calls` | 有效整数上限与已付调用数。无限额或范围外的上限为 `None` |

完整计划比较用 `Fraction(bill["spent_ns"], 10**9)` 作为 GPU 卡秒成本。原 V2 `exec_cost` 继续保留原始浮点合计。跨族比较时只对通过 `valid_for_portfolio` 的候选判断优劣。这个函数适用于尽力执行、需要直接证据方可返回、无额外覆盖或审计义务的公共契约，根部质量条件由比较器单独处理。

普通扫描失败后候选保持未决。V2 用 `unverified` 同时记录了普通失败和待核验项。第六轮会区分两者。无成功保证时，两条路线都可在尽力执行契约下付费后留下普通未决项。任何核验债、承诺成功的档位失败、缺物理支持、超支、费率违约或审计失败均不可接受。强制模式把 `overflow` 也标为无效读出，并在 `SUCCESS_BREACH` 或 `SUPPORT_FAILURE` 后停止派发。

### 可复现的一纳秒反例

下例用 12 个合成项和价格 $c(w)=1+8/w$。原 V2 按宽度 3 派发时总额为 11 卡秒，审计通过。每个请求上取整为 3,666,666,667 纳秒，合计 11,000,000,001 纳秒。预算多一纳秒时两族控制器对同一批 3 个请求付费完全相等。

```bash
PYTHONPATH=tmps/deciprobe-theory-20261223:. .venv/bin/python -B - <<'PY'
from round6.adapters.baselines import run
from round6.validation.test_baselines import Backend, inputs

for budget, guard in ((11, False), (11, True), (11.000000001, True)):
    public, cat, q, costs = inputs(cap=budget)
    result = run("fixed_0p8b", public, cat, q, Backend(costs), costs, enforce_ns=guard)
    bill = result.stats["round6_ns"]
    print(budget, guard, bill["calls"], bill["spent_ns"], bill["reason"])
PY
```

```text
11 False 3 11000000001 NS_CAP_EXCEEDED
11 True 0 0 NS_CAP_REJECTED
11.000000001 True 3 11000000001 None
```

独立核验还覆盖相同上限来自共享池、35 项中仅后 3 项付不起、单次错价在总额中抵消、失败付费及成功保证。两族等价检查使用 3 项合成域，两个独立的模拟后端共享同一费率与响应函数。两条路线付费相同只在派发了同一物理批次时成立，不推导跨策略的一般收益。
