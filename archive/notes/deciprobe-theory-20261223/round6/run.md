# 运行、解释和复核一条查询

[系统图与契约](README.md) · [核验记录](verification.md) · [命令入口](__main__.py) · [可复制样例](examples.py) · [输入类型](contracts/query.py)

## 五分钟走完一条查询

在 DeciProbe 主仓根目录运行。使用主仓已有的 Python 3.12 环境和 `system.v2`。目录中的 `round6` 是独立研究包。合成模式和原版候选还需主仓冻结的 Main4 模板。无需启动模型服务。只有 `support`、`surface` 和 `cal` 来源需要本地完整资料。

```bash
export PYTHONPATH="$PWD/tmps/deciprobe-theory-20261223:$PWD"
.venv/bin/python -B -m round6 --help
.venv/bin/python -B -m round6 demo route --input
.venv/bin/python -B -m round6 demo route --plan --detail
.venv/bin/python -B -m round6 demo route --input |
  .venv/bin/python -B -m round6 run --trace |
  .venv/bin/python -B -m round6 check
```

`plan` 不发目标请求。`run` 只运行一条入选程序。`check` 接受包含 `host_sha256` 和内层轨迹的整份报告，验证公开输入、程序、账本、回执、冻结结果和验收，重新核验时 `target_reads=0`。`--detail` 额外保留各轮已报菜单、名额和估值依据、派发键与冻结结果。`--trace` 用于第六轮原生程序。旧 V2 候选用 `--detail` 查看其原生轨迹和独立审计。没有可执行计划时不生成执行轨迹。

### 修改一个契约条件

下例把低档和参考档都放入菜单。只有参考证据可录取。给定合成价表、$K=1$、$\lambda=0.07$，逐项覆盖必须付出至少 1.6。在这个单项例中，最优动作是花 8 做参考判断。去掉覆盖要求，立即停止更好。把价格换成 0.08，仍保留逐项覆盖，低档完工即可。[切换证明及数值](theory/dispatch.md)

```bash
.venv/bin/python -B -m round6 plan --detail <<'JSON'
{
  "source": {"kind": "synthetic", "n": 1, "groups": false, "seed": 3},
  "query": {"limit": 1, "utility_floor": -1, "budgets": {"exec": 8}},
  "contract": {"coverage": "direct", "eligibility": "reference"},
  "controls": {"tiers": ["tdec_0p8b", "tdec_9b"], "widths": [1], "groups": [], "price": 0.07},
  "guarantees": {"success": ["tdec_0p8b", "tdec_9b"]},
  "strategy": "route"
}
JSON
```

比较 `proposal.routes[0].winner` 的 `net` 和 `objective_value`。前者扣了整个当前波的名义费，后者还计入被替代的保底费用。这个例子中二者约为 $-0.06$ 和 $+0.052$。`reserve_ns` 是当前最坏预留，`remaining_witness_ns` 是这一步之后仍必须买得起的保底后缀。`spent_ns` 才是实际结算。

## 四种入口对应四种回答

| `strategy` | 做什么 | 边界 |
|---|---|---|
| `route` | 直接按 `controls` 走原生逐波路由，默认入口 | 使用冻结信号及查询内更新。局部估值、波宽菜单与升级队列都可能漏掉全局最优 |
| `certified` | 只接受无先验的 T132 证明。盲区须另声明 `unrestricted=true` 才尝试反向定理 | `NO_CERTIFICATE` 表示构造或证明不足。`B1_NO_COMMON_POLICY` 只在允许所有参考向量且其余信号可完全相同的类上成立 |
| `auto` | 先试 T132，失败时在允许使用模型的范围内回到 `route` | 未限制的盲区声明、正效用底线缺少规律、超出效用上限或覆盖计数矛盾时不自动放宽 |
| `menu` | 有 `risk` 时默认。生成兼容的完整候选，在给定假设上计价、比较，只执行胜出者 | 要求显式的模型支持。用 `search_complete`、`omitted` 和 `information` 判断实际覆盖的搜索范围 |

也可把 `strategy` 直接设成[登记过的 Main4 名字](adapters/baselines.md)。当前适配的公共范围是尽力执行、直接证据、定价重放、仅执行账户可付费，兼容的档位和批宽。旧策略不能接收原生的强制审计、逐路径质量或规划上限。条件不符时按不兼容处理。

## 输入单据

JSON 对象从标准输入读取。未知字段、重复键和非有限数字会被拒绝。预算字段允许字符串 `"inf"`。具体字段与组合检查见[解析器](contracts/config.py)和[查询类型](contracts/query.py)。

| 部分 | 主要字段和默认行为 |
|---|---|
| `source` | 默认合成 16 项、种子 3。`groups` 控制原序四成员组，`drift` 和 `reverse` 只作用于目标端场景，`view_cost` 提供合成收费视图。`ratio` 可模拟结算失约。真实投影只接受 `cal` |
| `query` | `op` 取 `filter` 或 `join`。`limit=null` 表示不限数量，0 仍要履行覆盖。`r_tp/l_fp/l_fn` 默认均为 1，`utility_floor` 与 `epsilon_ref` 至多指定一个。参考协议默认 `tdec_9b`、`D2_famB_g5`、原分数 ≥ 0.5 |
| `contract` | `coverage` 取 `best/logical/direct/reference`，默认 `best`。其余模式默认覆盖全域，`minimum` 为绝对项数。`eligibility` 为 `direct/reference`。`goal` 为 `utility/cost`，后者以已满足的显式要求为准，无任何要求时可直接停止 |
| `contract` 内的审计 | `audit_n` 默认为 0。启用时同时传 `audit_delta` 与独立的 `audit_seed`。默认尽力审计，`require_audit=true` 将发证列为硬义务。种子必须由独立来源给出，执行前不得利用将抽到的位置 |
| `guarantees` | `success` 只列有有效 S0 保证的档位，默认空集。默认 `scope=tariff-replay` 和 `max_charge_ratio=1`。若给其他上界须为结算模型命名。这些承诺是输入，不能根据一次成功推断 |
| `controls` | 档位名 `tdec_0p8b/tdec_2b/tdec_4b/tdec_9b`。空 `tiers` 取全部。默认 `groups=["S1","S2"]`、`upgrades=true`，`widths=[1,4,8,16,32,64]`。宽度须递增且含 1，尾批按实际宽度计价 |
| 访问和学习 | `access` 取 `single/auto/bm25/keyword_overlap/paid`，默认单桶。`probe` 是计入执行的随机前缀上限，`probe_tier` 可固定档位。`prior_weight` 默认用目录样本量。`local_map=false`，启用后普通执行对默认至少 4 个且跨录取线，`anchors` 控制额外参考购买。`gate_weight` 为参考组反馈的先验等效组数，未给时停用 |
| 规划开销 | `max_quotes` 限制累计尝试报价次数，`cpu_ms` 是原生提议循环的协作式 CPU 时限，二者默认无限。`rank_work=100000` 控制单次多排名估值工作量。`ranked`、`terminal` 默认开启。`completion_only` 仅执行保底。策略随机种子默认 20261211 |

### 四本账与一个或多个池

- `query.budgets` 的 `part/exec/tune/audit` 分别支付视图、执行和核验、额外校准、冻结后审计。默认只有执行不设上限，其余为零。原型只接受统一的 `gpu_s` 单位，报告用整数卡纳秒。
- 独立上限可另加 `"pools":[{"name":"shared","accounts":["exec","audit"],"cap":23}]`。任一池余额不足都不能派发。`release_unused_tune` 只有在调优和执行共享有限上限时才可开启。
- 也可只传 `"budgets":{"total":5,"tune_share":0.2}`。总额向下取整一次，`part_share/tune_share/audit_share` 默认均为零，各取整后剩余分给执行。未用的调优份额允许按规则退回。与 V2 开发示例默认 5% 不同。
- `controls.price` 是显式的单位卡秒效用价格。没有指定时，原生路由从各桶动作外推的分配曲线估计机会成本，T135 证明只剩一波时归零。显式价格在最后一波仍有效。内生价格只作相对排序，毛收益为正的候选在估计净值非正时也可能被选中。不会把这项估计当成全局最优性证明。

### 风险和付费信号

给 `risk` 后，`scenarios` 是事先固定的外生假设，不能来自同一目标上未派发的真实分数。下例演示相同探测前缀之后在两种档位间选择。每条被估值的假设路径都在自己的账本中付足费用，最终仅在目标执行一条。假设研究用 CPU 时间单列。

```bash
.venv/bin/python -B -m round6 plan <<'JSON'
{
  "source": {"kind": "synthetic", "n": 8, "seed": 7, "groups": false},
  "query": {"limit": 2, "budgets": {"exec": 23}},
  "controls": {"probe": 1, "probe_tier": "tdec_0p8b", "groups": [], "widths": [1, 4]},
  "risk": {
    "mode": "expected",
    "scenarios": [{"seed": 1}, {"seed": 10}],
    "probabilities": ["1/2", "1/2"],
    "variants": {"after_low": {"route_tiers": ["tdec_2b"]}, "after_high": {"route_tiers": ["tdec_9b"]}},
    "plans": ["route", "after_low", "after_high"],
    "adapt": ["after_low", "after_high"],
    "include_frozen": false
  }
}
JSON
```

| 字段 | 约束 |
|---|---|
| `mode` | `common` 求共同最优，`expected` 要求总和精确为 1 的 `probabilities`，`worst` 取最坏目标，`regret` 最小化最坏遗憾，`protect` 需给 `baseline` 的可部署名字 |
| `quality_scope` | 默认 `hard` 将质量要求放在每条执行路径。`model` 只在完整策略结果上按该风险模式判定，`expected` 按期望，其余按各声明世界。覆盖、预算、资格和发证仍为硬要求 |
| `plans` | 省略时从兼容候选生成。菜单内 `route` 是不探测的单桶候选，`configured` 是给定的整套控制，重复配置只保留首个名。若参考证据齐备且承诺成功，另生成 `reference_early` 和 `reference_full` |
| `variants`、`adapt` | 可从请求的 `controls` 派生具名策略。条件组合仅允许共同付费前缀、仅改变 `route_tiers` 的路线。已付信号按顺序取失败 −1、校准概率低于 0.5 取 0、其余取 1。未覆盖信号执行预设后备并记 `off_support` |
| `max_paths`、`max_states` | 前者只收完整的策略与世界组合，须至少能评完一条策略。后者限制 T136 的期望质量组合搜索，默认 100000。菜单拒绝依赖机器负载的 `cpu_ms`，可用 `max_quotes` |

上方示例两个信号都选 `after_low`，与同前缀固定续策相比信息价值为零。探测结果不同并不自动要求换挡。续策若在任一声明世界发生物理失约，保留其费用和失败原因、将该路线列入 `excluded_physical`，其余可行策略仍可执行。

若想看会改变决策的完整小反例，运行 `demo information` 和 `demo costly`。前者展示先验不可区分时买信号可消除遗憾，后者展示付费后的整体表现变差。两者只输出假设比较，无目标执行。

## 只读真实资料

```bash
.venv/bin/python -B -m round6 support |
  .venv/bin/python -B -c 'import json,sys; print(json.load(sys.stdin)["summary"])'
.venv/bin/python -B -m round6 surface --task biodex_reaction --tokens 2211 --width 32 --price 1 --A 2 --F 1
.venv/bin/python -B -m round6 surface --task biodex_reaction --tokens 2211 --width 4 --price 1 --low tdec_0p8b --frozen 0.4 --pi 0.4
```

`support` 仅读 27 份校准汇总和身份元数据。`surface` 再加 A800 价表。`--mu` 给定一个固定替补边际，`--prevalence` 可给包含当前先验的区间。`point_winners` 使用目录代表点，`stable_winners` 在指定的表示误差和选择率假设下仍赢。二者都没有运行请求。

真实输入可以取 `"source":{"kind":"cal","task":"biodex_reaction","first_group":4}`。可另选 `first_n` 个候选或显式 `cids` 及 `gids`。一份投影至多 64 项、32 个原组，不能拆分、变序或创造缺失请求。只需看动作时用 `plan`。对纯 S0 投影，若需要在假设世界比较策略，则每个情景必须指定 `seed` 和 `coupling`，可取 `paired_star/paired_chain/independent/comonotone`。这些是[外加的联合模型](theory/panels.md)，不会恢复目录没有记录的关联。对带组的实际投影尚无通用联合生成器。

## 输出怎么验收

| 字段或状态 | 含义 |
|---|---|
| `target_reads` | 本次实际读取的目标 DM 回执数。模型比较、公开资料与独立复核不算目标派发 |
| `result.physical_calls`、`spent_ns` | 原生执行按阶段、原语、档位分列请求，分账户记录模拟实耗。结算未知时另看 `unsettled`，不能把已付小计当完整账单 |
| `acceptance.compiled_execution_valid` | 编译后的程序成功完成。原始质量要求另看 `requested_floor_on_frozen_path` 的 `proved/refuted/undetermined` 等状态 |
| `BOUND/EXACT` | 分别为冻结后置信下界和已知全域的精确值。`UNFUNDED` 或 `NO_SAMPLING_FRAME` 表示未发出抽审界 |
| `PLANNING_TIME/PLANNING_QUOTES` | 可选搜索被截断，继续已保付的义务。结果可能仍有效 |
| `NEED_DIRECT_GUARANTEE/NO_FUNDED_WITNESS` | 缺成功保证或未找到可付的保底。强制发证另见 [T141](theory/issuance.md) |
| `INFEASIBLE_COUNT/INFEASIBLE_UTILITY_CEILING/INFEASIBLE_COVERAGE_IN_MENU` | 仅对已证的计数矛盾、效用上限、当前物理菜单的覆盖下界作否决 |
| `NEED_PREFERENCE_OR_SIGNAL/NEED_PROBABILITIES` | 当前供给的规律没有共同赢家或欠缺概率。`PLANNING_INCOMPLETE` 表示额外搜索仍可能找到可行策略 |
| `trace_check=passed` | 记录自洽。当前核验没有证明服务来源可信、模型正确或全局最优。[逐项范围](theory/trace.md) |

### Python 接口

```python
from round6.examples import presets
from round6.host import query, verify_document

request = presets()["anchors"]
preview = query(request)
assert preview["target_reads"] == 0
report = query(request, execute=True, detail=True, trace=True)
checked = verify_document(report)
assert checked["target_reads"] == 0 and checked["valid"]
```

若要继续研究算子，[公开物理域](operators/board.py) 接收无回执的 `ReplayBundle`、冻结 `Catalog` 和 `CostModel`。真实回执服务由宿主在执行期间单独绑定。将统计假设、视图报价与完整策略交给 [compare](optimizer/portfolio.py)，不要把目标后端作为假设世界来源。当前宿主依赖可信 Python 代码和只读资料，未提供隔离任意第三方程序的沙箱。
