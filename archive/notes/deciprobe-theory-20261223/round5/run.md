# 先运行一条查询

[一次双进程运行](decision-guide.md) · [结构与三个总表](README.md) · [选择与中断保证](05-optimizer/workflow.md) · [验收](acceptance/README.md) · [统一入口](engine/workflow.py)

在 `tmps/deciprobe-theory-20261223/round5/` 下，用 Python 3.12 或 3.13 运行。以下命令只需要标准库。所有示例均为合成输入。

```bash
python3 -B -m engine
python3 -B -m engine demo quota --path 0 --resolve
python3 -B -m engine demo quota --path 4 --resolve
python3 -B -m engine demo tune --path 2 --json
python3 -B -m engine demo adaptive --path 7
python3 -B -m engine demo adaptive --path 8
python3 -B -m engine demo paired --seed 0 --path 0
python3 -B -m engine demo paired --seed 0 --path 2
python3 -B -m engine demo audit --path 0
python3 -B -m engine demo audit --path 1
python3 -B -m engine sample | python3 -B -m engine plan --details
```

第一条列出全部场景。`demo` 先解题，再把 `--path` 指定的合成回执行交给独立应答函数。随机演示用固定种子 95，可显式更改。`--states 0` 只使用具名程序的前缀及构造式求解。`--cpu-ms 0` 演示规划中断。`--resolve` 对 `recall` 禁用 S4 后重解，对 `serial`、`calibrated` 和 `conditional` 另作三次禁用门控的重解，对 `conditional` 再禁用条件切换，对通用小图按 [T102.3](05-optimizer/workflow.md) 对完整有限图的逐波替代选择分别重算，不计入原方案的求解耗时。`--json` 额外给出每个程序的数值、失败原因、列质量、候选资格、欠验和实际账单。有限图与跨组轨迹分列假设分支 `hypothetical_reads`、已接受的 `settled_reads` 和[冻结时质量界](acceptance/receipts.md)。

## 1　六类验收和额外组合

| 契约族 | 直接运行的例子 | 决定及翻转条件 |
|---|---|---|
| 逻辑全覆盖，达标省费 | `sparse`，Join 两成员 | 同参考零容限。全扫 2，S1 为 7/5，S2 为 5/4。预算从 3 降到 2，最坏展开不够，改全扫。让 S2 误关一种单阳，改 S1 |
| 逐项留痕，达标省费 | `direct`、`upgrade` | 只改覆盖时仍需两项直接证据。另一个两档例中，选择性升级费用 5，纯高档 6，置信带级联已最优 |
| 紧预算，尽力执行 | `partition` | 两个分区共用一份总额。付 1 购方向，再花 2 直查，效用 1。禁用视图重解为 1/2。总额只有 2 时不再物化 |
| 预算与质量联合约束 | `quality` | 误报损失 5，至少一项直接证据，须高档阳性才可返。预算 2 可达效用 1/2，预算 1 可以留痕但承诺冲突，预算 0 为硬无解 |
| 有限名额、替换与发证 | `quota`、`audit` | 一个名额。先填满即停的最佳固定顺序为 7/10，允许替换得到 41/50。发证例额外预留审计费，只有冻结后可看审计标签 |
| 冷启动与域漂移 | `drift`、`worst`、`tune` | 两列模型要求反向扫描，不指定折中时报告 B1。允许抽签并追求最坏期望时各半选，值 1/2。另付 1 个调优单位，配对后共同最优值 1 |
| 相邻段条件切换 | `conditional` | 只用第一组已付回执引出的回退费决定第二组派门或直查，可容许任意组间相关 |
| 只有校准汇总 | `calibrated` | 按固定样本上界和原序波价在 S0、S1、S2 之间选择，比较费用证书的大小，仍需准备所有硬分支 |
| 全查询调度与全局候补 | `serial`、`recall` | 由组门与低档回执决定后续阶段是否买门、升级或探测。可以保留超过名额数的候补，在冻结时统一选择 |
| 自由组合 | `audit` | 全域直接留痕、局部参考、全局名额 1、审计留额 1、总池 5。事前发证率 4/5。两条回执均冻结候选 1，抽审分别违规和发证 |
| 不指定先验的参考匹配 | `reference` | 只给可靠直查和批价。保证任意布局零遗憾，最坏费 3。若首项已满且可停，实际只付 1 |
| 无先验，依回执改批宽 | `paired` | 预算 8，首查花 3。命中选单个贵项，未中时合查两项便宜项。这个条件分支占半数抽签票，计入全部票据后最优遗憾 $3/4$，静态最优 $4/5$ |
| 按已付读出决定混批 | `batch` | 无判别信息的 S4 可与贵项合发。按反馈切换最优遗憾 $3/4$，事先决定是否使用为 $4/5$。按档分别计价时结论会改变 |
| 无先验，异价同波折扣 | `wide` | 单发查一项，成对查两项，同一预算连知情者也查不到三项。私有最优遗憾为 1，确定性为 2 |
| 无先验、异价直查、允许失败 | `single`、`adaptive` | 一个名额时均衡覆盖昂贵与便宜项，最坏遗憾 $1/2$。两个名额时先付 1，示例路径 7 首项未中后再查两项，路径 8 首项命中后转查昂贵项 |

`cold("shared")` 与 `cold("reuse")` 在 [Python 示例](engine/scenarios.py)中另测。总额 3 内留出 1 给调优，付完低档与锚点后只剩 1，无法购买费用 2 的返回证据。独立调优额可以把总支出增至 4。若契约本来就要候选 0 的参考且执行额为 4，同一对读出可以由普通执行取得，调优账为零仍可利用。这三个例子的资源和义务不同，不能把差值都归给调优算法。

模型不知道当前实际路径。在展示某一条路径时，规划摘要没有变化。`quota` 的 0 号路径先暂列候选 0，再用 1 替换。4 号路径第一项已足够强，直接冻结。`--resolve` 显示的是从起点评估的数值，费用作为负奖励进入多级目标。命令行摘要将负费用转回正数。

## 2　把自己的输入送入优化器

`python3 -B -m engine sample` 打印可修改的单条 JSON。`python3 -B -m engine plan query.json` 只规划。`python3 -B -m engine run query.json` 在标准输出逐行送出 JSON 事件，标准输入逐行接收回执。省略文件或传 `-` 时，`plan` 读取整个标准输入，`run` 先读取一行紧凑查询，后面只收回执。引擎不会自行调用设备、网络或主仓库。查询没有已验证方案时只交付规划报告。

在 `plan` 或 `run` 后加 `--resolve-steps 6` 可用另计的六次受限重解检查完整有限图。也可给 `--resolve-cpu-ms 100`。`--resolve` 单独使用时不设诊断上限。`root_scores` 是同条件下从起点重算的目标向量，见[两种回执逐项对照](05-optimizer/inspection.md)。

[解析器](01-contract/wire.py) 接受四种数据格式，各自有独立的字段约束。数字用非负整数计数，概率和权重可用引号包围的分数或精确小数。禁止不带引号的浮点近似、重复字段、未声明的附加输入。真实应答表、测试真值、路径编号和执行后端不属于查询输入。示例中的物理、统计保证均是构造条件。实际使用必须为其单独提供可信依据。

### 通用有限表 `finite-v1`

| 字段 | 语义和可调整项 |
|---|---|
| `domain`、`reference` | 有序 Filter 单键或 Join 实体对、绑定谓词与身份的作用域、参考档、协议、阈值和同分规则。可附 `tie_ids` |
| `query` | 上限 `k`，不限填 `null`。`coverage` 列各 `kind`、`need` 和可选索引列表 `scope`。证据最低档、原分数线、效用三系数和可选监测键独立。预算列出四账、同单位池、最小化账户、可选 `hold` 和 `earmark` |
| `device` | `hard` 表示物理报价可兑现。这个格式每次按报价原值结算。`rates` 按完整请求键优先、其次按原语与档号如 `S0.0` 索引。整数数组按整波宽度从 1 开始给出该请求费用。缺价不派。未采集的可用请求计入 `missing_replay`，该前缀用乐观外界，待补充后才可缩紧。超窗或资格不符可直接排除。`availability` 有 `default` 和可选逐键 `keys`，可选 `AVAILABLE`、`TOO_LONG`、`INELIGIBLE`、`UNOBSERVED`。`guaranteed` 只能列已保证有效的键 |
| `device.layouts` | 可选有序分组模板，每项含 `kind,tier,width,gates,side`，门为两个有理数。侧为 `F,L,R` 之一。可附 `mode,partitions,needs,when,fresh`。付费依赖未满足前不提供组键、状态或排除表。`extra` 注册视图和 S4，`anchors` 为候选、参考档、配对低档三元组。这里将相应高档键指定为调优专用，须先获得有效配对低档值，从 `B_tune` 扣费，无法再走普通执行账户。正常执行配对复用不填此项 |
| `hypotheses` | 事前联合假设及范围、版本、硬支持保证。每行 `mass` 为逐列原始质量，`truth` 是该假设下完整参考布局，`reads` 是可能回执，空向量表示失败，缺键表示动作缺模型。可用 `envelope` 来源和 `summaries` 中的系数向量、下界、上界三元组约束混合权重。未给混合时不自动等权 |
| `target` | 常规目标含按优先级排列的 `utility,cost,coverage` 子序列、风险 `weighted,worst,common,hull` 和 `randomize`。只有加权目标给 `prior`。权重按原始输入列序填写。若全表 `mass=[]`，按硬行序填写且须给出 `summaries`。约束顶点的顺序由 [T117](03-uncertainty/coordinates.md) 转换。可加 `floor` 或 `epsilon`。也可显式选择 `risk=regret` 及随机许可，参照同一语言内各模型知情最优。`null` 为未指定偏好 |
| 特别目标 | 只给 `fixed_width_prices=true` 并不附假设时申请 T99.2 的零参考遗憾保证。一次检查点审计用 `terms,goal,law,objective`，字段见 [T100](05-optimizer/issuance.md) 与[可复算样本](acceptance/wire_check.py) |
| `target.risk=direct-regret` | 无假设表的纯参考直查，按 [T105](05-optimizer/coverage-game.md)、[T106](05-optimizer/multi-quota.md)、[T110](05-optimizer/wide-quota.md) 与 [T111](05-optimizer/count-game.md) 最小化同预算知情可行者的最坏效用遗憾，参数见下文 |
| `library,restrict,protect` | 可选具名顺序、带内升级区间、[先探后固定扫描](01-contract/pinned.md)、菜单开关，可禁止某类原语或指定请求键。保护对象为同一输入下的已核验具名程序，比较逐模型期望效用。覆盖和质量仍须分别满足 |
| `work` | 显式给 `states`，其他可给 `offers,calls,templates,cpu_ms`，见 [T102.2](05-optimizer/workflow.md)。只对已知很小的输入把 `states` 设为 `null` 才适合做完整搜索 |

`restrict.disabled` 与 `restrict.disabled_keys` 使用数组，例如 `["S1","S2"]`。`protect` 必须是保底程序名，未指定时省略。事前表中已公开的执行参考与审计参考逐键核对，明示失败与缺少键严格区分。输入的十进制指数绝对值上限取 Python 的 `sys.int_info.default_max_str_digits`。输出超出解释器十进制显示范围时，整数采用 `{"integer_hex":"0x..."}`，分数采用 `{"rational_hex":["0x...","0x..."]}`，负号在前。可选解释失败时仍给出最终账单和 `diagnostic_error`。

异价直查的目标可写成 `{"risk":"direct-regret","randomize":true,"complete":true,"width_prices":true,"feedback":true}`。需要初始菜单封闭、只有参考档 S0、无额外覆盖和监测要求，正例有返回资格。`complete` 声明所有有效阴、有效阳和失效位置事前固定，允许所有全有效二元布局且每种都可只透露已问位，费用精确稳定。没有这个保证就交付 B2。比较者知道布局但只能从有效直接命中中返回，遵守相同价格和预算。`randomize` 明确是否授权私有抽签。数值是 TP 遗憾乘以 $R_{\rm TP}+L_{\rm FN}$。

- 一个名额时，`width_prices=true` 表示任意同宽组合均可部署，每项以自己的该宽度费率相加。`work.states` 是受限线性规划可用窗口数，0 仍做构造，`null` 才做完整小域精确枚举。一般有序组合报价需 Python 适配器，使用 `width_prices=false` 并限小域全枚举。
- 多名额且只有单发时使用正整数价格，`feedback=false` 只许预先选窗口。开启反馈允许按已付历史选择后继。费用 $(1,1,1,2)$、预算 3、名额 2 且每个真阳价值 1 的例子，确定性最优遗憾为 1，预先随机选窗口为 $4/5$，允许反馈为 $3/4$。一般异价实例可返回非零间隙。
- 多名额且可以合波时须声明 `width_prices=true`。所有组合拆波不增费时可归约到单发问题。否则先按 T110 求可达身份和任意组合可买人数 $m$、最多可买人数上界 $n$。两者重合时即使允许反馈也不能改善保证。`feedback=false` 仍允许满额早停。
- 多名额下仍有间隙时，先保留可执行窗口，再按 [T111](05-optimizer/count-game.md) 将完整价行相同的身份分组。`states` 限制人数表和反馈状态的总数，`offers` 限制更新与分支，`profiles` 限制主问题表，`calls` 限制最佳响应。对未经压缩的大量异价行应给有限上限。`states=0` 保留构造解。
- Python 下 `report.execute_session(session,randbelow=...)` 可接入 [T99](06-runtime/portable.md) 的同一会话。已用合成回执检查，保证范围仅限所声明的直查菜单。完整菜单还有组或付费视图时，不能把该比较结论直接推广到全系统。

### 登记已知强基线

`python3 -B -m engine sample --pinned | python3 -B -m engine plan --details` 使用零个搜索扩展状态。`library.pinned` 声明先买视图，后按已付读出选择具名的固定顺序。有此候选时，已核验单一基线的效用从 $1/2$ 达到 1，与完整搜索相同。`protect="view-then-pin"` 要求各个模型下至少维持该基线的期望效用。核验这类程序也占用 `work.templates`。详见[失败、未匹配和越界](01-contract/pinned.md)的区别。

### 无统计的同宽同价直查 `blind-v1`

仅参考直查时，不用构造联合假设。下面例子只有四个名额，失败位置任意但须事前固定，比较者也要面对同样的失败和预算。用引擎的 `plan` 命令读取这份 JSON。详情见 [T104](05-optimizer/blindfold.md)。

```json
{
  "schema":"blind-v1","scope":"nine/v1","protocol":"reference-bit",
  "size":9,"prices":[[2,3],[5,8]],"failures":null,"complete":true,
  "query":{"k":4,"coverage":[],"min_tier":0,"min_score":1,"tp":1,"fp":1,"fn":0,
           "budget":{"caps":{"part":0,"exec":9,"tune":0,"audit":0},
                     "units":["credit","credit","credit","credit"],"minimize":["exec"]}},
  "target":{"comparator":"feasible","randomize":true},
  "work":{"states":128}
}
```

这里 `prices` 为整波人数与总价，任意原序组合须同价。`failures=null` 表示对有效数量毫无保证。最优最坏遗憾为 4/3。若只把 `comparator` 改成 `ideal`，最优最坏遗憾为 4，空方案已达到，按同分省费直接返回。可在 `target` 给 `tolerance`，改成先满足效用遗憾容限再省费。`work.states` 限制容量动态规划的前缀表行数。所需表超过限制会报告未知。

## 3　执行握手

先用 `python3 -B -m acceptance.round_trip` 实际体验双向通信。[示范客户程序](acceptance/round_trip.py)只按本波票据应答，独立计账。它使用固定的合成价表和结果，具体反例见[核验记录](acceptance/handoff.md)。

[回执处理](06-runtime/dialogue.py) 先输出 `planning`，只有 `ready=true` 才能派发。收到 `{"dispatch":T}` 时，原样回送 `T` 作为 `ticket`，包括作用域、协议、波号、请求和预留价格。响应只含下列字段。

| 模式 | 响应 |
|---|---|
| `finite-v1`、`serial-v1`、`linked-v1` | `{"ticket":T,"reads":[[1]],"bill":T.bill}`。示例假定原额结算，账单必须报告实际发生的分账金额。每个已付键一个向量，按原序，失败向量为 `[]`。S2 向量为 none、各原序成员、multi |
| `blind-v1` | `{"ticket":T,"bits":[1,null],"fee":3}`。每个身份一个二值或失败 `null` |
| T100 的 `{"audit":T}` | `{"ticket":T,"bit":0,"fee":1}`。抽审附已冻结结果，审计回执不能改它 |

**可以直接复算的两波交互。** 以下仅为默认 `sample` 的确定性合成回执。它先物化 `view`，收到 1 后派 `S0.0.1`，再次收到 1 后冻结 `[1]`，即候选 B。两波分别记入 `part=1` 与 `exec=2`，总额为 3。首个读出若为 0，第二张票会改查 A。实际后端每次只响应当前票据。

```bash
{
  python3 -B -m engine sample
  cat <<'SYNTHETIC_RECEIPTS'
{"ticket":{"bill":{"audit":0,"exec":0,"part":1,"tune":0},"gates":[],"keys":["view"],"members":[[0,1]],"protocol":"toy-v1","scope":"demo-v1","turn":0,"version":"sim-v1"},"reads":[[1]],"bill":{"audit":0,"exec":0,"part":1,"tune":0}}
{"ticket":{"bill":{"audit":0,"exec":2,"part":0,"tune":0},"gates":[],"keys":["S0.0.1"],"members":[[1]],"protocol":"toy-v1","scope":"demo-v1","turn":1,"version":"sim-v1"},"reads":[[1]],"bill":{"audit":0,"exec":2,"part":0,"tune":0}}
SYNTHETIC_RECEIPTS
} | python3 -B -m engine run
```

最后输出 `execution`。`planning.predicted` 是模型值。`execution.spent` 是执行结算，若有审计，含审计总额见 `audit.spent_total`。缺账时报告未知。执行与冻结要看实际状态，不能因选到了计划就断定查询已成功。具体账单和允许的读出类型以本波为准。正式接入必须由授权适配器按票据读取对应身份。协议检查不证明外部提供的假设或读出来源真实。

**故障时看什么。** 已知账单与非法读出独立处理。浮点数字按非法读出处理，非整数分数请用精确字符串。若金额字段重复、缺失或无法解码，总支出未知。`blind-v1` 还给出 `known_spent`、`attempted`、`unresolved_count` 和 `overspent`。`POLICY_STOP` 表示有限图选定的停机，`terminal_revision` 单列最后一次改策状态。`planning.solves` 是有范围标记的内部子问题，是否能派发以顶层 `ready` 为准。共同最优的 `scores` 和逐动作重算都按原始目标逐模型展示。见[异常回执和决策范围核对](acceptance/handoff.md)。

执行允许的起点抽签和均匀审计由进程独立取数，结束后报告 `draws` 中的分母和抽签结果。测试夹具另行固定数带。标准验收从独立子进程传入两条不同的合法应答，检查首张票据一致并在此后分流。还覆盖缺账、错波号、读出越界、额外字段、实际超费和抽审违规。

```bash
python3 -B -m acceptance.wire_check
```

```text
JSON external plan and two paid paths, same first ticket, budget 3 -> 2 changes plan
8 invalid inputs, 8 receipt faults, all stopped before the next wave
frozen before audit, decision identical on both independent reviews
prior-free failure support, 4/3 vs 4, two failed receipts charged, tolerance fee 8
preflight audit/reference discrepancies 18 invalid declarations 8
```

## 4　Python 入口

```python
from engine.scenarios import sparse
from engine.workflow import Work, compare, optimize
from engine.explain import describe, trace

example = sparse()
budget = Work(states=128, offers=512)
report = optimize(example.task, work=budget)
print(describe(report, details=True))
if report.ready:
    result = example.play(report, 1)
    print(trace(report, result))
contrast = compare(example.task, work=budget, kinds=("S1", "S2"))
print(contrast.gain, contrast.selected_gain)
```

自建 `Task` 时，用 `report.execute(observe)` 将独立的 `Ticket → Receipt` 后端接入执行。投影到原生分数时用 `execute_projected(session, projection)`，需先满足 [T101](06-runtime/projected.md)。曲面收费、动态生成组与已付反馈更新由 Python 接口支持。正式 V2 代码不依赖本目录。真实包只进行过[一次四项费用与票据核对](06-runtime/portable.md)。

专用规模求解采用 `Blocks`，由输入明确声明跨区可交换或给出可信 Beta 规律。前者走 T98.5，后者按方向自动选择 T98.6 或一般 T98。执行使用本次范围和协议绑定的同步 `Order → Receipt` 闭包，也可使用 T95 桥接。见[同表核验](acceptance/counted.md)。

有限图还可用 `report.execute(observe, propose=...)` 请求可选的后缀替换。用已付状态和已允许信息提出一个纯程序。若回调抛出 `TimeoutError` 或 `engine.deploy.ProposalLimit`，保持原已核验续策并记录原因，详见[改策时的资源耗尽](06-runtime/replan-limit.md)。

## 5　从请求生成跨组条件策略

```bash
python3 -B -m engine demo serial --path 7
python3 -B -m engine demo serial --path 16
python3 -B -m engine sample --serial | python3 -B -m engine plan --details
```

这是一个有先验、无名额上限的五项 Join。两个分支只改变第一组的结果。后续可见性、协议、预算和其余潜在结果全都相同。

| 对比 | 路径 7 | 路径 16 |
|---|---|---|
| 第一组 S1 后 | 关组，余额 9 | 全验，余额 5 |
| 第二组 | 可以付 S2 和最坏展开费 5 | 先保留末项最低费用 1，只能付两次直接判断共 4 |
| 第三组 | 余额 4，低档模糊，升级到参考档 | 余额 1，保留低档判断 |
| 冻结与实耗 | 返回 2、3，付 10 | 返回 0 到 4，付 10 |

起点期望费 $53/8$，全查询期望损失 $1/16$。这两条路径的实耗都不是均费。[T109](05-optimizer/assembly.md) 给出达标证明、最优性下界、禁用 S1 和 S2 后的最优费、强基线和数值核验。这里的能力、质量和价格均为合成假设。

`serial-v1` 共用 `finite-v1` 的 `domain,reference,query,work`。`sections` 中每段的 `end` 为它在全域顺序中不含的右端点。局部 `identity,device,hypotheses` 绑定这一段，`library,restrict` 分段可选。局部请求从 0 编号，设备档号、全局身份和契约保持不变。`independence` 指向跨段独立与硬支持可拼的依据，系统不会从价表推断独立性。缺少依据时不给全局保证。`target` 指定 `objective="expected-exec"`、全查询参考期望损失上限 `epsilon` 和是否允许起点抽签 `randomize`。必须是全覆盖、无名额上限且只消耗执行费的规定子类，共享执行账户及含它的上限始终生效。

额外的 `work.profiles` 限制每段组合后继的次数。`plan --details` 列出可用程序、收费分格、压缩余额上的选项、到达概率和预留。`balance_key` 是保留将来可行性的余额代表，实际金额见派发轨迹。`run` 使用与 `finite-v1` 相同的回执格式，票据额外带有 `stage,local_scope,local_turn,offset`，成员按全局索引列出。同名局部键由阶段和作用域区分。

Python 调用 `compare(task,work=work,kinds=("S2",))` 可在同一输入下重解禁用 S2 的计划。`keys` 列举的键在每一段都禁用。只想禁用某段时直接在该段的 `restrict` 设置。费用最小化下，`gain` 是受限最优费减允许全集最优费的区间，`selected_gain` 是实际选中方案的预测均费之差。任一侧无达标见证时不相减，查看各自状态。

## 6　保留前段候补，按后来的信号决定返回

```bash
python3 -B -m engine demo recall --path 0
python3 -B -m engine demo recall --path 10 --resolve
python3 -B -m engine demo recall --path 11 --json
python3 -B -m engine sample --linked | python3 -B -m engine plan --details
```

| 合成路径 | 首段已付 A、B | 再买 C 的信号 | 全查询返回 | 花费 |
|---|---|---|---|---:|
| 0 | $3/4,1/2$ | 不买 | A | 2 |
| 10 | $3/4,2/3$ | 读出 0 | B | 3 |
| 11 | $3/4,2/3$ | 读出 1 | A | 3 |

A 的净收益在两个环境下均为 $1/2$。B 的先验平均净收益都是 $1/3$，第二种读出却会让两列的净收益分别变成 $1,-1/3$。此时付费辨别环境能改变最佳返回。禁用 S4 后重解，起点效用从 $5/8$ 降至 $1/2$。信号无直接资格，C 仍是未决。每波的 `before.held` 只包含已结束段留下的候补。`before.branches` 给不同回执下的下一步或全局返回。`provisional_after` 是当前段的暂列项，最终以冻结身份为准。

`linked-v1` 沿用 `serial-v1` 的分段字段，新增 `labels` 对齐每段的模型列。`independence` 必须指出给定该列时各段独立与所有硬行能组合的依据。`order=fixed` 固定次序，`order=free` 允许选择下一个未访问段，不回访也不跨段合批。可有部分覆盖和全查询 LIMIT。`target` 用 `weighted` 或 `worst`，指定优先级、随机化许可，按需附加 `floor` 或 `epsilon`。费用在目标向量中取负，实付金额始终取正。省略 `bins` 计算精确候补分，正整数让候补的条件阳性率向下量化。量化不会改变请求与账单，收益界和搜索范围见 [T112](05-optimizer/linked.md)。派发采用第 5 节的票据。

## 7　只有成组统计时如何运行

```bash
python3 -B -m engine sample --calibrated | python3 -B -m engine plan --details
python3 -B -m engine demo calibrated --path 0 --resolve
python3 -B -m engine demo calibrated --path 2
python3 -B -m engine demo calibrated --path 3 --json
```

沿用 `finite-v1`，不填 `hypotheses`。`target.risk=certified-cost` 指定在参考档、全覆盖与可承担的期望损失 `epsilon` 下，最小化期望费用的保守证书。显式给 `randomize`、`stationary`。需要逐项参考有效性保证，且同一项的参考位在不同批宽、全验和门后单验时一致。`calibration.fixed` 同时覆盖抽样设计、候选门、名额、目标费率和回退分批程序的预登记。可选 `target.calibration` 给预先登记的校准来源、协议、名额、风险、精度、各门的关组、全验、见证位置频数与截断漏失和。具体字段和不宜外推的情形见 [T115](05-optimizer/certified.md)。

不提供汇总时只剩范围界，可退到分批参考全查。存在汇总时要核对样本单位与迁移偏差。`--details` 展示各可用段的费用、损失上界和最坏支出。`mean_cost_upper` 是目标规律下的均费上界，`reserve` 是派发时逐路径必备的额度，`spent` 才是本次账单。

## 8　两个组的展开可能相关时

```bash
python3 -B -m engine sample --conditional | python3 -B -m engine plan --details
python3 -B -m engine demo conditional --path 0 --resolve
python3 -B -m engine demo conditional --path 1
python3 -B -m engine demo conditional --path 3 --json
```

仍用 `certified-cost`，显式指定 `target.feedback=true` 后增加相邻两段的条件切换，默认关闭。两段顺序、门和触发价位都由程序选。用 `--resolve` 在同一执行额下重新求解关闭切换的方案。`tickets[].triggers` 给出回退费用切点、触发概率下界和最坏均费对应的概率。看 `trigger/` 与 `bypass/` 可区分第二段实际走了哪条路线。允许第一组读出与第二组潜在费用相关。界的适用范围、同名额下可变的风险支出和反例见 [T116](04-applicability/trigger.md)。

## 9　从另一台主机带来的汇总如何复用

在来源主机按[登记清单](03-uncertainty/export.md)准备获准的配对记录。`python3 -B -m engine.calibration_export < registered.jsonl > query.json` 成功后，只转交已经填入计数的公开查询。若冻结协议允许 S2 概率和舍入误差，在 `device.choice_error` 明写上限，默认严格等于 1。用 `python3 -B -m engine plan query.json --details` 读取。下列命令使用等价的合成计数。

```bash
python3 -B -m engine sample --pooled | python3 -B -m engine plan --details
```

该例在 `target.calibration` 用 `cohorts` 替代 `histograms` 与固定的 `k`。每个来源类别只提供门类型、门限、采样根据、配对计数与适用目标。每项 `targets` 含物理键、原序成员和三元组分布的总变差上界 `tv`，这个转移条件需要外部保证。`cells` 逐项记录 `branch,positives,confirmed,frequency`。按原序从 0 编号的整数标单验，另有 `closed` 和 `full`。同一份计数可换真实报价、预算和 `query.k`，见[核验表与迁移前提](03-uncertainty/cohorts.md)。

## 10　固定价表的长查询

当 `planning.static_execution=true` 时，`python3 -B -m engine run query.json` 自动用 [T119](06-runtime/static.md) 在首次派发前复核整条路线，再按已付回执更新剩余预留。握手和默认轨迹格式不变。在 `finite-v1` 中，合格的 `certified-cost`、`direct-regret` 和 `menu-regret` 路线可以走这条路径。后两种需要抽签后批序固定，仅依已满名额提前停。是否适用以报告为准。

把命令改为 `python3 -B -m engine run query.json --compact` 可省略每波完整暂列和欠验快照。此时 `execution.trace_mode=compact`，`provisional_after` 与 `owed_after` 为 `null`，`remaining_checks` 保留核验欠数。动作、成员、门、实付、已接受读出和最终冻结仍可对账。没有回执时继续保持实付未知。其他可执行方法会在派发前拒绝此选项。

Python 中先查 `report.can_stream`，再调用 `report.execute_static(observe, randbelow=draw, compact=True)`。`report.execute` 保留通用执行用于逐波对照。独立的合成长例可用 `python3 -B -m acceptance.stream_scale --time` 运行。

## 11　怎样判断还缺哪一条信息

```bash
python3 -B -m engine demo drift --resolve
python3 -B -m engine sample --conflict | python3 -B -m engine plan --details --advice-steps 5
python3 -B -m engine sample --conflict | python3 -B -m engine plan --advice-steps 5 --advice-for feasible
```

冷启动例列出逐模型最优首波以及各自策略的交叉得分。`conflict.joint_test` 使用完整求解结果。同一个首波可能对应不同后续，多个不同首波也可能都有共同的并列最优替代。两条示例本身不能证明信息不足。

三方向例只有 2 个共池单位。直查花 2，信号花 1。`--advice-steps N` 在已有完整的有限 `common` 结论上单独诊断，最多尝试 $N$ 次组扩展，可加 `--advice-cpu-ms` 限制额外搜索。`--advice-for optimal` 是默认，表示要达到全部逐模型最优水平，本例需要三个无误差标签，固定长两位。`feasible` 只检查原始硬约束和质量承诺，本例没有额外质量底线，单一标签即可。尝试把 `query.budget.pools[0][1]` 调到 3，并分别采用 `["utility"]` 与 `["utility","cost"]`，付费信号对两个目标有不同作用，见 [T120](04-applicability/advice.md)。

`advice.lower,upper` 是所需标签数的界，`bits` 是对应固定长位数界，`groups` 是上界的条件见证。Python 入口 `engine.advice.diagnose(report, steps=N, purpose="optimal")` 的每组含 `profiles` 和条件 `decision`。只有事前可靠的外部分类才可使用对应决策。命令行的诊断不会接收真实行号、推断分组归属或改变原报告的 `ready`。购买信号要走带账单的计划。

**看清搜索范围。** `languages` 列出物理语言、禁用原语、禁用键和同批顺序限制。`FULL` 仅指该语言。`initial.ready_keys` 按设备依赖列就绪键，`ready_after_exclusions` 进一步去掉显式禁用项，`modeled_waves` 是已建立回执分支的具体波。三者均不能代替整条路线的硬履约检查。`protect` 显示待保护基线。规划时档数、额度与 `work` 一并核对。`TEMPLATE_LIMIT` 表示受保护基线尚未检查，`STATE_LIMIT`、`OFFER_LIMIT` 与 `CALL_LIMIT` 标出有限搜索中已用到的限额。查看 `reason` 可区分未查、被拒和明确缺项。

## 12　没有先验，菜单中还有其他请求

```bash
python3 -B -m engine sample --mixed | python3 -B -m engine plan --details
```

[混批例](04-applicability/menu-regret.md) 仅要求尽力执行。两个可返回的参考 S0 单发各花 4，同发每项花 2，预算 3。S4 没有保证能揭示方向，却能和任一个 S0 合波只花 3。`search.screen.first_gap=[1,2,2,1]` 表示一项参考和一项辅助混批的折扣上界 2 大于辅助费下界 1。程序保留 S4 并核算真实批价。`padding` 列出额外请求身份。允许私有随机，最坏命中遗憾 $1/2$。

目标 `risk=menu-regret` 显式声明参考判决和失败事前固定 `fixed_outcomes=true`，物理键至多各用一次。`binary_family=true` 另外保证对抗集合含每个完全有效位布局至少一个无泄露、辅助反馈也确定的完整世界点质量，不能从一份快照推定。置为 `false` 保留执行上界，下界取零。`feedback` 默认允许按已付回执调度，`randomize` 必须给出。比较者知道布局，仍须在同一菜单和预算里购买直接确认。`screen.universal_count` 是任意这些人数可买的见证，`maximum_count` 是可能尝试人数的上界。`zero_scope` 表示在哪个比较范围内遗憾为零。详见 [T122](05-optimizer/padding.md)。

## 13　先查一项再决定是否混批

```bash
python3 -B -m engine demo batch --seed 1 --path 0 --resolve
python3 -B -m engine demo batch --seed 1 --path 4 --resolve
python3 -B -m engine sample --batch | python3 -B -m engine plan --details
```

第 1 号便宜项先付 1，未中则余下两项逐一单发，命中则将贵项与 S4 合发。合成例在同一知情比较者下的私有静态最坏遗憾是 $4/5$，反馈策略为 $3/4$。[T123](05-optimizer/mixed-game.md) 给出完整最优区间。`search.mixed_game` 展示价格分组数、图规模、初始界、私有票数和是否采用该路线。无额外先验。均匀重排只作用在同价的参考身份。
