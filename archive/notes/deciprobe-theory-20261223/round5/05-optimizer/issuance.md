# T100　把冻结报告与发证目标分开执行

[05 优化器](README.md) · [06 执行器](../engine/running.py) · [联合接口](issuance.py) · [核验](issuance_check.py)

这是 [T90 单次检查点规划](../../round4/review.md) 在 [T97 已付历史图](prefixes.md) 上的实现衔接。沿用 [T75 审计保证](../../round4/certification.md) 和 [T95 物理执行](../02-plans/programs.md)，不增加独立统计定理。

| 用户要求 | 调用 | 需要的预先信息 |
|---|---|---|
| 查询结束后按证据报告 | `report(board, outcome, terms, sizes, ...)` | 已冻结 T95 结果、允许追加抽审的身份、协议、费用与抽样设计。无需候选联合规律 |
| 从起点承诺发证率，满足后尽量省费 | `solve(graph, terms, goal, law=law)`，随后 `plan.execute(...)` | 另需执行与审计的联合假设、各模型下限及成本目标 |
| 直接最大化发证率或达标且发证率 | `solve(..., objective="issued")` 或 `objective="valid"` | 同上。所有给定下限继续生效 |

## 1. 可以承诺的量

给定已冻结的返回集，令 $G$ 表示相对同一参考协议的真实结果集遗憾不超过 $\epsilon$，$C$ 表示审计状态为 `CERTIFIED`。在每个输入模型中分别计算

$$
u=\mathbb E[\text{终局效用}],\quad s=P(C),\quad v=P(C\cap G),\quad c=\mathbb E[\text{计入目标的总费用}].
$$

`Goal(weights, utility, issued, valid, randomize, mandatory=False)` 沿用 T90。三个门限元组分别约束 $u,s,v$，每个元组为空或为每个模型提供一条下限。`weights` 为归一化模型权重或 `"worst"`。加权时优化加权均值，最坏时成本取最大、概率取最小。`randomize` 仅许可在起点抽取完整条件程序。`mandatory=True` 要求每条硬支持行、每种审计抽样都发证，包括所有模型权重均为零的行。它比要求各模型 $s=1$ 更强。

默认 `objective="cost"` 最小化成本，成本只加 `Budget.minimize` 指定的同单位账户。若要一起计算执行与审计，请显式列入 `("exec", "audit")`。另外两种模式直接最大化各自概率，同分时不保证最省费。所有模式均检查独立上限、共池、预留与覆盖。发证本身允许统计误差，误发概率受审计设计的 $\delta$ 控制。不能将 $1-\delta$ 解释成发证后真实达标的条件概率。规划中的 $v$ 也不能替代一次真实审计。

## 2. 支持范围与输入

- `Graph` 提供全部允许的执行前缀、波反馈、费用、终止资格和潜在真值。每行是一种联合情形，不能把单项边际随意相乘补齐。要求与 T90 相同的参考阈值取等为正，参考直查键在所有节点保持固定。普通执行可含 S1 等条件波，已付状态仍由 T95 更新。
- `Terms(ids, fees, epsilon, delta, complete=True)` 单独声明额外购买权限，`fees` 依次是返回层和未返回层的固定单价。只允许额外购买已公开、无付费前置依赖、无排斥关系的同协议参考直查。执行阶段的动作屏蔽和审计阶段的购买授权分别给定。禁止审计新增购买时传空 `ids`，仍能免费复用已付有效参考。失败项保持未决，已经尝试的参考项不能重新抽审。未授权项进入最坏界。
- `Law(graph.model.catalog, protocol, version, terms.ids, rows)` 与本次假设表、参考协议、物理版本和审计身份顺序绑定。每行按 `terms.ids` 提供潜在参考位或 `None`，后者表示该次读取会失败且照价收费。要求结果不依赖波形、路径或抽样位置。实现核对行数、有效位、保证成功标记和所有已建模参考尝试。潜在结果与其他反馈的联合对应关系仍是调用者需要担保的统计输入。它来自获准的假设，不能从当前执行后端预读。未获保证时保留冻结后报告，不能签发事前概率承诺。
- 完整的 `graph.grow(states=None)` 只穷尽声明语言。若仅收集了部分前缀，或有明确 `UNOBSERVED` 动作，默认拒绝。显式 `restricted=True` 时仅比较已安装的边及其各合法停止决策。`plan.scope` 保留语言名、展开状态与缺失键。此时 `OPTIMAL`、`HARD_INFEASIBLE`、`CERTIFICATE_CONFLICT`、`PROMISE_CONFLICT` 均限于该子图，不能推及未搜部分。三种冲突分别表示无法满足执行硬约束、硬性发证要求或均值门限，不提供派发程序。

## 3. 从图到执行

`issuance.solve` 把图的节点、支持行和条件分支接给 `review.Planner._menu`。在每个合法终点，遍历有资格的返回子集和两层样本量。已有证据能确定达标或违规时不再付费。其他情况只允许不抽或预设一次累计检查点。按 T90 的分层无放回计数计算每个硬支持行的发证概率。审计结果不进入任何冻结前分支。

每个候选保留逐模型 $(u,s,v,-c)$ 坐标。续策组合按同一公开回执划分，权重为各假设行的原始质量。支配裁剪对上述三种目标均安全，因为所有受约束或优化的坐标只会因逐项增加而改善。最后调用 T90 的 `_best`，以 $-c,s,v$ 中的目标块作为待最大化坐标，其余门限不变。若允许随机化，则在完整硬可行程序间解同一个有限线性问题。`plan.score` 以原方向报告目标值，`plan.cost` 给出所选策略对应的加权或最坏费用，`utility, issued, valid, prices` 给出逐模型预测。

`plan.parts` 中的每项为概率和可读公开帧的 `Program`。取出一个程序单独运行不会自动兑现混合承诺和审计安排。使用 `plan.execute(observe, review=..., randbelow=...)` 或 `dispatch(plan, observe, ...)` 才执行被选中的整套方案。完整方案绑定本进程原始规划结果，复制后改写字段的对象不能派发。这里未实现带发证承诺的中途换策，也不支持任意跨进程恢复。

**预留。** 设预算已有审计保留额 $H$。在终点检查整份审计费用 $a$，并为每个包含审计账户的预算行再计 $\max(0,a-H)$，其他行记零。对波行动和预算行 $j$，递推

$$
R_j(h)=\max_z\left\{\operatorname{charge}_j(z)+R_j(hz)\right\}.
$$

T95 已在各行预留 $H$ 的适用份额，所以共池实际保护的是同一路径冻结前费用加 $\max(H,a)$。这一数值不超过行上限，因为冻结前路径保持 $H$，且终点检查了实付加 $a$。不能把不同回执分支上的执行最高费和审计最高费直接相加。首波另按后端硬报价检查，派发后按实付结算。

**执行。** 冻结前直接进入 `engine.running._play`，接受 `Ticket → Receipt` 后端。逐波约束支持、公共历史、原生读出与账目。仅当 T95 冻结快照与所选叶相等时才启用其唯一审计账户。此时 `review(ticket)` 收到 `AuditTicket`，包含作用域、版本、同协议请求、抽样次序、所属层、预留额及冻结快照，返回 `AuditReceipt(ticket, bit_or_None, fee)`。进程内适配器应回传原票据对象。`randbelow(n)` 必须每次在已有历史条件下均匀、独立地取 $0,\dots,n-1$，包括策略抽签和冻结后的样本抽取。

抽审沿用 `Outcome.audit`，计划模式另将全部已付抽审位与该叶的联合支持求交。费用、票据或支持不符时停止，作废报告，保留本次可识别的实付与原始回执。已建模 `None` 是收费失败，按未决处理。账单无法识别时总额为 `None`。`result.outcome` 是冻结前 T95 轨迹与不可更改的结果，`result.report` 为独立审计结论，`result.records` 为抽审票据记录，`result.spent` 为合计账单。冻结后报告模式没有模型支持表，只检查协议、资格、计费与证书。两种入口共用唯一审计账户，不能看过结论后重抽。

## 4. 合成例与独立核验

在 `round5/` 下可运行下例。示例构造器只使用合成假设，真实回执另由测试后端按票提供。此例的确定性策略只抽唯一一项，随机数函数只能遇到 $n=1$。

```python
from fractions import Fraction as F
from engine.issuance import Goal, Law, Terms, report, solve
from engine.issuance_check import _buy, _one, _one_backend
from engine.plans import fixed
from engine.running import run

g = _one()
t = Terms((0,), (1, 1), 0, 0, True)
law = Law(g.model.catalog, g.board.contract.protocol, g.board.version, t.ids, ((0,), (1,)))
goal = Goal("worst", (F(3, 5),), (F(4, 5),), (), False)
p = solve(g, t, goal, law=law)
assert (p.cost, p.issued) == (2, (F(4, 5),))
x = p.execute(_one_backend(0), review=_buy((0,)), randbelow=lambda n: 0)
assert x.status == "VIOLATED" and x.outcome.final.returned == (0,)

# 另一次独立查询先执行固定程序，冻结后才委托报告。
f = run(g.board, fixed(0, (0,)), _one_backend(0), auditable=t.ids)
y = report(g.board, f, t, (1, 0), review=_buy((0,)), randbelow=lambda n: 0)
assert y.status == "VIOLATED" and y.outcome.final == f.final
```

**单项切换。** 必须直查一项，$K=1$，命中、误返、漏返权重均为 1。低档恒报阳性，费 1，参考为阳性的概率 $4/5$。参考档费 4，共池 4，审计另限 1，抽查一项费 1。$\epsilon=\delta=0$，最低效用 $3/5$。独立枚举得到三种非支配的发证率与成本组合。

| 策略 | 发证率 | 总成本 |
|---|---:|---:|
| 低档后停止 | 0 | 1 |
| 低档后冻结，再审一项 | $4/5$ | 2 |
| 直接参考档，复用结果 | 1 | 4 |

当最低发证率为 $9/10$ 时，纯策略切到参考档，允许随机化则后两种各半，期望费 3。直接最大化发证率也选参考档。若禁止追加购买，即使门限降到 $4/5$ 也需参考档。单独做冻结后报告若查出低档误返，结果保持原样。脚本枚举上述三点的费用下包络，并逐一回放策略票据和真值。

**条件审计。** 两项逻辑全覆盖、$K=1$。S1 费 1，开组概率 $1/4$，开后需付 4 直查两项。闭组时两项均阴，冻结后按风险 $1/2$ 均匀抽查一项，费 1。要求硬性发证。全路径共池上限为 5，禁用 S1 的最优成本为 4，允许时为 $3/4\cdot 2+1/4\cdot5=11/4$。脚本逐分支检查 T95 的欠账、冻结、票据和收费，首波共池预留为 5。

**发证与真达标。** 三项均未返回，只能抽两项，$\epsilon=0,\delta=1/3$。总体全阴和恰一阳时，分别有 6 条与 2 条有序抽样路径在全部 6 条中获证。一阳情况下获得的都是误证。两模型的全阴权重分别为 $1/2$ 与 $1/4$，故发证率为 $(2/3,1/2)$，真达标且发证率为 $(1/2,1/4)$。两种概率分别作目标时均核对加权与最坏情形。

**复杂度与限制。** 含 $m$ 个有资格身份的终点最多枚举 $\sum_{j=0}^{\min(K,m)}\binom mj$ 个答案。每个答案最多尝试 $(N_0+1)(N_1+1)$ 组配额，$N_i$ 为两层可抽数。每种配额按 T90 枚举不利和失败计数并调用 T75 精确反演。条件续策的前沿乘积、图大小和精确有理数求解均可能很大。转换另按所选策略的全部节点及支持遍历，显式历史键的哈希随历史长度增长。图规模受限不等于后续前沿计算受限。当前只支持小型有限图、一次预定检查点和层内同价，未声明大型问题或任意自适应审计算法的最优性。

本目录运行 `python3 -B issuance_check.py`。检查还包括失败尝试不可重买、零质量必防行、混合票、截断图、额外购买上限、重复审计、异常收费与单项合法而组合不可能的审计回执。未访问真实请求包。

```text
one item pure, randomized 1,2,2,4,4 1,5/4,2,3,4 T95 paths 28
post-freeze VIOLATED frozen (0,) audit 1 hold charged once
mandatory gate 11/4 no gate 4 shared reserve 5
audit wins per six draws 6 2 issued 2/3 1/2 valid 1/2 1/4
zero-mass failure UNRESOLVED joint contradiction UNSUPPORTED_AUDIT_TRAJECTORY charged 2
```

## 事前表的核对时机

[绑定](../01-contract/compile_query.py) 先从声明的 `Hypotheses` 中核对当前已公开、已给出潜在读出的每个参考请求。只核对假设，不访问设备。成功的二值判定必须与同一布局吻合。随后 [check_inputs](issuance.py) 在生成任何候选前将同键的明确失败或二值结果与审计表逐行匹配。不能因为执行账户不够购买该键，或本次图展开数为零，跳过这个一致性条件。缺键仍然表示未知。依赖动态回执的 `Model` 继续在各到达前缀核对。该核验不能替代明示的支持保证。

[JSON 核验](../acceptance/wire_check.py) 交叉了两个执行额度和三档展开上限，同一请求的失败冲突、参考位冲突和非法读出共 18 次均在派发前停止。
