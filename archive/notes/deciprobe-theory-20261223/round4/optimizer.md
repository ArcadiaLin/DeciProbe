# T92.2　把查询契约和可见环境编译成一项物理选择

[统一入口](optimizer.py) · [端到端核验](optimizer_check.py) · [连续规律的判别](hull.md) · [机制适用矩阵](applicability.md) · [现实缺口](grounding.md) · [估值所需信息](moments-needed.md) · [选择所需信息](decision-rank.md)

**接口的承诺。** 在给定的物理语言中，交付一份可以逐波执行的条件计划，或者明确它为什么还不存在、尚未找到或尚不能选择。下文给出相对于已声明输入的保证。设备能否履行报价、假设表是否涵盖现实、是否可以取用所列统计，分别由物理适配、统计构建和信息授权保证。控制器不能用运行时真值替调用者作这些声明。

## 1. 谁填写哪些输入

| 来源 | 入口 | 语义和必须保留的事实 |
|---|---|---|
| 查询契约 | [Query、Budget、Count](physical.py) | 名额、覆盖合取、证据资格、效用、账户、同单位池、不可逆调优释放、冻结前审计预留。`min_tier` 影响返回资格，`Count("direct",n)` 统计已有个体判决，二者不能相互替代 |
| 优化准则 | `Demand(priorities, risk, randomize, prior=(), floor=None, epsilon=None)` | 按给定顺序先优化前一级，再在所有前级最优者中比较下一级。`utility` 取终局效用，`cost` 最大化所选账户费用的负数，`coverage` 取逻辑处置数。硬预算和覆盖下限与这些均值目标同时生效 |
| 更细承诺 | [Intent](runtime.py) 与 [Row](decide.py) | 可并列多行取最小余量、加多条保护或目标，例如相对每个给定基线的效用不降、限制首波结构使用率。成本和质量的单位不自动换算。任意设定异单位同级最小余量需要外部给出可比尺度 |
| DM 能力和可见性 | `Domain`、档位、`Family`、`admit`、`extra`、`anchors`、`permit` | 冻结域和协议。按 [T81](pipeline.md) 的有序成员、共享侧、依赖与互斥生成，按 [T89](catalogue.md) 搜索宽度与允许的门控。`staircase=True` 声明静态掩码许可向上封闭，且允许用自愿重查模拟额外强制展开 |
| 执行能力 | `Device(ref, width, price, shape, threshold, complete=True)` | 设备支持哪些波，整波价格怎样依赖实际反馈和设备模式。完整性声明须包括失败、硬零质量分支、回退和按波报价。私有设备状态若参与选择，需要先给它可见的反馈或纳入物理状态 |
| 语义不确定性 | `hypotheses(registry)` 和可选的 `summaries` | 每行描述一种可能的参考位、潜在读出和计费模式。模型列是在执行前许可的联合假设。调用者应给出版本与证据来源。不得读取实际未派发结果生成这些行 |
| 可选的外部方案和限制 | `baselines, calls, expansions, projection` | 有标号基线只读取付费历史。工作上限是标量求解次数和状态展开次数。已遗漏的机制要参加上界比较，必须有 [T80](omissions.md) 的投影保证 |
| 执行与复核 | `decision.execute(observe=..., randbelow=...)` | 只向后端发出当前波。选择私有随机路线时使用独立均匀整数。T66 可接入已付历史后缀建议。只有冻结后才允许使用单独的审计账户 |

`Demand.floor` 与 `epsilon` 分别表示期望效用下限和相对同一名额下理想参考的期望效用损失上限。这里 $\epsilon$ 用效用单位。相对真实可部署基线要用 [T86](portfolio.md) 在相同账户和资格下先计算基线向量，再用 `Intent` 加承诺。`baselines` 只是搜索种子。需要冻结时发证的查询转 [T90](review.md)，不能由 `Budget.hold` 或 `Demand.epsilon` 自动推出发证率。

## 2. 一个可直接运行的例子

在本目录用 `python3 -B` 执行。已知两位置恰一阳，事前不掌握其分布。对一个许可的假想设备，信息动作能指出阳性位置但不能签发资格，费 1，参考判断费 2。花费预算限制为 3。只返参考确认的阳性。

```python
from generate import Domain
from optimizer import Demand, choose, prepare
from physical import Bill, Budget, Device, Feedback, Query, Request, World

def hypotheses(registry):
    for j, y in enumerate(((1, 0), (0, 1))):
        signals = {a.key: (j,) if a.kind == "S4" else (y[a.ids[0]],)
                   for a in registry.requests}
        yield World((), y, signals)

domain = Domain("toy-v1", "filter", (("a",), ("b",)))
q = Query(Budget(Bill(exec=3)), k=1, min_score=1, fn=0)
dev = Device(0, price=lambda batch, z, mode:
             Bill(exec=1 if batch[0].kind == "S4" else 2), complete=True)
problem = prepare(domain, q, dev, (0,), (), admit=lambda a: "AVAILABLE",
                  extra=(Request("rank", "S4", (0, 1)),),
                  hypotheses=hypotheses, summaries=())
decision = choose(problem, Demand(("utility",), "hull", True))
assert decision.status == "COMMON_OPTIMUM"

# 此时才创建一次合成执行。策略只能通过已发请求获得读出。
def observe(wave):
    key, = wave.keys
    if key == "rank":
        return Feedback(((1,),), Bill(exec=1))
    return Feedback(((int(key == "S0.0.1"),),), Bill(exec=2))

from secrets import randbelow
receipt = decision.execute(observe=observe, randbelow=randbelow)
print(decision.scope, decision.status, receipt.final.returned, receipt.spent.exec)
```

```text
DECLARED COMMON_OPTIMUM (1,) 3
```

**示例假设信号完全正确。** 若只能知道单次输入长度和平均准确度，需要放入更多可能行，不能假造这个信息动作。例中只假设两种物理情形。取 `World((),...)` 与 `summaries=()` 表示所有行布局的任意分布都容许。没有指定每行等概率。

将预算降至 2，信号挤掉唯一的确认机会，位置分布未知，两种极端统计规律下需要相反首步。此时即使允许起点抽签也没有共同最优者。若用户明确接受最大化最坏期望，纯策略的最坏值为 0，抽签各查一侧一半保证 $1/2$，且两边命中概率和不超过 1，故不能更高。若增加统计约束 `summaries=(((1,0), F(2,3), F(3,4)),)`，其中 `F` 为 `fractions.Fraction`，所有相容规律下都应查第一项。实际上只要能保证第一项概率至少 $1/2$，已足以选择这一共同首步。若相容范围严格跨过 $1/2$ 则不行。这就是该决策所需的统计边界。

在原预算 3 下，先买信号取得 TP 为 1。若同时要求在 TP 最大者中期望费最小，两极端模型各自能以 2 达到 1，但同一方案无法分别在二者都以 2 达到 1。**只增加一个次级偏好即可改变共同最优性。** 此时能共同命中仍然有用，是否值得多花 1 改由用户的取舍决定。

## 3. 从统计摘要到动作

先按公开结构枚举模板命令 `widths`，再调用 `hypotheses`，最后用 `bind` 生成门控单元和合法波。`admit` 只判断公开可注册性。若某组在购买特征后才知道成员，必须在注册时保留所有可能版本以及相应解锁条件，或由等价生成器延后生成。任何付费前提不得在此处分支读取本次结果。

有概率的输入中，设第 $h$ 列为一个完整候选规律。无概率时用每个已声明硬行为一个可能的点质量。线性区间 `summaries` 的每个三元组为系数向量、下限、上限，其中系数在**输入列** 上定义，无概率时在输入行上定义。用 [T64](../round3/moments.py) 计算

$$
\mathcal P=\{\mu\ge0:\mathbf1^\top\mu=1,\quad
              \ell_j\le a_j^\top\mu\le u_j\quad\forall j\}.
$$

把 $\mathcal P$ 的各顶点作为新的列，原始硬行一条不删。对给定策略，其效用、实付成本、覆盖、首次使用和质量余量在 $\mu$ 上都仿射。禁止将任意条件率不加分母约束直接当作线性矩。若无概率的行表没有明确的不确定集合，或没有硬支持，准备阶段报 `Missing`。声明相互矛盾的矩时抛 `ValueError`，不把空的不确定集合解释为每条承诺都可满足。

| `risk` | 比较问题 | 可证范围 |
|---|---|---|
| `weighted` | 明确给出一组权重，分别按该规律计算承诺和目标 | 权重依次对应编译后的列。有摘要时看 `Prepared.vertices` 核对顺序，不能沿用原列顺序 |
| `worst` | 全部列同时满足承诺，逐级最大化本级各列最小值 | 对所有允许的凸组合精确。成本目标在最坏列最小化期望费用。硬上限始终按所有必防路径 |
| `common` | 对每个列出的模型，比较者只需满足该模型的均值承诺。检查有无方案同时达到各自最优 | 只比较已列的有限模型。若 `prepare` 收到连续集合的摘要，须使用 `hull`，避免漏查内部模型 |
| `hull` | 每个相容凸组合都要能共用最优方案 | 支持零条或一条随规律变化的仿射质量承诺和多个字典序目标。先做顶点检查，再按需要启用 [T92.1](hull.md) |

`summaries=None` 保留输入的有限模型列。`summaries=()` 明确声明整个单纯形。两者在用户指定最坏期望时可以得出同一结论，在共同最优问题上可能不同。手写 `Intent` 直接对已编译各列的指定行求解，不会替调用者把这些行解释成任意非线性风险或已知规律最优的参照。

## 4. 合成定理和选择的边界

**T92.2。** 固定 [T66](language.md) 的有限观测协议、真正完整的硬支持和收费、符合信息约束的假设列、公开结构模板和上述契约。假设各静态准入、报价与依赖声明正确，门控监管只读 T89 所述的扩展掩码，且在删除较强门时，[T67.5](dominance.md) 的自愿重查模拟成立。对 `prepare` 产生的空间，或直接给出的 T66、[T87](mosaic.md) 原生空间，在不限规划工作量的精确模式下有以下保证。

1. 对指定 `weighted`、`worst` 或直接指定的 T74 行问题，有解时 `choose` 返回字典序最优条件策略。这包括对已付后缀的分流、继续买信号、提前停止、同批的联合决策和名额替换。没有硬可行路线与有硬路线但承诺不可达可分别判明。
2. 对 `common` 和 `hull`，若能达到每种可能情况单独选择时的最优值，返回一个达到它们的策略。若不能，区分已经无法共同达标与仍可达标但必须另作取舍。不替用户决定最坏期望准则或把每个环境的最优执行结果拼起来。
3. 若要比较省略机制，第一、二项默认只在已建模的子语言内成立。对用户显式声明了 T80 物理投影的单级目标，可得到扩充语言的上下界和闭合判据。

**证明。** 模板生成只读取冻结描述。T89 在所有合法批次和硬反馈上，将连续门控的每个行为归入有限代表。在声明许可向上封闭且允许自愿核验时，较少强制核验的门能按相同反馈保留原目标。不能由此关掉原本必须发的直接判决。T66 在代表空间内按可见历史归纳给出完整策略树，强基线若符合逐波翻译条件也在其中。每次更新付费历史，相容集合由所有与该历史一致的假设行组成，零概率硬行仍然存在，只要有相容分支无法履约，就不能派发该动作。

T73 标量递推和 T77 的确定性前沿保留所需的最大值。T74 在允许抽签时通过有限列生成与自适应惩罚求同一可行凸包上的最优点。若 [T91](compiler.md) 认证了统计分解、物理交换和价格等价，改用 T87 和 [T88](mosaic-pure.md) 仍有相同的可达坐标。回译到原始身份后，再按源问题重算每条获选策略。有限可达集合及目标的线性结构保证第一项。用户注册带身份历史的外部策略时，原入口保留 T66 逐个核验。直接提供 T87 实例只接受同一实例的已认证方案。

[T84](common.md) 将各环境最优水平同时列为承诺，求交判定第二项的有限情形。凸包情形中，若无均值承诺，则各生成点的字典非正差在任意凸组合上仍字典非正。首目标最大化效用、质量线也限制同一效用时，各生成点上不可行的对手同样严格输在首级，所以仍成立。其余情形在顶点共优之后，还要检查单个成分及两成分混合。T92.1 给出必要充分性，任何反例否决所有顶点共优者。第三项由已知策略可执行和首次接触遗漏机制的理想信息模拟给出。证毕。

**条件的含义。** 第一项要求足以比较所有可行策略的联合假设。若不知道套用哪个统计模型，但有完整硬行和明确的可能分布集合，第二项可能已经足够。不存在共优者也不等于当前可见证据完全无用。`proof.feasible` 可能有达标见证，用户仍可另选风险口径。确定无共同最优的反例只说明原信息和比较要求不足，不保证加买一个信号便能达到全信息最优。信号的价格、读出、差错、反馈时机和它带来的解锁机会都应一起重新进入物理空间。

## 5. 执行时读取哪些字段

先看 `Decision.scope`，再看 `status`，最后看是否有 `plan`。最外层的 `status` 代表已经完成的检验，内部 `proof.status` 有时只对应先做的顶点问题。

| 字段或状态 | 可据此做什么 |
|---|---|
| `DECLARED` | 只针对声明的原语、模板、形状和观测语言。既不包含未注册的设想，也未保证支持与真实服务一致 |
| `KNOWN_ONLY` | 至少一键因 `UNOBSERVED` 缺资料。`missing` 列出这些键。可用内解作为达标候选，不能把子语言的无解或最优外推。`menu.rejected` 还区分超窗、结构不合法、依赖和无可用门 |
| `PROJECTED` | 已有扩充语言投影。`CLOSED` 表示数值已闭合，`OPEN` 表示尚有缺口。只返回已知侧的真实计划 |
| `OPTIMAL` / `COMMON_OPTIMUM` | 可执行所选策略。前者看 `proof.fixed`，后者把所有已证最优值列入 `intent.promises`，保证严格后缀改策也不能破坏它们 |
| `FEASIBLE` | 可执行保底。看 `proof.fixed` 的已证前缀与下一层 `lower, upper`。按 `cost` 报告费用区间时要换号并交换两端 |
| `HARD_INFEASIBLE` | 已证明本范围硬可行集为空。不得由样本不够、保守收费上界过大或超时得出 |
| `PROMISE_CONFLICT`、`INDIVIDUAL_CONFLICT`、`JOINT_CONFLICT` | 分别为目标约束冲突、至少一个情况单独不达标、单独都可达标却不能统一承诺。受限计算下未区分个体时见 T84 的状态约定 |
| `NEED_PREFERENCE_OR_SIGNAL` | 共同达标与共同最优分离，`plan=None`。若凸包反例推翻顶点结论，可在 `interior` 查到相容权重和实际比较策略。`NO_COMMON_OPTIMUM` 单独表示已证不共优但还未判清能否共同达标 |
| `UNRESOLVED` / `UNRESOLVED_HULL` | 缺足够的计算证明。后者已在顶点找到了共同最优，尚未计算完整连续比较，保留内层诊断，不能据此按整族共优派发 |
| 实际收到支持外票据 | T66 留存票据并返回 `SUPPORT_FAILURE`，T87 抛出 `Missing` 附带订单和回执。两者均终止本证书。可预期的模型失败读出应当早已进入必防分支 |

`calls` 与 `expansions` 对一次选择内的主求解问题共享，包括共同最优诊断。T80 在这个入口先解已知侧，再把余量给外界，外界以起点可混合的更宽问题求上界。仅设置这两个限额不能限制请求枚举、假设表、顶点、基线复核、T91 编译与回译、单个状态内波数、线性主问题、整数位宽或墙钟。完整 T92.1 前沿不在这两个计数器内，有显式限额时不擅自运行该附加检查。需要硬 CPU 截断时，必须预先完成保底的验证，并为可中断求解、状态发布和运行时留独立资源。

`execute` 对原有标号问题及回译后的问题统一调用 [T81](pipeline.md)。`propose` 只能给已付历史下的完整候选后缀。普通替换维持每个目标行与承诺行。选择独立的统计容错 `guard` 会改为 [T76](transfer.md) 的风险保证，原证书只描述更换前的策略。原生 T87 接收的是分块订单，返回块内身份，须有到冻结域的映射。它支持原计划内的动态分流，不接收此额外改策回调或 T81 的冻结账户。

## 6. 端到端检查

`python3 -B optimizer.py` 产生前十一行演示输出。`python3 -B optimizer_check.py` 还在 30 个穷举可达向量上随机生成 80 组三份双优先级目标，固定种子 2401，允许并列最小余量、费用、覆盖、带符号触发率与硬承诺，直接求各组最优集合及交集。最后对 39 个分块问题逐身份展开，在指定行上检查每个压缩前沿点真实可达且互不支配，所有完整策略向量都被前沿覆盖。

第一例是包含四个成员的同一共享侧 Join，参考位独立且每项阳性率 $1/10$，零参考损失，S0、S1、S2 单发各花 1。合成 S2 完美区分全阴、单阳位置和多阳，单阳必须同档确认，多阳必须全验。宽度 4 时，单阳概率为 $4(1/10)(9/10)^3$，多阳概率为 $1-(9/10)^4-4(1/10)(9/10)^3$。所以期望费为 $1+P(单阳)+4P(多阳)=938/625$，最大费 5。逐项必覆盖时至少 4 个直接判决，额外分组不会省钱。逻辑覆盖降至预算 4 时，硬支持内所有成员都为阳的路径不允许额外判组。后一结论还用了组内无先前直查、直接证据不能凭空产生以及只在每一条都过线时才有零期望损失。所列现象不能当作现有 S2 的实测优势。

```text
join logical 5 S2.0.L.0.1.2.3 938/625 max 5
join direct 5 S0.0.0 4 max 4
join logical 4 S0.0.0 4 max 4
no solver calls FEASIBLE -4 UNRESOLVED
no frequencies NEED_PREFERENCE_OR_SIGNAL worst pure 0 mixed 1/2
paid signal COMMON_OPTIMUM cost tie-break NEED_PREFERENCE_OR_SIGNAL one moment COMMON_OPTIMUM
three conflicts JOINT_CONFLICT INDIVIDUAL_CONFLICT HARD_INFEASIBLE
omitted KNOWN_ONLY 1 OPEN 9/10 1
omitted KNOWN_ONLY 3 CLOSED 9/10 9/10
native lift T91 3/4 -3/2 blocks 25000 T87 319/400
vertex agreement reversed 8 law 1/2 gap 1/2
profiles 30 {'COMMON_OPTIMUM': 5, 'INDIVIDUAL_CONFLICT': 27, 'JOINT_CONFLICT': 2, 'NEED_PREFERENCE_OR_SIGNAL': 46}
labeled to block Pareto frontiers 39 retained 173
```
