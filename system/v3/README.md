# V3 · 从查询契约到可核对的模型调用

[Project overview](../../README.md) · [研究原则与验收](../../RESEARCH.md) · [原版 V2](../v2/README.md) · [测试](../../tests/v3/) · [合成输入](examples.py)

**[第二片的系统接口与短证明](SLICE2.md)** 将条件升级、同档核验后的跨档复核和共享复核上限接入同一分配器。[三题开发回放](../../experiments/v3_slice2.py) 分开核对加性菜单的联合可行性、程序的逐路径预留和冻结后的实际质量。

**[第一片的系统接口与短证明](SLICE1.md)** 记录通用契约编译、固定序最优排批、逐项与判组的块分配，以及两题六契约的[开发回放](../../experiments/v3_slice1.py)。当前四档分配器支持无名额上限的尽力提效和全覆盖达标省费。有限名额保留在小域求解器中。恰好或至少返回指定数量、一般质量线和其他保证方式尚未接入。

**早期原型范围。** [M0 的 Task](model.py) 对全覆盖只接受参考资格、无名额上限和零参考容限。[早期四档回放](../../experiments/v3_pilot.py) 固定为尽力执行、均衡效用、无名额上限，使用单分区。以下示例保留原有比较条件。

本页的 **M0 有限示例**采用固定候选域、单请求波、静态价格与离散联合分布。用同一套代码回答三个问题。多一笔预算应该用来扫新项还是复核？第一波结果何时值得改变计划？判组平均省费时，硬预算能否允许派发？

[四档排批与原组约简的配对回放](PILOT.md) 另接入真实模型回执与 v2 批宽曲面。它复用这里的完整程序选择规则和 V2 执行器，用可扩展的近似分配替代小域枚举。[开发回放结果](PILOT_RESULTS.md) 分开核算了换档、覆盖和判组收益。下文的命令与验收范围只描述 M0。

## 1　从一条决定开始

在仓库根目录用 Python 3.12+ 运行。示例只依赖标准库，不需要网络、本地数据、模型或 GPU。

```bash
python -m system.v3
mkdir -p outputs
python -m system.v3 --html > outputs/deciprobe-v3-demo.html
python -m system.v3 choice
python -m system.v3 choice --loss 5
python -m system.v3 choice --reference-only
python -m system.v3 choice --limit 2
```

打开 `outputs/deciprobe-v3-demo.html` 可在 12 种情形之间切换。页面只展示同一次运行产生的决策与账单，无需启动服务。命令行的 `vs current` 和 JSON 的 `objective_delta` 相对当前承诺计算，提效时是预计录取增量之差，省费时是预计节省的模拟 GPU 秒，正数表示改善。不可付计划的数字只供诊断。

第一波已付 1，低档直接判决给出 $p_x=0.7$。余额 2，刚好够一次参考调用。另一个候选 $y$ 只有先验 $p_y=0.5$，不能直接入选。两者独立。参考调用揭示对应目标位。录取最多 $K$ 项，允许空返。只有直接证据才能获得资格，有效参考判决优先于低档。

在相同目标和 $K$ 下，计划间比较可消去共同的漏报项。输出的 `gain` 是预计终局录取增量

$$
E[J] = E[(R_{\mathrm{TP}}+L_{\mathrm{FN}})\mathrm{TP} - L_{\mathrm{FP}}\mathrm{FP}].
$$

它不含共同的 $-L_{\mathrm{FN}}\min(K,M)$，其中 $M$ 是全域参考阳性数。因此可以比较同一契约下两条后续计划的差，不能把它当成完整效用或不同契约间的可比得分。取 $R_{\mathrm{TP}}=L_{\mathrm{FN}}=1$。

| 变更 | 现在停 | 复核 $x$ | 新查 $y$ | 解释 |
|---|---:|---:|---:|---|
| 默认一席，误报损失 1 | 1.10 | 1.40 | **1.55** | 查 $y$ 未中还能保留 $x$ |
| 误报损失 5 | 0 | **1.40** | 1.00 | 低档 $x$ 已无正录取价值 |
| 仅接受参考确认 | 0 | **1.40** | 1.00 | 低档 $x$ 没有资格 |
| 允许两席 | 1.10 | 1.40 | **2.10** | $y$ 命中时可同时保留 $x$ |

默认情况下 $x$ 的录取增量为 $2\times0.7-0.3=1.10$。查 $y$ 后的预计终值为 $0.5\times2+0.5\times1.10=1.55$。这些是对**未来结果**的模型期望。下方 `Paid requests` 只显示这一次实际走过的合成分支。

## 2　分开看硬条件、模型期望和基线保护

```bash
python -m system.v3 feedback
python -m system.v3 feedback --protect
python -m system.v3 feedback --miss
python -m system.v3 feedback --limit 1
python -m system.v3 --allowance 0 feedback
```

参考逐项费均为 1，总预算 2，默认两席。基线按 $x,y,z$ 顺序扫，满额或不可付即停。两种假设分布都有 $P(x)=0.5$、独立的 $P(y)=0.6$ 和 $P(z\mid x=0)=0.1$。首胜时 $P(z\mid x=1)$ 分别为 0.9 和 0.3。优化器知道两种分布及哪一种被指定为名义分布。它看不到当前未购买的回执。

| 首胜后的一席 | 名义分布下的预计终值 | 备选分布下的预计终值 |
|---|---:|---:|
| 沿基线查 $y$ | 3.20 | 3.20 |
| 改查 $z$ | 3.80 | 2.60 |
| 立即停 | 2.00 | 2.00 |

- `Nominal` 在满足硬要求和名义质量要求的计划中按名义期望选择。
- `Protected` 另要求每个声明分布下的条件期望都不低于**当前承诺**。缺少比较所需的统计时不准据此换策。这个约束只在声明模型内成立，单次结果可能变差。
- `Chosen` 根据该次查询选择的风险规则执行。默认按名义期望，`--protect` 启用保护。同值时保留原计划。`--allowance 0` 让系统继续执行原程序，不评估任何替代项。
- `Spent` 是该条路径从起点支付的模拟 GPU 秒。剩余费用估计从当前波界开始计算。`reserve` 是派发前必须持有的额度，下一波重算，不能把各波预留直接相加。

首败时两种规则都查 $y$。单席首胜后则直接停。在两席下按整个查询计算，条件改策相对基线的预期命中差分别是 $+0.15$ 和 $-0.15$，等于首胜概率乘以条件命中差。这里复用的是生产首波，无额外探测费。

**名额也会让同一候选换档。** [独立的 Join 测试](../../tests/v3/test_decisions.py) 固定两席，首波后余额始终是 2。比较低档扫 $b,c$（各费 1）与只用参考档查 $b$（费 2）。两项独立，概率分别为 0.70 和 0.55。下表给出扣除首波已确认收益后的条件期望。

| 首波回执 | 低档扫两项 | 参考档查一项 | 下一次派发 |
|---|---:|---:|---|
| 未命中，剩两席 | **1.75** | 1.40 | 低档 $b$ |
| 命中，剩一席 | 1.10 | **1.40** | 参考档 $b$ |

此例中两种计划费用相同。剩余名额改变了多查一项的价值，不需要给低档或参考档设置经验优先级。

## 3　约简必须付得起所有强制分支

```bash
python -m system.v3 coverage --budget 8
python -m system.v3 coverage --budget 10
python -m system.v3 coverage --budget 10 --open
python -m system.v3 coverage --budget 10 --direct
```

两项参考逐项判断各费 4。S1 存在性判断费 2。理想门控以 $1/4$ 的概率开组，开组后必须逐项核验。目标为覆盖全域、模型下相对参考零损失、最小化预计费用。完整性义务与模型质量分别核对。

| 契约 | S1 预计费用 | 最坏预留 | 选中的程序 | 合成实付 |
|---|---:|---:|---|---:|
| 逻辑覆盖，帽 8 | 4 | 10 | 逐项 | 8 |
| 逻辑覆盖，帽 10 | 4 | 10 | S1 | 关组 2，开组 10 |
| 逐项覆盖，帽 10 | 10 | 10 | 逐项 | 8 |

不可付的全覆盖计划也会显示假设解除上限后的费用，用于解释拒绝原因。`reserve_exceeds_cap` 阻止实际派发。即使统计模型只给关组分支正概率，硬预留仍包括开组费用。若低价关组会漏掉参考阳性，`below_reference` 排除该计划。

S2 唯一见证使用原有 [V2 门控](../v2/gates.py)。见证只产生同档直接核验义务，不能凭组输出直接入选。组信号无效时全验。无效逐项判断已计费，保留先前有效的直接证据。强制核验失败留下 `unfulfilled`。超过报价的实费保留在账上，`tariff_breach` 终止后续派发。

## 4　怎样接入一个程序

```python
from system.v3.examples import feedback
from system.v3.session import verify

session = feedback(protect=False)
prefix = session.advance()
assert prefix.history.used == ("ref:x",)
report = session.plan()
assert report.nominal.name == "ref:z"
assert report.protected.name == "fixed"
session.commit(report)
session = session.pause().resume()
result = session.finish()
verify(result)
assert result.history.used == ("ref:x", "ref:z")
```

```mermaid
flowchart LR
    Q["契约与可见请求"] --> G["生成完整后续程序"]
    H["已付历史"] --> G
    G --> V["按分布模拟至冻结"]
    M["声明的联合分布"] --> V
    G --> B["最坏费用与资格检查"]
    V --> S["按目标与保护规则选择"]
    B --> S
    S --> C["提交当前版本的程序"]
    C --> E["预留后派发一波"]
    E --> H
    E --> F["冻结或报告失败"]
```

| 模块 | 公开入口与边界 |
|---|---|
| [契约与证据](model.py) | `Task` 复用 [QueryContract](../v2/contract.py) 与 [ActionSpec](../contracts.py)。固定候选身份、请求指纹、同档核验键、覆盖与资格。`History` 只保存已付记录与义务 |
| [程序与生成](programs.py) | `Program` 支持有序请求、满额早停和两阶段置信带复核。`propose` 在尽力模式比较当前完整后缀、停止和一次新调用后停止。全覆盖在起点比较逐项或一个原组加其余逐项 |
| [语义不确定性](planner.py) | `Law` 用正整数权重列出假设的联合响应。`estimate` 按付费历史条件化，仅在模拟准入后用假设参考位计分。权重、货币和期望用有理数计算，原始读出及门控阈值保留输入精度 |
| [资源与适用性](programs.py) | `quote` 与统计分布独立。逐调用向上取整到卡纳秒，执行帽和同单位共享帽向下取整。组核验、全覆盖后缀优先预留，预算和名额属于整条查询 |
| [比较与选择](planner.py) | `review` 保留当前程序、名义选择、保护选择、实际选择、被拒依据和未评估的候选数。`allowance` 限制评估的替代数，不是 CPU 秒上限 |
| [派发与检查](session.py) | `Session.advance` 独占 [ReplayBackend](../layer2/backends/replay.py)。`plan` 不付费，`commit` 只接受本会话最新的评估。`pause` 一次性交接，`finish` 停止可选搜索并完成承诺。`verify` 用轨迹重算决策与账单，不读取后端 |

新增合成输入时，仿照 [examples.py](examples.py) 分别构造公开的 `Task`、假设的 `Law` 和后端私有的目标响应。不得用未付目标填充假设分布。每次独立比较都从空账和新后端开始。`snapshot()` 返回只读状态，恢复用同一进程内的一次性交接，不支持跨机器持久化。

## 5　验收范围

```bash
python -m system.v3 --json feedback --protect
uv run --locked python -m pytest -q tests/v3
```

[差分测试](../../tests/v3/test_baselines.py) 运行真实 V2 控制器和 V3 程序，对照输入顺序、单请求波、静态价格下的固定参考扫描与两阶段级联。核对每次请求、预留、结算、资格变化、停止与最终输出。每个已付波界交接后再执行。两者只在测试的共同子集上做对照，V2 浮点价格、Platt 变换与本例直接读出在边界可能不同。

[决策测试](../../tests/v3/test_decisions.py) 独立枚举隐藏响应，检查首个分歧前决定不变及整条条件程序的加权命中数。[运行时测试](../../tests/v3/test_session.py) 覆盖暂停、过期提交、预算、核验、损坏轨迹和超价。轨迹一致只说明记录可重算，不保证模型准确、候选完备或全局最优。

本原型只处理固定可见菜单、参考档和至多一个低档。候选可以是行或已给定配对，相关性须在有限联合分布里显式给出。暂不估计真实分布、不从原始文本生成请求、不做跨分区调度或真实硬件定价。仅支持有限 `B_exec`，未实现物化、额外校准、独立发证、任意质量线和实时后端。相应配置会被拒绝。现有系统能力与历史实验请分别查阅 [V2 文档](../v2/README.md) 和 [Main4 报告](../../docs/experiments/main4/final-report.md)。
