# 在有限图中登记先探后固定扫描的基线

[运行入口](../run.md) · [输入示例](wire.py) · [声明检查](pinned.py) · [执行程序](../engine/plans.py) · [验收](../acceptance/pinned_check.py)

## 最小修改

在第五轮目录运行下例。它生成的对象与 `engine.wire.pinned_sample()` 相同。原有 `sample()` 已在 `device.extra` 声明视图 `view`，在 `library.orders` 声明 `reverse`。这里用公开的域顺序 `input` 和后者组成两个固定队列。

```python
from engine.wire import parse, pinned_sample, sample
from engine.workflow import optimize

doc = sample()
doc["work"]["states"] = 0
doc["library"]["pinned"] = [
    {
        "name": "view-then-pin",
        "key": "view",
        "cases": [[[0], "input", 0], [[1], "reverse", 0]],
        "failure": ["input", 0],
        "otherwise": ["reverse", 0],
    }
]
assert doc == pinned_sample()
task, work = parse(doc)
report = optimize(task, work=work)
assert report.selected_named == "view-then-pin"
```

`finite-v1` 的 `library.pinned` 是按尝试顺序排列的数组。每项必须恰有以下五个字段。标签使用无首尾空白的非空可打印字符串。

| 字段 | 约束 |
|---|---|
| `name` | 基线名必须唯一，禁用斜杠以免占用自动生成的名称。可在顶层用 `protect` 指定这个名字 |
| `key` | 一个在 `device.extra` 静态登记的 `view` 或 `S4` 键，不能带 `needs` 或 `when`。登记不调用可用性服务，实际入图时仍要通过设备和语言检查 |
| `cases` | 数组，每项为 `[非空读出向量, 顺序名, 档号]`。各项按整个向量精确匹配，整数和有理数字符串遵循原协议。`["0.5"]` 和 `["1/2"]` 属于同一类，重复声明会拒绝。空表允许只区分成功和失败 |
| `failure` | `[顺序名, 档号]`，仅供模型支持且合法结算的空向量 `[]` |
| `otherwise` | 同样的二元数组，用于模型支持但不在 `cases` 中的非空向量 |

所有分支都必须引用 `input` 或登记的全域排列。档号来自 `device.tiers`，不能超过参考档。输入不能携带函数、任意表达式或额外代码。表中没有自动调参或估计分布的步骤。调用方提供读出类别、排列、档号和模型。分段输入不接受此字段。

## 执行与保证

每个声明编译成一个 `after` 程序。第一波只购买探测键，`view` 记入分区账户，`S4` 记入执行账户。列为探测的 S4 还受增量探测上限约束。后续只按这张已付回执选择一个 `v2_queue(fixed(...))`。扫描全域排列，满额即停，余额不足时尝试更短的同序前缀并重算整波价。名额、覆盖、派发宽度和共池继续使用同一份契约。无可付前缀又无法合法停止时，整条候选被拒绝。

- `Library.programs` 先于自动模板。每条尝试占用一个 `work.templates` 名额，拒绝也计入。`generate=false` 仍保留显式程序。`work.states=0` 仍检查候选的全部硬支持分支，允许在已验证的图上优化。
- 选中原基线时，探测后固定扫描顺序和档位。一般优化还可能将已验证的动作重组。用 `protect` 时，在可编译为单个风险目标的查询上要求各模型列的期望效用均不低于指定基线。保护允许其他执行路线。若模板额度阻止检查，报告 `UNRESOLVED`。若显式禁用视图使受保护基线被拒绝，报告 `MISSING`。
- 未建模的新反馈、坏票据或失约价格不能通过默认分支进入策略。输入中的回退只参与对既有支持的编译。实际回执超出支持时保留已知实付，停止出具结果。

## 合成核对

`python3 -B -m acceptance.pinned_check` 在两个等概率布局上比较。原队列固定先查一人，预测效用为 $1/2$，花费 2。登记后先花 1 获得方向，再花 2 确认，预测效用为 1。零展开时报告 `FEASIBLE`，两级目标在有无新增基线的完整图上都达到效用 1、费用 3。切换为只最小化费用时，未保护的选择费用为 2，保护后为 3。这些是声明模型下的合成结果。

```text
states=0 fixed 1/2 pinned 1 complete 1
view 0/1 -> S0.0.0/S0.0.1, part 1 + exec 2, unseen failure charged and halted
cost 2 -> protected 3, templates=0/1/2 enforced
disabled kind/key, unavailable probe and insufficient pool refused
S4 failure / otherwise / exact vector, tiers 0 and 1, exec 1 + 2
malformed or unsupported declarations refused 47
```
