# 在来源主机汇总门与同档参考

[汇总器](calibration_export.py) · [预登记计数与适用前提](cohorts.md) · [独立入口核验](../acceptance/export_check.py) · [查询示例](../run.md)

**最小交付。** 如果要判断某一类原序 S1 或 S2 是否值得列入参考档的全覆盖计划，来源主机可以只交付一份带计数的查询。原始分数、来源成员和逐请求记录留在来源主机。只做一次已获许可的 `cal` 配对统计。无需全题回放、轮换预算或重做消融。

## 先用合成输入走通

在 `round5/` 运行。前两个进程模拟来源主机，最后一个进程只接触公开模板和计数。

```bash
python3 -B -m engine.calibration_export --sample |
  python3 -B -m engine.calibration_export |
  python3 -B -m engine plan --details
```

运行 `python3 -B -m acceptance.export_check` 的标准输出如下。

```text
256 cal units -> 5 cells -> 2 target groups, plan OPTIMAL 374232865/33554432
registration, split, key, order, width or readout refused 35 plus 5 CLI failures
shared frozen reads across two registered gates, 3 cache mismatches rejected
threshold, tie, paid failure branches 12 binary64 cut and explicit tolerance OK
```

这里 `256` 是合成样本数，`5` 是非空计数行数。导出文档逐字段等于 `python3 -B -m engine sample --pooled`。输出分数约 11.153，指在已登记条件计划中最小的均费上界。本例硬预留 26。改变预算与名额后用同一份计数选出的计划见 [T118 第四节](cohorts.md)。

## 来源主机要准备什么

只接收标准输入的 JSON Lines。文件由数据持有人从已有、允许使用的配对记录生成。程序不会连接远端、遍历数据目录、采集模型结果或抽取测试样本。

| 何时 | 字段 | 要求 |
|---|---|---|
| 看读出之前，第一行 | `schema="paired-cal-v1"`、`query`、`units` | `query` 是完整的公开 `finite-v1` 文档，使用 `certified-cost` 和 `cohorts`。所有 `cells` 都为空数组。排除 `library`、`protect` 和 `hypotheses` |
| 同一行，按登记次序列出抽样单元 | `units[i]={cohort,request,members}` | 来源类别名、冻结组请求键、成员的有序不透明身份。一个类别内不得重复计同一请求或同一批成员的排列。每类都要有样本 |
| 后续每行，与登记逐项对齐 | 同上三字段，以及 `snapshot,split,scope,protocol,tier,kind` | 依次匹配 `source.version`、`cal`、`source.scope`、校准协议、参考档、原语。快照和目标设备版本分开登记 |
| 同一条样本的配对 | `gate,s0` | 门的原始向量，及原序全体同档直接参考的身份和分数。用冻结的首个有效直接结果，不能只给开组的参考 |

第二行示例如下。

```json
{"cohort":"paired-joins","request":"source-g0","members":["0-a","0-b"],"snapshot":"fixture-v1","split":"cal","scope":"calibrated-gates","protocol":"toy-v1","tier":0,"kind":"S2","gate":[1,0,0,0],"s0":[["0-a",0],["0-b",0]]}
```

`gate` 对 S1 为单分数数组，对 S2 按无见证、各原序位置、其他分支的冻结顺序提供。`[]` 专指已付的门失败，走全验。未采集的门、缺少直接参考、残缺概率向量或未登记的新增行会导致整份输入被拒。只有事先登记过的不同门限才可共用同一组已付分数。相同键再次出现时会比对读出。`s0` 中同一成员的参考分数也必须前后一致。

**数值协议。** JSON 只收整数或引号内的精确十进制、分数。binary64 来源用 `str(Fraction.from_float(x))` 保留原值。`device.choice_error` 是校准和结算共用的 S2 概率和绝对误差限，默认 0，只允许 $0\le e<1$，不重归一化。该值须来自冻结的协议。仅当原门比较的是 binary64 加法舍入后的结果，才用 [T99 的转换](../06-runtime/portable.py) `_threshold(x)` 给出见证比较的精确切点。例如 `0.2` 和 `0.75` 的上一浮点数相加，精确和小于浮点 `0.95`，浮点和却与之相等。容差本身不会改变见证切点。

## 过机边界

在来源主机执行 `python3 -B -m engine.calibration_export < registered.jsonl > query.json`。仅在退出码为 0 时转交 `query.json`。输入错误时退出码为 2，不输出部分计数，标准错误只报告 `INVALID_PAIRED_CALIBRATION`。在优化器主机执行 `python3 -B -m engine plan query.json --details`。查询中的目标组和费率来自公开模板，统计部分只新增 `branch,positives,confirmed,frequency`。它们足以重定价并按 $K$ 计算截断漏失，无法恢复任意换档或方向探测所需的联合信息。

**还需数据持有人保证。** 键须绑定协议、档位、模型、输入及顺序，成员身份在整个来源范围内须唯一且一致。模板只填获准公开的信息。接口检查清单和数据相符，无法证明清单确实事前冻结、原始数据合法、抽样单元独立、同一实体的重复使用无影响或每个目标均符合给定迁移半径。汇总也没有隐私保证。缺少这些依据就保留缺口，不能把样本均值、孤立成功或零次失败当成目标保证。若仅缺可靠统计，可删除 `target.calibration` 让求解器按范围界和直接方案重新评估。若连参考成功及价格承诺都缺失，应按 [B2](../interfaces.md) 记录。
