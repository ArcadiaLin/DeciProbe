# 从接手者的入口验收

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

运行指南（`round5/run.md`） · 系统结构（`round5/README.md`） · 验收范围（`round5/acceptance/README.md`）

本页用合成输入验证公开接口、选择、执行和故障。每组都可在第五轮目录单独复算。未访问模型或真实数据。

## 1　付费依赖须合法，未解锁的内容仍然不可见

检查器（`round5/01-contract/dependencies.py`） 在能力描述绑定时先验证声明。曾有一份输入令 `view` 依赖自己。它在登记之前已被过滤掉，系统仍把缩小后的菜单称为完整，名义最优值从 1 变成 $1/2$。空键、拼错的键、布尔键和不可能启动的正向环都有类似风险。

现在先检查键、条件回执类型、形状与单条件矛盾，再对有显式生产者的依赖做可达性检查。`needs` 要求成功，`when` 可依赖已付失败。`exclude` 是互斥。公开登记的专用锚点仍要在同项低档成功后才能使用。组键按分区与固定共享侧的成员次序验证，在同一个桶中查位置即可，无需生成所有组合。静态阶段不查询 `admit`、报价或 `derive`。缺实际回放、超窗或物理不合格仍由可见阶段区分。

**边界。** 该检验只证明依赖来源有定义。跨请求联合条件、实际可用性、历史与余额要到后面再检验。Python `derive` 可以按已付历史发布额外合法组，静态检查不会把所有尚未生成的合法组键判为错误。

运行 `python3 -B -m acceptance.dependency_check`。最后一项使用 80 选 40 的全部子序列模板，校验一个被引用的键即可。

```text
wire rejected 16 invalid declarations, finite/serial/linked
paid visibility, failure condition, dynamic group and prerequisite cycles OK
public tuning slot, paid low-tier success and dependent S4 OK
layout membership 1440 ordered tuples, 78 generated keys
80 choose 40 without expansion, depth 2000 without recursion
```

## 2　账单、证据、停止理由与求解范围

- **账单。** 反馈为 `[[0.9]]` 违反精确数输入要求。曾因整条 JSON 被拒绝而同时丢失有效的超费账单。现在逐字段检查，只要明确且可核对就记录费用，读出不会因此变为可用证据。重复金额字段、断流或无法解析的整条回执仍保留未知。大域直查模式另报已知实耗和已尝试人数。
- **冻结。** 自适应有限图选中终局给 `POLICY_STOP`。保持、替换或拒绝后缀的最后一次检查另写 `terminal_revision`。未满足义务不得冻结，审计不改变已冻结的答案。
- **解释。** 冷启动 `tune` 同时达到两个模型的目标向量 $(1,-4)$。求解器内部把这些水平均作为承诺并检查可行性，此时常数零目标没有效用含义。现在重算其他首波时显示能否维持共同最优，以及可行时的原目标向量。对局部搜索，`solves` 中的无解可能只指已生成子图，`planning.status` 给出全局结论。过大的 CPU 计时参数按输入错误报告。
- **握手。** 测试直接读取运行指南（`round5/run.md`）第 3 节里两张合成回执，送给独立 `engine run` 进程，逐张比对派发票据和最终账单。

运行 `python3 -B -m acceptance.settlement_check`。

```text
malformed receipts 40 including 30 verified excess charges, 5 ambiguous bills
blind batches, excess 20, partial 3, invalid bit and complete 9
audit invalid label, excess 7, frozen output unchanged
scoped subproblem status, per-law goals, distinct terminal reason, timer range checked
handbook two-ticket JSON view -> S0.0.1 paid 1+2 frozen [1]
```

## 3　各样例一律从外层入口开始

运行 `python3 -B -m acceptance.handoff_check`。遍历 20 个场景（`round5/engine/scenarios.py`），每种都用零状态扩展、一步扩展、零 CPU 额和完整搜索。对无决定的报告，尝试派发必须在调用观测后端之前失败。对有决定的报告，分别用相同数带遍历该例所有合成行。比较相同已付前缀的下一步、执行账和共享池，核验冻结、未决、名额和参考质量区间。完整真值只在冻结以后用于验收。

```text
20 synthetic cases, 80 reports, 52 scalar bounds
20 CPU interruptions, 27 rejected dispatches, 53 executable plans
seeds (0, 95), 942 freezes, 2096 waves, 2120 repeated prefixes
4326 reference completions, audits 2 certified and 2 violated
```

两次审计判为违约，均与已冻结的构造布局一致。20 次零额中断只验证无规划额度时的行为。运行中发生 CPU 截断、已验证保底保存和界的正确性另见 T102（`round5/05-optimizer/workflow.md`）。按给定模型选到的最优动作与设备是否兑现承诺是两个需要分别核对的问题。

## 4　已付前缀不能因断流消失

运行 `python3 -B -m acceptance.interruption_check`。在已成功付款后对后续读取或抽签分别注入 `EOFError` 和 `StopIteration`。覆盖二值流、异价选批、阶段计数、审计、原生回放、类别投影与 JSON 输入。没有有效实付信息的派发会留下未知总额。按冻结报价计费的模拟回放即使读取失败仍收整波模拟费用。抽签阶段尚未新增派发时沿用已知支出。审计中断保持结果冻结。外部日志持久化和输出故障由调用方处理。

```text
paid-prefix cases=10 EOFError=ok StopIteration=ok
AssertionError=propagated normal-generator-end=FROZEN
```

回调内部断流与正常结束迭代要分开处理。测试也要求程序缺陷导致的断言能传出。普通路线和固定表的失约、布尔票据及欠验核对另见 T119（`round5/06-runtime/static.md`）。

## 5　从校准主机到独立执行进程

运行 `python3 -B -m acceptance.round_trip`，3.12 和 3.13 都只需标准库。客户程序（`round5/acceptance/round_trip.py`） 用合成来源（`round5/03-uncertainty/export.md`）汇总一次。每一行单独启动 `engine run --compact`，先写入一条公开查询，等它发票后才给本波原始读出。逐波独立核价，断言与余额、原序成员和冻结相符。未给执行进程传入样本列表、路径编号或未来答案。

```text
B=15 K=1 closed A3 HARD_INFEASIBLE no dispatch
B=22 K=1 closed reserve=16 paid=16 S0.0.0->S0.0.1+S0.0.2->S0.0.3 [1]
B=23 K=1 closed reserve=23 paid=9 S2.0.L.0.1->S2.0.L.2.3->S0.0.3 [3]
B=23 K=1 failed reserve=23 paid=23 S2.0.L.0.1->S0.0.0+S0.0.1->S0.0.2+S0.0.3 [1]
B=23 K=1 second reserve=23 paid=22 S2.0.L.0.1->S0.0.1->S0.0.2+S0.0.3 [1]
B=25 K=1 second reserve=25 paid=18 S2.0.L.0.1->S0.0.1->S2.0.L.2.3->S0.0.3 [1]
B=23 K=1 missed reserve=23 paid=6 S2.0.L.0.1->S2.0.L.2.3 []
B=26 K=1 failed reserve=26 paid=19 S2.0.L.0.1->S0.0.0+S0.0.1->S2.0.L.2.3->S0.0.3 [1]
B=26 K=2 failed reserve=16 paid=16 S0.0.0->S0.0.1+S0.0.2->S0.0.3 [1, 3]
B=26 K=1 direct reserve=16 paid=16 S0.0.0->S0.0.1+S0.0.2->S0.0.3 [1]
B=26 K=1 no-data reserve=16 paid=16 S0.0.0->S0.0.1+S0.0.2->S0.0.3 [1]
B=26 K=1 no-sla B2 MISSING no dispatch
```

`+` 表示同波。`closed, failed, second` 指后端为首门准备的关组、失败、见证指向原序第二位。仅收到该票才提供。`missed` 让两门均误关，`direct` 要求逐项覆盖，`no-data` 移除校准包，`no-sla` 移除参考成功保证。前两波票据相同且只在第二次应答后分流的对照为 23 额度的 `closed` 和 `missed`。构造中身份 1、3 为阳，`missed` 的真实参考遗憾为 1，执行端只知区间 $[0,1]$。冻结时不能从逻辑覆盖或期望承诺反推本次无损。完整决策推导见系统使用说明（`round5/decision-guide.md`）。
