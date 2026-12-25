# 从预测分支到冻结后的质量界

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

运行入口（`round5/run.md`） · 执行控制器（`round5/engine/running.py`） · 报告（`round5/engine/explain.py`） · 补全核验（`round5/acceptance/receipts_check.py`）

## 哪条回执会改变选择

运行 `python3 -B -m engine demo quota --path 0 --resolve`，再把路径改为 `4`。名额只有一个，两种结果都能进入暂定集合。第一项的低档分数为 $9/10$ 时，继续花费一次，第二项的 $19/20$ 使其可以替换首项。第一项为 $99/100$ 时停。`hypothetical_reads` 列出合同许可的模型在当前前缀上的可能反馈，逐列条件概率在零质量时留空。真正派发后，`settled_reads` 只含该票已校验并并入历史的读出，失败的空向量和整张票未被接受的 `null` 分开记录。后者仍保留可核对的实付。合成例的回执行号不会送进规划器。

跨组例用 `python3 -B -m engine demo serial --path 7 --resolve`。预测分支给出阶段内选择及下一步。跨段时另有 `next_stage,next_program,stage_return`，阶段内请求键可重复使用，全局身份见 `members`。同一假设分支的 `exec_after` 是整条查询的剩余额度。另从起点禁用 S1、S2、两者重解。只使用合成假设，不触发额外派发。专用求解器没有通用小图的逐波反事实选项。

## 参考未知与覆盖

执行报告中 `unresolved` 按逻辑覆盖计算，完成覆盖仍可有未知参考。T95 和 T109 完成时，`quality` 仅用已付且有效的参考位、固定返回集和契约。审计结论另列。对候选数 $n$、冻结数 $s$，把无限额的 $K$ 取为 $n$，记返回中实际阴性数为 $f$，未返回中实际阳性数为 $o$。此时 $s-f$ 个命中，最多还有 $\min(K-s+f,o)$ 个名额内漏报。按本项目效用和 T75（`round4/certification.md`） 的定义，

$$
U=R_{\rm TP}(s-f)-L_{\rm FP} f-L_{\rm FN}\min(K-s+f,o),
$$

$$
D=(R_{\rm TP}+L_{\rm FN})\min(K-s+f,o)+L_{\rm FP}f.
$$

效用 $U$ 在两个计数上非增，相对理想参考的损失 $D$ 非减。分别取已知错误数和该数加上相应层的全部未知数即可给出两端。只考虑已付有效参考位时，未知位都可独立补成相应极端，故界可达。附加的逻辑、模型或受限布局信息可使范围更窄。本报告不把这些额外假设带入无分布验收。`blocked_for_audit` 包含不能按当前审计协议再购的未知项。`audit.lower,upper,hard_upper` 在执行一次发证时另列，含义按 T100（`round5/05-optimizer/issuance.md`），保留审计设计的风险口径。

例如 `audit --path 0` 冻结时已知参考 1 项、未知 1 项，损失区间 $[0,1]$。依据实际抽审回执收紧到 $[1,1]$。本例没有改动冻结集。预测承诺成立和单次实现合格是两个问题。

## 缺采集的外界

若某项不可回放，直接从物理空间删去它再报告无解，可能把采集条件误作设备能力。`UNOBSERVED` 在解锁后计入 `missing_replay`。对该前缀沿用 T97 免费完美后续的乐观界，覆盖未知操作和它可能改变的同波费用。`scope` 为 `PREFIXES`。即使已有程序可执行，仍须报告剩余差距。若外界已经与已证计划相遇，也可证当前目标最优。若完整列举的已知菜单无解且外界仍可行，交付 `MISSING`。明确禁用的键或原语不影响受限语言，超窗和结构不符也不会被乐观补成可用。未付费前不额外查看锁住的组或键。

`python3 -B -m acceptance.receipts_check` 枚举四项、不同名额、分数损失和全部已知位置，逐个补全并比较两端。另核对未采键、永久排除、禁用门、两种已付读出、支持外回执和账本。标准输出如下。

```text
frozen completions 7776 sharp utility and reference loss intervals
unobserved reference MISSING, unobserved view FEASIBLE, permanent exclusions separate
accepted paid steps 136 hypotheses separated from settlement, audit and refusal
```
