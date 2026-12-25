# T95 补充 · 用公开前缀重放 V2 选择器

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

适配与对照（`round5/acceptance/v2_policy.py`） 在只含 S0 的小域上把原版自适应选择器、付费探测后冻结、固定低档、词法低档、全域参考、串行与交错两档级联共七个程序注册进 T97（`round5/engine/graph.py`）。同一批程序也能在 T95（`round5/engine/running.py`） 独立派发。三个合成硬支持行共 21 次对照、62 波。七个程序在本例预算下均可部署。加上全域参考覆盖后只有参考程序能在全部硬行履约。

## 适配接口与边界

`as_program(name, board, factory)` 返回 `Program`。调用方给出只依赖公开元数据、冻结配置与固定种子的 `factory(backend) -> Engine`。可由 `setup()` 取得示例板和字典，直接调用 `run(board, ops["adaptive"], backend(0))` 或用 `Graph(board, model).seed(ops.items()).grow()` 编入有限图。模型假设、实际应答与策略工厂分离。合成数据同进程，依赖可信工厂，未设置进程隔离。

1. 每次提议重建 V2，令 `ReplayBundle.observations` 为空。主仓库 `system/v2/api.py:253–271` 构造原策略。`controller.py:532–568` 完成提案、预留、裁剪与可能的重试，`layer2.py:Executor.execute` 才将实际动作交给后端。拦截点放在该后端，保留了这些控制器决定。
2. 已付部分严格按历史顺序喂回有序键、原分与失败。逐波核对档位、成员和账单。第一波尚未购买的动作只做公开报价与分账检查，退出私有引擎并返回 `Send`。若原程序停机就直传有序答案与原因。每个前缀还核对已结费用与 V2 准入次序。实际后端只接受通过第五轮检查的票据。
3. 由确定性归纳，若前 $j$ 波与原引擎相同，重放到此处的策略状态与公开输入均相同，下一次后端请求或终止决定也相同。轮数为 $w$ 时全程重做 $O(w^2)$ 个历史波，额外开销是 CPU。未重付 DM 费。其他程序给出的历史若动作不同，即使结果集相同也拒绝接管。脚本将固定低档历史交给自适应程序，得到 `V2_PREFIX`。
4. 用独立整次 `Engine.run` 作为对照。逐波核对原有序请求、读出或失败、预测价、预留、结算、答案增删和 T97 程序树的实际子枝，逐次核对停止原因、有序答案与累计费用。再用各硬行结果手算两列期望效用与费用，对账图中的具名策略。

工厂须保证模型、模板、分词、输入身份、标定与公开元数据固定对应。本例只接静态公开请求表、执行账户、按档分波的确定整数价和能无损还原为 binary64 的读出。冻结 Platt 也直接调用 V2 函数。失败收费并保留未决状态。不能用任意区间代表分数代替原分重放，V2 可据此重排与换分区。若要用压缩读出，另需证明整段重放在同一类上决策不变。

[旧对照](v2-parity.md) 的组债务与批宽差异仍在。此适配器拒绝组、额外结构探测、在线 MAP、付费视图、外部特征库与调优购买。视图购买可能绕过 DM 后端，组验证还需显式暴露发起用途、锁定成员、欠验集合及最坏费用。仅能在此例精确价下把总账还原成逐项费用。账单漂移、时钟驱动的调度和未绑定的随机性均不在保证内。

## 合成输入与承诺

- 六项 Filter，$K=3$，命中得 1、误报扣 1、漏报扣 0，H 分数至少 $1/2$ 判阳。低档 L 用冻结 Platt 参数 $(1,0)$。档内一项按 L 3、H 6 计，两项按 L 2、H 4 每项计，整波至多两项，执行硬上限 24。第 4 号低档失败，六个 H 均保证有效。编号从 0 起。
- 公开 BM25 特征固定，可选单区与按 1.5 分两区。种子 1，初始探索量固定 2，$\kappa=1$。探测后冻结显式取 `freeze_after_waves=1`，API 默认 3。`system/v2/optimizer.py:587–594` 在执行阶段冻结影子价、非升级单元计划和选择率，仍检查可执行性。固定参考关掉满额即停。两级级联带为 $[1/4,3/4)$。与 `system/v2/configs/optimizer.yaml` 示例不同，此处手设小域、分区、档位、种子和批宽，关闭组、在线校准、额外探测和尾部保护。各策略仍由原 API 派生自己的配置。
- 三行见脚本 `LOW` 和 `HIGH`，分母均为 8。第 0、2 行探索读出相同，下一波同为 H0 与 H1。第二波之后第 0 行自适应停止，冻结版继续花 8。第 1 行探索后选分区。第一波探索费用 8 已全额计入。
- V2 自身只接预算契约，用冻结 Catalog 与已付样本执行。T97 从外部另给两列联合模型，行概率分别为 $(9/10,1/10,0)$ 与 $(1/10,9/10,0)$。质量下限 $5/2$ 由 T97 对候选完整计划检查。该约束未注入 V2 的内部估计，也不能由 V2 的启发式预测自行签发。

固定低档与词法低档同价并列，第一列效用 $13/5$ 达标，第二列 $-3/5$。只按第一列选择时成本 8。要求两列都达标并最小化最坏期望费时，最佳具名程序为自适应，费用 $107/5$。T97 用串行级联的四波，在合法直查资格内改选终局集合，费用 20。该改选利用给定联合模型，超出了原串行基线的准入规则。例如第 0 行返回第 1、2、3 项，其中第 1 项低档分数仅 $1/4$。若查询要求硬分数下限，需另写入资格条款。第三行两列质量权重均为零，仍检查账本与资格，实际效用只有 1。两列期望承诺不能当成逐行下限。图只含种子前缀，`FEASIBLE` 未宣称全空间最优。

额外要求六项参考覆盖时，第 0 行自适应在费用 16 处停机但缺覆盖。第 1 行也已花 16，原版下一步单查 H4 需 6，再补 H1 又需 6，超过余款 8。保留完整后路（`round5/engine/guards.py`） 在派发前拒绝该波。把 H4 与 H1 同查正好花 8，却会改变原策略。此处保留拒绝，未强改基线。

## 复算

主仓库 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`，Python 3.12.14。在主仓库根目录运行。仅克隆 `tmps` 缺少 V2 及其依赖。全程使用合成内存对象，无外部数据和推理服务。

```bash
.venv/bin/python -B tmps/deciprobe-theory-20261223/round5/acceptance/v2_policy.py
.venv/bin/ruff check --no-cache tmps/deciprobe-theory-20261223/round5/acceptance/v2_policy.py
```

脚本标准输出如下。

```text
adaptive 0 single H5+H3 H0+H1 cost 16
adaptive 1 split H5+H3 H0+H2 H4 cost 22
adaptive 2 single H5+H3 H0+H1 H2+H4 cost 24
freeze 0 single H5+H3 H0+H1 H2+H4 cost 24
freeze 1 split H5+H3 H0+H2 H4 cost 22
freeze 2 single H5+H3 H0+H1 H2+H4 cost 24
7 policies 3 rows 62 waves
fixed U 13/5 -3/5 adaptive U 3 3
weighted FEASIBLE cost 8 best named fixed
worst FEASIBLE cost 20 best named adaptive
worst selected row utilities 3 3 1
full reference retained reference adaptive INSUFFICIENT_COVERAGE
before single H4 COMPLETION_CAP Bill(part=0, exec=12, tune=0, audit=0)
```
