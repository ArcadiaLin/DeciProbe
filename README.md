# DeciProbe

**Physical planning for semantic filters and joins.** Given a query contract,
decision model primitives, semantic uncertainty, and resource constraints,
how can a database system derive, select, and adapt physical execution plans
that optimize the contracted objective?

DeciProbe 研究固定候选域上的语义过滤与连接。查询契约决定什么结果合法、何时完成、优先优化什么。系统在预算内比较逐项扫描、跨档级联、分组约简和利用已付观测调整的计划。简单扫描可能已经最合适。

[中文论文稿](paper/draft.zh.md) · [研究原则](RESEARCH.md) · [系统](system/README.md) · [实验报告](docs/experiments/README.md) · [理论](theory/README.md) · [历史复现](archive/README.md)

## 想先解决哪个问题

| 问题 | 入口 |
|---|---|
| 论文提出了哪些主张，证据到哪一步 | [论文导读](paper/README.md) · [统一比较](docs/experiments/unified/RESULTS.md) · [按问题查报告及交互图](docs/experiments/README.md) |
| 换契约、模型或统计信号会怎样 | [契约定义](docs/designs/query-contracts.md) · [选档](docs/experiments/unified/MODEL_CHOICE.md) · [机会与精度](experiments/diagnostics/opportunity/README.md) · [跨家族教师](experiments/diagnostics/gemini/README.md) |
| 在哪改执行逻辑，怎样核对 | [运行时地图](system/README.md) · [统一调用](system/optimizer/README.md) · [测试](tests/) · [实验代码与输入](experiments/README.md) |
| 哪些结论有证明，适用条件是什么 | [七个问题](theory/README.md) · [T0–T169 定位](theory/index.md) · [机制短证明与实测](docs/experiments/mechanisms/README.md) |
| 早期研究、阶段结果和临时核查在哪里 | [逐篇目录](docs/experiments/catalog.md) · [讨论](docs/discussions/README.md) · [来源与摘要](archive/evidence.csv) · [旧版代码](archive/README.md) |

### 如何理解当前结果

[27 谓词开发回放](docs/experiments/unified/RESULTS.md)里，四档池、30% 预算下有 21 题因效用或名额变化而更换档位集合。相比同池预选强基线，均衡外部效用有 15 胜、3 平、9 负。质量达标省费仍有明显缺口，逻辑和逐项全覆盖分别只有 8 题、9 题实际达标，对手各有 12 题。该比较使用已阅数据、冻结的模型读出和 A800 v2 回放价。它不能证明新数据上的稳定收益或实机加速。

## 在本机看一次决策

在根目录用 Python 3.12+ 和 [uv 锁定环境](uv.lock)运行。下面只用合成输入和 CPU，运行示例不需要数据、模型或密钥。已有采集环境同步依赖时保留 `--extra collect`。

~~~bash
uv sync --locked
uv run --locked python -m system unified
uv run --locked python -m system choice
uv run --locked python -m system choice --loss 5
uv run --locked python -m pytest -q
~~~

第一条查询调用[实际优化入口](system/optimizer/example.py)，用 4 个模拟纳秒处理两项，返回 `a`。后两条使用[有限精确参照](system/reference/)检查一个剩余名额的选择。`x` 已有低档判决，`y` 还没有直接证据。预算只够再做一次参考判决。

| 误报损失 | 立即停 | 核验 x | 扫描 y | 选择 |
|---|---:|---:|---:|---|
| 1 | 1.10 | 1.40 | **1.55** | 扫描 y |
| 5 | 0.00 | **1.40** | 1.00 | 核验 x |

如需查看 12 个离线小例，先创建 `outputs/`，再运行 `uv run --locked python -m system --html > outputs/demo.html`。实测和回放的输入边界见[实验说明](experiments/README.md)。当前开发入口只有 `system/` 中的一套优化器。报告里的 V1、V2、V3 是相应阶段的名称。旧版系统及早期实验可[在独立目录恢复](archive/README.md)。

只检查[报告和数表](docs/experiments/README.md)时可运行 `uv run --locked python -m pytest -q tests/test_evidence.py`。无本地数据时，完整回归会跳过依赖 E17 开发输入和 A800 v2 价表的两项检查。
