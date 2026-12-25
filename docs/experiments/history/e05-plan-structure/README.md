# 多谓词计划结构：DP、子集卷积与判断粒度

> [归档说明](../../../../archive/README.md)　本地输入及原始运行文件未随报告发布。

这是用户授权的探索性研究原型。先读 [冻结问题与协议](PROTOCOL.md)，结论写入[讨论文档](../../../discussions/semantic-join-physical-optimization-design.md)。没有正式留出评测，也没有完整语义优化器。

本轮代码在首次提交 `a6a031d` 后新增；没有改变 E03/E04 基线。输入来自本地冻结的 `runs/semantic-capabilities/v1/tasks.json`，包含 8 个商品、Q63/Q64/Q67 的完整有序对矩阵；需有 [E04 产物](../e04-semantic-capabilities/README.md)。原始商品、标签、论文原文及输出留在忽略目录，不进入 Git。原始标签是 Qwen 协议参照，不是人类真值。

代码职责：

| 文件 | 验证的问题 |
|---|---|
| `algorithms.py` | 谓词顺序 DP；朴素预算 DP；ranked-zeta/Möbius 分层可行性与见证恢复 |
| `offline.py` | 固定标签下的关系子集 memo、逐节点新事实成本、完整事实集合状态、采样基数近似 |
| `tradeoff.py` | 调用数与候选元组处理代理成本/每节点候选上限的权衡 |
| `factors.py` | 语义边关系物化；保留完整绑定的自然哈希连接 |
| `factor_planning.py` | 物化后按因子子集优化 $C_{out}$ 和 $C_{max}$；实际执行恢复出的树 |
| `live.py` | 单谓词、联合双问题、直接合取与短路后的实测请求/成本分析 |
| `selection.py` | 相同描述上的 pointwise、二叉 pairwise 堆与 setwise 堆；三种初始顺序，Top-3 |
| `audit.py` | 核对冻结计划、意图、响应、显式恢复、源码版本和文档链接 |

使用 E04 已锁定的独立环境；没有新增 root workspace。纯代数/固定标签脚本也可直接用 Python 3.12。`selection.py` 复用 E04 的固定 rubric；HTTP 复用其 `api.py` 账本，凭证只读取根 `.env` 的白名单项，不写入产物。

```bash
uv sync --project experiments/e04-semantic-capabilities --frozen
experiments/e04-semantic-capabilities/.venv/bin/python -m unittest discover -s experiments/e05-plan-structure -v

python3 experiments/e05-plan-structure/offline.py runs/plan-structure/v1/offline
python3 experiments/e05-plan-structure/tradeoff.py runs/plan-structure/v1/tradeoff
python3 experiments/e05-plan-structure/factors.py runs/plan-structure/v1/factors
python3 experiments/e05-plan-structure/factor_planning.py runs/plan-structure/v1/factor-planning

experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/live.py prepare runs/plan-structure/v1/conjunction/base
experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/live.py run runs/plan-structure/v1/conjunction/base
experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/live.py branches runs/plan-structure/v1/conjunction
experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/live.py run runs/plan-structure/v1/conjunction/branches
experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/live.py analyze runs/plan-structure/v1/conjunction

experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/selection.py runs/plan-structure/v1/selection
experiments/e04-semantic-capabilities/.venv/bin/python experiments/e05-plan-structure/audit.py runs/plan-structure/v1
```

准备命令拒绝覆盖已有冻结目录；重做需使用新的版本目录。HTTP run 默认只执行未尝试的请求，不自动重试。失败时保留 trace，明确检查后用 `live.py run <具体阶段目录> --retry-failed` 恢复，再重启 selection 以重放已成功的阶段并继续依赖请求。意图没有对应响应时必须先核对，不可盲目重发。

六项测试覆盖：每个子集/资源的卷积计数与朴素算法一致；四叶树和模式穷举；谓词顺序全排列；理想全序上的不同分支堆；关系 memo 与未剪枝树枚举；自然连接保留中间见证。实际模型是否具有全序、是否校准属于实验问题，不能由算法测试证明。

阅读数字时的限制：

- offline 的精确成本计划使用完整标签作为免费规划信息，是 oracle 重放。不能把执行判断数差异称为已部署优化器的净节省；已有完整暖缓存时模型调用可为零。
- 采样计划单独列 profiling 调用，当前未抵扣其缓存收益。基数估计使用边独立性近似，不是新估计器。
- `tradeoff` 的 CPU 价格与候选上限是敏感性参数；不是实测延迟/字节，也不代表流式执行的内存下界。
- 风险多项式只是合成整数资源。真实置信度约束仍需条件风险估计、分布适用域和误差传播验证。
- 合取切片仅有两个参照阳性；新提示下的阴性准确率不能证明召回可靠。
- Setwise 的外部排序参照用 Q64 的逐项胜数派生效用，保留原关系的非传递性，不把它修成真全序。单组八条记录不能证明跨数据有效性。
- 小规模 Python 卷积实现更慢；原论文的速度优势没有在本轮复现。`Cmax` 是内部节点最大基数，不是精确内存峰值或并行 makespan。

本地主要结果：合取（`runs/plan-structure/v1/conjunction/analysis.json`）、固定标签计划（`runs/plan-structure/v1/offline/analysis.json`）、候选处理权衡（`runs/plan-structure/v1/tradeoff/analysis.json`）、物化因子（`runs/plan-structure/v1/factors/analysis.json`）、因子连接计划（`runs/plan-structure/v1/factor-planning/analysis.json`）、判断粒度（`runs/plan-structure/v1/selection/analysis.json`）、账本核对（`runs/plan-structure/v1/audit.json`）。源码快照保留于各阶段和最终审计目录，避免后续编辑改变旧运行的解释。
