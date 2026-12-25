# 讨论中形成的补充研究

这两项研究从统一比较暴露的问题出发。它们使用已阅开发集，分别补充了机会、估计精度和参考信号的证据。校准教师的购买在当时单列，不把外部模型加入本地执行池。

## 在哪一层继续投入

| 问题 | 入口 | 可以复查什么 |
|---|---|---|
| 如果总能选对，追加动作还有多少空间 | [27 题机会分析](opportunity/README.md) · [命题与证明](opportunity/theory.md) | 计划库的事后上限、执行后兑现、误差半径、两种相容规律、信息获取费用 |
| 强单档已经可以预选，还需要查询内换挡吗 | [选档实测](../../docs/experiments/unified/MODEL_CHOICE.md) · [首档与奇偶分配](opportunity/data/A_value.csv) | 逐题选档有机会的 132 格中有 118 格兑现。简单奇偶分档的 48 个增益格中有 10 格兑现。限于相应对照库 |
| 误差来自监督来源还是保留了多少分数信息 | [11 谓词教师比较](gemini/README.md) · [等量监督估计对象](gemini/estimands.md) · [方法](gemini/method.md) | 7 个来源，每题 256 个 cal 锚点，分别购买两款教师共 5,632 次有效请求。实际选中程序仍在本地运行 |
| 改口径会不会改变方向 | [教师数表](gemini/appendix.md) · [移除 9B 的控制组](gemini/no9.md) · [事后比较](gemini/secondary.md) | 相对二值 9B，高精外部效用每千候选改用二值 Decision 2 增加 13.63，保留本地连续 9B 增加 15.22。二值 Decision 2 的 LIMIT 变化为每查询 −8.20 |

## 证据与复核

1. 机会分析给出[数据字典及原命令](opportunity/replication.md)、[18 表的哈希](opportunity/data/checksums.json)和[核验记录](opportunity/verification.txt)。其中的 M 是冻结 A–C 后增加的比较。
2. 教师研究保留[采集前协议](gemini/protocol.md)、[费用](gemini/data/fees.csv)、[复现边界](gemini/replication.md)、[来源清单](gemini/provenance.json)和[核验记录](gemini/verification.txt)。20 张主表和 9 张补充表随文保存。`fixed.csv.gz` 与 `routed.csv.gz` 按解压后的 CSV 字节校验。
3. [恢复归档](../../archive/README.md)后，从副本的 `tmps/v3-opportunity/` 与 `tmps/v3-gemini/` 访问原始代码和生成记录。现可直接打开[优化机会](opportunity/index.html)与[离线教师](gemini/local-effect.html)两份交互图。原文的复现命令适用于该副本。汇总校验无需服务、模型、逐项数据或密钥。重建逐条路径需要另备对应的受控输入。
