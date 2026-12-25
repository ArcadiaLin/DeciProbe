# 实验报告

如果只读三份，按顺序看[统一比较](unified/RESULTS.md)、[优化机会与估计精度](../../experiments/diagnostics/opportunity/README.md)、[更换校准教师](../../experiments/diagnostics/gemini/README.md)。它们分别回答执行得怎样、还有多少可改善的空间、现有观测能否兑现这种空间。

[逐篇目录](catalog.md)可按文件名、问题或阶段检索。[来源清单](../../archive/evidence.csv)列出原始位置、版本与摘要。[归档说明](../../archive/README.md)提供早期代码、完整证明、独立核验和交互报告的恢复方法。

## 交互图表

下载仓库后，可用浏览器在本地打开下列 HTML。每份图表都带汇总数据。看完再从下表查协议、逐题表和失效案例。

| 记录 | 切换什么 | 同时留意 |
|---|---|---|
| [Main4 来源差异](main4/cohorts/D-vs-B-sources.html) | 对照不同来源、效用与条件 | 此处的 B 是允许改变批宽的逐项对手 |
| [首判档位](grounding/round7/first-decision.html) · [新旧曲面对比](grounding/round7/surfaces.html) | 观察批宽和定价对档位的影响 | 首判的局部比较没有计入完整的后续策略 |
| [A 费用与效用](unified/surfaces.html) · [C 同池对照](unified/competition.html) | 选择契约与模型池 | 区分预选计划和已知结果后才找到的最好计划 |
| [补充选档](unified/model-choice.html) · [机会与统计精度](../../experiments/diagnostics/opportunity/index.html) | 查看单档选择、两档分配与可兑现机会 | 后加的比较有自己的对手和可行域 |
| [离线教师](../../experiments/diagnostics/gemini/local-effect.html) | 在同契约下换教师和对手，分开固定计划与改选收益 | LIMIT 按查询计，其他两项按千候选计。另查[保留本地连续分数](../../experiments/diagnostics/gemini/secondary.md) |

## 按问题找证据

| 想判断什么 | 先看 | 建议一起看 |
|---|---|---|
| 改契约或缩小模型池，档位会不会变 | [四档、五个池与三档预算](unified/RESULTS.md) | [附加的首档选择对照](unified/MODEL_CHOICE.md)与[逐题表](../../experiments/diagnostics/opportunity/data/routing_by_task.csv) |
| 优化器赢过谁，又在哪些任务上输掉 | [同池统一比较](unified/README.md) | [预选对手审计](unified/unified-comparator-audit.md)、[逐格结果](unified/tables/cells.csv)、[Main4 按来源拆分](main4/cohorts/D-vs-B-cohorts.md) |
| 批次扩大后，原有优势还剩多少 | [先导试验](mechanisms/PILOT_RESULTS.md) | [Main4 更换对照](main4/final-report.md#batch)与[A800 价格修订](calibration/hardware-cost-surface-v2.md) |
| 分组省下的钱，整题还能否省下 | [BioDEX 固定成员核对](mechanisms/slice1-report.md) | [放开异构级联后的整题对照](mechanisms/slice2-report.md) |
| 共享名额和实体反馈分别起什么作用 | [LIMIT、替补与复核](mechanisms/slice3-report.md) | [同题八格程序明细](mechanisms/tables/slice3-results.csv) |
| 发现漂移后，是否应该买锚点 | [方向、映射与购买分开比较](mechanisms/slice4-report.md) | [统一查询冷启动复核](unified/paper-synthesis.md)及[27 题配对](unified/paper-cold-pairs.csv) |
| 误差来自估值、候选库，还是参考目标 | [机会分解](../../experiments/diagnostics/opportunity/README.md) | [条件与证明](../../experiments/diagnostics/opportunity/theory.md)、[质量损失](unified/tables/loss.csv) |
| 跨家族教师是否比保留本地连续分数更好 | [等量锚点比较](../../experiments/diagnostics/gemini/README.md) | [采集前协议](../../experiments/diagnostics/gemini/protocol.md)、[完整表](../../experiments/diagnostics/gemini/appendix.md)与[事后对照](../../experiments/diagnostics/gemini/secondary.md) |

## 按研究阶段查原文

| 阶段 | 保存的资料 | 使用范围 |
|---|---|---|
| [先导探索与 E02–E17](history/README.md) | 早期报告、协议、日志、工作负载预览与旁支试验 | 追溯动机和被淘汰的选择。SemCEB 单列 |
| [运行目录里的补充材料](../../archive/field-notes/README.md) | 物理成本试点、E14、E15 分析与图、E16、E17 自动表、C 早期稿 | 保留生成时状态和修订前记录 |
| [Main1](main1/README.md) · [外部标签](main1/external-gold/README.md) | 成本核算、逐项能力、升级与回退 | 先核对单次调用口径和错误来源 |
| [Main2](main2/README.md) · [外部标签](main2/external-gold/README.md) | 分区、真实组、受控稀疏度、路由 | 机制有利条件与失效案例 |
| [Main3](main3/README.md) · [外部标签](main3/external-gold/README.md) | 逐波选择、校准、审计、实机核对与回归 | [实机证据](main3/external-gold/3.5-stage-a4-batch-and-live-gpu.md)有独立范围 |
| [Main4](main4/README.md) · [分效用表](main4/by-utility/README.md) | 12 来源、27 谓词，固定和自适应批宽的强基线 | 旧系统开发比较。保留负收益、失败与核验欠账 |
| [理论期间的核查](grounding/README.md) | 实证简报、统计量清点、历史接口核对、换挡与路径、费用重算 | 区分测量、条件演算与设计建议 |
| [先导与四次机制切片](mechanisms/README.md) | 任务书、短证明、完整报告、复核表 | 局部机制比较，各片独立定义对手 |
| [统一求解 A–C 与附加选档 M](unified/README.md) | 合同、程序、同池强基线、兑现状况和归因 | 开发集全矩阵与单独冻结的附加诊断 |
| [讨论中形成的补充研究](../../experiments/diagnostics/README.md) | 优化机会、信息精度、Gemini 教师与负对照 | 保留探索属性，区分买过的云回执和模拟本地执行 |

## 比较前先对齐口径

- **研究对象**　同一结果可同时按指定 9B 参考和来源标签计分。复现参考与改善外部质量可能相反。BioDEX 的外部监督受词表覆盖限制。
- **完成条件**　先核对覆盖、资格、名额、质量与预算履约。只有达标结果才进入省费比较。预审拒绝、实际失约与严格不可行分别登记。
- **统计单位**　同题种子先配对。题等权、来源等权、按候选归一化和每查询总分回答不同问题。旧阶段的 A、B、D 等字母只在各自报告内有意义。
- **成本**　历史静态计价、A800 曲面回放、实机卡秒、CPU 规划和云端货币分别保留。Main4 的 `replay-a-v2` 是回放版本。统一比较的 `hardware-cost-surface-v2` 是批宽价表版本。
- **证据等级**　已阅开发集、校准选择、事后机会、独立实现复算、合成反例各有用途。独立复算可以发现错误，不能将已阅样本升级为独立确认。
