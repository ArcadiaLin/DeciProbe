# 工作负载的长度、选择率与指令核查

[工作负载提案](experimental-workloads.md) · [逐题统计](workload-matrix.csv) · [画像时的英文谓词及修订建议](workload-predicates.csv) · [指令配置](workload-instructions.yaml)

**2026-12-18，CPU 数据画像。** 主表只接纳具有现成外部答案的查询。每个来源的监督字段和允许推导方式见下文。模型运行用于取得执行观测和复现指定参照，禁止用预测补全评测答案。本轮未调用模型，指令判断基于渲染检查和来源定义。

## 1. 同时覆盖九种长度与选择率组合

长度采用完整逐项请求的输入 Token 中位数，包含模板、字段名和正文。选择率按来源标注的阳性比例计算。以下边界用于描述负载，不进入优化器或分组门控。分带根据开发数据选择，正式测试按同一边界重新报告实收分布，禁止看到结果后换题。

| 逐项输入 | 稀疏，低于 10% | 中间，10% 至不足 30% | 稠密，至少 30% | 合计 |
|---|---|---|---|---:|
| 短，低于 200 | 4 · GoEmotions 三题、BANKING77 | 1 · AG News | 4 · Movie 过滤两题、FEVER 两题 | 9 |
| 中，200 至不足 600 | 1 · ESCI 互补 | 4 · ESCI 无关、两道跨表匹配、PQA maybe | 5 · Movie 连接两题、ESCI 精确及替代、PQA yes | 10 |
| 长，至少 600 | 4 · Enron 两题、BioDEX、法规能源 | 2 · 法规金融、法规主题连接 | 2 · 法规贸易和农林渔业 | 8 |
| 合计 | 9 | 7 | 11 | 27 |

**均衡比较。** 保留全量来源等权主表。补充一张九格等权表，在每格内先平均同来源的谓词配对差，再平均来源，最后每格占 1/9。逐格列出原始任务和来源数。若出现空格或某格没有可算的归一化差，标明缺口，暂停九格总分。少数格只有一个来源，格间差异只用于描述。避免人为删减正例，也不重复抽取同一来源充数。

**优先看两条同候选对照。** ESCI 固定 25,003 对商品，用互补、无关、精确三个谓词覆盖 4.95%、16.29%、44.15%。MultiEURLEX 以同一批英文法规分别判能源、金融、贸易，训练侧为 2.01%、15.71%、55.65%。这两组可观察谓词变化时优化器会否切换计划，仍混有难度差异。另以法规过滤和法规 × 主题连接的相同文档子集检查长文本放在成员侧和共享侧的代价。固定主题的 Filter 与 Join 中该主题的切片共用来源标签，计算成本时保留 Join 实际访问的其他主题，不把共享请求免费分给单个配对。

**测量边界。** [CSV](workload-matrix.csv) 的评测目标量与画像样本量分列。旧八题和 ESCI 新谓词用已查看的 E16 开发切分，BioDEX 限原 125 篇。Movie 连接用 SF 2000 去重后全域。新增来源只用训练侧或 PubMedQA 非测试部分。GoEmotions、BANKING77、MultiEURLEX 的分类表连接分别随机抽取 400、200、500 个左实体，与 28、77、21 个类别做表积。其他画像按相应切分全量统计阳性率。按 Python 随机种子 20261218 无放回抽至多 512 项，使用本地 0.8B New256 分词器和 D2 模板估计中位数、P90。未采集的新谓词用 CSV 的 profile_predicate。201 Token 的 Amazon–Google 接近切点，指令冻结后须复测。实际组长、组内阳性数、共享占比、模型判阳率须另报，不能从该表直接推算。

## 2. 外部答案如何取得

| 来源 | 可用答案与限制 |
|---|---|
| Movie、FEVER | 使用现有情感标签、给定证据下的支持或反驳标签。Movie 同向和反向由两个情感标签相等或不同确定，按官方评测去重 |
| Enron | 提及取 mentions_entity，合取取 fraudulent。单独非新闻过滤在域外未知，退出评测 |
| ESCI、[DeepMatcher](https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md) | 只评来源给出的配对。ESCI 取 E/S/C/I 对应类别，两道匹配直接读取 label。未列配对不能当负例 |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)、[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) | 商业新闻取来源类别，银行意图逐个与单一来源意图对照。仅传文本和待判断的类别描述 |
| [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions)、[MultiEURLEX](https://huggingface.co/datasets/nlpaueb/multi_eurlex) | 使用发布的多标签集合成员关系。保留并列阳性，法规使用英文原文与[官方一级主题名称](https://github.com/nlpaueb/multi-eurlex/blob/master/data/eurovoc_descriptors.json)。不能把原文和译文当成独立文档 |
| [PubMedQA](https://github.com/pubmedqa/pubmedqa) | 只用 PQA-L，yes 和 maybe 各自与 final_decision 比较。屏蔽 LONG_ANSWER、模型预测和其他派生字段 |
| [BioDEX](../../experiments/e11-dataset-construction/README.md) | 训练侧固定 100 个反应，来源列表给出成员标记。保留历史任务并单列，未列项是来源负类，缺少独立语义排除证据 |

**拒绝自行补标。** 冻结前按候选键检查外部答案唯一、非空、类别合法和作用域一致。缺失时优先修复来源版本、映射或解析错误，仍有缺失的任务不进入完整标注主表。不从模型输出、同义词规则或未标记配对猜测答案。来源标签也可能有噪声，不能统一声称人工逐对审核。

## 3. 指令是否与任务相符

[逐项 D2](../../experiments/e16-bucket-criteria/src/prompts.py) 的真假问题、[存在性及唯一见证](../../experiments/e17-operator-structure/src/structures.py) 的事件空间都能表示这些谓词。逐题检查了两成员渲染，输出分别为二选一、二选一、四选一。以下建议只影响下一次协议冻结，未修改已采模板。谓词、分组顺序、消息字节有变化均需新观测。

1. **分组最值得改的是见证指令。** 存在性明确说每个成员分别和共享记录配对，唯一见证只问有多少项满足。Join 版建议复用存在性的配对说明，并写明逐项独立判断，再按本组满足数选 none、唯一位置或 multi。即使原任务只有一个正确意图，也可能在其他组中，当前组允许为空。多标签任务允许同组多个阳性。逐项、存在性与见证必须引用同一谓词。分数、阈值和录取策略不写进指令。
2. **Enron 必须区分旧定义和来源定义。** 旧指令举 Raptor、LJM 两例。[Stretto 来源代码](https://github.com/DataManagementLab/stretto/blob/6a540eab0581fa7e4b2605421839bfc3dde77eae/reasondb/evaluation/benchmarks/curated.py#L189-L208)列 Raptor、Deathstar、Chewco、Fat Boy。对已用 1,000 封邮件做不区分大小写的子串检查，四名称覆盖 79 个来源阳性中的 76 个，另命中 0 个负例。旧两例覆盖 69 个阳性，另命中 1 个负例。这只说明词表关联，不能据此重标，也不等于指令收益。保留旧题回归，正式采集采用来源定义，并补同四名称的免费词法对照。
3. **交代类别边界。** ESCI 区分精确、替代、互补与无关，不能将低相关直接等同无关。GoEmotions 的 neutral 独立说明。PubMedQA 的 maybe 指证据支持不确定的结论，避免把字段缺失直接当 maybe。实体匹配需要明确允许哪些元数据差异，不能只比较标题。对 Movie、FEVER 保持原判别条件。BioDEX 需区分实际报告与背景提及，保留来源标签局限。
4. **长文本先检查上下文。** 以种子 20261218 打乱原文，按顺序取无重叠满组，在唯一见证模板下实测。Enron 实体过滤 500 条逐项均可编码，四项组 0/125、八项组 1/62 超限。法规贸易过滤 11,000 条逐项有 19 条达到或超过 32,768 Token，四项组 33/2,750、八项组 50/1,375 超限。该检查含逐项本身超限的成员，实际分桶需重算。组超限先尝试合法小组或逐项，逐项仍超限时保留候选与失败原因，单列覆盖率。参考判决不完整时不得宣称全域参考效用，不截断全文后套用原标签。

**复现位置。** 训练侧样本与归档位于 `references/datasets/workload-profile/`。本地 `runs/e11-dataset-construction/workload-profile/` 中的 `sources.csv` 记录下载地址和 SHA-256，`inspect_profile.py` 的默认模式及 `eur` 参数分别生成两组画像，`check_length.py` 检查原文与拼组长度。旧查询、SemBench 和 PubMedQA 沿用各自来源记录。以上只验证覆盖、渲染和长度，判别质量及修订后的收益尚待同档配对实验验证。
