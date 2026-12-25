# E15 utility-v2

本轮问题：**在相同样本、相同语义契约和明确的效用目标下，不同模型与
Thinking／读出配置在各数据特征桶内的效用差异是多少？升级收益是否随特征变化？**

本轮不估计 GPU 成本、延迟、经济交叉点，不构造 Router 或新算子。后续成本实验应单独
测量不同工作负载下的 GPU 计算时间；本轮仅保留原始响应和 usage 作为推理溯源。

## 需要纠正的原问题

| 原问题 | v2 处理 |
|---|---|
| Thinking 开关与答案生成／单步读出混在一起 | off/low × generate/readout 四组；分别比较 |
| `Keep your reasoning brief` 限制所有 Thinking 档位 | 去掉长度指令；统一通用 R/E/U/G、P/B/D/O 语义规则 |
| 各 DM 参数档位使用不同 B0 提示词 | 新协议中三档使用相同语义内容与原生 New256 输出适配；不改历史 B0 |
| low 解析失败后用 off 答案代替，掩盖策略身份 | 新协议无修复回退；失败、截断、缺失推理单列且计入效用 |
| YAML 与实际运行脱节，旧样本文件静默复用 | 所有新入口读取同一配置；配置、代码、数据和 tokenizer 指纹变化即拒绝复用 |
| 报告有固定数值及不受数据支持的趋势文案 | 报告由实际 CSV 生成，不自动宣布单调、优势区域或交叉 |
| Join 行被当作独立统计证据 | 以查询／比赛组聚簇 Bootstrap 和整组配对置换，报告组数 |
| 用“某桶显著、另一桶不显著”解释特征效应 | 直接检验最低桶与最高桶的升级效用差 |

## 新比较组

- `qwen4_off_generate` / `qwen4_low_generate`：同一 system/user，原生 off/low，
  相同最终标签格式、解码温度和输出上限。
- `qwen4_off_readout` / `qwen4_low_readout`：相同 TRUE/FALSE 单步概率读出。
  low 复用 **low_generate 的原始推理**，不包含其最终答案；推理不完整时不改用 off。
- 同 Thinking 档位的 generate/readout：观察读出协议的影响。low 两组共享一次推理，
  其相关性是设计的一部分，不视为独立重复。low_readout 是“思考后读出”协议，
  不能声称它与无推理的 off 只差一个内部开关。
- `tdec_2b/4b/9b`：共同语义内容与原生概率输出；接口输出编码与 LLM 不同，
  跨家族差异仍不能完全归因为参数规模。

不按任务或模型挑选最优提示词，不使用领域示例。模型原生接口的输出编码适配与
语义规则分开记录。新模板不是“最佳模板”，而是一套固定的可比协议。

## 效用与统计

沿用项目四组目标 `U_bal/U_hp/U_hr/U_htp`：
`U = (R_TP·TP − L_FP·FP − L_FN·FN) / N`。失败输出不删掉，逐项施加
`−max(L_FP, R_TP+L_FN)`，并报告失败数；这是一项显式评价约定，可在新配置中讨论后修改。

主比较是固定决策。连续概率模型的两折组隔离 Platt 校准及目标阈值策略作为
`oof_tau` 次级结果单列，不与“同读出方式的 Thinking 效应”混称。
置信区间与检验条件于本次分桶和校准结果，不代表未经接触的新保留集确认。

分桶仅依据输入特征，在所有档位使用同一批样本。主长度变量为数据字符数，避免
把某档提示词开销定义为通用文本长度。BM25、实体重合、约束计数沿用历史特征缓存，
明确视为任务相关代理变量；不从相关性声称其因果作用。缺失值单独成桶，重复分位点合并，
二维边界两个轴都保存。报告每桶样本数、组数、正负例数、失败数、效用与配对差。

## 运行

在项目根目录使用已有环境：

```bash
experiments/semstats-semceb-sf1000/.venv/bin/python experiments/e15-feature-regime-analysis/scripts/run_utility.py prepare
experiments/semstats-semceb-sf1000/.venv/bin/python experiments/e15-feature-regime-analysis/scripts/run_offline_analysis.py --source historical
```

`prepare` 不调用模型，生成可审阅的 `protocol.json`（配置、源数据、选样和提示词示例）。
更改配置时使用 `--config PATH`；已有输出的协议指纹不匹配时必须使用新 `run_dir`。
历史与新协议输出隔离，旧 E14/E15 产物保留。历史重分析仍是原来的提示词与修复策略，
不能作为新四组公平对照的结论。

新一轮推理需先确定样本规模、目标和请求预算，再对已准备的协议运行，例如：

```bash
experiments/semstats-semceb-sf1000/.venv/bin/python experiments/e15-feature-regime-analysis/scripts/run_utility.py infer --tier qwen4_low_generate --max-requests 100
```

`--max-requests` 是本次命令的 HTTP 尝试上限，含传输重试，不会自动扩展；
相同协议可断点续跑。先完成 `qwen4_low_generate`，再运行 `qwen4_low_readout`。
所有配置档位在同一选样池上完成后，运行 `run_offline_analysis.py --source current`。
不完整配对池会报错，不通过删掉未完成样本生成漂亮的报告。

旧 `run_controlled_gpu.py` 已停止提供 C1/C2 成本扫描入口；历史实现仅供追溯。
当前配置中的 8192 是共享 completion 上限，尚未执行新推理；正式运行前需要检查
截断率并冻结该上限，不因观察到某一档质量较差而事后单独放宽。
