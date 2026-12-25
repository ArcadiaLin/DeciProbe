# 语义原语与复用能力实验

目标是研究语义替代、概率与排序、成本—可靠性、行级物化和集合 Aggregate，而非完整查询系统。与总览中旧的“E4 全量 DM 标注待定计划”分开理解：本目录是这次授权的能力探索，没有改动该旧计划或 E2 标注任务。

主讨论与解释：[研究文档](../../../discussions/semantic-join-physical-optimization-design.md)。输入和所有运行产物位于本地忽略目录 `runs/semantic-capabilities/v1/`。

## 冻结范围和来源

- `config/exploration-v1.json` 在首批响应前定义 9 个查询、576 个任务、开发与验证谓词、固定种子、模型模式及主要指标。
- Filter 每题均匀抽 64 条；四道 Join 共享 8 条商品的完整有向方阵，保留自连接对角线。验证谓词留出，但记录有意共享以研究复用；不称为记录独立验证。
- 原始字段与 E2 渲染一致；Q87 的标题／特征与其他 Join 的 description 分开物化，禁止字段泄漏。标签在抽样后读取，不进入模型 payload。
- SemCEB：<https://github.com/utndatasystems/SemCEB>，实际 revision 记录于根 manifest（当前 `fec6bde7d1b23fc751f8701872fafda777a63942`）。Qwen 参照不是人类真值；Q10 另有确定性解析。
- 本地模型 config 哈希、权重文件大小／mtime、SGLang 镜像与启动命令保存于 `deployment.json`。该权重元数据不是完整权重内容哈希。reranker 使用[官方模型卡](https://huggingface.co/Qwen/Qwen3-Reranker-8B)中的 yes/no logits 读出，本地模型卡及 config 可审计。
- 后续实验由早期观测触发，单独冻结版本与计划，不作为预注册的盲测。`ordering-more` 的三组新记录在冻结 rubric 和阈值后选择，排除所有早先排序实验记录。

## 环境与主步骤

```bash
uv sync --project experiments/e04-semantic-capabilities
cd experiments/e04-semantic-capabilities
.venv/bin/python -m unittest -v
.venv/bin/python prepare.py ../../runs/semantic-capabilities/v1
.venv/bin/python decision.py prepare ../../runs/semantic-capabilities/v1
.venv/bin/python decision.py run ../../runs/semantic-capabilities/v1
.venv/bin/python decision.py prepare ../../runs/semantic-capabilities/v1 --mode choice
.venv/bin/python decision.py run ../../runs/semantic-capabilities/v1 --mode choice
```

`prepare` 拒绝覆盖。复现已有结果时用新目录名；不可覆盖旧计划。运行根 `.env` 提供 Gemini 配置，密钥只进入请求头。每一 HTTP 尝试先写 intent，再保存完整响应或脱敏错误；并发有限，无自动重试。

`api.execute(..., retry_failed=True)` 可显式补测已记录的失败项一次；补测保留旧失败，写入 recovery 标记。未决网络 intent 必须先核对，不能当作未调用直接重发。源码及计划哈希在执行前校验，源版本快照位于 `source-snapshots/`。

## 本地资源和执行方式

embedding 使用已有 `127.0.0.1:8002` 服务。独立 Qwen3.8-27B 实例使用 GPU 1、端口 30001；模型启动参数和固定镜像以 `deployment.json` 为准，未向正在打标的 30000 服务追加负载。reranker 在相同固定 SGLang 镜像内用 Transformers 单独加载到 GPU 1，先完成再启动 LLM。

`local_rerank.py` 输出两种 instruction 下的逐任务分数、未填充 Token 数、批执行秒数及峰值显存；完整日志在 `reranker-container.log`。模型加载与推理分开记录。LLM 的诊断短输出失败保持原状，后续约束输出和单 Token 读出使用不同运行目录。

以下所有模式使用 `phases.py prepare ROOT MODE` 冻结，再用 `phases.py run ROOT MODE` 执行：

| MODE | 用途 |
|---|---|
| `embedding` | 复用文档向量与谓词感知查询向量 |
| `llm-short` | 无 thinking、24 Token 自由标签；实际全部格式失败，不掩盖 |
| `llm-thinking` | 预先抽定每题 8 项，与其他模式同输入比较 |
| `summary` | 每个确切字段视图一次行级摘要，属于 Map |
| `decision-cost` | 同一 72 项上独立 noul 和二选一 Choice 的实际成本 |
| `decision-materialized` | 摘要加原文长度的后续 Join 判断；不声称无损 |

`constrained.py prepare/run ROOT` 测试同语义 Prompt 的语法约束标签；`label_head.py prepare/run ROOT` 测试普通 LLM 在明确回答前缀后读一个 TRUE/FALSE Token。后者概率只是在两个标签上的条件读出，不当作原始完整序列概率。

## 有语义结构的编排探索

```bash
# 有限角色状态支持两个 Boolean 事实，剩余关系仍需验证。
.venv/bin/python role_states.py prepare ROOT
.venv/bin/python role_states.py run ROOT
# 真正的集合 Aggregate；与行级 Map 区分。
.venv/bin/python aggregate.py prepare ROOT build
.venv/bin/python aggregate.py run ROOT build
.venv/bin/python aggregate.py prepare ROOT screen
.venv/bin/python aggregate.py run ROOT screen
# 仅改变存在量词／变量绑定说明的诊断版本。
.venv/bin/python binder_probe.py prepare ROOT
.venv/bin/python binder_probe.py run ROOT
# 语义摘要与长度元数据消融。
.venv/bin/python material_ablation.py prepare ROOT
.venv/bin/python material_ablation.py run ROOT
# Choice 反复选取并移除，直到 none；每轮请求和状态单独保存。
.venv/bin/python choice_enumeration.py ROOT
# 固定 rubric 和初始开发记录校准的门限，再验证新记录。
.venv/bin/python order_probe.py prepare ROOT
.venv/bin/python order_probe.py run ROOT
.venv/bin/python order_probe.py analyze ROOT
.venv/bin/python order_validate.py prepare ROOT
.venv/bin/python order_validate.py run ROOT
.venv/bin/python order_validate.py analyze ROOT
.venv/bin/python order_structure.py ROOT
# 强基线：对相同候选／排序配对共享规则或左记录，实际测量布局质量。
.venv/bin/python fanout_baseline.py prepare ROOT
.venv/bin/python fanout_baseline.py run ROOT
.venv/bin/python fanout_baseline.py analyze ROOT
.venv/bin/python ordering_fanout.py prepare ROOT
.venv/bin/python ordering_fanout.py run ROOT
.venv/bin/python ordering_fanout.py analyze ROOT
```

`ROOT` 指新的运行根目录。排序原型用单条记录的 Score 分布建立比较代理，再对不确定配对回退。分布乘积不解释成已校准的配对概率；门限的开发经验误差不保证跨记录或跨谓词风险。对照双方使用相同的自连接身份规则。

排序验证发现少量 Qwen 标签缺失时保留原定记录和全部请求，只在质量分母中明确排除未知标签。首次准备失败原因保存在 `ordering-prepare-failed-01/`，没有通过重采样获得完整或有利结果。

## 分析与解释

```bash
.venv/bin/python analyze.py ROOT
.venv/bin/python extend.py ROOT
.venv/bin/python synthesis.py ROOT
```

分析保留每题阳性数；没有阳性时 Recall/AUC 为未知，不报告完美召回。开发集校准器只拟合开发谓词，验证原语时同时保留原始与校准指标。独立调用和五问题共享调用之间的 Token 差在 72 项上实测校验；其余单原语成本标为可加模型推算，不能冒充全部实际独立调用。

报告整理时修正了一个指标口径：普通 LLM 的硬标签只报告分类指标，不再从 0/1 标签生成虚假的 100% 置信度或概率指标。单标签 logits 的条件概率保留单独的概率分析。原始响应和旧源码版本均保留，分类准确率与任务选择没有改变。

角色筛查、Choice 后接 noul、集合粗筛和标尺回退中的 fine 判断有明确的离线重放部分；所报告的计划成本包含建设及回退模型量，不作为实际在线吞吐或实付账单。所有诊断尝试仍进入总账。

云端仅按[已核实的公开付费标价](https://aistudio.google.com/docs/models/gemini-decision-1#pricing)给出已知用量的情境估算；实际账户支付未知。GPU 本地成本、云端美元、不同 Tokenizer 的 Token 数分别保留；并发与缓存未完全匹配的运行不能用于直接声称延迟优势。物化摊销只针对新判断，重复的完全相同查询应同时给直接方案计入结果缓存。
