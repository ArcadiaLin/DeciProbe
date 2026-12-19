# 提示词结构与判别读出

本规范用于固定 Filter 和有方向 Join 的语义契约、输入组织与计费边界。首版使用 T-Decision-1 的 `noul`、`choice`、`score`。复用实验记录时，实际字节和读出以相应冻结渲染器为准。

## 1. 九个模块

新设计按 `R/E/U/G → P/B/D/O → A` 组织和审查。模块说明每段信息的职责，模型适配器将其映射到接口要求的位置。检查不同判断结构时，先对齐每个成员的正例语义，再检查如何打包、输出和回退。

| 模块 | 约定 |
|---|---|
| `R` 任务 | 单表过滤、定向配对、组判断或指定标尺评分 |
| `E` 证据 | 只依据允许字段，肯定判断须支持全部约束 |
| `U` 缺失 | 缺失证据不能证明肯定断言。显式“未提及”需检查完整允许字段 |
| `G` 输出协议 | 使用原语允许的标签集合，固定标签与事件的对应关系 |
| `P` 谓词 | 保留变量方向、否定、比较关系及量词 |
| `B` 绑定 | 明确左右别名、字段投影、共享侧与成员顺序 |
| `D` 数据 | 按冻结字段顺序和渲染规则提供允许的证据 |
| `O` 事件 | 明确二元命题、互斥完备状态或有序标尺及其方向 |
| `A` 回答前缀 | 由模型模板生成，实际编码部分计入输入 Token |

相同前缀便于核对输入差异。当前双向注意力部署禁用前缀缓存，跨请求的相同文本每次计费。一次请求内共享锚点、复用已经物化的观测、减少请求或改用其他档位才会改变实际工作量。

## 2. 现有记录的物理格式

[E16 实际配置](../../experiments/e16-bucket-criteria/config/active_e02_semceb.yaml)与 [E17 配置](../../experiments/e17-operator-structure/config/default.yaml)对四档均使用 `D2_famB_g5`，包括 9B。旧协议表中的 9B D1 适用于相应历史实验。重放时须核对记录的协议、结构模板和输入哈希。

[逐项渲染器](../../experiments/e16-bucket-criteria/src/prompts.py)采用 `oss-new256-ascii-v1`。D2 单条 user 消息的实际顺序如下，尖括号表示渲染结果。

```text
Decide using the state below. Return only the label of the best option.
State:
<JSON 编码的记录或共享记录与有序成员>
Question:
<任务、判别条件或标尺问题>
Options:
<标签 1>: <事件 1>
<标签 2>: <事件 2>
...
```

D2 把字段绑定和正文放在 `State`，把问题与谓词放在 `Question`，把事件语义放在 `Options`。证据与缺失规则的显式程度随冻结模板而异。例如 S2 明写两条规则，S0 使用简短的字段约束。复现时不能擅自补写九段标签、添加 system 消息或把谓词移到正文前面。

1. 对 `state` 使用冻结的 JSON 编码。按选项的插入顺序从 New256 取标签，保留 `option_keys` 和事件位置。
2. 应用单 user 轮模板，`add_generation_prompt=True`，`enable_thinking=False`。核对回答前缀后各标签能以单 Token 追加，且 ID 与检查点的 `new256-profile.json` 一致。
3. SGLang `/generate` 请求按标签 ID 读取单步 logprob。冻结参数包括 `max_new_tokens=1`、`temperature=1.0`、`top_p=1.0`、`top_k=-1`、`min_p=0.0`。按选项集合归一化，保存原生分布及有效标签总质量 `label_mass`。
4. 记录输入 Token、缓存 Token、模板与输入版本、无效或溢出状态。模型原生分布用于后续校准，`label_mass` 与某个事件的正确率分开检验。

## 3. 结构与事件的对应

[E17 结构渲染器](../../experiments/e17-operator-structure/src/structures.py)为 `e17_structures_v3`。组内每个成员沿用同一逐项谓词。Join 共享同一实体时只渲染一次共享侧，调整展示顺序不能改变谓词方向。

| 结构 | 事件与顺序 | 读出边界 |
|---|---|---|
| S0 · `noul` | `false, true` | 单项 `prob_true` 经冻结读出得到逐项判断 |
| S1 · `noul` | 全组不满足、至少一项满足 | `p_group_positive` 对应整组 OR |
| S2 · `choice` | `none, only_1, …, only_m, multi`，$m$ 为实际成员数 | `only_i` 表示只有第 $i$ 项满足。`multi` 表示至少两项满足。回退范围由控制器选择 |
| S4 · `score` | 特定任务定义的五档等级，保留完整向量 | Q064 比较描述详尽程度，Q063 是负对照，RotoWire 使用球员得分区间 |

**位置核对**　S2 的 Item 编号从 1 开始，`witness_index` 从 0 开始。若有四个成员，`only_2` 指向 `member_item_ids[1]`。若仅有一个成员，直接走 S0。保留 `choice_probs` 的全部选项，便于重放不同排除阈值。沿 S2 返回的正例都要由同档 S0 确认。

**标尺核对**　双侧比较使用两份等级向量。E17 累加左等级严格高于右等级的乘积项，众数同档标为残差。把该组合分数解释为条件概率需要相应的独立性依据或联合分布。RotoWire 使用单份向量，证据未建立时另行回退。

## 4. 模板变更与可比性

重放可以改变路由阈值和复核范围。更改指令、选项内容或顺序、字段绑定、组内成员、标尺或读出协议时，须重新核对动作身份。已采集的概率只能回答原输入对应的问题。新请求要记录模型与 tokenizer 版本、渲染器、模板哈希、实际输入哈希、标签映射、推理参数及[成本](model-cost-catalog.md)。

<a id="v2-instructions"></a>

## 5. 按任务装配 V2 指令

[指令目录](workload-instructions.yaml)以 `task_id` 关联[工作负载表](workload-matrix.csv)。先从 `tasks` 取谓词和输入表名，再从 `datasets` 取算子、候选域和有序字段，最后按 `structures` 组装问题和事件。长度、选择率、外部答案和参考判决均不传给模型。

| 改动位置 | 用途 |
|---|---|
| `selection.task_id` | 例如从 `esci_complement` 切到 `esci_exact`，沿用相同商品对与字段 |
| `predicate_version` | `profile` 复现画像谓词。仅有候选修订的 8 题可选 `proposed`，逐项和两种约简同步切换 |
| `witness_version` | `original` 沿用 E17 问法。`scoped` 仅改唯一见证的问题，明确配对关系和当前组可为空 |
| `structure`、`group_size`、`model` | 逐项用 1，约简目标组长用 4 或 8。尾组按实际成员数展开，单项走逐项。档位不改写谓词 |

在项目根目录运行下例，可预览所选任务的单条 user 消息。示例用占位文本检查结构，真实请求必须从相同候选域按绑定投影。新增任务可复用已有输入表，新来源需另声明绑定并核对外部答案覆盖。

```python
import json
from pathlib import Path
import yaml
from system.layer2.acquisition.common import P, ST

cfg = yaml.safe_load(Path("docs/designs/workload-instructions.yaml").read_text())
sel = cfg["selection"]
task = cfg["tasks"][sel["task_id"]]
data = cfg["datasets"][task["input"]]
pred = task["predicates"][sel["predicate_version"]]
meta = dict(data, predicate=pred, _shared_alias=data.get("shared_alias"))
op, kind, n = data["op"], sel["structure"], sel["group_size"]
structure = cfg["structures"][kind]
template = structure["question"]
assert sel["model"] in cfg["protocol"]["models"]
assert n in ([structure["group_size"]] if kind == "S0" else cfg["inputs"]["group_sizes"])

def record(alias, i):
    return {f: f"sample {alias}.{f} {i}" for f in data["bindings"][alias]["fields"]}

if kind == "S0":
    row = {a: record(a, 1) for a in data["bindings"]}
    state, _, _ = P.build_tdecision_item(cfg["protocol"]["id"], meta, row)
    template = template[op]
else:
    shared, member = ST.resolve_sides(meta)
    anchor = record(shared, 1) if shared else None
    members = [record(member, i) for i in range(1, n + 1)]
    build = {"S1": ST.build_group_existence_item, "S2": ST.build_count_witness_item}
    state, _, _ = build[kind](meta, anchor, members)
    n = len(members)
    if kind == "S2":
        template = template[sel["witness_version"]]

rules = cfg["rules"]
question = template.format(
    n=n, scope=rules["scope"][op].format(n=n), condition=P.format_condition(op, pred),
    evidence=rules["evidence"], missing=rules["missing"],
)
options = {}
for event in structure["options"]:
    indices = range(1, n + 1) if event.get("repeat") == "members_1_to_n" else [None]
    for i in indices:
        options[event["key"].format(i=i)] = event["text"].format(i=i)
lines = [f"{code}: {text}" for code, text in zip(P.NEW256_LABELS, options.values())]
print(cfg["protocol"]["user"].format(
    state_json=json.dumps(state, ensure_ascii=False), question=question, options="\n".join(lines),
))
```

**接入边界**　目录用于选型和核对。示例复用冻结渲染器的 State、字段引用和标签表，从 YAML 读取问题及选项。现有采集入口接受单任务配置，需要另给无标签 JSONL 路径、摘要和输出位置，不能直接传入整份目录。`scoped` 目前仅供预览，正式采集前需在渲染器中独立版本化。谓词和问法的对照每次只改一项，变更请求按 §4 重新核对。

<a id="31-llm"></a>

[历史提示词规范](archive/prompt_structure.md)保留了外部模型对照和旧接口模板。早期算子文档引用的自回归模板见[归档 §3.1](archive/prompt_structure.md#31-llm)。
