# 提示词基本结构规范（LLM / DM / Reranker / Embedding）

> **历史版本**　保留提交 `2ca90b4` 时的设计与实验口径，文中的“当前”指原文撰写时。见[现行设计](../README.md)与[对应文档](../prompt_structure.md)。

本文档定义面向四类模型原语的**基础提示词抽象结构（以 Baseline 为准）**，作为各类物理算子复用与扩展的共同基准，不展开具体算子的独立设计。

实际算子设计与验证中，若任务条件、接口能力或实验发现需要调整本规范，Agent 可以提出修改请求，说明原因及对语义契约、前缀复用和成本比较的影响，经确认后更新本文档。

---

## 1. 设计目标与核心原则

1. **按抽象顺序组织，而非僵化套用字面格式**
   不强制每个 Prompt 字面照搬固定标签，但要求严格按照“稳定性从高到低”的抽象模块顺序组织输入。
2. **前缀缓存友好（理论可算、引擎可命中）**
   跨请求不变的系统规则、查询谓词与共享文本前置，随候选或输出事件变化的部分后置；由此在理论上可直接按最长公共前缀（LCP）核算缓存复用成本，在实践中也能最大化命中 Prefix/Radix Cache。
3. **语义契约同构、成本差异可归因**
   不同模型与算子共享同一套证据规则、缺失规则与允许字段视图，避免因提示词结构或输出格式长度不一致而扭曲成本与质量对比。

---

## 2. 九大抽象模块

| 模块 | 内容与职责 | 典型稳定性（缓存层级） |
|---|---|---|
| `R` | 角色与任务类型（Filter / 有方向 Join 判断者） | 全局 / 同类任务不变 |
| `E` | 证据规则（仅依赖提供字段，要求支持全部约束，禁止臆测） | 全局 / 同类任务不变 |
| `U` | 缺失与未知规则（缺失不构成肯定；显式“未提及”须核查完整允许字段） | 全局 / 按谓词类型不变 |
| `G` | 通用输出编码（`<answer>TRUE</answer>`、单字母或模型原生输出协议，不改变真假定义） | 同类接口不变 |
| `P` | 目标查询谓词（含明确变量名与允许字段引用） | 同查询不变 |
| `B` | 变量绑定与可见字段域（变量 → 有序角色 → 允许字段投影） | 同查询 / 同锚点不变 |
| `D` | 实际记录文本数据（按 `B` 的固定字段顺序无损渲染） | 共享容器 / 锚点内不变，随候选变化 |
| `O` | 本次输出事件定义（在 `[E]` 与 `[U]` 下精确界定 TRUE/FALSE 或多态选项语义） | 随分支或算子动作变化 |
| `A` | 回答起始前缀（如 `<think>\n\n</think>\n\n<answer>`，位于输入末尾，用于单步读出） | 固定后缀，计入输入 Token |

---

## 3. 按照模型分类的模板设计（以 Baseline 为准）

### 3.1 LLM

适用于通用自回归 LLM（如 `Qwen3.5-9B`、`Qwen3.8-27B`）。按 `SYSTEM: R → E → U → G`、`USER: P → B → D → O`（可选 `ASSISTANT: A`）组织：

```text
SYSTEM
  [R] Judge an ordered semantic join.
  [E] Use only the supplied fields. Require support for every constraint.
  [U] Missing evidence does not establish a positive assertion.
      For an explicit "not mentioned" condition, inspect the complete allowed field view.
  [G] Return exactly <answer>TRUE</answer> or <answer>FALSE</answer>.

USER, turn 1
  [P] P(a, b): a supplies materials that b can be used with.
  [B] a := Left;  visible fields := description_json.
      b := Right; visible fields := description_json.
  [D] Left.description_json:  <field content>
      Right.description_json: <field content>
  [O] TRUE means P(a, b) is established under [E] and [U].
      FALSE means it is false or not established under those rules.
```

- **Filter Baseline**：将 `[R]` 改为单表过滤判断，`[B]/[D]` 仅包含单条记录的允许字段。
- **单步读出协议 `[A]`**：非思考模式下，可在输入末尾拼接固定回答前缀（如 `<think>\n\n</think>\n\n<answer>`）并做单步 `max_tokens=1` logprob 读出；思考模式下则保留完整推理生成并单列计费。
- **前缀复用特性**：Join 按 `(Left, Right)` 排序扫描时，同左锚点共享 `R → E → U → G → P → B_L → D_L` 前缀。

---

### 3.2 DM（以 Gemini Decision 1 接口为准）

适用于 TypeSafe System One / Gemini Decision 1 接口。核心特点是**单次前向直接输出决策头概率分布**，无自回归解码，且支持单个 `input` 下挂载多个 `questions` 共享输入编码。

**统一抽象结构（先固定模块顺序，再映射到 JSON 接口）**：

```text
INPUT (shared across all questions in one request)
  [P] P(a, b): a supplies materials that b can be used with.   # 跨谓词共享时移入各 question 的 [Instructions]
  [B] a := Left;  visible fields := description_json.
      b := Right; visible fields := description_json.
  [D] Left.description_json:  <field content>
      Right.description_json: <field content>

QUESTION (<q_id>, type = noul | choice | score)
  [Instructions]
    [R] Judge an ordered semantic join (or rate/select according to the task).
    [E] Use only the supplied fields. Require support for every constraint.
    [U] Missing evidence does not establish a positive assertion.
        For an explicit "not mentioned" condition, inspect the complete allowed field view.
  [Criteria]   # 对应模块 [O]，按三种原生原语分别组织
    - noul   : {true_description, false_description}
    - choice : {opt_00: <event 0>, opt_01: <event 1>, ...}   # 互斥完备事件
    - score  : [<level_1 (lowest)>, ..., <level_L (highest)>] # 有序标尺档位
```

**JSON 接口模板（覆盖 `noul` / `choice` / `score` 三种原语）**：

```json
{
  "model": "<dm-model-id>",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] a := Left (description_json); b := Right (description_json).\n[D] Left.description_json: <field content>\nRight.description_json: <field content>",
  "questions": {
    "verdict_noul": {
      "type": "noul",
      "instructions": "[R] Judge an ordered semantic join.\n[E] Use only the supplied fields. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(a, b) is established under [E] and [U].",
        "false_description": "P(a, b) is false or not established under [E] and [U]."
      }
    },
    "verdict_choice": {
      "type": "choice",
      "instructions": "[R] Select the single mutually exclusive outcome under [E] and [U].\n[E] Use only the supplied fields. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion.",
      "criteria": {
        "opt_00": "Event 0 description (anchored to [E] and [U]).",
        "opt_01": "Event 1 description (anchored to [E] and [U])."
      }
    },
    "verdict_score": {
      "type": "score",
      "instructions": "[R] Rate the strength of support (or target rubric level) strictly under [E] and [U].\n[E] Use only the supplied fields.\n[U] Missing evidence does not establish a positive assertion.",
      "criteria": [
        "Level 1 (lowest): Fields explicitly contradict the condition or lack all required detail.",
        "Level 2: Weak or partial evidence; required constraints are not established.",
        "Level 3: Moderate or borderline support.",
        "Level 4: Strong support for required constraints.",
        "Level 5 (highest): Explicit, unambiguous support for all constraints."
      ]
    }
  }
}
```

- **Baseline 约定**：逐项 Filter / 逐对 Join Baseline 使用单问题 `type = "noul"`；`Filter` 时 `input` 仅含单条记录允许字段。
- **三原语共性**：`noul`、`choice`、`score` 共享同一份 `INPUT` 与 `[E]`/`[U]` 规则，仅在 `type` 与 `[Criteria]`（即 `[O]` 事件空间）上区分；输出为原生概率分布，不把响应 JSON 字符数计作生成 Token。

---

### 3.3 Qwen3-Reranker

适用于 `Qwen3-Reranker-8B`（及同系列 Cross-Encoder Reranker）。遵循官方 Instruction-Aware 模板，以单步 `yes` / `no` logit 差经 Softmax 得到相关性分数（不视作已校准的真值概率）：

**模块映射**：
- `SYSTEM`（官方固定）← `[R] + [G]`
- `<Instruct>` ← `[E] + [U]` 的精简任务说明
- `<Query>` ← `[P]`（Filter 直接放谓词；Join 放谓词 + 左侧锚点 `[B_L][D_L]`）
- `<Document>` ← `[B][D]`（Filter 放候选记录；Join 放右侧候选 `[B_R][D_R]`）
- `ASSISTANT` 后缀 `[A]`（官方固定）← `<think>\n\n</think>\n\n`，读取下一 token 的 `yes` / `no` 概率

**Baseline 模板**：

```text
SYSTEM (fixed)
  Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".

USER
  <Instruct>: Judge strictly based on the provided fields. Require explicit support for all constraints; missing evidence does not satisfy a positive assertion.
  <Query>: [P] <predicate> (For Join, append Left anchor fields here)
  <Document>: <candidate record allowed fields>

ASSISTANT prefix [A]
  <think>

  </think>

```

- **前缀复用特性**：固定查询（Filter）或固定左锚点（Join）扫多个候选 `<Document>` 时，`SYSTEM + <Instruct> + <Query>` 构成完全共享前缀。

---

### 3.4 Qwen3-Embedding

适用于 `Qwen3-Embedding-8B` 双塔向量编码。官方模型支持 Instruction-Aware Query 编码，而 Document 侧保持纯文本编码以便跨查询复用向量索引：

**模块映射**：
- **Query 侧**（按查询或左锚点编码一次）：`Instruct: <[R]+[E] 任务说明>\nQuery: <[P] (+ Join 时的 Left 允许字段)>`
- **Document 侧**（按记录允许字段编码一次，可跨查询缓存复用）：`<[B][D] 允许字段无损渲染文本>`（不加 `Instruct:` 前缀）

**Baseline 编码模板**：

```text
# Filter Query 向量（单查询编码 1 次）
Instruct: Given a semantic filter condition, retrieve records whose fields explicitly satisfy all constraints.
Query: <predicate [P]>

# Join Left 向量（每个左记录编码 1 次）
Instruct: Given a semantic join condition and a Left record, retrieve Right records that satisfy the ordered relationship.
Query: Condition: <predicate [P]>
Left (<allowed cols>): <Left field content>

# Document / Right 向量（每条记录按允许字段编码 1 次，可跨查询复用）
<Record allowed field content>
```

- **相似度与决策边界**：向量余弦相似度仅作为廉价打分信号（非校准概率），必须经独立校准或风险门控后用于预筛与回退，不能直接等同于二元真值判断。
