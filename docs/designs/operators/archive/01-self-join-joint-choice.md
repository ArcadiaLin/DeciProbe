# OP-01：自连接联合状态与选优事件 Choice 算子

> **状态**：设计规范 + 开发集 D 探索 + 冻结验证（`V_25`） | **对应提案**：[提案汇总 §一.1](../../../discussions/2026-11-30-physical-operator-zoo.md#1-自连接联合状态与选优事件-choice-算子) | **通用规范**：[README.md](../README.md)
> **适用逻辑算子**：二路/多路同表自连接（`R ⋈ R`、`A ⋈ B ⋈ C`） | **开发集 D**：`Q063`、`Q064` | **验证集**：V-record `Q063`/`Q064`；V-query `Q069`、`Q081` 及多路派生任务 `D/V-chain`、`D/V-star`、`D/V-triangle`

---

## 1. 任务契约与设计思路

- **输入**：
  - **二路联合状态模式**：非对角无序对 $\{a, b\}$（$a \neq b$），按确定性次序绑定至中性槽位 $(\text{Item 1}, \text{Item 2})$；互斥完备 4 态空间 $\mathcal{Y}_2 = \{00, 10, 01, 11\}$（均不成立、仅 $1\to 2$、仅 $2\to 1$、双向均成立）。
  - **多路选优展开模式**：固定锚点 $r$ 与 $k$ 条同表候选 $\{s_1, \dots, s_k\}$（或同表小团 $\{a, b, c\}$）；组内选优事件空间（含 `opt_none` 吸收项）。
- **输出**：
  - 4 态联合分布 $q(y),\, y \in \mathcal{Y}_2$ 及边缘分数 $\tilde{p}_{1\to 2} = q(10) + q(11)$、$\tilde{p}_{2\to 1} = q(01) + q(11)$；
  - 选优事件分布 $q_{\mathrm{sel}}(e)$（仅作展开优先级，不等同于独立边匹配概率）；
  - 审计元数据（原始分布、有效质量 $M_{\text{valid}}$、回退标记、资源向量）。
- **结构前提与边界**：
  - 不假设自连接对称、反对称或唯一匹配；无序容器 $\{a, b\}$ 仍严格绑定两条有序边 $(a, b)$ 与 $(b, a)$。
  - 对角对 $(a, a)$（若契约保留）直接走单边逐对判断，不进入 4 态容器。
  - **选优事件与完整状态分离**：两者使用独立问题/读出，不混入同一非互斥选项集。
- **核心思路与闭合路径**：
  1. **二路 4 态联合**：一次前向同时读取 `{Item 1, Item 2}` 并输出双向联合分布，消除 `[D]` 重复编码并保留正反方向比较语境。
  2. **多路选优 + 局部闭合**：避免多路自连接 $2^m$ 状态爆炸（如三元组 6 边对应 64 态），先由选优 `choice` 排序高潜力候选/方向，再对选中项调用 4 态 `choice` 或逐边 `noul` 补齐精确边并组装多路绑定。
  3. **单边局部复核**：当联合分布质量集中于单边分歧（如 $q(10)+q(11)$ 极高仅反向不确定），按校准风险仅复核分歧方向，避免整对双边重算。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline：逐对独立 noul（2 次请求 / 2 次编码 D）"]
        direction TB
        B1["Req 1: input=[P, B(a,b), D(a,b)] | question: noul P(a,b)"] --> O1["p_raw(a→b)"]
        B2["Req 2: input=[P, B(b,a), D(b,a)] | question: noul P(b,a)"] --> O2["p_raw(b→a)"]
    end

    subgraph S["Fair Control (Shared-2B)：共享输入双分支 noul（1 次请求 / 1 次编码 D）"]
        direction TB
        S0["Req 1: input=[P, B_sym(1,2), D(1,2)]"]
        S0 --> S1["q_fwd: noul P(1→2)"]
        S0 --> S2["q_rev: noul P(2→1)"]
    end

    subgraph OP["OP-01：4 态联合状态 Choice（1 次请求 / 1 次编码 D / 1 个联合头）"]
        direction TB
        OP0["Req 1: input=[P, B_sym(1,2), D(1,2)] | question: choice {s_00, s_10, s_01, s_11}"]
        OP0 --> OP1["q(00), q(10), q(01), q(11) -> 边缘化 + 校准 + 局部单边复核"]
    end
```

| 比较维度 | 逐对 Baseline（DM `noul` / LLM 逐对） | `Shared-2B`（Fair Control） | OP-01 联合状态 `Choice`（2-way 4 态） | OP-01 选优展开（多路 $k$ 候选） |
|---|---|---|---|---|
| **基本判断单位** | 单条有序边 $(a, b)$ | 无序对 $\{a, b\}$ 上两条独立边 | 无序对 $\{a, b\}$ 上 4 态联合事件 | 锚点与 $k$ 候选 / 小团组内选优 |
| **每对非对角边请求数** | 2 次 | DM：1 次（2 questions）；LLM：2 次（共享前缀） | **1 次（1 question / 1 forward）** | 1 次粗定位 + 按优先级展开 |
| **`[D]` 编码次数** | 2 次（左右颠倒无法跨方向复用缓存） | 1 次（DM 共享 `input`；LLM 命中前缀缓存） | **1 次（物理单次传输与编码）** | 1 次编码整组候选 |
| **决策头 / 解码步数** | 2 次二元头 / 2 步读出 | 2 次二元头 / 2 步读出 | **1 次 4 分类头 / 1 步读出** | 1 次 $(k+1)$ 分类头 + 局部精判 |
| **跨方向联合信息** | 无 | 弱/无（两个 `noul` 头隔离） | **有（显式 $q(00..11)$ 与单边分歧信号）** | 组内相对竞争优先级 |
| **优化归因** | 基准参照 | **纯共享输入 / 前缀缓存收益** | **缓存外再省 1 次头/调度 + 联合建模与单边复核** | **剪除多路无效展开分支** |

- **附加代价（异列字段扩张）**：同列自连接（$C_L = C_R$）无额外字段开销；异列自连接（$C_L \neq C_R$）须对 `Item 1`、`Item 2` 均渲染并集列 $C_{\cup} = C_L \cup C_R$，导致单次 `[D]` 长度膨胀，需计入 $c_{\mathrm{joint}}$。

---

## 3. 提示词结构与跨模型实现

**统一渲染与绑定规则**：
- **规范槽位**：默认按 `doc_id` 字典序分配 `Item 1 := min(a, b)`、`Item 2 := max(a, b)`；开发诊断增设**槽位交换组**（互换 `Item 1`/`Item 2`）检测位置偏置（$q_{a,b}(10)$ vs $q_{b,a}(01)$）。
- **字段投影**：Baseline 仅渲染当前方向的 $(C_L, C_R)$；`Shared-2B` 与 OP-01 均按固定列序渲染 $C_{\cup}$，并在 `[B]` 中注明两方向各自的合法读取列。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

#### (1) `gemini-decision-1` Baseline：逐对独立 `noul`（非对角对需发 2 次，第二次交换 `Left`/`Right`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] a := Left (visible fields: description_json); b := Right (visible fields: description_json).\n[D]\nLeft.description_json: <Item a field content>\nRight.description_json: <Item b field content>",
  "questions": {
    "edge_ab": {
      "type": "noul",
      "instructions": "[R] Judge an ordered semantic join.\n[E] Use only the supplied fields. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(Left, Right) is established under [E] and [U].",
        "false_description": "P(Left, Right) is false or not established under [E] and [U]."
      }
    }
  }
}
```

#### (2) `gemini-decision-1` Fair Control：`Shared-2B`（单 `input` + 双独立 `noul`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] Two items (Item 1, Item 2) from the same table. Forward (1 -> 2): a := Item 1 (description_json), b := Item 2 (description_json). Reverse (2 -> 1): a := Item 2 (description_json), b := Item 1 (description_json).\n[D]\nItem 1.description_json: <Item 1 field content>\nItem 2.description_json: <Item 2 field content>",
  "questions": {
    "dir_1_to_2": {
      "type": "noul",
      "instructions": "[R] Judge the ordered semantic join for direction (a := Item 1, b := Item 2).\n[E] Use only the supplied allowed fields for each role. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(Item 1, Item 2) is established under [E] and [U].",
        "false_description": "P(Item 1, Item 2) is false or not established under [E] and [U]."
      }
    },
    "dir_2_to_1": {
      "type": "noul",
      "instructions": "[R] Judge the ordered semantic join for direction (a := Item 2, b := Item 1).\n[E] Use only the supplied allowed fields for each role. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(Item 2, Item 1) is established under [E] and [U].",
        "false_description": "P(Item 2, Item 1) is false or not established under [E] and [U]."
      }
    }
  }
}
```

#### (3) `gemini-decision-1` OP-01a：2-way 4 态联合状态 `choice`（推荐 `J4_strict(opt)` 模板）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] Two items (Item 1, Item 2) from the same table. Forward (1 -> 2): a := Item 1 (description_json), b := Item 2 (description_json). Reverse (2 -> 1): a := Item 2 (description_json), b := Item 1 (description_json).\n[D]\nItem 1.description_json: <Item 1 field content>\nItem 2.description_json: <Item 2 field content>",
  "questions": {
    "joint_4state_strict": {
      "type": "choice",
      "instructions": "[R] Evaluate P(a, b) independently in BOTH directions (Forward 1 -> 2 and Reverse 2 -> 1), then select the single mutually exclusive joint truth state.\n[E] Use only the supplied fields. Require strict, explicit textual evidence for EVERY constraint in a direction; topical similarity or partial overlap is NOT sufficient.\n[U] Missing or ambiguous evidence does NOT establish a positive assertion. If neither direction has clear, complete support, select opt_00 (Neither).",
      "criteria": {
        "opt_00": "Neither direction holds (00): P(Item 1, Item 2) is FALSE and P(Item 2, Item 1) is FALSE.",
        "opt_01": "ONLY Forward (1 -> 2) holds (10): P(Item 1, Item 2) is strictly TRUE, while P(Item 2, Item 1) is FALSE.",
        "opt_02": "ONLY Reverse (2 -> 1) holds (01): P(Item 1, Item 2) is FALSE, while P(Item 2, Item 1) is strictly TRUE.",
        "opt_03": "BOTH directions hold (11): P(Item 1, Item 2) is strictly TRUE and P(Item 2, Item 1) is strictly TRUE."
      }
    }
  }
}
```

- **DM 接口约定**（见[键名与顺序敏感度探测](../../../experiments/2026-11-20-gemini-decision-choice-order-and-key-sensitivity.md)）：正文全部置入 `input`（`tagged` 风格），`criteria` 仅放短状态定义；统一采用纯中性字典序键名 `opt_00..opt_03` 并在 `[U]` 中显式强调“证据不足选 `opt_00`”，可显著抑制 4 态 softmax 过自信。
- **反对称 3 态裁剪变体（`J3_antisym`）**：当语义契约或结构审计确认 `11` 态极罕见时（如 `Q063` 0.0%、`Q064` ~1%），可裁剪 `opt_03` 为 3 态 `{opt_00: neither, opt_01: 1->2, opt_02: 2->1}`（与 OP-02a 衔接），进一步降低选项开销并提升小模型判别力。

#### (4) `gemini-decision-1` OP-01b：多路选优事件 `choice`（阶段 1 排序 + 阶段 2 局部验证）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] Anchor r (description_json) and k candidates [C1]..[Ck] (description_json) from the same table, listed in arbitrary order. Candidate pairings are ordered as (a := Anchor r, b := Candidate Ci).\n[D]\nAnchor r.description_json: <Anchor r field content>\n[C1].description_json: <Candidate 1 field content>\n[C2].description_json: <Candidate 2 field content>\n...\n[Ck].description_json: <Candidate k field content>",
  "questions": {
    "select_top_candidate": {
      "type": "choice",
      "instructions": "[R] Given Anchor r and candidates [C1]..[Ck] in arbitrary order, identify which single candidate most strongly satisfies P(Anchor r, Candidate) under [E] and [U], or select None if no candidate has clear support. (This ranks candidates for verification, not an exhaustive match set.)\n[E] Use only the supplied fields. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion.",
      "criteria": {
        "opt_00": "None of [C1]..[Ck] has clear evidence satisfying P(Anchor r, Candidate) under [E] and [U].",
        "opt_01": "Candidate [C1] most strongly satisfies P(Anchor r, [C1]).",
        "opt_02": "Candidate [C2] most strongly satisfies P(Anchor r, [C2]).",
        "opt_0k": "Candidate [Ck] most strongly satisfies P(Anchor r, [Ck])."
      }
    }
  }
}
```

- **阶段 2 闭合**：按 $q_{\mathrm{sel}}$ 优先级对选中候选调用 4 态 `choice` 或逐边 `noul` 闭合；三元组小团 $\{a, b, c\}$ 变体可将 6 条有向边 + `None` 编码为 7 选项 `opt_00..opt_06`，仅决定优先核验顺序。

#### (5) 本地蒸馏 DM：`Tacit-9B`（`/srv/models/decision`）同构映射

| 抽象模块 | `Tacit-9B` 字段 | 说明 |
|---|---|---|
| `[P] + [B] + [D]` | `state` | 置于 `State:` 段；同对/同组命中 vLLM Prefix Cache |
| `[R] + [E] + [U]` | `question` | 置于 `Question:` 段 |
| `[O]` | `options` | Baseline（`kind="noul"`）省去 `options` 读 `Yes/No`；OP-01（`kind="choice"`）传入 4 条状态描述，单步归一化 `A..D` logits |
| `[G] + [A]` | 原生单步读出头 | 零生成 Token；`adaptive=True` 时对 top-2 logprob 间隔小于 $\tau_{\text{tacit}}$ 的低置信样本升级至 CoT 复核 |

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- **Baseline 与 `Shared-2B`**：Baseline 沿用 [prompt_structure.md §3.1](../../prompt_structure.md#31-llm)；`Shared-2B` 共享 `SYSTEM + [P] + [B_sym(Item 1, Item 2)] + [D]` 前缀，仅末尾 `[O]` 分别询问正反两向，末尾拼 `[A] = <think>\n\n</think>\n\n<answer>` 单步 `max_tokens=1` 读取 `TRUE`/`FALSE` logprobs。
- **OP-01a（2-way 4 态联合 `Choice`）**：

```text
SYSTEM
  [R] Judge an ordered semantic join in BOTH directions between two records (Item 1 and Item 2) from the same table.
  [E] Use only the supplied allowed fields for each role. Require support for every constraint in each satisfied direction.
  [U] Missing evidence does not establish a positive assertion; treat unsupported directions as FALSE.
      For an explicit "not mentioned" condition, inspect the complete allowed field view.
  [G] Return exactly one state label inside <answer>...</answer>: A, B, C, or D.

USER, turn 1
  [P] P(a, b): a supplies materials that b can be used with.
  [B] Forward (1 -> 2): a := Item 1 (visible fields := description_json); b := Item 2 (visible fields := description_json).
      Reverse (2 -> 1): a := Item 2 (visible fields := description_json); b := Item 1 (visible fields := description_json).
  [D] Item 1.description_json: <Item 1 field content>
      Item 2.description_json: <Item 2 field content>
  [O] Select the single mutually exclusive joint outcome under [E] and [U]:
      A = Neither direction is established (00): P(Item 1, Item 2)=FALSE and P(Item 2, Item 1)=FALSE.
      B = ONLY Forward (1 -> 2) is established (10): P(Item 1, Item 2)=TRUE and P(Item 2, Item 1)=FALSE.
      C = ONLY Reverse (2 -> 1) is established (01): P(Item 1, Item 2)=FALSE and P(Item 2, Item 1)=TRUE.
      D = BOTH directions are established (11): P(Item 1, Item 2)=TRUE and P(Item 2, Item 1)=TRUE.

ASSISTANT prefix [A] (non-thinking single-step readout; trailing newline required for single-letter A/B/C/D)
  <think>

  </think>

  <answer>
  
```

- **读出与守卫**：`TRUE/FALSE` 读出使用 `[A]=<answer>`（`M_valid≈0.9999`）；单字母多选 `A/B/C/D` 或 `0/A..H` 须在 `<answer>` 后加换行（`[A]=<answer>\n`），否则 `Qwen3.5-9B` 会将约 `84%` 质量压在 `\n` 上（`M_valid≈0.15`）并翻转 argmax。从下一 Token top-20 logprobs 提取目标标签归一化；$M_{\text{valid}} < m_{\min}$（如 $0.90$）或缺失标签时标为异常并强制回退，不静默判假。
- **OP-01b（多路选优）**：`[G]` 改用单字符候选编号（`0`=None，`A..H`=至多 8 候选），防多 Token ID 切分，沿用 `[A]=<answer>\n` 单步读出。

### 3.3 Reranker 与 Embedding 边界

- **Cross-Encoder Reranker（`Qwen3-Reranker-8B`、`bge-reranker-v2-m3`）**：
  - **不支持原生 4 态/选优 `Choice`**：输出头固定为二元 `yes/no` logit 差或单标量，且 Join 模板中 `<Query>` 含 `Left`、`<Document>` 含 `Right`，交换方向无法跨正反复用 `<Query>` 前缀。
  - **合法辅助角色**：固定左锚点时可复用 `<Query>` 前缀做低成本候选粗排（Pre-ranker），为 OP-01 提供候选组 $\{s_1, \dots, s_k\}$；截断遗漏计入 FN。
- **双塔 Embedding（`Qwen3-Embedding-8B`、`bge-m3`）**：
  - **不支持原生 4 态/选优 `Choice`**：双塔独立编码缺乏跨记录交互注意力，无法建模方向性联合相关性。
  - **合法辅助角色**：大规模自连接前置 $O(n)$ 向量召回/分块，缩小送入 OP-01 的无序对集合；编码费用与召回 FN 完整入账。

### 3.4 跨模型实现对照总表

| 模型结构与实例 | 4 态 `Choice` | 多路选优 `Choice` | 相对 Baseline 变化 | `[D]` 复用机制 | 校准与回退 |
|---|---|---|---|---|---|
| **云端 DM** `gemini-decision-1` | 原生支持 | 原生支持（`tagged`） | 2 次 `noul` → 1 次 `choice`；与 `Shared-2B` 分离结构增益 | 单请求 `input` 共享编码 | 必须校准；回退单/双边 `noul` 或强模型 |
| **本地 DM** `Tacit-9B` | 原生支持 | 原生支持 | 2 次 `yes_no` → 1 次 4 态前向，0 解码 Token | 单次前向共享 + vLLM Prefix Cache | 必须校准；支持同模型 `adaptive CoT` |
| **通用 LLM** `Qwen3.5-9B` / `27B` | 协议模拟（`[A]` 单步） | 协议模拟（单字符标签） | 2 次前向 → 1 次前向；相比 `Shared-2B` 省 1 次调度与后缀 | 单次前向共享 / Radix Cache | 监控 $M_{\text{valid}}$；需校准；回退逐对或 thinking |
| **Reranker** `Qwen3-Reranker-8B` / `bge-reranker-v2-m3` | 不支持 | 仅逐项打分排序 | 非算子本体；仅作固定锚点前置粗排 | 同左锚点复用 `<Query>`，正反不共享 | 非校准概率；截断遗漏计入 FN |
| **Embedding** `Qwen3-Embedding-8B` / `bge-m3` | 不支持 | 仅向量近邻召回 | 非算子本体；仅作大规模前置召回 | 记录编码 $O(1)$ 次全表复用 | 弱相似信号；召回漏检计入 FN |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["同表记录集合 R (|R| = n)"] --> SPLIT{"记录对类型"}
    SPLIT -->|"对角对 (a, a)（若契约保留）"| DIAG["直接单边判断 (noul / 逐对 LLM)"]
    SPLIT -->|"非对角无序对 {a, b} (M = n(n-1)/2)"| JOINT["OP-01: 4 态联合 Choice -> 输出 q(00), q(10), q(01), q(11)"]
    JOINT --> GUARD{"读出有效且无接口失败?"}
    GUARD -->|"否"| FB_BOTH["回退：双边独立判断 (a→b) 与 (b→a)"]
    GUARD -->|"是"| MARG["边缘化与独立校准: p_hat(1→2)=Cal(q10+q11), p_hat(2→1)=Cal(q01+q11)"]
    MARG --> DEC["按 (L_FP, L_FN) 比较单边提交风险与局部复核期望收益"]
    DEC -->|"单边低风险"| COMMIT["直接提交该定向边 (TRUE / FALSE)"]
    DEC -->|"单边高不确定/高风险"| FB_ONE["局部单边复核（仅复核分歧方向）"]
    DIAG --> ASM["汇总全部有序边 / 组装多路绑定结果"]
    FB_BOTH --> ASM
    COMMIT --> ASM
    FB_ONE --> ASM
```

### 4.1 概率校准与局部复核判据

- **边缘化与校准**：互斥 4 态仅保证 $\sum q(y)=1$ 自洽，不保证边缘分数 $\tilde{p}_e$ 校准；需经独立校准集或有预算在线校准得到 $\hat{p}_e = f_{\text{cal}}(\tilde{p}_e, \mathbf{x})$（并显式处理跨谓词先验漂移）。
- **单边风险决策**：对定向边 $e \in \{(1\to 2), (2\to 1)\}$，在误差权重 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$ 下：
  $$
  \tau^* = \frac{L_{\mathrm{FP}}}{L_{\mathrm{FP}} + L_{\mathrm{FN}}}, \qquad R_{\text{commit}}(\hat{p}_e) = \min\bigl(L_{\mathrm{FP}}(1-\hat{p}_e),\, L_{\mathrm{FN}}\hat{p}_e\bigr).
  $$
  仅当单边复核预期风险下降超过折算成本 $\lambda c_v$，即 $R_{\text{commit}}(\hat{p}_e) - R_{\text{ver}}(\hat{p}_e) > \lambda c_v$ 时，触发该分歧方向的**局部单边复核**（相比整对回退最多再降一半回退成本）。
- **多路绑定加权**：多路连接中一条假/漏边会放大为多条最终绑定误差，需结合选优分布与估计扇出按贡献分配复核预算。

### 4.2 成本模型与回本边界

设表规模为 $n$，非对角无序对 $M = \binom{n}{2}$（$2M$ 条非对角有序边），省略两侧一致的对角边：
$$
C_0 = 2M \cdot c_0, \qquad C_{\mathrm{op}} = H + M \cdot c_{\mathrm{joint}} + (2M \cdot r_{\mathrm{edge}}) \cdot c_v.
$$
- **回本条件**：单对边际节省 $\Delta c_{\text{pair}} = 2c_0 - c_{\mathrm{joint}} - 2 r_{\mathrm{edge}} c_v > 0$，且规模 $M > H / \Delta c_{\text{pair}}$。
- **分结构成本拆解**：
  - **DM（`gemini-decision-1`）**：$2c_0$ = 2 请求 + 2 次 `[D]` 编码 + 2 `noul` 头；`Shared-2B` = 1 请求 + 1 次 `[D_{\cup}]` 编码 + 2 `noul` 头；$c_{\mathrm{joint}}$ = 1 请求 + 1 次 `[D_{\cup}]` 编码 + 1 个 4 态 `choice` 头。同列长文本且 $r_{\mathrm{edge}}$ 低时，$c_{\mathrm{joint}}/(2c_0) \to 0.5\times$。
  - **本地 LLM / `Tacit-9B`**：同步记录加权 Token 与 Prefix Cache 开/关条件下的真实配对墙钟及 GPU 设备秒。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照与消融矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 编号 | 名称 | 说明 | 检验目的 |
|---|---|---|---|
| `Ref` | 冻结参考标注 | 27B 协议全量逐对标签 | 统一评估 FP/FN、期望效用、Exact 4-state Match 与校准 |
| `B0` | Baseline 机制（逐对） | 每模型独立运行逐对 `noul` / 逐对 LLM | 同模型基准机制（`1.00×` 参照） |
| `B1` | Fair Control（`Shared-2B` / `Shared-kB`） | DM 单 `input` 挂 2 或 $k$ 个 `noul`；LLM 共享前缀双分支 | 分离共享编码/缓存收益与联合/选优机制收益 |
| `B2` | 槽位交换诊断组 | 互换 `Item 1`/`Item 2` 运行 OP-01a | 量化位置偏置与方向对称性（模型适用门控） |
| `OP-01a` | 2-way 联合状态 Choice | `J4_strict(opt)` / `J3_antisym` + 单边局部复核 / 校准 | 检验二路自连接同模型 TPS 与质量—成本前沿 |
| `OP-01b` | 多路选优展开 | `select_k`（$k \in \{2,4,8\}$）+ Stage-2 Top-$m$ 复核（含 `D-star` / `D-chain`） | 检验最优批大小 $k^*$ 与端到端元组效率 |

### 5.2 优势区间与失效边界（经 D 探索与 `V_25` 冻结验证校准）

| 主轴维度 | 已验证的同模型优势区间（`D` → `V` 一致通过） | 已验证失效边界与防护 |
|---|---|---|
| **文本长度与字段重叠** | 中长文本且同列自连接（$C_L = C_R$）：`[D]` 占比高，编码减半收益单调扩大（长文本 Token 降至 `0.62–0.64×`） | 极短文本（固定模板占比高）或异列自连接（$C_{\cup}$ 膨胀），节省收窄 |
| **二路 DM：`OP-01a` vs `Shared-2B`** | `gemini-decision-1` 上 **`J4_strict(D-same-cal)`** 在 `V-record`（`Q063`/`Q064`）与对称 `V-query`（`Q081`）均打赢 `B0` 与 `Shared-2B`（`Tok/E[CorrP]` `0.58–0.67×`、`Tok/TP` `0.48–0.65×`、`ΔL≈0`）；反对称谓词上 `J3_antisym` 进一步降至 `0.34–0.58×` | (1) **对称谓词（`Q081`）严禁启用 `J3_antisym`**（100% 命中失效：`F1=0.000, Tok/TP=∞, Tok/E[TP_P]=3.43×`）；(2) **弱/歧义比较新谓词（`Q069`）**上静态跨谓词校准 `D-pool-cal` 无法阻止误报暴涨（`FP=128, ΔL=+0.20`），须配在线阳性率监测与 `Shared-2B/B0` 回退 |
| **稀疏度与关系形态** | 强 DM（`gemini-decision-1`）在**稀疏有向（`Q063`）、稠密比较（`Q064`）及对称多列（`Q081`）**均保持高判别力（`AUC≈0.94–0.97`） | 弱/噪声比较谓词（如 `Q069` `details_json` 日期误导）或弱小模型（`Qwen3.5-9B` 在 `Q064` 连 `B0` 均近随机）不可直接启用 |
| **模型能力与位置偏置门槛** | `B2` 首项偏置低、支持中性槽位绑定的强 DM（`gemini-decision-1` 偏置 `+0.016/+0.064`） | 9B 级模型（`Tacit-9B`、`Qwen3.5-9B`）存在强首项偏置（`+0.20–+0.36`）；`Tacit-9B` 即使 `J3_antisym` 在 `V-record Q064` 也出现显著质量退化（`ΔL=+0.118 [+0.035,+0.207]`），当前 9B 底座不足以稳定替代同模型 `B0` |
| **多路选优 `OP-01b` 与 `Shared-kB` 分界** | **`gemini-decision-1` 稀疏有向任务最大红利区**：`V-record Q063` 上 `OP-01b(k=4, s=0.70, top2)` 实现 `F1 0.640 > B0 0.615`，五项效率 `0.56–0.63×` 全面优于 `Shared-4B`（`0.65–0.81×`） | (1) `Tacit-9B` 上 `OP-01b` 在 `V-record Q063` 与 `V-query Q069` 的 `Tok/TP` 全面恶化（`1.30–5.03×`）；(2) 多列对比新谓词 `Q081` 上 **`Shared-4B`（`Tok/TP=0.32×`）反超 `OP-01b`（`0.66×`）**，优化器应将 `Shared-kB` 与 `OP-01b` 并列为同级物理候选 |

---

## 6. 历史探索审计（E07）

早期探索（[提案汇总 §一.1](../../../discussions/2026-11-30-physical-operator-zoo.md#实证探索与冻结验证结果e07--qwen35-9b)，代码 `experiments/e07-operator-zoo/src/ops/op01_self_join_joint_choice.py`）**不直接继承结论**，协议偏差如下：
1. **缺少 DM 原语**：仅测了通用 LLM（`Qwen3.5-9B`），未实现 `gemini-decision-1` 或 `Tacit-9B` 原生 `choice` vs `noul`；
2. **Prompt 未对齐规范**：4 态 `SYSTEM` 遗漏 `[U]`、混放 `[O]`，未使用 `[A]` 单步强制读出；
3. **算子未闭环**：未实现单边局部复核，也未实现多路选优展开（`OP-01b`）；
4. **静态校准漂移**：直接将 `D_train` 混合 Platt 校准器无调整迁移至 `V-query`，导致 `(1,5)` 非对称阈值错位。

---

## 7. 开发集 D 初步探索实证（2026-12-01，非冻结验证）

> 以下所有测量严格限定于开发集 `D`（`Q063 D_train_A` 190 对 / 380 边 / 18 正边，`Q064 D_cal` 190 对 / 380 边 / 184 正边，三路 `D-star = Q063(A,B) ∧ Q083(A,C)` 23 真实三元组；零接触 `V` 实体与 `V` 谓词）。遵循 [README.md](../README.md) 口径：**每个模型独立运行 `B0` Baseline 机制并标定为 `1.00×`，所有 `Tokens / Success` 与 `Tokens / E[Success Prob]` 严格限定同模型跨机制对比**。

### 7.1 二路自连接同模型效率对比（`B0` / `Shared-2B` / `J4` / `J4_strict(opt)` / `J3_antisym`）

#### `Q063 (D_train_A)` — `gemini-decision-1`（同模型 `B0 = 1.00×`，`B2` 槽位交换一致率 `93.3%` / 首项偏置 `+0.016`）

| 机制 | 总 Token | AUC | F1 (`TP/FP/FN`) | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/E[JointP]` | `Tok/TP` | `Tok/E[TP_P]` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `B0`: 逐对 `noul` | 241,794 (1.00×) | 0.9695 | 0.706 (`12/4/6`) | 653.5 (1.00×) | 712.2 (1.00×) | 1,598.5 (1.00×) | 20,150 (1.00×) | 22,748 (1.00×) |
| `B1`: `Shared-2B` | 173,527 (0.72×) | 0.9756 | 0.667 (`10/2/8`) | 469.0 (0.72×) | 512.7 (0.72×) | 1,152.8 (0.72×) | 17,353 (0.86×) | 16,879 (0.74×) |
| `OP-01a`: 初版 `J4_raw` | 165,547 (0.68×) | 0.9538 | 0.471 (`12/21/6`) | 469.0 (0.72×) | 486.4 (0.68×) | 1,091.6 (0.68×) | 13,796 (0.68×) | 12,929 (0.57×) |
| `OP-01a`: `J4+SE_fb(6%)` | 179,032 (0.74×) | 0.9437 | **0.710 (`11/2/7`)** | 482.6 (0.74×) | 495.6 (0.70×) | 1,044.5 (0.65×) | 16,276 (0.81×) | 20,297 (0.89×) |
| `OP-01a`: `J4_strict(opt)` | 157,947 (0.65×) | **0.9699** | 0.520 (`13/19/5`) | 443.7 (0.68×) | 455.8 (0.64×) | 1,001.0 (0.63×) | 12,150 (0.60×) | 12,118 (0.53×) |
| `OP-01a`: **`J4_strict_cal`** | 157,947 (0.65×) | 0.9567 | 0.645 (`10/3/8`) | **428.0 (0.65×)** | **438.7 (0.62×)** | **928.2 (0.58×)** | **15,795 (0.78×)** | 20,699 (0.91×) |
| **`J3_antisym`（3 态）** | 142,557 (0.59×) | 0.9461 | 0.609 (`14/14/4`) | **393.8 (0.60×)** | **404.2 (0.57×)** | **874.1 (0.55×)** | **10,183 (0.51×)** | **11,131 (0.49×)** |

#### `Q064 (D_cal)` — `gemini-decision-1`（同模型 `B0 = 1.00×`，`B2` 一致率 `76.7%` / 首项偏置 `+0.064`）

| 机制 | 总 Token | AUC | F1 (`TP/FP/FN`) | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/E[JointP]` | `Tok/TP` | `Tok/E[TP_P]` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `B0`: 逐对 `noul` | 237,956 (1.00×) | 0.9480 | 0.855 (`145/10/39`) | 718.9 (1.00×) | 781.4 (1.00×) | 1,886.9 (1.00×) | 1,641 (1.00×) | 1,758 (1.00×) |
| `B1`: `Shared-2B` | 171,608 (0.72×) | 0.9453 | 0.855 (`147/13/37`) | 520.0 (0.72×) | 563.3 (0.72×) | 1,346.8 (0.71×) | 1,167 (0.71×) | 1,233 (0.70×) |
| `OP-01a`: `J4_oof_cal` | 163,628 (0.69×) | 0.9325 | **0.855 (`148/14/36`)** | 495.8 (0.69×) | 539.8 (0.69×) | 1,280.4 (0.68×) | 1,106 (0.67×) | 1,121 (0.64×) |
| `OP-01a`: **`J4_strict_cal`** | 156,028 (0.66×) | 0.9264 | 0.843 (`145/15/39`) | **478.6 (0.67×)** | **518.6 (0.66×)** | **1,248.4 (0.66×)** | **1,076 (0.66×)** | **1,081 (0.61×)** |
| **`J3_antisym`（3 态）** | 140,638 (0.59×) | 0.9318 | 0.794 (`127/9/57`) | **447.9 (0.62×)** | **461.3 (0.59×)** | **1,099.5 (0.58×)** | 1,107 (0.67×) | 1,115 (0.63×) |

#### `Q063` & `Q064` — 本地 `Tacit-9B` 与 `Qwen3.5-9B`（各自同模型 `B0 = 1.00×`）

| 任务 / 模型 | 机制 | 总 Token | AUC | F1 (`TP/FP/FN`) | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/E[JointP]` | `Tok/TP` | `Tok/E[TP_P]` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `Q063` / `Tacit-9B` | `B0`: 逐对 `yes_no` | 201,134 (1.00×) | 0.9342 | 0.330 (`16/63/2`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| (`B2`: `66.7%` / `+0.201`) | `OP-01a`: `J4_raw` | 146,547 (0.73×) | 0.7641 | 0.265 (`9/41/9`) | 0.70× | 0.65× | 0.60× | **1.30×** | **1.11×** |
| | `J3_antisym` | 126,787 (0.63×) | 0.7807 | 0.222 (`7/38/11`) | 0.60× | 0.55× | 0.52× | **1.44×** | 1.00× |
| `Q064` / `Tacit-9B` | `B0`: 逐对 `yes_no` | 197,106 (1.00×) | 0.9312 | 0.839 (`148/21/36`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| (`B2`: `40.0%` / `+0.350`) | `B1`: `Shared-2B` | 222,566 (1.13×) | 0.8606 | 0.716 (`116/24/68`) | 1.27× | 1.21× | 1.28× | 1.44× | 1.27× |
| | `OP-01a`: `J4_raw` | 144,533 (0.73×) | 0.8571 | 0.662 (`99/16/85`) | 0.85× | 0.75× | 0.73× | 1.10× | 0.91× |
| | **`J3_antisym`（3 态）** | 124,773 (0.63×) | **0.9012** | **0.730 (`115/16/69`)** | **0.69×** | **0.62×** | **0.54×** | **0.81×** | **0.72×** |
| `Q063` / `Qwen3.5-9B` | `B0`: 逐对 LLM (`C_tok`) | 160,073 (1.00×) | 0.9018 | 0.198 (`17/137/1`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| (`B2`: `36.7%` / `+0.350`) | `OP-01a`: `J4_raw` | 101,302 (0.63×) | 0.7327 | 0.172 (`10/88/8`) | 0.54× | 0.54× | 0.51× | **1.08×** | 1.00× |
| `Q064` / `Qwen3.5-9B` | `B0`: 逐对 LLM (`C_tok`) | 168,640 (1.00×) | 0.5252 | 0.560 (`121/127/63`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| (`B2`: `46.7%` / `+0.356`) | `OP-01a`: `J4_raw` | 100,159 (0.59×) | 0.6138 | 0.400 (`55/36/129`) | 0.52× | 0.56× | 0.46× | **1.31×** | **1.13×** |

- **单边局部复核 vs 整对回退（`gemini-decision-1`）**：`Q063`（`risk_thr=0.20`）单边复核 `7.4%`（`~0.758×`）vs 整对 `14.7%`（`~0.832×`），同达 $\Delta L=-0.0026$；`Q064`（`risk_thr=0.30`）单边复核 `16.6%`（`~0.853×`）vs 整对 `24.7%`（`~0.935×`），同达 $\Delta L=+0.0000$。
- **长度分档（`short → med → long`）**：`gemini-decision-1` 的 `J4` Token 比单调下降（`Q063`: `0.750× → 0.693× → 0.641×`；`Q064`: `0.766× → 0.711× → 0.633×`），长文本 `AUC` 达 `0.983–0.986`。

### 7.2 全图 `OP-01b` 扩展（`k ∈ {2, 4, 8}`）vs `Shared-kB` 公平对照（`Q063 D_train_A` 全部 380 边 / 18 正边）

#### `gemini-decision-1`（同模型 `B0 = 1.00×`）

| 机制 | 总 Token | `TP/FP/FN` | F1 | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | Stage-1 特征 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `B0`（`k=1`, 380 calls） | 241,794 (1.00×) | `12/4/6` | 0.706 | 1.00× | 1.00× | 1.00× | 1.00× | baseline |
| `Shared-2B`（200 calls） | 191,377 (0.79×) | `11/2/7` | 0.710 | 0.79× | 0.80× | 0.86× | 0.84× | AUC=0.9701 |
| `OP-01b(k=2, s=0.70, top1)` | 195,114 (0.81×) | `11/3/7` | 0.688 | 0.81× | 0.78× | 0.88× | 0.83× | Top1=16/18, NoneAUC=0.94 |
| `Shared-4B`（100 calls） | 158,512 (0.66×) | `7/2/11` | 0.519 | 0.66× | 0.67× | **1.12×** | 0.85× | 多候选稀释 `noul` 置信度 |
| **`OP-01b(k=4, s=0.70, top1)`** | **148,300 (0.61×)** | **`11/3/7`** | **0.688** | **0.61×** | **0.59×** | **0.67×** | **0.65×** | **S1=0.52×, Top1=14/16, Top2=16/16, NoneAUC=0.92** |
| **`OP-01b(k=4, s=0.70, top2)`** | 172,842 (0.71×) | **`12/4/6`** | **0.706** | 0.71× | 0.69× | 0.71× | 0.72× | **零质量损失（完全复现 B0）** |
| `Shared-8B`（60 calls） | 145,366 (0.60×) | `9/6/9` | 0.545 | 0.61× | 0.62× | 0.80× | 0.72× | AUC=0.9630 |
| **`OP-01b(k=8, s=0.70, top2)`** | **139,764 (0.58×)** | **`10/2/8`** | **0.667** | **0.58×** | **0.55×** | **0.69×** | **0.72×** | **S1=0.44×, Top1=12/12 (100%), NoneAUC=0.89** |
| `OP-01b(k=8, s=0.50, top1)` | **113,273 (0.47×)** | `8/1/10` | 0.593 | **0.47×** | **0.45×** | 0.70× | **0.66×** | 仅复核 13/380 边（受多匹配块限制） |

#### `Tacit-9B`（同模型 `B0 = 1.00×` — 负结果：被 `Tok/TP` 证伪）

| 机制 | 总 Token | `TP/FP/FN` | F1 | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | Stage-1 特征 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `B0`（`k=1`, 380 fwds） | 201,134 (1.00×) | `16/63/2` | 0.330 | 1.00× | 1.00× | 1.00× | 1.00× | baseline |
| `OP-01b(k=2, s=0.50, top1)` | 191,594 (0.95×) | `9/34/9` | 0.295 | 0.89× | 0.87× | **1.69×** | **1.38×** | Top1=12/18, NoneAUC=0.84 |
| `OP-01b(k=4, s=0.50, top1)` | 137,118 (0.68×) | `7/21/11` | 0.304 | 0.62× | 0.57× | **1.56×** | **1.23×** | Top1=9/16, NoneAUC=0.79 |
| `OP-01b(k=8, s=0.50, top1)` | 113,573 (0.56×) | `4/18/14` | 0.200 | 0.51× | 0.46× | **2.26×** | **1.62×** | Top1=5/12, NoneAUC=0.73 |

### 7.3 三路派生自连接 `D-star = Q063(A,B) ∧ Q083(A,C)`（`D_train_A`，23 真实三元组）

- **`gemini-decision-1`**：`Q083` `B0` 具有高区分度（`AUC=0.8664`），但原始 `noul` 概率高度保守（`p_pos_med=0.202, max=0.405 < 0.50`），硬阈值 `0.50` 下各计划均输出 `0` 元组；按连续 **`Tok / E[TupleP]`** 同模型对比：`B0 → B0` 为 `1.00×`（`337,506 tok`），`Shared-2B → B0` 降至 **`0.72×`**，`OP-01b(k=4, s=0.7, t2) → B0` 降至 **`0.80×`**（零召回损失），`OP-01b(k=4, t1) → OP-01b(k=4, t2)` 降至 **`0.79×`**（总 Token `0.65×`）。
- **`Tacit-9B`**：`B0 → B0` 命中 `11/23` 元组（`Tok/TrueTuple = 1.00×`）；两腿连用 `OP-01b(k=4)` 因两阶段召回连乘衰减仅命中 `3–5/23` 元组，`Tok/TrueTuple = 1.66×–2.71×`、`Tok/E[TupleP] = 1.58×–2.60×`，明确不可替代 `B0`。

### 7.4 同模型优势空间总图（进入正式验证的候选配置）

1. **云端原生 DM（`gemini-decision-1`）**：
   - 二路自连接首选 **`J4_strict_cal`**（通用双向）与 **`J3_antisym`**（反对称约束），全维度效率优于 `B0` 与 `Shared-2B`（`0.49×–0.78×`）；
   - 多路/固定锚点稀疏自连接首选 **`OP-01b(k=4, s=0.70, top1/top2)`** 与 **`OP-01b(k=8, s=0.70, top2)`**，在 `Tok/E[CorrP]` 与 `Tok/TP` 上双双击败 `B0` 及公平对照 `Shared-kB`（`0.55×–0.71×`）。
2. **本地蒸馏 DM（`Tacit-9B`）**：仅在反对称稠密比较（`Q064`）上通过 **`J3_antisym`** 建立全面优势（`0.54×–0.81×`）；稀疏 4 态与多路 `OP-01b` 在 `Tok/TP` 上明确失效（`1.30×–2.26×`）。
3. **非思考通用小 LLM（`Qwen3.5-9B`）**：受限于 `B2` 严重首项偏置（`+0.35`）与 `Tok/TP` 退化（`1.08×–1.31×`），不作为 OP-01 的优势载体。

---

## 8. 冻结验证实证（`V-record` & `V-query`，2026-12-01）

> **冻结协议**：完全复用 commit `ff8d4e9` 冻结的提示词与参数（`OP-01a`：`J4_strict(opt)`、`J3_antisym`；`OP-01b`：`k=4, s=0.70, top1/top2`），零提示词微调、零 `V` 标签窥探；Platt 校准器仅由 `D` 集拟合（`V-record` 用同题 `D`，`V-query` 用 `Q063+Q064` 混合 `D`）。切片为标签盲取的确定性子集 `V_25 = sorted(V)[:25]`（25 个隔离实体 / 300 无序对 = 600 有序边；`gemini-decision-1` 共 6,900 次调用与 `Tacit-9B` GPU 2 均 0 错误）。所有指标严格按**同模型跨机制（各模型 `B0 = 1.00×`）**报告。

### 8.1 `V-record`（同谓词新实体：`Q063`、`Q064`）

#### 二路机制对比

| 任务 / 模型 | 机制 | 总 Token | AUC | F1 (`TP/FP/FN`) | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/E[JointP]` | `Tok/TP` | `Tok/E[TP_P]` | 95% 实体聚簇 CI $\Delta L(1,1)$ vs `B0` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`Q063` (`V-record`)**<br>`gemini-decision-1`<br>17/600 (`{00:283,10:10,01:7}`) | `B0`: 逐对 `noul` | 1.00× | 0.9845 | 0.615 (`8/1/9`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | — |
| | `B1`: `Shared-2B` | 0.73× | 0.9773 | 0.571 (`8/3/9`) | 0.74× | 0.73× | 0.73× | 0.73× | 0.74× | `+0.0033 [-0.0052, +0.0156]` |
| | **`J4_strict(D-same-cal)`** | 0.67× | **0.9731** | 0.579 (`11/10/6`) | **0.67×** | **0.64×** | **0.61×** | **0.48×** | 0.74× | `+0.0100 [-0.0139, +0.0389]` |
| | **`J3_antisym`** | 0.60× | 0.9585 | 0.560 (`14/19/3`) | **0.61×** | **0.58×** | **0.57×** | **0.34×** | **0.43×** | `+0.0200 [-0.0105, +0.0607]` |
| **`Q063` (`V-record`)**<br>`Tacit-9B` | `B0`: 逐对 `yes_no` | 1.00× | 0.9013 | 0.255 (`12/65/5`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | — |
| | `J4_strict(D-same-cal)` | 0.69× | 0.7837 | **0.000 (`0/0/17`)** | 0.63× | 0.55× | 0.44× | **`inf`** | **3.78×** | `-0.0883 [-0.1684, -0.0259]`（全判负） |
| | `J3_antisym` | 0.64× | 0.8110 | 0.280 (`7/26/10`) | 0.60× | 0.57× | 0.52× | **1.10×** | 0.93× | `-0.0567 [-0.1173, -0.0035]` |
| **`Q064` (`V-record`)**<br>`gemini-decision-1`<br>287/600 (`{01:144,10:139,00:15,11:2}`) | `B0`: 逐对 `noul` | 1.00× | 0.9459 | 0.834 (`218/18/69`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | — |
| | `B1`: `Shared-2B` | 0.74× | 0.9397 | 0.841 (`224/22/63`) | 0.73× | 0.74× | 0.73× | 0.72× | 0.72× | `-0.0033 [-0.0371, +0.0366]` |
| | **`J4_strict(D-same-cal)`** | 0.67× | 0.9383 | **0.834 (`224/26/63`)** | **0.67×** | **0.67×** | **0.66×** | **0.65×** | **0.62×** | **`+0.0033 [-0.0386, +0.0420]`** |
| | `J3_antisym` | 0.60× | 0.9458 | 0.780 (`192/13/95`) | 0.62× | 0.59× | 0.59× | 0.68× | 0.64× | `+0.0350 [+0.0052, +0.0697]` |
| **`Q064` (`V-record`)**<br>`Tacit-9B` | `B0`: 逐对 `yes_no` | 1.00× | 0.9274 | 0.835 (`232/37/55`) | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× | — |
| | `J4_strict(D-same-cal)` | 0.70× | 0.7838 | 0.640 (`166/66/121`) | 0.86× | 0.76× | 0.81× | 0.97× | 0.79× | **`+0.1583 [+0.0567, +0.2630]`** |
| | `J3_antisym` | 0.64× | 0.8314 | 0.657 (`156/32/131`) | 0.75× | 0.68× | 0.66× | 0.96× | 0.81× | **`+0.1183 [+0.0350, +0.2069]`** |

#### 多路 `OP-01b (k=4, s=0.70)` vs `Shared-4B` on `Q063 (V-record)`

| 模型 | 机制 | 总 Token | `TP/FP/FN` | F1 | `Tok/CorrEdge` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | Stage-1 特征 |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| **`gemini-decision-1`** | `B0` (600 calls) | 1.00× | `8/1/9` | 0.615 | 1.00× | 1.00× | 1.00× | 1.00× | baseline |
| | `Shared-4B` (150 calls) | 0.65× | `7/1/10` | 0.560 | 0.65× | 0.66× | 0.74× | 0.81× | AUC=0.9633 |
| | `OP-01b(k=4, top1, v=24)` | **0.54×** | `6/0/11` | 0.522 | **0.54×** | **0.52×** | 0.72× | 0.70× | **Top1=12/12 (100%), NoneAUC=0.93** |
| | **`OP-01b(k=4, top2, v=48)`** | **0.58×** | **`8/0/9`** | **0.640** | **0.58×** | **0.56×** | **0.58×** | **0.63×** | **F1 严格超 B0，五项全胜** |
| `Tacit-9B` | `B0` (600 fwds) | 1.00× | `12/65/5` | 0.255 | 1.00× | 1.00× | 1.00× | 1.00× | baseline |
| | `OP-01b(k=4, top1/top2)` | 0.77×/0.98× | `7/41/10` / `9/54/8` | 0.215/0.225 | 0.74×/0.96× | 0.67×/0.89× | **1.31×/1.30×** | **1.26×/1.27×** | Top1=8/12, NoneAUC=0.78 |

### 8.2 `V-query`（保留新谓词、新列：`Q081`、`Q069`）

#### `Q081`（对称多列 `description_json + details_json`，38/600 正边，`4state = {00:277, 11:15, 01:6, 10:2}`）

- **`gemini-decision-1` 2-way**：
  - **事前登记失效边界 100% 应验**：裁剪 `11` 态的 `J3_antisym` 彻底崩塌（`TP/FP/FN = 0/0/38, F1 = 0.000, Tok/TP = inf, Tok/E[TP_P] = 3.43×`）；
  - **保留 `11` 态的 `J4_strict(raw / D-pool-cal)` 完胜 `B0` 与 `Shared-2B`**：`AUC = 0.9399`，`F1 = 0.217`（`5/3/33` vs `B0` `4/2/34`、`Shared-2B` `1/1/37`），$\Delta L(1,1) = +0.0000\ [-0.0211, +0.0206]$，五项效率全优（`Tok/CorrEdge = 0.61×`、`Tok/E[CorrP] = 0.58–0.61×`、`Tok/E[JointP] = 0.53–0.61×`、`Tok/TP = 0.49×`、`Tok/E[TP_P] = 0.62–0.74×`；`Shared-2B` 的 `Tok/TP = 2.64×`）。
- **`gemini-decision-1` 多路（`k=4`）**：`OP-01b(k=4, s=0.70, top1)` Stage-1 达 `Top1 = 26/34 (76.5%)`、`Top2 = 32/34 (94.1%)`、`NoneAUC = 0.88`，闭环复现 `B0` 的 `4/2/34` 且 `Tok/TP = 0.66×`、`Tok/E[CorrP] = 0.63×`；而 **`Shared-4B` 在该多列对比题上反成最优**（`8/5/30, F1 = 0.314, Tok/TP = 0.32×, Tok/E[TP_P] = 0.52×`）。
- **`Tacit-9B`**：各机制在阈值 `0.50` 下均保守判负（`0/0/38`，`AUC = 0.83–0.87`）；按连续 `Tok/E[TP_P]` 衡量，`J4_strict` 为 `0.57–0.67×`，`OP-01b k=4 top1` 为 `0.37×`（`Top1 = 23/34, Top2 = 33/34, NoneAUC = 0.83`）。

#### `Q069`（`details_json`“更新版本”，极稀疏 8/600 = 1.33%，`{00:292, 10:4, 01:4}`）—— **跨谓词失效边界**

- **基线与联合状态退化**：`gemini-decision-1` 上 `B0` 仅得 `AUC = 0.7969`、`0/1/8`（`Tacit-9B B0`: `0.7325`, `0/14/8`）；`gemini-decision-1` 的 `J4_strict` 虽将 `AUC` 提至 `0.8526` 并找回 `6/8` 正例（`Tok/E[TP_P] = 0.12×`），但将无关商品的日期先后误判为“更新版本”，致误报暴增至 `125` 条（$\Delta L(1,1) = +0.1967\ [+0.1170, +0.2887]$），且**静态跨谓词校准 `D-pool-cal` 完全无效（`FP = 128`, $\Delta L = +0.2017$）**。
- **多路 `OP-01b k=4`**：在 `Q069` 上 `NoneAUC = 0.62`（`Top1 = 3/8`），`Tok/E[TP_P]` 恶化至 `1.08–1.48×`（`Tacit-9B` 为 `5.03×`），验证了高噪声/弱基线新谓词下不可盲目启用。

### 8.3 冻结验证核心结论

1. **通过验证的核心收益区（`gemini-decision-1`）**：`V-record`（`Q063`、`Q064`）与对称多列 `V-query`（`Q081`）上，`J4_strict` 与 `OP-01b(k=4, s=0.70, top2)` 均稳定交付 **`0.48×–0.67×` 同模型 TPS 效率**且不损质量（`Q063 OP-01b top2` 与 `Q081 J4_strict` F1 甚至严格高于 `B0`）。
2. **验证坐实的三条上线红线**：
   - 对称谓词严禁裁剪 `11` 态（`Q081 J3_antisym` 彻底失效）；
   - 新谓词迁移不能依赖静态 `D-pool-cal`，须增加小样本在线阳性率监测门控（如检测到 `J4` 阳性率异常偏离 `B0` 如 `Q069` 时自动退回 `Shared-2B/B0`）；
   - `Tacit-9B` 在 `V-record Q064` 显著退化（$\Delta L = +0.118$）、稀疏 `OP-01b` 的 `Tok/TP` 全面恶化，证明当前 9B 蒸馏 DM 尚不满足 OP-01 稳定部署门槛；且在优化器计划空间中应将 `Shared-kB` 与 `OP-01b` 并列为同级物理候选。
