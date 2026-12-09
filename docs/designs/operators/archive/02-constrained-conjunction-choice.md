# OP-02：约束压缩与合取联合状态 Choice 算子

> **状态**：已完成规范设计、D 集探索与 `V_25` 冻结验证 | **对应提案**：[提案汇总 §1.2](../../../discussions/2026-11-30-physical-operator-zoo.md#2-约束压缩与合取联合状态-choice-算子)
> **适用逻辑算子**：带反对称/传递约束的自连接（二元/三元）、同绑定多谓词合取 Join / Filter | **开发集 D**：`Q064`（2-way 3 态、3-way 7 态）、`Q064 ∧ Q070`（同列高选择率合取）、`Q064 ∧ Q083`（同列稠密×稀疏合取）、`D-conj = Q062 ∧ Q083`（同列双稀疏合取） | **验证集**：V-record `Q064`、`Q064 ∧ Q070` / V-query `V-conj = Q079 ∧ Q082`（异列稀疏合取）

---

## 1. 任务契约与设计思路

- **输入 / 输出**（区分两类子算子，均保持语义契约 $\mathcal S$ 与完整候选域 $\Omega$ 不变）：
  - **OP-02a（代数约束压缩 Choice）**：
    - **2-way 3 态（`J3_antisym`）**：输入有序化无序对 $\{d_1, d_2\}$（$d_1 < d_2$，排除对角线）及单谓词 $P$，在反对称前提下裁剪 `11`，输出 3 态分布 $q \in \Delta(\{\texttt{00}, \texttt{10}, \texttt{01}\})$，边缘化为 $p_{12} = q(\texttt{10})$、$p_{21} = q(\texttt{01})$。
    - **3-way 7 态（`T7_absorb`）**：输入无序三元组 $\{d_1, d_2, d_3\}$（$d_1 < d_2 < d_3$，覆盖 6 条有向边 $(d_1,d_2),(d_2,d_1),(d_1,d_3),(d_3,d_1),(d_2,d_3),(d_3,d_2)$），在严格全序前提下将无约束 $2^6 = 64$ 态压缩为 $3! = 6$ 个严格全序态加 1 个吸收态 $G$（表示存在平局 `00`、双向同时成立 `11` 或 3-环），输出 7 态分布 $q \in \Delta(\{\pi_1,\dots,\pi_6, G\})$；严格全序上的每条有向边边缘概率为 $p_{u\to v} = \sum_{\pi: u \succ_\pi v} q(\pi)$，吸收态质量 $q(G)$ 触发三元组局部回退。
  - **OP-02b（同绑定合取联合状态 Choice：`Conj4`）**：
    - 输入同一有序绑定 $(a, b)$（非对角，$a \neq b$）上的两个语义谓词 $P_1(a,b)$、$P_2(a,b)$ 及各自允许列投影的并集 $D_\cup = \Pi_{\mathrm{col}(P_1)\cup\mathrm{col}(P_2)}(a, b)$；
    - 输出 4 态联合分布 $q \in \Delta(\{\texttt{00}, \texttt{10}, \texttt{01}, \texttt{11}\})$（分别表示 $\neg P_1 \land \neg P_2$、$P_1 \land \neg P_2$、$\neg P_1 \land P_2$、$P_1 \land P_2$），直接读取合取概率 $q(\texttt{11})$（必要时兼读边际 $p_1 = q(\texttt{10})+q(\texttt{11})$、$p_2 = q(\texttt{01})+q(\texttt{11})$），绕开独立性近似 $p_1 p_2$ 与 Fréchet 区间松弛。
- **结构前提与边界**：
  - **OP-02a**：反对称/传递性不能仅从自然语言字面推定，必须在 D 上审计真实标签违规率；`J3_antisym` 若用于对称或允许双真谓词将制造不可修复的 FN（已在 OP-01 的 `Q081` 上证伪）；`T7_absorb` 必须保留吸收态 $G$，但若模型对 $G$ 发生保守坍缩，则退化为全量回退。
  - **OP-02b**：必须保留两个原谓词及各自字段绑定，**不得重述为一个模糊单谓词**；合取任务同时面对真实系统的**短路执行基线（`B0-ShortCircuit`）**——先执行选择率更低或字段更短的谓词 $P_1$，仅对通过项执行 $P_2$。
- **闭合路径与核心思路**：
  - `T7_absorb` 仅在 $q(G)$ 低于阈值且 6 条边校准风险满足提交条件时一次提交全部 6 条边，否则将该三元组拆回逐对/共享对复核；注意三元组本身只覆盖所有有序对的一个覆盖划分（Steiner 三元组系或不相交打包），未覆盖边按 2-way 路径补齐。
  - `Conj4` 对低置信/边界配对回退到双 `noul` 或逐谓词短路复核，输出完整有序绑定 $(a,b)$ 的最终布尔合取判定。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline B0：独立 noul 与短路执行"]
        B1["2a 3-way B0: 6 次独立编码 [D] + 6 个 noul"]
        B2["2b B0-Full: P1 独立编码 + P2 独立编码"]
        B3["2b B0-SC: 先跑稀疏/短列 P1 -> 仅阳性再跑 P2"]
    end
    subgraph FC["Fair Control：共享输入公平对照"]
        F1["2a Shared-6B: 单次编码 (d1,d2,d3) + 6 个独立 noul"]
        F2["2b Shared-Conj2B: 单次编码 D_union + 2 个独立 noul (P1, P2)"]
        F3["2b Conj-Direct-noul: 单次编码 D_union + 1 个合取 noul (P1 AND P2)"]
    end
    subgraph OP["OP-02：约束压缩与合取 Choice"]
        O1["OP-02a T7_absorb: 单次编码 (d1,d2,d3) + 1 个 7 态 choice (6 全序 + G)"]
        O2["OP-02b Conj4: 单次编码 D_union + 1 个 4 态 choice -> 直接读 q(11)"]
    end
```

| 维度 | `B0-Full` | `B0-ShortCircuit`（2b 实用基线） | `Shared-6B` / `Shared-Conj2B`（Fair Control） | `Conj-Direct-noul`（单头对照） | `OP-02a (J3 / T7)` | `OP-02b (Conj4)` |
|---|---|---|---|---|---|---|
| 基本判断单位 | 单边 / 单谓词 | 先 $P_1$ 后条件 $P_2$ | 共享上下文多独立 `noul` | 同绑定单合取 `noul` | 无序对（3 态）/ 三元组（7 态） | 同绑定双谓词 4 态 |
| DM 请求数 | 2（2-way）/ 6（3-way）/ 2（2b） | $1 + \hat{\pi}_1$（2b） | **1** | **1** | **1** | **1** |
| `[D]` 文本编码次数 | 2 / 6 / 2 | $L_1 + \hat{\pi}_1 L_2$ | 1（编码 $D_\cup$） | 1（编码 $D_\cup$） | **1**（三元组省 $3\times$ 相对 2-way） | 1（编码 $D_\cup$） |
| 决策头 / 解码步 | 2 / 6 / 2 个 `noul` | $1+\hat{\pi}_1$ 个 `noul` | 6 / 2 个 `noul` | 1 个 `noul` | **1 个 `choice`**（3 或 7 选项） | **1 个 `choice`**（4 选项） |
| 跨边/跨谓词相关性 | 无（需 $p_1 p_2$ 独立假设） | 条件执行隐含相关 | 无联合头（独立打分） | 隐式合取（无状态拆解） | 显式反对称 / 严格全序结构 | 显式读出 $q(\texttt{11})$ 与单边满足态 |
| 优化归因 | 基线 | **执行顺序短路红利** | **纯共享输入缓存红利** | 缓存 + 省 1 头 | 缓存 + 省 5 头 + 拓扑压缩 | 缓存 + 省 1 头 + 联合事件显式化 |

- **结构性附加代价**：
  1. **OP-02a (`T7_absorb`)**：3 条记录拼入同一上下文导致单次输入长度扩大 $1.5\times$（相对 2-way），且 7 个全序选项文本更长；一旦吸收态 $q(G)$ 触发回退，前期三元组开销成为沉没成本。
  2. **OP-02b (`Conj4`)**：若 $P_1$ 与 $P_2$ 使用**不同列**（如 `V-conj`: `features_json` + `description_json`），联合输入被迫对全量记录编码列并集 $D_\cup$，而 `B0-ShortCircuit` 仅对通过 $P_1$ 的极少阳性编码第二列，造成严重的**异列膨胀代价**。

---

## 3. 提示词结构与跨模型实现

严格遵循 `prompt_structure.md` 的 `R/E/U/G/P/B/D/O/A` 顺序。确定性渲染规则：
- `OP-02a`：无序对/三元组按 `doc_id` 字典序固定填入 `Record 1 / Record 2 (/ Record 3)`；诊断位置偏置时执行循环置换 `B2`（3-way 交换 `(1,2,3) → (2,3,1)`）。
- `OP-02b`：保留原有序绑定 `Left := a, Right := b`，列并集按固定顺序渲染，每个字段以 `### <Label> (<col>)` 标注；DM `criteria` 键名统一采用字典序中性键 `opt_00..opt_kk` 防服务端重排。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

#### (1) `gemini-decision-1` — OP-02a 3-way 7 态（`T7_absorb`）与 Fair Control（`Shared-6B`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] Directed predicate P(X, Y): <predicate_text>\n[B] Compare all 6 ordered pairs among Record 1, Record 2, and Record 3 (distinct records; same field schema).\n[D]\nRecord 1:\n<fields(d1)>\n\nRecord 2:\n<fields(d2)>\n\nRecord 3:\n<fields(d3)>",
  "questions": {
    "order7": {
      "type": "choice",
      "instructions": "[R] Classify the strict total ordering among Record 1, Record 2, and Record 3 under P(X, Y) (where X > Y means P(X, Y) is TRUE and P(Y, X) is FALSE).\n[E] Rely strictly on [D]. A strict total order requires all 3 unordered pairs to have a clear winner with no ties, no mutual TRUE, and no cycle.\n[U] Choose opt_06 ONLY if at least one pair is tied/incomparable, mutually TRUE, or forms a cycle under [D].",
      "criteria": {
        "opt_00": "Strict order: Record 1 > Record 2 > Record 3 (P(1,2), P(2,3), P(1,3) TRUE; reverses FALSE).",
        "opt_01": "Strict order: Record 1 > Record 3 > Record 2 (P(1,3), P(3,2), P(1,2) TRUE; reverses FALSE).",
        "opt_02": "Strict order: Record 2 > Record 1 > Record 3 (P(2,1), P(1,3), P(2,3) TRUE; reverses FALSE).",
        "opt_03": "Strict order: Record 2 > Record 3 > Record 1 (P(2,3), P(3,1), P(2,1) TRUE; reverses FALSE).",
        "opt_04": "Strict order: Record 3 > Record 1 > Record 2 (P(3,1), P(1,2), P(3,2) TRUE; reverses FALSE).",
        "opt_05": "Strict order: Record 3 > Record 2 > Record 1 (P(3,2), P(2,1), P(3,1) TRUE; reverses FALSE).",
        "opt_06": "Not a strict total order: at least one pair is tied/neither, mutually TRUE, or cyclic."
      }
    }
  }
}
```

- **`Shared-6B`（Fair Control）**：复用完全相同的 `input`，将 `questions` 替换为 6 个独立 `noul` 问题头 `e12, e21, e13, e31, e23, e32`，每头各自判定 `P(Record i, Record j)`。
- **2-way `J3_antisym`**：沿用 OP-01 已验证的 `opt_00..opt_02` + 严格 `[U]` 模板（见 `01-self-join-joint-choice.md §3.1`）。

#### (2) `gemini-decision-1` — OP-02b 合取 4 态（`Conj4`）vs `Shared-Conj2B` vs `Conj-Direct-noul`

```json
{
  "model": "gemini-decision-1",
  "input": "[P]\nP1(Left, Right): <predicate_1>\nP2(Left, Right): <predicate_2>\n[B] Left := Record A (visible fields: <union_cols_A>); Right := Record B (visible fields: <union_cols_B>). Evaluate P1 using only P1's allowed fields and P2 using only P2's allowed fields.\n[D]\nLeft:\n<fields_union(a)>\n\nRight:\n<fields_union(b)>",
  "questions": {
    "conj4": {
      "type": "choice",
      "instructions": "[R] Classify the joint truth state of (P1(Left, Right), P2(Left, Right)).\n[E] Rely strictly on [D]. Evaluate P1 and P2 independently against their exact stated conditions; do not merge them into a looser condition.\n[U] Default to FALSE for any predicate not explicitly established by its allowed fields.",
      "criteria": {
        "opt_00": "Neither holds: P1(Left, Right) is FALSE and P2(Left, Right) is FALSE.",
        "opt_01": "Only P2 holds: P1(Left, Right) is FALSE and P2(Left, Right) is TRUE.",
        "opt_02": "Only P1 holds: P1(Left, Right) is TRUE and P2(Left, Right) is FALSE.",
        "opt_03": "Both hold: P1(Left, Right) is TRUE and P2(Left, Right) is TRUE."
      }
    }
  }
}
```

- **`Shared-Conj2B`（Fair Control）**：复用相同 `input`，`questions` 放 2 个独立 `noul`：`p1`（判 `P1(Left, Right)`）与 `p2`（判 `P2(Left, Right)`）。
- **`Conj-Direct-noul`（单头对照）**：复用相同 `input`，`questions` 放 1 个 `noul`：`both`（判 `BOTH P1(Left, Right) AND P2(Left, Right) are established`）。
- **`B0-Full` / `B0-ShortCircuit`**：分别只编码单谓词允许列发送单头 `noul`；`B0-SC` 先全量运行低选择率/短列谓词 $P_1$，仅对 $\hat{p}_1 \ge \theta_{\mathrm{sc}}$ 的配对发送 $P_2$。

#### (3) 本地蒸馏 DM：`Tacit-9B`（`/srv/models/decision`）同构映射
- `state` 与 `gemini-decision-1` 的 `input` 同构；`T7_absorb` 使用 `kind="choice"` + 7 项 `options`（内部映射单字符标签 `A..G`）；`Conj4` 使用 `kind="choice"` + 4 项 `options`（`A..D`）；`Conj-Direct-noul` 与 `B0` 使用 `kind="yes_no"`（`Y/N`）。`Tacit-9B` 单前向仅支持单问题，故 `Shared-Conj2B` 需共享前缀的 2 次前向（前缀缓存对比见 §3.2）。

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- **单步 logprob 模板（`T7_absorb` / `Conj4`）**：`SYSTEM` 放 `[R][E][U][G]`，`USER` 放 `[P][B][D][O]`，`ASSISTANT` 预填 `[A]=<answer>\n`（**强制加尾部换行 `\n`**，避免 OP-01 发现的 84% 概率被 `\n` 抢占问题），单步 `max_tokens=1, logprobs=20` 读出 `A..G`（7 态）或 `A..D`（4 态）并检查 $M_{\mathrm{valid}} \ge 0.90$。
- **`Shared-Conj2B`（LLM Fair Control）**：先发送 `P1` 触发 Radix KV Cache，随后在同一 worker 上立即发送共享 `[P][B][D]` 前缀的 `P2`，真实计量 `prompt_tokens` 与 `cached_tokens`。

### 3.3 Reranker 与 Embedding 边界

- **原生不支持**：双塔 Embedding（`Qwen3-Embedding-8B` / `bge-m3`）与标量 Cross-Encoder Reranker（`Qwen3-Reranker-8B` / `bge-reranker-v2-m3`）均只输出单标量相关分，**无法表达 3/7 态严格全序方向或双谓词 4 态合取联合分布**。
- **合法辅助角色**：在同列双稀疏合取（如 `D-conj`）中，仅可作为前置召回候选预筛（对应 OP-14/OP-15），且须计入漏召回 FN 与嵌入建设成本。

### 3.4 跨模型实现对照总表

| 模型类别 | 具体模型 | `OP-02a (J3 / T7)` | `OP-02b (Conj4)` | `[D]` 复用机制 | 校准与回退要求 |
|---|---|---|---|---|---|
| 云端原生 DM | `gemini-decision-1` | 原生 `choice`（3/7 态） | 原生 `choice`（4 态）+ `Shared-Conj2B` + `Direct-noul` | 单 `input` 零输出 Token | 需 D 集 Platt 校准；`q(G)` 高时拆回逐对 |
| 本地蒸馏 DM | `Tacit-9B` | 原生 `choice`（`A..G`） | 原生 `choice`（`A..D`） | 单次前向 | 监测位置偏置与 `G` 坍缩；弱于阈值回退 |
| 本地自回归 LLM | `Qwen3.5-9B` / `27B` | 单步 logprob `A..G` | 单步 logprob `A..D` | 共享前缀 Radix Cache | 强制 `[A]=<answer>\n` + $M_{\mathrm{valid}} \ge 0.90$ 守卫 |
| Reranker / Embedding | `Qwen3-Reranker/Embed-8B` | 不支持（无方向/多态头） | 不支持（单标量） | 行级向量可复用 | 仅作前置召回，不独立实现 OP-02 |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["输入候选域 (2-way 对 / 3-way 三元组 / 同绑定合取对)"] --> ROUTE{"前置准入检查: 列重叠与稀疏度"}
    ROUTE -->|"异列或首谓词极稀疏 (2b)"| SC["B0-ShortCircuit: 先跑 P1, 仅阳性跑 P2"]
    ROUTE -->|"满足准入条件"| OP["OP-02 主算子前向 (J3 / T7 / Conj4)"]
    OP --> GUARD{"读出有效 (M_valid >= 0.90) 且无异常?"}
    GUARD -->|"否"| FB["局部回退: 逐对/逐谓词 B0 或 Shared-2B"]
    GUARD -->|"是"| ABS{"2a 3-way: 吸收态 q(G) > tau_G?"}
    ABS -->|"是"| FB
    ABS -->|"否"| CAL["D 集校准: q -> 校准边际/合取后验 p_hat"]
    CAL --> DEC{"边界不确定度落入复核带?"}
    DEC -->|"是"| FB
    DEC -->|"否"| OUT["按 Bayes 阈值 L_FP/(L_FP+L_FN) 提交最终结果"]
    FB --> OUT
    SC --> OUT
```

### 4.1 概率校准与局部复核判据

- **OP-02a (`T7_absorb`)**：对 6 条有向边 $(u, v)$ 计算严格全序边缘概率 $q_{u\to v} = \sum_{\pi: u\succ_\pi v} q(\pi)$；若 $q(G) > \tau_G$ 或 $\min_e \max(q_e, 1-q_e) < \tau_{\mathrm{edge}}$，整组三元组回退至 2-way `B0`（或 `Shared-2B`），否则经 D 拟合的 Platt 校准 $\hat{p}_e = \sigma(a \operatorname{logit}(q_e) + b)$ 按 Bayes 阈值 $t^* = L_{\mathrm{FP}} / (L_{\mathrm{FP}} + L_{\mathrm{FN}})$ 提交 6 条边。
- **OP-02b (`Conj4` / `Shared-Conj2B` / `B0-SC`)**：
  - `Conj4` 直接取 $q_{11} = q(\texttt{opt\_03})$，经 D 拟合的校准器得 $\hat{p}_{11}$；当 $\hat{p}_{11}$ 落入不确定区间 $[\theta_{\mathrm{lo}}, \theta_{\mathrm{hi}}]$ 时回退至 `B0-SC` 复核。
  - `B0-ShortCircuit` 顺序运行：先评估较稀疏/较短列谓词 $P_1$ 得到校准概率 $\hat{p}_1$；仅当 $\hat{p}_1 \ge \theta_{\mathrm{sc}}$ 时评估 $P_2$ 得 $\hat{p}_2$，最终合取后验取 $\hat{p}_{11} = \hat{p}_1 \hat{p}_2$（若 $P_1$ 被短路则 $\hat{p}_{11} = \hat{p}_1 \cdot \bar{p}_{2|1=0} \approx 0$）。对高召回权重 `(1,5)`，须下调 $\theta_{\mathrm{sc}}$（例如 $\theta_{\mathrm{sc}} \le t^*$）以防短路漏召回。

### 4.2 成本模型与回本边界

记单条记录/对的字段长度 $L_1 = |\mathrm{col}(P_1)|, L_2 = |\mathrm{col}(P_2)|, L_\cup = |\mathrm{col}(P_1)\cup\mathrm{col}(P_2)|$，单 `noul` 问题头固定指令开销 $q_0$，多态 `choice` 问题头开销 $q_c$，固定校准成本 $H$，回退率 $r$：

- **OP-02a (`T7_absorb` 覆盖 6 条边 vs `B0` 6 次独立 `noul`)**：
  $$C_0^{(6)} = 6(2L + q_0) = 12L + 6q_0, \qquad C_{\mathrm{T7}} = (3L + q_{\mathrm{T7}}) + r \cdot C_{\mathrm{fb}}$$
  在无回退理想情况下，$3L$ 对比 $12L$ 有高达 **$4\times$ 的理论输入压缩**（相对 2-way `Shared-2B` 的 $6L$ 仍有 $2\times$ 压缩）；但若 $r$ 接近 $1$（吸收态 $G$ 坍缩），$C_{\mathrm{T7}} \approx 3L + q_{\mathrm{T7}} + C_{\mathrm{fb}} > C_0^{(6)}$，立即亏损。
- **OP-02b (`Conj4` vs `B0-Full` 与 `B0-ShortCircuit`)**：
  $$C_{\text{B0-Full}} = L_1 + L_2 + 2q_0, \qquad C_{\text{B0-SC}} = (L_1 + q_0) + \hat{\pi}_1(L_2 + q_0), \qquad C_{\text{Conj4}} = (L_\cup + q_{\mathrm{c4}}) + r \cdot C_{\mathrm{fb}}$$
  - **对比 `B0-SC` 的精确回本条件**（$C_{\text{Conj4}} < C_{\text{B0-SC}}$）：
    - **同列场景**（$L_\cup = L_1 = L_2 = L$）：回本等价于 $(q_{\mathrm{c4}} - q_0) + r C_{\mathrm{fb}} < \hat{\pi}_1 (L + q_0)$。可见当首谓词通过率 $\hat{\pi}_1$ 较高（例如稠密合取 $\hat{\pi}_1 \gtrsim 0.25$）且 $r$ 较低时，`Conj4` 省去约 $\hat{\pi}_1 L$ 的重复编码；当 $\hat{\pi}_1 \ll 0.05$（双稀疏）时，`B0-SC` 仅约 $1.03L$，`Conj4` 难以跑赢。
    - **异列场景**（$L_\cup = L_1 + L_2$）：回本等价于 $(1 - \hat{\pi}_1) L_2 + (q_{\mathrm{c4}} - (1+\hat{\pi}_1)q_0) + r C_{\mathrm{fb}} < 0$——只要 $\hat{\pi}_1$ 不接近 $1$，**异列合取上 `Conj4` 在结构上严格劣于 `B0-ShortCircuit`**。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照与消融矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 组别 | 机制 | 作用 |
|---|---|---|
| `Ref` | 冻结 27B 协议金标签 | 评测参考真值（`D-conj`/`Q064∧Q070`/`V-conj` 均取非对角交集 $y_1 \land y_2$） |
| `B0-Full` | 同模型逐边/逐谓词独立 `noul` | 严格机制基线（各模型自身 `1.00×` 基准） |
| `B0-SC` | 同模型短路执行（先稀疏/短列 $P_1$，仅 $\hat{p}_1 \ge \theta_{\mathrm{sc}}$ 跑 $P_2$） | OP-02b 必须击败的强实用基线 |
| `FC-Shared` | `Shared-6B`（2a 3-way）/ `Shared-Conj2B`（2b） | 剥离纯共享输入缓存红利 |
| `FC-Direct` | `Conj-Direct-noul`（2b 单 `input` + 单合取 `noul`） | 剥离“4 态联合事件”相对“单头合取判断”的净增量 |
| `B2-Perm` | 3-way 循环置换 `(1,2,3)→(2,3,1)` 位置偏置诊断 | 检验 3 记录同时比较的排序一致性与首项偏置 |
| `OP-02a` | `J3_antisym`（2-way 3 态）、`T7_absorb`（3-way 7 态 + 局部回退） | 验证代数约束压缩收益与吸收态坍缩边界 |
| `OP-02b` | `Conj4`（同绑定 4 态 `choice` + 校准 + 局部复核） | 验证联合事件读出在不同列重叠与选择率下的优势域 |

### 5.2 优势区间与失效边界（经 D 探索与 `V_25` 冻结验证校准）

| 主轴 | 已验证优势区间 | 已验证失效边界与防护措施 |
|---|---|---|
| **代数前提与 3-way 压缩（OP-02a）** | **已验证（Cloud DM 强获胜）**：在严格全序成立率 $\ge 85\%$ 的强比较自连接（`Q064`）上，`gemini-decision-1` 的 `T7_absorb (D-cal) + S6/B0 (qG > 0.50)`（回退率 `7.5%`）在 `V-record` 上达成 `Tok=0.32×`、`Tok/TP=0.29×`、`F1=0.854`（高于 `B0 0.839` 与 `Shared-6B 0.844`），$\Delta\mathcal{L}_{11}=0.0000$，**显著击败 `B0` 与 `Shared-6B (0.43×)`** | 非反对称/对称谓词严禁启用；若严格全序率低或吸收态触发率 $r > 50\%$，须退回 `Shared-6B` 或 `J4_strict` |
| **模型原语与容量（OP-02a）** | 云端原生 DM `gemini-decision-1` 彻底摆脱吸收态坍缩（`V` 预测 `G` 仅 `32.5%`，7 态精确率 `53.8%`）；本地 `Tacit-9B` 在 `qG > 0.35` 下可作预算受限备选（`Tok=0.58×`, `F1=0.833` vs `0.867`） | **`Qwen3.5-9B` 确认失效**：对 `83.8%–86.2%` 三元组坍缩至吸收态 `G`（7 态精确率仅 `13.8%`），证实 E07 的 `G` 坍缩系 9B LLM 容量限制 |
| **同绑定合取（OP-02b `Conj4`）** | **无独立优势区间（已证伪/被支配）**：即便在最有利的同列双高选择率 `Q064 ∧ Q070` 上，全机制公平校准后 `Conj4` 在 `V-record` 发生跨谓词召回退化（`F1=0.162`, `Tok/TP=1.90×`），被 `B0-SC-cal`（`Tok=0.60×`, `F1=0.409`, `Tok/TP=0.60×`）与 `Shared-Conj2B`（`0.69×`, `F1=0.279`）双双支配 | **优化器规则：淘汰 `OP-02b (Conj4)` 与 `Conj-Direct-noul`**；同绑定合取默认采用 **`B0-ShortCircuit`**（先跑选择率更低或字段更短的谓词），仅当两谓词共享重列且首谓词校准通过率极高（$>65\%$）时考虑 `Shared-Conj2B` |
| **列重叠度与选择率（OP-02b）** | `B0-ShortCircuit` 在异列稀疏（`V-conj: 0.49×`）、同列稀疏×稀疏（`D-conj: 0.50×`）、同列稠密×稀疏（`Q064∧Q083: 0.61×`）与同列双稠密（`Q064∧Q070: 0.60–0.74×`）四个象限全面占优 | 异列合取（`V-conj = Q079∧Q082`）上 `Conj4` 因列并集膨胀成本高达 `0.87–1.01×`（近 `B0-SC` 的 $2\times$），且跨谓词静态迁移校准会引入额外 FP |
| **对角线与非对角契约** | 所有自连接/合取评测必须显式固定非对角规则（$a \neq b$） | 若混入自配对 $(a,a)$，会导致 `D-conj` / `V-conj` 产生大量平凡阳性，掩盖真实非对角域上的稀疏性 |

---

## 6. 历史探索审计（E07）

早期 E07 仅在未对齐 Prompt 的 `Qwen3.5-9B` 上运行，**本规范不继承其结论**，并审计出以下关键协议偏差：
1. **`D-conj = Q062 ∧ Q083` 对角线污染（重大偏差）**：E07 在 `D_cal` 上包含自配对 $(a, a)$（对角线），致使全部 `11` 个阳性均来自“商品与自身同任务且同用户”的平凡对角对；排除对角线后 `Q062 ∧ Q083` 在 `D_train(40)` 与 `D_cal(20)` 上真实阳性均为 **0**（因此本轮增补 `Q064 ∧ Q070` 稠密同列合取与 `Q064 ∧ Q083` 稠密×稀疏同列合取，保持非对角严格一致）。
2. **缺失云端 DM 与本地 DM 原语**：E07 仅测 `Qwen3.5-9B`，未验证云端原生 `gemini-decision-1` 是否也会像 9B 那样在 `T7_absorb` 的吸收态 `G` 上发生 85%–89% 坍缩，也未对比 `Shared-6B`、`Shared-Conj2B`、`Conj-Direct-noul` 公平对照。
3. **待转入本轮检验的风险线索**：
   - `gemini-decision-1` 在 `T7_absorb` 7 态三元组上能否避免 `G` 坍缩并真实打败 `Shared-6B` 与 `B0`？
   - 在**同列双高选择率合取** `Q064 ∧ Q070` 上，`Conj4` 与 `Conj-Direct-noul`、`Shared-Conj2B` 能否真实击败强基线 `B0-ShortCircuit`？
   - 在**异列稀疏合取** `V-conj = Q079 ∧ Q082` 上，云端 DM 是否同样验证“异列被 `B0-ShortCircuit` 支配”的结构性失效边界？

---

## 7. 开发集 D 初步探索实证（2026-12-01，非冻结验证）

在严格隔离 `V` 标签的前提下，使用共享冻结切分 `D_train_A`（拟合 Platt 校准器）与 `D_cal`（20 商品），在 `gemini-decision-1`、`Tacit-9B` 与 `Qwen3.5-9B` 上执行 `Model × Mechanism` 同模型核算（各模型自身 `B0 = 1.00×`）。所有 `Qwen3.5-9B` 多分类提示采用 `[A]=<answer>\n`，实测最小有效质量 $M_{\mathrm{valid}} \ge 0.985$。

### 7.1 OP-02a：`Q064` 3-way `T7_absorb`（`D_cal`，80 三元组 = 480 有向边，金标签严格全序 `93.8%`）

| 模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | F1 | AUC | ECE | $\Delta\mathcal{L}_{11}$ [95% CI] | 回退率 $r$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `gemini-decision-1` | `B0 (6× indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 0.871 | 0.963 | 0.079 | `0.0000` | 0.0% |
| `gemini-decision-1` | `Shared-6B (FC)` | `0.42×` | `0.44×` | `0.43×` | `0.46×` | `0.45×` | 0.825 | 0.955 | 0.110 | `+0.0354 [-0.0451,+0.1212]` | 0.0% |
| `gemini-decision-1` | `T7_absorb (cal)` | **`0.29×`** | **`0.31×`** | **`0.30×`** | **`0.27×`** | **`0.29×`** | 0.833 | 0.902 | 0.067 | `+0.0500 [-0.0375,+0.1445]` | 0.0% |
| `gemini-decision-1` | **`T7+B0 (qG>0.50)`** | **`0.39×`** | **`0.40×`** | **`0.40×`** | **`0.36×`** | **`0.38×`** | **0.851** | 0.911 | **0.051** | `+0.0312 [-0.0430,+0.1098]` | 8.8% |
| `gemini-decision-1` | **`T7+S6 (qG>0.50)`** | **`0.33×`** | **`0.34×`** | **`0.34×`** | **`0.31×`** | **`0.32×`** | 0.839 | 0.909 | 0.062 | `+0.0417 [-0.0377,+0.1226]` | 8.8% |
| `Tacit-9B` | `B0 (6× indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 0.875 | 0.942 | 0.128 | `0.0000` | 0.0% |
| `Tacit-9B` | `T7+B0 (qG>0.35)` | `0.58×` | `0.60×` | `0.59×` | `0.63×` | `0.66×` | 0.842 | 0.941 | 0.119 | `+0.0250 [-0.0144,+0.0670]` | 35.0% |
| `Qwen3.5-9B` | `B0 (6× indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 0.299 | 0.478 | 0.135 | `0.0000` | 0.0% |
| `Qwen3.5-9B` | `T7_absorb (raw)` | `0.29×` | `0.27×` | `0.26×` | `0.65×` | `0.35×` | 0.170 | 0.772 | 0.219 | `-0.0417 [-0.1687,+0.0820]` | 0.0% |

- **关键诊断**：`gemini-decision-1` 预测 `G` 比例仅 `31.2%`（7 态精确率 `45.0%`，`B2` 循环置换一致率 `60.0%`），`Tacit-9B` 预测 `G` 为 `40.0%`（精确率 `42.5%`），而 `Qwen3.5-9B` 高达 `83.8%`（精确率仅 `13.8%`）——直接证伪“所有模型均在 `T7` 吸收态坍缩”的 E07 泛化推论。

### 7.2 OP-02b：同绑定合取（`D_cal` 全部 380 非对角有序对）

1. **最有利象限：同列双高选择率 `Q064 ∧ Q070`（均读 `description_json`，阳性 `59/380 = 15.5%`）—— 全机制同源 `D_train_A` 公平校准**：

| 模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | TP/FP/FN | F1 | AUC | $\Delta\mathcal{L}_{11}$ [95% CI] | 备注 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `gemini-decision-1` | `B0-Full (cal)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 31/11/28 | **0.614** | **0.917** | `0.0000` | 100% |
| `gemini-decision-1` | **`B0-SC-cal(p2≥0.50)`** | **`0.71×`** | **`0.71×`** | **`0.69×`** | **`0.71×`** | **`0.78×`** | **31/11/28** | **0.614** | 0.898 | **`0.0000`** | 2nd:`38%` |
| `gemini-decision-1` | `B0-SC-cal(p2≥0.25)` | `0.83×` | `0.83×` | `0.82×` | `0.83×` | `0.83×` | 31/11/28 | **0.614** | 0.911 | `0.0000` | 2nd:`61%` |
| `gemini-decision-1` | `Shared-Conj2B (cal)` | `0.68×` | `0.68×` | `0.69×` | `0.81×` | `0.75×` | 26/7/33 | 0.565 | 0.898 | `+0.0026 [-0.0337,+0.0444]` | 0% |
| `gemini-decision-1` | `Conj-Direct (cal)` | `0.59×` | `0.61×` | `0.62×` | `1.52×` | `0.93×` | 12/4/47 | 0.320 | 0.838 | `+0.0316 [-0.0223,+0.0922]` | 0% |
| `gemini-decision-1` | `Conj4 (cal)` | `0.62×` | `0.64×` | `0.64×` | `0.92×` | `0.77×` | 21/8/38 | 0.477 | 0.879 | `+0.0184 [-0.0278,+0.0742]` | 0% |

2. **同列稠密×稀疏 `Q064 ∧ Q083`（阳性 `10/380 = 2.6%`）与双稀疏 `D-conj = Q062 ∧ Q083`（非对角阳性 `0/380`）**：
   - `Q064 ∧ Q083`（`gemini-decision-1`）：`B0-SC(th=0.20)` 仅对 `16%` 跑第二谓词，`Tok=0.61×`、`AUC=0.975`（与 `B0-Full` 完全无损），全面优于 `Shared-Conj2B`（`0.68×`, `AUC=0.946`）与 `Conj4`（`0.62×`, `AUC=0.938`）；`Tacit-9B` 上 `B0-SC(th=0.50)` 达 `Tok=0.64×`、`F1=0.364`，而 `Conj4 (raw)` 坍缩至 `0/0/10`（`Tok/TP = ∞`）。
   - `Q062 ∧ Q083`（非对角零阳性）：`B0-SC(th=0.20)` 在三模型上均只需 `0.50×` Token（2nd pass `1%`）、`0 FP`，严格支配 `Conj4`（`0.62–0.69×`，`Qwen` 甚至误报 `17–74` 个 FP）。

---

## 8. 冻结验证实证（`V-record` & `V-query`，2026-12-01）

在接触任何 `V` 标签前，将全部 `D_train_A` 拟合的 Platt 校准参数与阈值冻结于 `frozen_val_manifest.json`（`sha256=05078bbbd52b`），在标签盲选的 `V_25 = sorted(V)[:25]` 上一次性运行三个模型并由独立评估脚本出表。

### 8.1 OP-02a：`V-record Q064`（80 三元组 = 480 有向边，金标签严格全序 `87.5%`）

| 模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | F1 | AUC | ECE | $\Delta\mathcal{L}_{11}$ [95% CI] | 回退率 $r$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `gemini-decision-1` | `B0 (6× indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 0.839 | 0.953 | 0.072 | `0.0000` | 0.0% |
| `gemini-decision-1` | `Shared-6B (FC)` | `0.43×` | `0.43×` | `0.44×` | `0.43×` | `0.46×` | 0.844 | 0.944 | 0.089 | `-0.0042 [-0.0478,+0.0309]` | 0.0% |
| `gemini-decision-1` | `T7_absorb (D-cal)` | **`0.29×`** | **`0.29×`** | **`0.31×`** | **`0.26×`** | **`0.29×`** | 0.847 | 0.917 | 0.055 | `+0.0083 [-0.0443,+0.0625]` | 0.0% |
| `gemini-decision-1` | **`T7+S6 (qG>0.50)`** | **`0.32×`** | **`0.32×`** | **`0.33×`** | **`0.29×`** | **`0.32×`** | **0.854** | 0.927 | 0.048 | **`+0.0000 [-0.0521,+0.0541]`** | 7.5% |
| `gemini-decision-1` | **`T7+B0 (qG>0.50)`** | **`0.36×`** | **`0.36×`** | **`0.38×`** | **`0.32×`** | **`0.36×`** | **0.855** | 0.927 | **0.045** | **`+0.0000 [-0.0489,+0.0498]`** | 7.5% |
| `Tacit-9B` | `B0 (6× indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 0.867 | 0.942 | 0.094 | `0.0000` | 0.0% |
| `Tacit-9B` | `T7+B0 (qG>0.35)` | `0.58×` | `0.60×` | `0.61×` | `0.63×` | `0.67×` | 0.833 | 0.911 | 0.099 | `+0.0271 [-0.0237,+0.0814]` | 32.5% |
| `Qwen3.5-9B` | `B0 (6× indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 0.214 | 0.514 | 0.137 | `0.0000` | 0.0% |
| `Qwen3.5-9B` | `T7_absorb (raw)` | `0.29×` | `0.29×` | `0.27×` | `0.44×` | `0.37×` | 0.155 | 0.691 | 0.246 | `-0.0063 [-0.0939,+0.0876]` | 0.0% |

- `gemini-decision-1` 在 `V-record` 上 7 态精确率达 **`53.8%`**（`G` 仅 `32.5%`），`T7+S6 (qG>0.50)` 在零均衡损失下将总 Token 压缩至 **`0.32×`**（`Tok/TP = 0.29×`），相对公平对照 `Shared-6B (0.43×)` 再降 **26%** 成本且 F1 更高（`0.854` vs `0.844`）。`Qwen3.5-9B` 则复现 `86.2%` 的 `G` 坍缩。

### 8.2 OP-02b：`V-record`（`Q064 ∧ Q070`，300 对，阳性 `33/300 = 11.0%`）与 `V-query`（`V-conj = Q079 ∧ Q082`，300 对，非对角阳性 `0/300`）

| 任务与模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | TP/FP/FN | F1 | AUC | $\Delta\mathcal{L}_{11}$ [95% CI] | $\Delta\mathcal{L}_{15}$ |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `V-rec Q064∧Q070` (`gemini`) | `B0-Full (D-cal)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 9/2/24 | **0.409** | **0.870** | `0.0000` | `0.0000` |
| `V-rec Q064∧Q070` (`gemini`) | **`B0-SC-cal(p2≥0.50)`** | **`0.60×`** | **`0.60×`** | **`0.58×`** | **`0.60×`** | `0.82×` | **9/2/24** | **0.409** | 0.835 | **`0.0000`** | `+0.0400` |
| `V-rec Q064∧Q070` (`gemini`) | **`B0-SC-cal(p2≥0.25)`** | **`0.74×`** | **`0.74×`** | **`0.72×`** | **`0.74×`** | **`0.77×`** | **9/2/24** | **0.409** | **0.868** | **`0.0000`** | **`-0.0367`** |
| `V-rec Q064∧Q070` (`gemini`) | `Shared-Conj2B (D-cal)` | `0.69×` | `0.70×` | `0.71×` | `1.04×` | `0.83×` | 6/4/27 | 0.279 | 0.840 | `+0.0167 [-0.0143,+0.0570]` | `+0.0533` |
| `V-rec Q064∧Q070` (`gemini`) | `Conj-Direct (D-cal)` | `0.60×` | `0.61×` | `0.61×` | `1.79×` | `0.83×` | 3/0/30 | 0.167 | 0.851 | `+0.0133 [-0.0170,+0.0549]` | `-0.0467` |
| `V-rec Q064∧Q070` (`gemini`) | `Conj4 (D-cal)` | `0.63×` | `0.64×` | `0.64×` | `1.90×` | `1.12×` | 3/1/30 | 0.162 | 0.798 | `+0.0167 [-0.0104,+0.0513]` | `+0.0833` |
| `V-rec Q064∧Q070` (`Tacit`) | `B0-SC(th=0.20)` vs `Conj4` | `0.57×` vs `0.70×` | `0.57×` vs `0.70×` | `0.57×` vs `0.72×` | `0.57×` vs `∞` | `0.82×` vs `1.37×` | 1/0/32 vs 0/0/33 | 0.059 vs 0.000 | 0.738 vs 0.707 | `0.0000` vs `+0.0033` | `+0.0167` vs `+0.1533` |
| `V-qry Q079∧Q082` (`gemini`) | `B0-SC(th=0.20)` vs `Conj4` | **`0.49×`** vs `0.87×` | **`0.49×`** vs `0.87×` | **`0.49×`** vs `0.87×` | — | — | 0/0/0 vs 0/0/0 | — | — | `0.0000` vs `0.0000` | `0.0000` vs `+0.0067` |
| `V-qry Q079∧Q082` (`Qwen`) | `B0-SC(th=0.20)` vs `Conj4` | **`0.50×`** vs `1.01×` | **`0.50×`** vs `1.01×` | **`0.50×`** vs `1.06×` | — | — | 0/0/0 vs 0/0/0 | — | — | `0.0000` vs `0.0000` | `0.0000` vs `+0.0333` |
| `V-qry Q079∧Q082` (`Tacit`) | `B0-SC(th=0.20)` vs `Conj4` | **`0.49×`** vs `1.00×` | **`0.49×`** vs `1.00×` | **`0.49×`** vs `1.01×` | — | — | 0/0/0 vs 0/0/0 | — | — | `0.0000` vs `0.0000` | `0.0000` vs `-0.0033` |

### 8.3 面向优化器的冻结验证核心结论

1. **OP-02a（3-way `T7_absorb`）准入规则**：仅在**云端原生 DM（`gemini-decision-1`）+ 强比较自连接（严格全序率 $\ge 85\%$）**下启用，推荐 `T7_absorb (D-cal) + S6 (qG > 0.50)`——可稳定实现 **`0.32×` 总 Token（`Tok/TP = 0.29×`）且 F1 零退化（`0.854` vs `0.839`）**，是继 `J4_strict (0.62×)` 之后在强比较自连接上的进一步 $2\times$ 结构压缩；`Qwen3.5-9B` 因 `86%` 吸收态坍缩永久禁用。
2. **OP-02b（`Conj4` / `Conj-Direct-noul`）正式淘汰**：在所有列重叠与选择率象限（含最有利的同列双稠密 `Q064 ∧ Q070`）及三个模型上，**`B0-ShortCircuit` 全面支配 `Conj4`**——既不损失召回（`V-record` `Tok/TP = 0.60–0.74×` vs `Conj4 1.90×`），又在异列稀疏 `V-conj` 上节省近一半 Token（`0.49×` vs `Conj4 0.87–1.01×`）。查询优化器应将同绑定合取默认映射为**基于可观测字段长度与选择率估计排序的 `B0-ShortCircuit`**。
