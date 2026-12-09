# OP-04：单匹配前提下的子集 OR 编码 Choice（受限候选）

> **状态**：已完成规范设计、D 探索与 V 冻结诊断（**正式淘汰：跨全模型被 OP-03 严格支配**） | **对应提案**：[提案汇总 §1.4](../../../discussions/2026-11-30-physical-operator-zoo.md#4-单匹配前提下的子集-or-编码-choice受限候选)
> **适用逻辑算子**：满足“块内至多 1 个匹配”前提的受限 Filter / Join 定位（**非完整通用替代**） | **开发集 D**：`Q063` 受控零/单/多匹配块（条件机制诊断） | **验证集**：V-query `Q065` 受控零/单匹配块及自然多匹配块（条件机制诊断）

---

## 1. 任务契约与设计思路

- **输入 / 输出**（条件机制诊断契约；固定原语义契约 $\mathcal S$）：
  - **输入**：1 条锚点记录 $a$ 与 $k$ 条编号为 $1..k$ 的候选记录 $\{s_1, \dots, s_k\}$（典型 $k \in \{4, 7\}$），构造 $m = \lceil \log_2(k+1) \rceil$ 个重叠二进制位子集 $S_j = \{i \in \{1..k\} : \text{bit}_j(i) = 1\}$（例如 $k=7, m=3$ 时，$S_1=\{1,3,5,7\}, S_2=\{2,3,6,7\}, S_3=\{4,5,6,7\}$）。
  - **OP-04a（联合状态 `OR-Choice`，$2^m$ 态）**：输出 $m$ 位存在性位串 $(b_3, b_2, b_1) \in \{0,1\}^m$ 上的联合分布 $q \in \Delta(\{0,1\}^m)$，其中 $b_j = \bigvee_{i \in S_j} y_i$。在**至多 1 个匹配前提**下，位串 `000` 解码为零匹配，非零位串对应的整数 $i \in \{1..k\}$ 解码为唯一匹配候选 $s_i$。
  - **OP-04b（DM 多头 `OR-mHead`，$m$ 个独立 `noul` 头）**：利用云端 DM 单 `input` 多 `noul` 特性，将 $k$ 个逐项头压缩为 $m = \lceil\log_2(k+1)\rceil$ 个子集存在性 `noul` 头（$k=7$ 仅需 3 头），由 $(p_{S_1}, \dots, p_{S_m})$ 组合解码零/单匹配位串。
- **结构前提与边界**：
  - **严格存在性 OR 碰撞（不可逆信息丢失）**：该编码为布尔 OR 而非线性纠错码——当块内出现 $\ge 2$ 个匹配时（如 $s_1$ 与 $s_2$ 同为真），其 OR 位串 `001 | 010 = 011` 与“仅 $s_3$ 为真”**完全不可区分**，无法无损恢复多匹配，也无单比特奇偶校验保证。
  - **受控实验声明**：评估器按标签构造的零/单/多匹配切片仅用于检验**模型的重叠子集索引遵循能力与多匹配碰撞失效**，**严禁将受控块收益宣称为无前提自然负载的部署收益**。
- **闭合路径与核心思路**：
  - 仅在外部结构约束（如外键唯一性）或额外多匹配检测器保证“至多一匹配”时才可解码提交；否则必须与完整算子（如 `OP-03 CW-k` 或 `Shared-kB`）对比净代价——由于本算子仍需在 `input` 中读取全部 $k$ 条候选原文，其与 `CW-k` 的核心差别仅在选项编码与决策头数量。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline B0 与直接竞品 OP-03"]
        B1["B0: k 次独立编码 + k 个 noul"]
        B2["OP-03 CW-k: 1 次编码 + 1 个 (k+2) 态 choice (支持多匹配检测)"]
    end
    subgraph FC["Fair Control：Shared-kB"]
        F1["1 次编码 + k 个独立 noul 头 (无多匹配碰撞)"]
    end
    subgraph OP["OP-04：重叠二进制子集 OR 编码"]
        O1["OP-04a OR-Choice: 1 次编码 + 1 个 2^m 态 choice (须至多1匹配)"]
        O2["OP-04b OR-mHead (DM): 1 次编码 + m=ceil(log2(k+1)) 个独立 noul 头"]
    end
```

| 维度 | `B0` | `Shared-kB` (FC) | `OP-03 CW-k`（直接竞品） | `OP-04a OR-Choice` | `OP-04b OR-mHead` (DM) |
|---|---|---|---|---|---|
| 候选 `[D]` 编码次数 | $k$ 次（锚点 $k$ 次） | 1 次 | 1 次 | 1 次 | 1 次 |
| 决策头 / 选项规模 | $k$ 个 `noul` | $k$ 个 `noul` | 1 个 $(k+2)$ 态 `choice` | 1 个 $2^m \approx k+1$ 态 `choice` | **$m = \lceil\log_2(k+1)\rceil$ 个 `noul`** |
| 多匹配处理 | 精确支持 | 精确支持 | 显式 `multi` 态触发拆分 | **不可区分碰撞（系统误差）** | **不可区分碰撞（系统误差）** |
| 认知/索引复杂度 | 低 | 低 | 低（直接指认 1..k） | **极高**（跨重叠子集心算位串） | 中高（每个头扫描约 $k/2$ 项） |
| 相对 `CW-k` 的理论节省 | — | 省回退但多 $k-1$ 头 | 基准 | **几乎为零**（仅少 1 个选项，反增子集定义文本） | 相对 `Shared-kB` 省 $k-m$ 个头，相对 `CW-k` 不省 |

- **结构性附加代价**：`OR-Choice` 须在提示中显式列出 $m$ 个重叠子集成员表，选项文本与指令长度往往**不短于 `CW-k`**，且在无唯一性前提下必须额外支付多匹配检测或承受碰撞误差。

---

## 3. 提示词结构与跨模型实现

严格按 `R/E/U/G/P/B/D/O/A` 组织；子集映射固定为 $k=4 \Rightarrow S_1=\{1,3\}, S_2=\{2,3\}, S_3=\{4\}$（位串 $b_3 b_2 b_1 \in \{000..100\}$ 及碰撞态）；$k=7 \Rightarrow S_1=\{1,3,5,7\}, S_2=\{2,3,6,7\}, S_3=\{4,5,6,7\}$（$2^3=8$ 态 `opt_00..opt_07`）。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

#### (1) `gemini-decision-1` — OP-04a `OR-Choice`（$k=7$, 8 态）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(Anchor, Candidate): <predicate_text>\n[B] Anchor := Left; Candidates 1..7 := distinct Right records. Binary subsets: S1={1,3,5,7}, S2={2,3,6,7}, S3={4,5,6,7}.\n[D]\nAnchor:\n<fields(anchor)>\n\nCandidate 1:\n<fields(s1)>\n...\nCandidate 7:\n<fields(s7)>",
  "questions": {
    "or_code": {
      "type": "choice",
      "instructions": "[R] Determine the 3-bit existence vector (S3, S2, S1), where bit Sj = 1 iff AT LEAST ONE candidate in subset Sj satisfies P(Anchor, Candidate i).\n[E] Rely strictly on [D]. Check subset membership exactly: S1={1,3,5,7}, S2={2,3,6,7}, S3={4,5,6,7}.\n[U] Default each candidate to FALSE unless explicitly supported.",
      "criteria": {
        "opt_00": "(S3=0, S2=0, S1=0): no match in any subset.",
        "opt_01": "(S3=0, S2=0, S1=1): match(es) only in S1 (decodes to Candidate 1 if unique).",
        "opt_02": "(S3=0, S2=1, S1=0): match(es) only in S2 (decodes to Candidate 2 if unique).",
        "opt_03": "(S3=0, S2=1, S1=1): match(es) in S1 and S2 only (decodes to Candidate 3 if unique).",
        "opt_04": "(S3=1, S2=0, S1=0): match(es) only in S3 (decodes to Candidate 4 if unique).",
        "opt_05": "(S3=1, S2=0, S1=1): match(es) in S1 and S3 only (decodes to Candidate 5 if unique).",
        "opt_06": "(S3=1, S2=1, S1=0): match(es) in S2 and S3 only (decodes to Candidate 6 if unique).",
        "opt_07": "(S3=1, S2=1, S1=1): match(es) in S1, S2, and S3 (decodes to Candidate 7 if unique)."
      }
    }
  }
}
```

- **OP-04b `OR-mHead`（DM 专属多头变体）**：复用完全相同 `input`，将 `questions` 换为 3 个独立 `noul` 头 `s1`（`AT LEAST ONE of Candidates {1,3,5,7} satisfies P`）、`s2`（`{2,3,6,7}`）、`s3`（`{4,5,6,7}`），按独立位积 $q(b_3 b_2 b_1) = \prod_{j=1}^3 p_{S_j}^{b_j}(1-p_{S_j})^{1-b_j}$ 解码候选身份。
- **本地 `Tacit-9B`**：`OR-Choice` 用 `kind="choice"` 映射 8 选项 `A..H`（单前向）。

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- `SYSTEM [R][E][U][G]` + `USER [P][B][D][O]` + `ASSISTANT <answer>\n`（单字符标签 `A..H` 防 `\n` 抢占，强制 $M_{\mathrm{valid}} \ge 0.90$）。

### 3.3 Reranker 与 Embedding 边界

- **原生不支持**：均无法对重叠子集计算布尔存在性 OR 位串；且在零/单匹配定位场景下，Reranker 直接对 $k$ 条候选打标量分取 Top-1 本身即不需要子集 OR 编码。

### 3.4 跨模型实现对照总表

| 模型类别 | 具体模型 | `OR-Choice` | `OR-mHead` | 相对 `CW-k` 的结构优劣 |
|---|---|---|---|---|
| 云端原生 DM | `gemini-decision-1` | 原生 8 态 `choice` | 原生 3 头 `noul`（单 `input`） | 需实证检验 `OR-mHead` 是否比 `OR-Choice` 更稳，但两者均无多匹配检测且未比 `CW-k` 更省 |
| 本地蒸馏 DM | `Tacit-9B` | 原生 8 态 `choice` | 需 3 次前向（无收益） | 子集索引复杂，无多匹配检测 |
| 本地自回归 LLM | `Qwen3.5-9B` | 单步 logprob `A..H` | 需 3 次前缀缓存前向 | 易数错子集归属 |
| Reranker / Embedding | `Qwen3-Reranker/Embed-8B` | 不支持 | 不支持 | 不适用 |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["受限输入块: 1 锚点 + k 候选 (k=4 或 7)"] --> PRE{"结构前提: 块内至多 1 个匹配?"}
    PRE -->|"否 / 未知"| ALT["直接转向 OP-03 CW-k 或 Shared-kB"]
    PRE -->|"是 (受控机制检验)"| OP["OP-04 前向: OR-Choice (2^m 态) 或 OR-mHead (m 头 noul)"]
    OP --> GUARD{"读出有效且位串合法 (idx <= k)?"}
    GUARD -->|"否"| FB["回退逐项 B0"]
    GUARD -->|"是"| DEC["按二进制位串解码: 0 -> 全负; idx in 1..k -> 仅 idx 判正"]
    DEC --> OUT["输出项级判定与概率 (多匹配将发生不可逆 OR 碰撞)"]
    FB --> OUT
    ALT --> OUT
```

- **概率解码与成本边界**：
  - `OR-Choice` 将 $q(\texttt{opt\_0i})$ 直接映射为候选 $i$ 唯一成立的后验；`OR-mHead` 由 $m$ 个子集概率 $p_{S_j}$ 计算每条合法位串的概率 $q(b) = \prod_j p_{S_j}^{b_j}(1-p_{S_j})^{1-b_j}$。
  - **成本对比 `OP-03 CW-k`**：两者读入完全相同的 $L_a + k L_s$ 上下文；`OR-Choice` 的固定指令开销 $q_{\mathrm{or}} \ge q_{\mathrm{cw}}$（须额外声明重叠子集映射表），且在 `multi` 块上无法触发安全拆分；`OR-mHead` 须支付 $m$ 个 `noul` 头，其 Token 成本介于 `CW-k`（1 头）与 `Shared-kB`（$k$ 头）之间，同样缺乏多匹配检测。因此只要 `OR-Choice` / `OR-mHead` 的精确解码率不能显著超越 `CW-k`（几乎不可能），**OP-04 在帕累托前沿上即被 `OP-03 CW-k` 与 `Shared-kB` 严格支配**。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 条件机制诊断矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 组别 | 机制 | 作用 |
|---|---|---|
| `B0` | 同模型逐对独立 `noul` | 项级基线（各模型自身 `1.00×`） |
| `FC-Shared` | `Shared-kB`（DM 单 `input` + $k$ 独立 `noul`） | 共享输入公平对照 |
| `Comp-CW` | `OP-03 CW-k`（同批 $k \in \{4, 7\}$） | 直接竞品，检验 OP-04 是否存在任何帕累托优势 |
| `OP-04a` | `OR-Choice`（$2^m$ 态联合位串） | 检验云端 DM / 本地 DM / LLM 的子集索引遵循度 |
| `OP-04b` | `OR-mHead`（DM 专属 $m=3$ 独立 `noul` 头） | 检验将重叠子集拆成独立 `noul` 头能否修复位串心算退化 |

### 5.2 优势区间与失效边界（经 D 探索与 `Q065 V` 冻结诊断校准）

| 主轴 | 已验证结果 | 已验证失效边界与优化器规则 |
|---|---|---|
| **相对 `OP-03 CW-k` 帕累托支配** | **无任何优势区间（跨三模型一致证实）**：即便在最强的 `gemini-decision-1` 上，`OR-Choice` 与 `OR-mHead` 因附加重叠子集映射表导致 Token **高于 `CW-k`**（`k=7`: `0.36–0.46×` vs `CW-7 0.31–0.42×`），同时在 `k=7` 单匹配与多匹配上精确率、F1 与 `Tok/TP` 均劣于 `CW-k` | **优化器硬规则：永久淘汰 OP-04（含 `OR-Choice` 与 `OR-mHead`）**，所有受限单匹配/稀疏群组定位一律改用 `OP-03 CW-k` 或 `Shared-kB` |
| **重叠子集索引遵循度** | 云端 DM `gemini-decision-1` 在 `k=4` 单匹配上可达 `72%–80%`，但在 `k=7` 跌至 `56%–60%`；DM 专属 `OR-mHead`（3 独立头）在单匹配上严重退化（`20%–48%`, `Tok/TP=0.59–2.29×`） | `Tacit-9B` 与 `Qwen3.5-9B` 在重叠子集索引上全面失效（单匹配精确解码率仅 `8%–32%`，`Tok/TP = 2.54×` 至 `∞`） |
| **多匹配 OR 碰撞边界** | 无优势区间 | 全部三模型在自然多匹配块上精确解码率均为 **`0.0%`**，且无安全拆分的 `multi` 信号 |

---

## 6. 历史探索审计（E07）

早期 E07 仅在 `Qwen3.5-9B` 上测试了 `OR-Choice`，**本规范不继承其结论**，并审计出以下缺口：
1. 未测云端原生 DM（`gemini-decision-1`）与本地 DM（`Tacit-9B`），未区分“9B 算力限制”还是“OR 编码本身结构性劣于 `CW-k`”；
2. 未测 DM 专属的 `OR-mHead`（$m=3$ 独立 `noul` 头）变体，也未在同一批受控块上并排对照 `OP-03 CW-k` 与 `Shared-kB` 的同模型 `Tok/TP`。

---

## 7. 开发集 D 受控条件机制诊断（`Q063 D_train`，2026-12-01）

在 `Q063 D_train`（40 商品）上构造严格受控的 `zero (25) / one (25) / multi (10)` 块（$k \in \{4, 7\}$，**仅作条件机制诊断，不宣称自然负载部署收益**），并排对照同模型 `B0`、`Shared-kB`、`OP-03 CW-k`、`OP-04a OR-Choice` 与 `OP-04b OR-mHead`：

| 模型 & 批大小 | 块类型 | `OP-03 CW-k`（精确 / F1 / Tok / `T/TP`） | `OP-04a OR-Choice`（精确 / OR / F1 / Tok / `T/TP`） | `OP-04b OR-mHead`（精确 / F1 / Tok / `T/TP`） |
|---|---|---|---|---|
| `gemini` `k=4` | `zero` (25) | `88.0%` / — / **`0.49×`** / — | `76.0%` / `76.0%` / — / `0.57×` / — | `92.0%` / — / `0.57×` / — |
| `gemini` `k=4` | `one` (25) | `68.0%` / `0.718` / **`0.51×`** / `0.54×` | `80.0%` / `80.0%` / `0.800` / `0.59×` / `0.49×` | `48.0%` / `0.514` / `0.59×` / `0.98×` |
| `gemini` `k=4` | `multi` (10) | `20.0%` / `0.400` / **`0.50×`** / `1.50×` | **`0.0%`** / `10.0%` / `0.400` / `0.59×` / `1.76×` | **`0.0%`** / `0.095` / `0.58×` / `8.69×` |
| `gemini` `k=7` | `zero` (25) | `84.0%` / — / **`0.40×`** / — | `68.0%` / `68.0%` / — / `0.44×` / — | `100.0%` / — / `0.45×` / — |
| `gemini` `k=7` | `one` (25) | **`60.0%`** / **`0.632`** / **`0.41×`** / **`0.51×`** | `60.0%` / `60.0%` / `0.579` / `0.45×` / `0.61×` | `20.0%` / `0.214` / `0.46×` / `2.29×` |
| `gemini` `k=7` | `multi` (10) | `0.0%` / **`0.400`** / **`0.42×`** / **`1.17×`** | **`0.0%`** / `70.0%` / `0.333` / `0.45×` / `1.58×` | **`0.0%`** / `0.000` / `0.46×` / `∞` |
| `Tacit-9B` `k=7` | `zero / one / multi` | `40% / 24% / 70%` (`Tok=0.48–0.50×`, `one T/TP=2.08×`) | **`0% / 16% / 0%`** (`Tok=0.49–0.51×`, `one T/TP=2.66×`) | — |
| `Qwen3.5-9B` `k=7` | `zero / one / multi` | `0% / 8% / 30%` (`Tok=0.49–0.50×`) | **`0% / 8% / 0%`** (`F1=0.000`, `T/TP=∞`) | — |

---

## 8. 冻结验证条件机制诊断（`V-query Q065`，2026-12-01）

冻结清单 `frozen_val_manifest.json`（`sha256=04ddb961f7a1`，零自由参数），在 `Q065 V` 上构造 `zero (25) / one (25) / multi (15)` 块（$k \in \{4, 7\}$）并在三模型上同步复核：

| 模型 & 批大小 | 块类型 | `OP-03 CW-k`（精确 / F1 / Tok / `T/TP`） | `OP-04a OR-Choice`（精确 / OR / F1 / Tok / `T/TP`） | `OP-04b OR-mHead`（精确 / F1 / Tok / `T/TP`） |
|---|---|---|---|---|
| `gemini` `k=4` | `zero / one / multi` | `92% / 64% / 47%` (`one F1=0.780`, **`Tok=0.42×`**, **`T/TP=0.39×`**) | `84% / 72% / 0%` (`one F1=0.727`, `Tok=0.52×`, `T/TP=0.49×`; `multi T/TP=1.10×`) | `100% / 60% / 0%` (`one F1=0.571`, `T/TP=0.77×`; `multi T/TP=4.33×`) |
| `gemini` `k=7` | `zero / one / multi` | `88%` / **`68%`** / **`33%`** (`one F1=`**`0.810`**, **`Tok=0.32×`**, **`T/TP=0.26×`**) | `92%` / `56%` / **`0%`** (`one F1=0.683`, `Tok=0.36×`, `T/TP=0.36×`) | `92%` / `48%` / **`0%`** (`one F1=0.529`, `Tok=0.38×`, `T/TP=0.59×`) |
| `Tacit-9B` `k=7` | `zero / one / multi` | `92% / 36% / 20%` (`one F1=0.571`, **`Tok=0.39×`**, **`T/TP=0.51×`**) | `92% / 12% / 0%` (`one F1=0.138`, `Tok=0.40×`, `T/TP=2.62×`) | — |
| `Qwen3.5-9B` `k=7` | `zero / one / multi` | `64% / 52% / 7%` (`one F1=0.438`, **`Tok=0.40×`**, `T/TP=1.08×`) | `8% / 20% / 0%` (`one F1=0.074`, `Tok=0.41×`, `T/TP=7.70×`) | — |

### 8.1 面向优化器的冻结结论

**OP-04（`OR-Choice` 与 DM 专属 `OR-mHead`）正式淘汰**：即使在具备强推理能力的 `gemini-decision-1` 上，OP-04 也没有任何帕累托占优点——其 Token 始终高于同批 `OP-03 CW-k`（因重叠子集表额外消耗 Token），在 $k=7$ 单匹配上的 F1 与 `Tok/TP` 全面劣于 `CW-k`，且在多匹配上存在不可修复的 OR 碰撞（精确率 `0.0%`）。查询优化器永不选择 OP-04。
