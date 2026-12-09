# OP-03：概率群组测试 Choice 算子

> **状态**：已完成规范设计、D 集探索与 `V-query` 冻结验证 | **对应提案**：[提案汇总 §1.3](../../../discussions/2026-11-30-physical-operator-zoo.md#3-概率群组测试-choice-算子)
> **适用逻辑算子**：稀疏 Semantic Filter、稀疏固定锚点 Semantic Join | **开发集 D**：`Q022` / `Q023`（稀疏评论 Filter）、`Q063`（稀疏 Join）、`Q064`（稠密 Join 失效边界对照） | **验证集**：V-query `Q024`（稀疏评论 Filter）、`Q065`（稀疏商品-评论 Join）、`Q079`（稀疏商品-商品 Join）

---

## 1. 任务契约与设计思路

- **输入 / 输出**（固定语义契约 $\mathcal S$，完整覆盖候选域 $\Omega$）：
  - **输入**：一组 $k$ 条同质候选（Filter 为 $k$ 条记录 $\{r_1,\dots,r_k\}$；Join 为 1 条固定锚点记录 $a$ 与 $k$ 条右表候选 $\{s_1,\dots,s_k\}$，均按确定性 `doc_id` 顺序自然分块，**严禁按真值构造有利块**）。
  - **OP-03a 计数见证模式（`CW-k`，$(k+2)$ 态）**：输出互斥完备事件空间
    $$\mathcal Y_{\mathrm{CW}}(k) = \{\texttt{zero}\ (\text{0 个匹配}),\ \texttt{only\_1},\dots,\texttt{only\_k}\ (\text{仅第 } i \text{ 项匹配}),\ \texttt{multi}\ (\text{至少 2 个匹配})\}$$
    上的联合概率分布 $q \in \Delta(\mathcal Y_{\mathrm{CW}}(k))$，用于整块零提交、单见证提交或局部拆分回退。
  - **OP-03b 二分测试模式（`BinSplit-k`，4 态）**：将 $k$ 条候选均分为左半 $L = \{1,\dots,k/2\}$ 与右半 $R = \{k/2+1,\dots,k\}$，输出 4 态分布
    $$\mathcal Y_{\mathrm{BS}} = \{\texttt{00}\ (\text{全无}),\ \texttt{01}\ (\text{仅右半有}),\ \texttt{10}\ (\text{仅左半有}),\ \texttt{11}\ (\text{两半都有})\}$$
    由此边缘化得半区存在概率 $q_L = q(\texttt{10})+q(\texttt{11})$、$q_R = q(\texttt{01})+q(\texttt{11})$，决定只展开存在匹配的半区。
- **结构前提与边界**：
  - **无唯一匹配硬前提**：`CW-k` 通过显式 `multi` 态吸收多匹配块并触发拆分，因此**合法覆盖任意多匹配 Filter / Join**；但全局稀疏不保证每个锚点局部稀疏（高扇出锚点会高频触发 `multi`）。
  - **上下文与注意力瓶颈**：随着块大小 $k$ 增大，中间候选易被模型漏看（Lost-in-the-Middle），造成零提交假阴性（$\mathrm{FN}_{\mathrm{zero}}$）；在稀疏查询上单次误判零提交即可令 `Tok/TP` 急剧恶化甚至坍缩至 $\infty$。
- **闭合路径与核心思路**：
  - 将“0 匹配整块跳过”“唯一匹配一步定位”“多匹配安全拆分”线性化为 $k+2$ 态（或 4 态二分）；未满足安全提交门槛的块（`multi` 或低置信）按固定策略回退至逐项 `B0`（或 DM `Shared-kB`），保证所有候选均产出最终二元布尔判定与校准概率。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline B0：逐项独立 noul"]
        B1["Req 1..k: 重复编码指令/锚点 + 单条候选 + 独立 noul"]
    end
    subgraph FC["Fair Control：Shared-kB（单 input 多独立 noul）"]
        F1["1 次编码指令/锚点 + k 条候选 + k 个独立 noul 头"]
    end
    subgraph OP["OP-03：概率群组测试 Choice"]
        O1["OP-03a CW-k: 1 次编码 + 1 个 (k+2) 态 choice -> 零/单提交或拆分回退"]
        O2["OP-03b BinSplit-k: 1 次编码 + 1 个 4 态 choice -> 跳过空半区, 仅展开阳性半区"]
    end
```

| 维度 | `B0`（逐项独立 `noul`） | `Shared-kB`（Fair Control） | `OP-03a (CW-k)` | `OP-03b (BinSplit-k)` |
|---|---|---|---|---|
| 基本判断单位 | 单条记录 / 单对 $(a, s_i)$ | $k$ 条打包、$k$ 个独立头 | $k$ 条整块 $(k+2)$ 态 | $k$ 条整块 4 态二分 |
| 请求数（无回退 / 含回退） | $k$ | **1** | $1 + r \cdot k_{\mathrm{fb}}$ | $1 + (r_L + r_R)\cdot \frac{k}{2}$ |
| 锚点/系统指令编码次数 | $k$ 次（Join 重复编码锚点 $k$ 次） | **1 次** | **1 次**（回退时重编码） | **1 次**（仅展开半区重编码） |
| 候选正文编码次数 | 每条 1 次 | 每条 1 次 | $1 + r$ 次 | $1 + \frac{r_L+r_R}{2}$ 次 |
| 决策头 / 解码步 | $k$ 个 `noul` | $k$ 个 `noul`（重复 $k$ 份问题指令） | **1 个 `choice`**（$(k+2)$ 选项） | **1 个 `choice`**（4 选项） |
| 优化归因 | 基线 | **纯输入共享与锚点摊销红利** | 共享红利 + **压缩 $k-1$ 个决策头**（依赖高零/单提交率） | 共享红利 + **半区剪枝**（适合单块恰 1 阳性且 $k$ 较大） |

- **结构性附加代价**：
  1. **Filter 无锚点红利**：Filter 没有昂贵的左表锚点可摊销，相比 `B0` 仅节省系统规则与指令头重复开销（及 DM 多 `noul` 头开销）；一旦块回退率 $r$ 上升，重读 $k$ 条正文会立刻抵消收益。
  2. **多候选干扰代价**：将 $k$ 条记录并排放入同一上下文后，模型对单条稀缺阳性的敏感度可能下降（假阴性上升），从而推高 `Tok/TP` 与 `Tok/E[TP_P]`。

---

## 3. 提示词结构与跨模型实现

严格按 `R/E/U/G/P/B/D/O/A` 组织；批内候选按 `doc_id` 升序固定编号 `Candidate 1..k`；DM `criteria` 使用字典序中性键 `opt_00..opt_{k+1}`。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

#### (1) `gemini-decision-1` — OP-03a 计数见证 `CW-k`（以 Join 固定锚点为例；Filter 省去 `Anchor`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] Predicate P(Anchor, Candidate): <predicate_text>\n[B] Anchor := Left record (<l_cols>); Candidates 1..k := distinct Right records (<r_cols>). Evaluate each Candidate i independently against Anchor.\n[D]\nAnchor:\n<fields(anchor)>\n\nCandidate 1:\n<fields(s1)>\n...\nCandidate k:\n<fields(sk)>",
  "questions": {
    "group_cw": {
      "type": "choice",
      "instructions": "[R] Count how many of Candidates 1..k satisfy P(Anchor, Candidate i) and identify the unique match if exactly one holds.\n[E] Inspect EVERY Candidate 1..k carefully using only [D]. Do not overlook brief mentions in middle candidates.\n[U] Choose opt_00 ONLY if NONE of Candidates 1..k satisfies P. If 2 or more candidates satisfy P, choose opt_multi.",
      "criteria": {
        "opt_00": "0 matches: NONE of Candidates 1..k satisfies P.",
        "opt_01": "Exactly 1 match: ONLY Candidate 1 satisfies P (all others are FALSE).",
        "opt_0k": "Exactly 1 match: ONLY Candidate k satisfies P (all others are FALSE).",
        "opt_99": "2 or more matches: AT LEAST TWO candidates among 1..k satisfy P."
      }
    }
  }
}
```

- **OP-03b `BinSplit-k`（4 态）**：复用相同 `input`，将 `questions` 换为 4 态 `choice`：`opt_00`（`Left half [1..k/2]` 与 `Right half [k/2+1..k]` 均无匹配）、`opt_01`（仅右半区有 $\ge 1$ 匹配）、`opt_02`（仅左半区有 $\ge 1$ 匹配）、`opt_03`（两半区均有 $\ge 1$ 匹配）。
- **Fair Control `Shared-kB`**：复用相同 `input`，将 `questions` 换为 $k$ 个独立 `noul` 问题头 `c_01..c_0k`，逐一判断 `P(Anchor, Candidate i)`（或 Filter `P(Candidate i)`）。
- **本地 `Tacit-9B`**：`state` 与 `input` 同构；`CW-k` 用 `kind="choice"` 映射 `k+2` 个单字符标签（$k \le 8$ 时为 `A..J`）；`BinSplit-k` 用 4 态 `A..D`；`B0` 用 `kind="yes_no"`（`Yes/No`）。

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- `SYSTEM` 放 `[R][E][U][G]`，`USER` 放 `[P][B][D][O]`，`ASSISTANT` 预填 **`<answer>\n`**（单字符标签强制带尾部换行 `\n` 防概率坍缩）。
- `CW-k` 标签集：单字符 `0`（零匹配）、`A..H`（唯一匹配 $1..k$，$k \le 8$）、`Z`（$\ge 2$ 匹配）；`BinSplit-k` 标签集：`A..D`。单步 `max_tokens=1, logprobs=20` 读出并执行 $M_{\mathrm{valid}} \ge 0.90$ 守卫。
- LLM Fair Control `Shared-kB`：共享 `[P][B][D]` 前缀连续发送 $k$ 条逐项询问（同 worker 顺序执行以最大化 SGLang Radix Cache 命中），同步记录 `prompt_tokens` 与 `uncached_tokens`。

### 3.3 Reranker 与 Embedding 边界

- **原生不支持**：Reranker 与 Embedding 无法在一个块上直接输出“0 匹配 / 唯一见证 / 多匹配”的计数联合分布。
- **合法辅助角色**：可在分块前用 Embedding 相似度对候选排序聚簇（把疑似阳性集中到少数块，使绝大多数块成为真零块），但该排序与向量建设成本须完整入账（属 OP-15/OP-18 范畴；本算子默认评估自然顺序分块，不借用额外排序收益）。

### 3.4 跨模型实现对照总表

| 模型类别 | 具体模型 | `CW-k` / `BinSplit-k` | Fair Control | `[D]` 复用机制 | 校准与回退要求 |
|---|---|---|---|---|---|
| 云端原生 DM | `gemini-decision-1` | 原生 `choice`（`k+2` 态 / 4 态） | `Shared-kB`（单 `input` + $k$ `noul`） | 单 `input` 零输出 Token | D 集校准 `P(zero)` / `P(unique)`；未过阈拆回 `B0`/`Shared-kB` |
| 本地蒸馏 DM | `Tacit-9B` | 原生 `choice`（`A..J` / `A..D`） | 逐项 `B0`（无多头接口） | 单前向编码整块 | 监测稀疏阳性漏检；未过阈拆回 `B0` |
| 本地自回归 LLM | `Qwen3.5-9B` | 单步 logprob（`0/A..H/Z`） | 共享前缀 `Shared-kB`（Radix Cache） | 单前向 + Radix Cache | 强制 `<answer>\n` + $M_{\mathrm{valid}} \ge 0.90$ 守卫 |
| Reranker / Embedding | `Qwen3-Reranker/Embed-8B` | 不支持 | — | — | 仅可作为外部排序/预筛（OP-14/15/18） |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["自然分块输入: 块大小 k (Filter k 条 / Join 1 锚点 + k 候选)"] --> ROUTE{"前置稀疏度准入: 估计 pi_0 < pi_max?"}
    ROUTE -->|"否 (稠密查询)"| B0["直接回退 B0 / Shared-kB"]
    ROUTE -->|"是 (稀疏查询)"| OP["OP-03 前向: CW-k (k+2 态) 或 BinSplit-k (4 态)"]
    OP --> GUARD{"读出有效 (M_valid >= 0.90)?"}
    GUARD -->|"否"| SPLIT["拆分回退: 块内全部 k 项跑 B0 (或半区展开)"]
    GUARD -->|"是"| CAL["D 集校准: P_hat(zero), P_hat(only_i) 或 P_hat(L), P_hat(R)"]
    CAL --> ZC{"P_hat(zero) >= tau_zero?"}
    ZC -->|"是"| ZERO["整块零提交: k 项全判 FALSE"]
    ZC -->|"否"| UC{"CW-k: max_i P_hat(only_i) >= tau_uniq?"}
    UC -->|"是"| UNIQ["唯一见证提交: 仅 i* 判 TRUE, 其余 k-1 项 FALSE"]
    UC -->|"否"| SPLIT
    ZERO --> OUT["汇总全候选域二元判定与校准概率"]
    UNIQ --> OUT
    SPLIT --> OUT
    B0 --> OUT
```

### 4.1 概率校准与风险决策

- **整块零提交风险**：记块内真匹配数为 $M \in \{0, 1, \dots, k\}$，零提交后验为 $\hat{p}_0 = \sigma(a_0 \operatorname{logit}(q(\texttt{zero})) + b_0)$（在 D 集按任务类型拟合）。误判整块零提交的期望损失为 $L_{\mathrm{FN}} \cdot \mathbb{E}[M \mid \text{zero-commit}] \approx L_{\mathrm{FN}}(1 - \hat{p}_0)\bar{m}_{>0}$；当该风险低于展开成本 $\lambda C_{\mathrm{split}}$（等价于 $\hat{p}_0 \ge \tau_{\mathrm{zero}}$）时直接零提交。
- **唯一见证提交风险**：对 $\mathrm{argmax}_{i \in \{1..k\}} q(\texttt{only\_i})$，若校准唯一见证概率 $\hat{p}_{\mathrm{uniq}, i^*} \ge \tau_{\mathrm{uniq}}$，直接输出 $i^*$ 为正、其余 $k-1$ 项为负；否则整块回退。
- **二分半区展开（`BinSplit-k`）**：若 $\hat{p}_0 \ge \tau_{\mathrm{zero}}$ 整块零提交；否则对左半 $L$ 当 $q_L = q(\texttt{10}) + q(\texttt{11}) \ge \tau_{\mathrm{half}}$ 展开左半 $k/2$ 项（跑 `B0`），对右半 $R$ 当 $q_R = q(\texttt{01}) + q(\texttt{11}) \ge \tau_{\mathrm{half}}$ 展开右半 $k/2$ 项。

### 4.2 成本公式与回本边界

记锚点长度 $L_a$（Filter 时 $L_a = 0$）、单候选平均长度 $L_s$、单 `noul` 固定指令开销 $q_0$、群组 `choice` 固定指令与选项开销 $q_g(k)$、块级回退率 $r$（`BinSplit-k` 为平均展开半区比例 $r_{\mathrm{bs}} = \frac{1}{2}(r_L + r_R)$）：

$$C_0^{(k)} = k(L_a + L_s + q_0), \qquad C_{\mathrm{Shared\text{-}kB}}^{(k)} = L_a + k L_s + k q_0'$$
$$C_{\mathrm{CW}}^{(k)} = \bigl(L_a + k L_s + q_g(k)\bigr) + r \cdot C_{\mathrm{fb}}^{(k)}, \qquad C_{\mathrm{BS}}^{(k)} = \bigl(L_a + k L_s + q_{\mathrm{bs}}\bigr) + r_{\mathrm{bs}} \cdot C_0^{(k)}$$

- **回本边界**：
  - 相对 `B0`：`CW-k` 在 $(1-r) C_0^{(k)} > L_a + k L_s + q_g(k)$ 时回本。
    - **Join**（$L_a \approx L_s$）：理论下界为 $\frac{1+k}{2k} \to 0.50\times$（如 $k=4$ 约 `0.63×`，$k=8$ 约 `0.56×`），且当回退率 $r \lesssim 0.25$ 时大幅省 Token；
    - **Filter**（$L_a = 0$）：理论下界仅靠省去 $(k-1)q_0$，即 $\frac{k L_s + q_g(k)}{k(L_s + q_0)}$——**当单条评论较短（$L_s \lesssim q_0$，约 50–150 tokens）时收益极显著（可达 `0.35–0.50×`）**；若单条文档极长（$L_s \gg q_0$），Filter 群组测试的 Token 压缩上限趋近于 $1.00\times$。
  - **对比 `Shared-kB`（DM 关键对照）**：`Shared-kB` 同样只需编码 `Anchor` 1 次，且零回退（$r=0$），但须支付 $k$ 个 `noul` 问题头的指令开销 $k q_0'$；因此 `CW-k` 跑赢 `Shared-kB` 当且仅当省下的 $(k-1)q_0'$ 大于回退代价 $r C_{\mathrm{fb}}^{(k)}$ 且不牺牲真匹配发现效率 `Tok/TP`。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照与消融矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 组别 | 机制 | 作用 |
|---|---|---|
| `Ref` | 冻结 27B 协议金标签 | 评测参考真值（严格非对角） |
| `B0` | 同模型逐项/逐对独立 `noul` | 严格机制基线（各模型自身 `1.00×`） |
| `FC-Shared` | `Shared-kB`（DM 单 `input` + $k$ 独立 `noul`；LLM 共享前缀 Radix Cache） | 剥离锚点/前缀共享红利，检验 `CW-k` 净结构增益 |
| `OP-03a` | `CW-k`（$k \in \{4, 8\}$）+ D 校准 + 零提交 / 唯一见证 / 局部回退（回退至 `B0` 或 `Shared-kB`） | 主候选机制，测试批大小拐点与质量-成本前沿 |
| `OP-03b` | `BinSplit-k`（$k=8$，4 态半区二分展开） | 对比计数见证与二分测试的效率与召回表现 |

### 5.2 优势区间与失效边界（经 D 探索与 `V-query` 冻结验证校准）

| 主轴 | 已验证优势区间 | 已验证失效边界与防护措施 |
|---|---|---|
| **极稀疏短文本 Filter（$\pi_0 \lesssim 2\%$）** | **已验证（三模型全面强胜，远超 `Shared-8B`）**：`gemini-decision-1` 上 **`BinSplit-8(raw, tz=0.90)`**（无需校准，`Tok=0.40–0.53×`, `Tok/TP=0.40–0.53×`, `fnZ=0`, `F1=0.667–1.000`）与 **`CW-8(D-cal, tz=0.85)`**（`Tok=0.45–0.51×`, `fnZ=0`）比 `Shared-8B (0.74–0.76×)` 再省 **33%–47%**；`Tacit-9B` `CW-8(D-cal, tz=0.85)` 达 `0.67–0.75×` 且 F1 显著提升；`Qwen3.5-9B` `CW-8(D-cal, tz=0.95)` 达 `0.64–0.82×`, `fnZ=0` | `Qwen3.5-9B` 严禁裸用 `tz ≥ 0.80`（回退 94–99% → `1.55–1.76×`），也严禁将校准阈值降至 `0.85`（`Q024` 漏检 `2/6` 致 `Tok/TP=1.04×`） |
| **稀疏 Join（$\pi_0 \lesssim 5\%$）与 `Shared-kB` 竞争** | **机制分化**：云端 DM 在 `p×r`/`p×p` 稀疏 Join（`Q065`/`Q079`）上，零回退的 **`Shared-4B`/`Shared-8B`**（`0.49–0.62×`, `fnZ=0`, `Q065 F1=0.741` vs `B0 0.667`）已全面优于 `CW-k`（`0.58–0.93×`, `fnZ=0–3`）；`CW-4(tz=0.50)` 仅在 `Shared-4B` 召回明显退化的复杂角色 Join（`Q063`）上保留优势（`0.74×`, `F1=0.727` vs `Shared-4B 0.538`） | `Qwen3.5-9B` 在 Join 上彻底禁用 `OP-03`（裸阈回退 `94–100%` 致 `1.3–1.6×`，校准阈 `Q065` 漏检 `6–8/16` 阳性致 `Tok/TP=1.02–1.51×`）；`Tacit-9B` 仅在 `p×r` `Q065` `CW-4(raw, tz=0.80)` 略胜（`0.81×`, `fnZ=0`），`Q063` 失效（`1.53×`） |
| **稠密查询边界（$\pi_0 \gtrsim 15\%$）** | 无优势区间 | **三模型一致确认硬失效**（`Q064`, $\pi_0=48.4\%$）：`CW-4/8` 安全阈值下成本 `1.39–1.63×`；放低阈值在 `Tacit-9B` 触发灾难性漏检（`fnZ=177/184`, `Tok/TP=15.98×`） |
| **二分测试 `BinSplit-8` vs 计数见证 `CW-8`** | **推翻 E07 结论**：在 `gemini-decision-1` 极稀疏 Filter 上，`BinSplit-8(raw, tz=0.90)` **无需 D 集校准器**即达 `0.40–0.53×`、`fnZ=0`、`AUC=1.000`，因 4 选项比 `CW-8` 的 10 选项更短而追平甚至反超 `CW-8` | 在 `Qwen3.5-9B` 上确认失效（`Z=0%`，回退 `90–100%`，成本 `1.30–1.51×`） |

---

## 6. 历史探索审计（E07）

早期 E07 仅在 `Qwen3.5-9B` 上运行，**本规范不继承其结论**，并审计出以下关键协议偏差：
1. **`Q022` / `Q023` 开发校准集 `D_cal` 零阳性盲区（重大偏差）**：在 `reviews_sf1000_cap2000` 的 `D_cal`（700 条）中，`Q022` 与 `Q023` 真实阳性均为 **0 条**，导致 E07 报告的 `Q022 FN_zero = 0` 毫无召回检验力！本轮改在含真实阳性的 `D_train` 自然切片（`Q022: 7/1300`, `Q023: 7/1300`）上做 D 探索，并强制报告 `Tok/TP` 与 `Tok/E[TP_P]`。
2. **缺失 DM 原生实现与 `Shared-kB` 公平对照**：E07 未测 `gemini-decision-1` 与 `Tacit-9B`，也未在 Join 上对比零回退的 `Shared-kB`（OP-01 已证实 `Shared-4B` 在多路 Join 上极其强劲！）。
3. **待转入本轮检验的风险线索**：
   - 在稀疏 Filter（`Q022/Q023/Q024`）与稀疏 Join（`Q063/Q065/Q079`）上，`CW-k` 在 `gemini-decision-1` 上能否在不损失召回（`Tok/TP < 1.00×`）的前提下，同时击败 `B0` 与 `Shared-kB`？
   - `BinSplit-k` 在云端 DM 上是否比 `Qwen3.5-9B` 更具竞争力？
   - 9B 模型（`Tacit-9B`、`Qwen3.5-9B`）在 `CW-k` 上是否发生“零提交吞掉稀缺阳性”的伪节省？

---

## 7. 开发集 D 初步探索实证（2026-12-01，非冻结验证）

严格隔离 `V` 标签，使用含真实阳性的自然分块 `Q022`（`D_train[640:1280]`, `4/640`）、`Q023`（`D_train[:640]`, `4/640`）、`Q063`（`D_train_A`, `18/380`）与稠密边界 `Q064`（`D_cal`, `184/380`），在三模型上核算同模型相对自身 `B0 = 1.00×` 的效率倍率（Filter 校准器由 `Q022`/`Q023` 交叉拟合）。

### 7.1 稀疏 Filter（`Q022` & `Q023`，各 $N=640, \text{pos}=4\ [0.62\%]$）

| 任务与模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | TP/FP/FN | F1 | AUC | $\Delta\mathcal{L}_{11}$ [95% CI] | `Z/U/FB/fnZ` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `Q022` (`gemini`) | `B0 (indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 2/0/2 | 0.667 | 1.000 | `0.0000` | — |
| `Q022` (`gemini`) | `Shared-8B (FC)` | `0.75×` | `0.75×` | `0.75×` | `0.75×` | `0.79×` | 2/0/2 | 0.667 | 1.000 | `0.0000` | `r=0%` |
| `Q022` (`gemini`) | `CW-8(raw, tz=0.90)` | **`0.45×`** | **`0.45×`** | **`0.43×`** | **`0.45×`** | **`0.43×`** | 2/0/2 | 0.667 | 1.000 | `0.0000` | `96/2/1% fnZ=0` |
| `Q022` (`gemini`) | **`BinSplit-8(tz=0.90)`** | **`0.40×`** | **`0.40×`** | **`0.39×`** | **`0.40×`** | **`0.40×`** | 2/0/2 | 0.667 | 1.000 | `0.0000` | `Z96/1H4/2H0 fnZ=0` |
| `Q023` (`gemini`) | `B0` vs `Shared-8B` | `1.00×` / `0.74×` | `1.00×` / `0.75×` | `1.00×` / `0.74×` | `1.00×` / `0.99×` | `1.00×` / `0.72×` | 4/0/0 vs 3/0/1 | 1.000 / 0.857 | 1.000 | `+0.0016` | `r=0%` |
| `Q023` (`gemini`) | `CW-8(xcal, tz=0.95)` | **`0.48×`** | **`0.48×`** | **`0.47×`** | **`0.48×`** | **`0.44×`** | **4/0/0** | **1.000** | 1.000 | `0.0000` | `90/4/6% fnZ=0` |
| `Q023` (`gemini`) | **`BinSplit-8(tz=0.90)`** | **`0.42×`** | **`0.42×`** | **`0.41×`** | **`0.42×`** | **`0.42×`** | **4/0/0** | **1.000** | 1.000 | `0.0000` | `Z89/1H11/2H0 fnZ=0` |
| `Q022/Q023` (`Tacit`) | `CW-8(raw, tz=0.80)` | `0.67×`/`0.68×` | `0.66×`/`0.68×` | `0.65×`/`0.67×` | `0.67×`/`0.68×` | `0.67×`/`0.65×` | 4/2/0 & 4/3/0 | `0.800`/`0.727` | `0.999`/`1.000` | `-0.0016`/`-0.0063` | `fnZ=0/0` |
| `Q022/Q023` (`Qwen`) | `CW-8(xcal, tz=0.95)` | `0.64×`/`0.70×` | `0.64×`/`0.70×` | `0.61×`/`0.69×` | `0.64×`/`0.52×` | `0.64×`/`0.59×` | 4/0/0 & 4/2/0 | `1.000`/`0.800` | `1.000`/`0.998` | `-0.0031`/`0.0000` | `fnZ=0/0` |

### 7.2 稀疏 Join（`Q063`, `18/380`）与稠密边界对照（`Q064`, `184/380`）

- **`Q063`（稀疏 Join `4.74%`）**：
  - `gemini-decision-1`：`CW-4(raw, tz=0.50)` 达 **`Tok=0.74×`、`Tok/TP=0.74×`、`F1=0.727`**（优于 `B0 0.706` 与 `Shared-4B 0.538 / Tok/TP=1.10×`），$\Delta\mathcal{L}_{11}=-0.0026$；但 `tz ≥ 0.80` 裸阈回退 `45%–94%` 致成本升至 `0.98–1.48×`。
  - `Qwen3.5-9B` 与 `Tacit-9B`：`CW-4/8` 在所有安全阈值下均亏损（`1.13–1.62×`），9B 模型在长文本多候选 Join 上无法安全零提交。
- **`Q064`（稠密 Join `48.4%`，失效边界）**：
  - `gemini-decision-1`：`CW-4/8` 成本 **`1.39–1.51×`**（回退 `86%–98%`），而 `Shared-8B (FC)` 仅 `0.59×`（`F1=0.829`）。
  - `Qwen3.5-9B`：`CW-4/8` 成本 `1.53–1.63×`（回退 `99%–100%`）。
  - `Tacit-9B`：`CW-4(tz=0.50)` 漏检 `fnZ=177/184`（`Tok/TP=15.98×`），安全阈值 `tz=0.90` 回退 `99%`（`1.61×`）。

---

## 8. 冻结验证实证（`V-query`：`Q024`、`Q065`、`Q079`，2026-12-01）

在接触任何 `V` 标签前，于 `frozen_val_manifest.json`（`sha256=5c95b6f8f50f`）冻结全部 D 侧拟合的 Filter/Join 零块 Platt 校准器与阈值，在标签盲选的 `Q024`（`V` 前 640 条评论）、`Q065`（12 商品 × 32 评论 = 384 对）与 `Q079`（16 锚点 × 24 候选 = 384 非对角对）上一次性运行三模型并独立评估。

### 8.1 `V-query` 稀疏 Filter：`Q024`（$N=640, \text{pos}=6\ [0.94\%]$）

| 模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | TP/FP/FN | F1 | AUC | $\Delta\mathcal{L}_{11}$ [95% CI] | `Z/U/FB/fnZ` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `gemini-decision-1` | `B0 (indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 6/6/0 | 0.667 | 1.000 | `0.0000` | — |
| `gemini-decision-1` | `Shared-8B (FC)` | `0.76×` | `0.76×` | `0.76×` | `0.91×` | `0.85×` | 5/5/1 | 0.625 | 0.998 | `+0.0000 [-0.0111,+0.0102]` | `r=0%` |
| `gemini-decision-1` | **`CW-8(Dcal, tz=0.85)`** | **`0.51×`** | **`0.51×`** | **`0.50×`** | **`0.51×`** | **`0.46×`** | **6/4/0** | **0.750** | 0.999 | `-0.0031 [-0.0112,+0.0034]` | `84/9/8% fnZ=0` |
| `gemini-decision-1` | **`BinSplit-8(tz=0.90)`** | **`0.53×`** | **`0.53×`** | **`0.52×`** | **`0.53×`** | **`0.53×`** | **6/4/0** | **0.750** | **1.000** | **`-0.0031 [-0.0083,+0.0000]`** | `Z74/1H25/2H1 fnZ=0` |
| `Tacit-9B` | `B0 (indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 5/20/1 | 0.323 | 0.988 | `0.0000` | — |
| `Tacit-9B` | **`CW-8(Dcal, tz=0.85)`** | **`0.75×`** | **`0.74×`** | **`0.72×`** | **`0.75×`** | **`0.70×`** | **5/8/1** | **0.526** | **0.994** | **`-0.0187 [-0.0306,-0.0082]`** | `80/5/15% fnZ=0` |
| `Qwen3.5-9B` | `B0 (indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 6/14/0 | 0.462 | 0.997 | `0.0000` | — |
| `Qwen3.5-9B` | `CW-8(Dcal, tz=0.85)` | `0.70×` | `0.68×` | `0.66×` | `1.04×` | `0.99×` | 4/2/2 | 0.667 | 0.958 | `-0.0156 [-0.0275,-0.0047]` | `89/4/8% fnZ=2` |
| `Qwen3.5-9B` | **`CW-8(Dcal, tz=0.95)`** | **`0.82×`** | **`0.81×`** | **`0.79×`** | **`0.82×`** | **`0.79×`** | **6/6/0** | **0.667** | **0.999** | **`-0.0125 [-0.0226,-0.0045]`** | `78/4/19% fnZ=0` |

### 8.2 `V-query` 稀疏 Join：`Q065`（$p\times r$, `16/384 = 4.17%`）与 `Q079`（$p\times p$, `1/384 = 0.26%`）

| 任务与模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/E[CorrP]` | `Tok/TP` | `Tok/E[TP_P]` | TP/FP/FN | F1 | AUC | $\Delta\mathcal{L}_{11}$ [95% CI] | `Z/U/FB/fnZ` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `Q065` (`gemini`) | `B0 (indep)` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 9/2/7 | 0.667 | 0.931 | `0.0000` | — |
| `Q065` (`gemini`) | **`Shared-4B (FC)`** | **`0.57×`** | **`0.56×`** | **`0.56×`** | **`0.51×`** | **`0.53×`** | **10/1/6** | **0.741** | 0.926 | **`-0.0052 [-0.0208,+0.0000]`** | `r=0%` |
| `Q065` (`gemini`) | **`Shared-8B (FC)`** | **`0.49×`** | **`0.49×`** | **`0.49×`** | **`0.49×`** | **`0.48×`** | 9/3/7 | 0.643 | 0.922 | `+0.0026 [-0.0096,+0.0187]` | `r=0%` |
| `Q065` (`gemini`) | `CW-4(raw, tz=0.50)` | `0.61×` | `0.61×` | `0.59×` | `0.61×` | `0.58×` | 9/2/7 | 0.667 | 0.936 | `0.0000` | `75/5/20% fnZ=3` |
| `Q065` (`gemini`) | `BinSplit-8(tz=0.80)` | `0.59×` | `0.58×` | `0.56×` | `0.59×` | `0.59×` | 9/1/7 | 0.692 | 0.944 | `-0.0026 [-0.0144,+0.0000]` | `Z38/1H50/2H8 fnZ=1` |
| `Q065` (`Tacit`) | `CW-4(raw, tz=0.80)` | **`0.81×`** | **`0.79×`** | **`0.77×`** | **`0.81×`** | **`0.78×`** | **12/11/4** | **0.615** | **0.974** | `-0.0156 [-0.0572,+0.0000]` | `64/4/32% fnZ=0` |
| `Q065` (`Qwen`) | `CW-4(Dcal, tz=0.85)` | `0.86×` | `0.77×` | `0.77×` | **`1.51×`** | **`1.38×`** | 8/38/8 | 0.258 | 0.808 | `-0.0990`（伪节省！） | `64/0/36% fnZ=6` |
| `Q065` (`Qwen`) | `Shared-8B (uncach)` | **`0.46×`** | **`0.43×`** | **`0.44×`** | **`0.50×`** | **`0.44×`** | 13/58/3 | 0.299 | 0.944 | `-0.0599 [-0.1795,+0.0323]` | `r=0%` |
| `Q079` (`gemini`) | **`Shared-4B (FC)`** | **`0.62×`** | **`0.62×`** | **`0.67×`** | — | **`0.42×`** | **1/1/0** | **0.667** | 0.997 | `0.0000`（检出唯一阳性） | `r=0%` |
| `Q079` (`gemini`) | `CW-4(raw, tz=0.50)` | `0.65×` | `0.65×` | `0.66×` | — | `0.65×` | 0/0/1 | 0.000 | 1.000 | `0.0000` | `83/0/17% fnZ=0` |

### 8.3 面向优化器的冻结验证核心结论

1. **极稀疏短文本 Filter（$\hat{\pi}_0 \lesssim 2\%$）**：**强推荐启用 OP-03**。
   - `gemini-decision-1` 首选 **`BinSplit-8(raw, tz=0.90)`**（零校准即达 `0.40–0.53×`, `fnZ=0`, `AUC=1.000`）或 **`CW-8(Dcal, tz=0.85)`**（`0.45–0.51×`, `fnZ=0`），全面击败 `Shared-8B`；
   - `Tacit-9B` 选 `CW-8(Dcal, tz=0.85)`（`0.67–0.75×`, `fnZ=0`）；
   - `Qwen3.5-9B` 仅可用严格高阈值 `CW-8(Dcal, tz=0.95)`（`0.64–0.82×`, `fnZ=0`）。
2. **稀疏 Join（$\hat{\pi}_0 \lesssim 5\%$）**：在支持单 `input` 多 `noul` 的 **`gemini-decision-1`** 上，优化器应**优先选零回退的 `Shared-4B` / `Shared-8B`**（`0.49–0.62×`, `fnZ=0`），仅当锚点较短或 `Shared-kB` 出现召回退化时退而考虑 `CW-4`/`BinSplit-8`；在 `Qwen3.5-9B` Join 上禁用 `OP-03`。
3. **稠密查询（$\hat{\pi}_0 \ge 15\%$）**：在全部模型上硬性禁用 `OP-03`。
