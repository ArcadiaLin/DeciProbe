# OP-10：固定前缀单标签读出与 KV 分叉探针算子（`kv-fork-probe`）

> 算子定位：面向**同文档多谓词 Filter**（如共享 `description_json` 的 `Q000/Q007/Q039` 或共享 `review_text` 的 `Q030/Q031/Q032`）及**固定左锚点 Join**（如 `Q063`/`Q066`），通过“长文档 `[D]` 前置固定前缀 + 单 token 标签读出 `[A]` + 推理引擎前缀 KV 缓存分叉（或在 DM 端使用共享 `input` 多 `questions` 并行头）”，将 $k$ 次独立重复编码压缩为 $1$ 次共享编码加 $k$ 个短后缀分支，同时剥离**单标签读出红利**与**真实 KV 分叉加速红利**。

---

## 1. 任务契约与设计思路

### 1.1 输入输出契约与事件空间

- **输入**：共享文档 $D$（或固定左锚点 $D_L$）与同视图下的 $k$ 个独立二值谓词 $\{P_1, \dots, P_k\}$（多谓词 Filter 场景 $k=3$）或 $k$ 条右侧候选记录 $\{D_{R,1}, \dots, D_{R,k}\}$（固定锚点 Join 场景）。
- **输出**：每个分支 $j \in \{1, \dots, k\}$ 独立的条件概率 $q_j = P(Y_j = 1 \mid D, P_j)$ 与二值决策 $\hat{y}_j \in \{0, 1\}$；单标签读出需同步输出有效概率质量 $M_{\mathrm{valid}, j}$ 及引擎实测 `cached_tokens` 与墙钟耗时 $T_{\mathrm{wall}}$。
- **事件空间**：各分支物理隔离（互不串扰），各自为独立二值事件 $\{0, 1\}$，不改变原逻辑算子的联合语义或字段可见权限。

### 1.2 结构前提与违背处理

1. **严格同列视图前提**：分叉的 $k$ 个谓词必须共享同一允许列投影（如均仅可见 `description_json` 或 `review_text`），严禁将更大字段集塞入共享前缀而越权泄露未授权列。
2. **明确单 token 标签映射与质量守卫**：LLM 单标签读出（`Y`/`N`）需保证目标标签各占恰好 1 个词表 token，且首步概率质量 $M_{\mathrm{valid}} = P(\text{Y}) + P(\text{N}) \ge 0.90$；若不足则触发标准生成回退。
3. **推理引擎前缀缓存支持边界**：KV 分叉的物理算力/墙钟红利强依赖推理引擎（如 SGLang `UnifiedRadixCache`）及模型架构（纯 Attention vs 混合 Mamba/Linear-Attention 如 `Qwen3.5-9B`）；若模型含大量 Mamba 状态层或共享前缀过短，KV 分叉可能无法转化为墙钟加速。

### 1.3 闭合路径与结果组装

1. **文档前置模板构造**：将常规 Prompt 中 `P → B → D → O` 的查询前置顺序改为**文档前置** `R/E/U/G → B_shared → D_shared → [Fork Point] → P_j → O_j → A`，确保不同分支共享最长公共前缀（LCP $\approx |D| + |R/E/U/G|$）。
2. **分组调度执行**：
   - **LLM 端（`Qwen3.5-9B` / SGLang）**：以文档批（如 16 条文档）为单位，先提交全部文档的第 1 个分支 $P_1$ 预热 Radix Cache，立即并发分叉同一批文档的 $P_2, \dots, P_k$（`max_tokens=1, logprobs=20`）；严格对照 `flush_cache()` 后的冷缓存按查询顺序执行（`1Tok-Cold`）与标准多 token XML 生成（`B0-GenXML`）。
   - **DM 端（`gemini-decision-1`）**：通过原生单请求共享 `input = [B_shared] + [D_shared]` 挂载 $k$ 个并行 `noul` 问题头（`DM-MultiQ`），单次前向物理隔离编码 `[D]` 一次，零生成 token。
3. **校准与风险决策**：对每分支单 token 概率做可选的 `D_train` 1D Platt 校准（验证文档前置 + `Y/N` 读出是否相对标准 `TRUE/FALSE` 引入校准偏移），再按 $\tau^* = L_{\mathrm{FP}}/(L_{\mathrm{FP}}+L_{\mathrm{FN}})$ 输出各分支决策。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B0["B0: Independent Calls (Query-Major, Cold)"]
        B1["k separate prompts: [P_j, D]"] --> B2["Encode [D] k times + Generate <answer>TRUE</answer>"]
    end

    subgraph FC["Fair Control: 1Tok-Cold (Query-Major + flush_cache)"]
        F1["k separate prompts, max_tokens=1 (Y/N)"] --> F2["Encode [D] k times, 1-token readout (isolates decoding savings)"]
    end

    subgraph OP10_LLM["OP-10 LLM: Doc-First 1Tok-WarmFork (SGLang RadixCache)"]
        L1["Prefill shared [D] once (P_1)"] --> L2["Fork short suffixes P_2..P_k from KV snapshot (1-token Y/N)"]
    end

    subgraph OP10_DM["OP-10 DM Native: Shared-Input Multi-Question Fan-Out"]
        D1["Single request: input=[D], questions={q_1..q_k}"] --> D2["Single forward pass encodes [D] once, k parallel noul heads"]
    end
```

### 优化维度严格剥离表

| 维度 | `B0`（独立调用 / XML 生成） | `Fair Control`（`1Tok-Cold`） | `OP-10 LLM`（`1Tok-WarmFork`） | `OP-10 DM`（`DM-MultiQ`） |
|---|---|---|---|---|
| 消解多 token 解码开销 | 否（`~5–6` completion tok，`4×` 权重） | **是（1 completion tok）** | **是（1 completion tok）** | 原生 0 completion tok |
| 消除 `[D]` 重复编码（账单 Token） | $k \cdot L_D$ | $k \cdot L_D$ | 账单仍记 $k \cdot L_D$，跳过 `cached_tokens` | **账单实降为 $1 \cdot L_D$** |
| 真实墙钟加速来源 | `1.00×` | 减少解码步数 | 减少解码步数 + 实测 KV 命中加速 | **单次网络 RTT + 单次 `[D]` 编码** |
| 分支隔离性 | 完全隔离 | 完全隔离 | 完全隔离（独立后缀，仅共享前缀 KV） | 完全隔离（独立 `question` 头） |
| 结构性附加代价 | 无 | 需 `M_valid` 守卫与校准核查 | 文档前置可能改变 LLM 注意力分布 + Mamba 状态槽位开销 | 多问题 `instructions` 叠加少量 input tokens |

---

## 3. 提示词结构与跨模型实现

遵循 [提示词基本结构规范](../../prompt_structure.md) 并显式记录**文档前置变序**对前缀复用的影响：

1. **本地 LLM（`Qwen3.5-9B`，SGLang `UnifiedRadixCache`）**：
   - `SYSTEM`：`[R]`（通用二值语义判断者，跨 $k$ 谓词不变）→ `[E]` → `[U]` → `[G]`（仅输出单个字符 `Y` 或 `N`）；
   - `USER`：**共享前缀** `[B_shared] + [D_shared]` → **分叉后缀** `[P_j]`（具体谓词 $P_j$）→ `[O_j]`（`Y` = 成立，`N` = 不成立或未证实）；
   - `ASSISTANT` 预填 `[A]`：`<think>\n\n</think>\n\n<answer>\n`，单步 `max_tokens=1, logprobs=20` 读出 `Y`/`N` 概率并检查 $M_{\mathrm{valid}} \ge 0.90$。
   - **公平对照 `B0-GenXML`**：标准 `P → B → D → O` 顺序，生成 `<answer>TRUE</answer>` / `<answer>FALSE</answer>`（`max_tokens=16`），`logprobs` 在首 token 或生成结果上核算；并报告**加权计费 Token**（$T_{\mathrm{prompt}} + 4 T_{\mathrm{comp}}$）、**原始总 Token**、**去缓存有效 Prefill Token**（$(T_{\mathrm{prompt}} - T_{\mathrm{cached}}) + 4 T_{\mathrm{comp}}$）及**实测墙钟时间**。
2. **云端 DM（`gemini-decision-1`，原生 `DM-MultiQ`）**：
   - `input`：`[B_shared]` + `[D_shared]`（长文档仅编码一次）；
   - `questions`：`{q_0, q_1, ..., q_{k-1}}`，每个 `noul` 头携带各自 `[R] + [P_j] + [E] + [U]` 与 `criteria`。
   - **公平对照 `B0`**：$k$ 次独立 `noul` 请求。
3. **本地 DM（`Tacit-9B`）**：
   - 本仓库使用 HF `transformers` 批前向推理，无跨请求 Radix KV 缓存，且单次 `decide_batch` 一次仅读一个 `question`；故 `Tacit-9B` 在原架构下无法享受 KV 分叉（仅在 vLLM/SGLang 前缀缓存部署下适用），本轮不强行套用 `Tacit-9B` 制造伪 KV 对比。
4. **Reranker / Embedding 边界**：不适用多谓词 KV 分叉（Embedding 仅编码文档向量一次，但属于 `OP-15` 语义签名而非通用单标签判别探针）。

| 模型原语 | OP-10 实现形态 | 真实计费 Token 压缩 | 实测墙钟加速预期 | 核心关注指标 |
|---|---|---|---|---|
| `Qwen3.5-9B` (SGLang) | `1Tok-WarmFork` vs `1Tok-Cold` vs `B0-GenXML` | 仅去缓存算力降，名义总 Token 降幅来自单 token 解码 | 受 24 层 Mamba 线性注意力限制，需实测分长度段 | `Tok(wt)`, `EffTok`, `Wall_s`, `KV%`, `dL`, `max|Δp|` |
| `gemini-decision-1` | `DM-MultiQ`（共享 `input` 多 `noul` 头） | **真实账单 `total_input_tokens` 降近 $1/k$** | **单次 RTT 并发，实测大幅提速** | `Tok`, `Tok/Corr`, `Tok/TP`, `dL`, 跨头串扰检验 |
| `Tacit-9B` (HF) | 架构不原生支持跨请求 Radix KV 分叉 | 无 KV 复用 | 不适用 | 归类为引擎受限边界 |

---

## 4. 闭合执行流程、概率与成本模型

### 4.1 闭合执行流程

```mermaid
flowchart TD
    S0["Shared Document Batch D_1..D_B & k Predicates P_1..P_k"] --> G0{"Backend Engine?"}
    G0 -- "Cloud DM" --> DM1["Pack shared input=[D_i] with k parallel noul heads"]
    DM1 --> DM2["Single forward pass -> k isolated posteriors q_1..q_k"]
    G0 -- "Local LLM (SGLang)" --> L1["Order doc-first: [R/E/U/G + D_i] + [P_1 + O_1 + A]"]
    L1 --> L2["Prefill batch on P_1 (populate RadixCache)"]
    L2 --> L3["Immediately fork P_2..P_k (max_tokens=1, logprobs=20)"]
    L3 --> G1{"M_valid(Y,N) >= 0.90?"}
    G1 -- "No" --> FB["Fallback to standard B0-GenXML generation"]
    G1 -- "Yes" --> L4["Extract q_j = P(Y) / (P(Y)+P(N))"]
    DM2 --> CAL["Optional Frozen D-Calibrator -> Decision at tau*"]
    L4 --> CAL
    FB --> CAL
```

### 4.2 成本分解与回本不等式

设单文档长度为 $L_D$，共享系统/绑定头长度为 $L_{\mathrm{sys}}$，单分支查询后缀长度为 $L_q$，多 token 生成长度为 $L_{\mathrm{gen}}$（权重 $w_{\mathrm{out}} = 4$），KV 缓存实际命中率为 $h \in [0, 1]$：
- **本地 LLM 三级账单对比**：
  - `B0-GenXML`：$C_{\mathrm{B0}} = k (L_{\mathrm{sys}} + L_D + L_q + w_{\mathrm{out}} L_{\mathrm{gen}})$；
  - `1Tok-Cold`（剥离单标签解码红利）：$C_{\mathrm{cold}} = k (L_{\mathrm{sys}} + L_D + L_q + w_{\mathrm{out}} \cdot 1)$；
  - `1Tok-WarmFork`（去缓存有效算力 Token）：$C_{\mathrm{eff}} = k (1 - h)(L_{\mathrm{sys}} + L_D + L_q) + k w_{\mathrm{out}} \cdot 1$。
  - **关键拆解**：$C_{\mathrm{cold}} / C_{\mathrm{B0}}$ 衡量**纯单 token 读出红利**；$T_{\mathrm{wall,warm}} / T_{\mathrm{wall,cold}}$ 衡量**纯 KV 分叉墙钟加速**（严禁把单 token 解码红利混算为 KV 分叉收益）。
- **云端 DM 原生 `DM-MultiQ`**：
  $$C_{\mathrm{MultiQ}} = L_D + k \cdot L_{q,\mathrm{head}}, \qquad C_{\mathrm{B0,DM}} = k \cdot (L_D + L_{q,\mathrm{head}}),$$
  压缩比 $\frac{C_{\mathrm{MultiQ}}}{C_{\mathrm{B0,DM}}} = \frac{1 + k \cdot (L_{q,\mathrm{head}}/L_D)}{k \cdot (1 + L_{q,\mathrm{head}}/L_D)}$，当 $L_D \gg L_{q,\mathrm{head}}$ 时逼近 $1/k$（$k=3$ 时约 `0.45–0.55×`）。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照实验矩阵

| 模型 | 组别 | 说明 |
|---|---|---|
| `Qwen3.5-9B` | `B0-GenXML` | 标准 `P→D` 顺序 + `<answer>TRUE/FALSE</answer>` 生成（冷缓存，`1.00×` 基准） |
| `Qwen3.5-9B` | `1Tok-Cold` | 文档前置 + `Y/N` 单 token 读出 + 查询间 `flush_cache()`（剥离单 token 红利） |
| `Qwen3.5-9B` | `1Tok-WarmFork` | 文档批分组（先 `P_1` 预热再分叉 `P_2, P_3`）+ `Y/N` 单 token 读出（剥离真实 KV 分叉红利） |
| `Qwen3.5-9B` | `1Tok-WarmFork-Join` | 固定左锚点 Join（`Q063` / `Q066`）：同左文档预热后分叉所有右候选 |
| `gemini-decision-1` | `B0` | $k$ 次独立 `noul` 调用（`1.00×` 基准） |
| `gemini-decision-1` | `DM-MultiQ` | 单请求共享 `input=[D]` + $k=3$ 并行 `noul` 头（Filter）；以及固定左锚点 `Shared-4B`（Join） |

### 5.2 优势区间与失效边界（已由 §7/§8 实证校准）

1. **本地 LLM 红利归因主轴（单 token 读出 vs KV 分叉）——【已验证重大分化】**：
   - **单 token 概率读出（推荐默认作为通用解码机制）**：`1Tok-Cold` 相对 `B0-GenXML` 虽仅节省 `2–6%` 加权 Token 与 `4–26%` 墙钟时间（因 `<answer>TRUE</answer>` 本身较短），但其核心收益是将硬 0/1 文本输出升级为**高区分度连续概率分布**（`AUC` 从 `0.785–0.853` 跃升至 **`0.944–0.986`**），在非对称损失 `(5,1)/(1,5)` 下大幅降损（`-0.223 ~ -0.683`）；注意原始 `0.50` 阈值下召回略降（`Tok/TP = 1.10–1.72×`），需配合 1D 校准。
   - **KV 前缀分叉在混合 Mamba 架构常规文本上受限/失效**：在 `Qwen3.5-9B`（24 层 Mamba + 8 层 Full Attention）的 SGLang `UnifiedRadixCache` 上，`1Tok-WarmFork` 仅在长文本多谓词 Filter（`Q000/007/039`）获得微弱 `1.14–1.17×` 墙钟加速；在短评论（`Q030/031/032`）上仅 `1.04×` 且 `KV%` 反而低于 `B0-GenXML` 按查询批处理的 `61.4%`（因短评论上查询前缀长于文档）；在固定左锚点 Join（`Q063`、`Q066`）上，即使采用零阻塞两阶段流水线，`WarmFork` 仍**慢于且 KV 命中率低于 `1Tok-Cold`**（`Q066`: `5.96s / 55.8%` vs `5.22s / 63.0%`；`Q063`: `10.62s / 35.5%` vs `8.35s / 50.4%`），且存在 `max|Δp| = 0.031–0.062` 的暖/冷 Mamba 状态数值漂移。
2. **云端 DM `DM-MultiQ` 与 `Shared-4B` 主轴——【已验证长度与任务边界】**：
   - **长文档多谓词 Filter（`Q000/007/039`）强可用**：`DM-MultiQ(3H)` 在 `D_cal` 与 `V-record` 稳定实现 **`Tok = 0.78–0.82×`、`Tok/TP = 0.73–0.78×`、`Wall 2.62×` 提速**，且 F1/AUC 与 `B0` 几乎无损（`V`: `0.887 vs 0.889`, `AUC 0.975 vs 0.976`）。
   - **短文档极稀疏多谓词 Filter（`Q030/031/032`）边界失效**：因 `review_text` 短于每头 `[R/E/U/P_j]` 指令，`Tok` 仅压至 `0.93×`（仅省 7%），且轻微跨头概率偏移在 4 条稀疏正例上导致 `F1 0.667→0.286`、`Tok/TP = 2.79×`。**准入门槛须要求 $L_D > 1.5 \cdot L_{q,\mathrm{head}}$**。
   - **固定左锚点 Join（长左短右 `Q066` vs 对称重文本 `Q063`）**：在“长左文档 + 短右候选”的 `Q066` 上，Cloud DM `Shared-4B` 实现 **`0.58×` 全指标压缩（`Tok/TP=0.58×`）、`2.77×` 提速且 `F1 0.636 > 0.583`**；而在双长描述非对称角色连接 `Q063` 上，`Shared-4B` 发生召回塌缩（`F1 0.750→0.167, Tok/TP=3.77×`）。

---

## 6. 历史探索审计（E07）

早期 E07 脚本 `experiments/e07-operator-zoo/src/ops/op10_kv_fork_probe.py` 存在四项协议偏差，本轮不继承其结论：
1. **缺少云端 DM 原生 `DM-MultiQ` 同台对照**：仅测了 `Qwen3.5-9B`，未评估 DM 原生共享 `input` 多头扇出在长文档（`products`）与短评论（`reviews`）上的真实计费 Token 压缩与零串扰保真度。
2. **缺少固定左锚点 Join 实证**：提案明确分配了固定锚点 Join `Q063`（D）与 `Q066`（V），但 E07 仅测了单表多谓词 Filter，未测 Join 后缀含右记录时的实际收益边界。
3. **缺少同模型效率双指标与长度分层归因**：未核算 `Tok/Corr`、`Tok/TP`、`Tok/E[TP_P]` 及非对称损失 `(5,1)/(1,5)`，未按文档长度分桶剖析 SGLang `UnifiedRadixCache` 命中率拐点，亦未独立报告暖/冷概率偏差 $\max |p_{\mathrm{warm}} - p_{\mathrm{cold}}|$。
4. **未区分名义总 Token、加权 Token 与去缓存有效 Token**：本轮统一并列报告三者与真实墙钟耗时，彻底杜绝把单 token 解码红利混算为 KV 分叉收益。

---

## 7. 开发集 D 初步探索实证

### 7.1 `D_cal` 实测结果（`Q000/Q007/Q039` 共享描述 Filter `n=200, N=600`；`Q063` 固定左锚点 Join `N=380`）

| 模型 / 任务 | 机制 | Wall | KV% | 计费/加权 Tok | 去缓存 EffTok | Tok/Corr | Tok/TP | F1 | AUC | $\Delta\mathcal{L}_{(1,1)}$ [95% CI] | $\Delta\mathcal{L}_{(5,1)}$ | $\Delta\mathcal{L}_{(1,5)}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Qwen3.5-9B` `Q000/007/039` | `B0-GenXML` | `16.02s` | 28.7% | `1.00×` | `0.74×` | `1.00×` | `1.00×` | 0.800 | 0.846 | `+0.000` | `+0.000` | `+0.000` |
| `Qwen3.5-9B` `Q000/007/039` | `1Tok-Cold` | `14.50s` | 16.8% | `0.96×` | `0.80×` | `0.97×` | `1.20×` | 0.754 | **0.941** | `+0.007 [-0.030,+0.043]` | `-0.112` | `-0.163` |
| `Qwen3.5-9B` `Q000/007/039` | `1Tok-WarmFork` | `12.40s` | 33.0% | `0.96×` | `0.65×` | `0.97×` | `1.20×` | 0.754 | **0.940** | `+0.007 [-0.030,+0.040]` | `-0.108` | `-0.157` |
| `Qwen3.5-9B` `Q063` Join | `B0-GenXML` | `10.22s` | 51.4% | `1.00×` | `0.51×` | `1.00×` | `1.00×` | 0.064 | 0.585 | `+0.000` | `+0.000` | `+0.000` |
| `Qwen3.5-9B` `Q063` Join | `1Tok-Cold` | **`8.35s`** | **50.4%** | `0.98×` | `0.49×` | `0.70×` | `4.92×` | 0.036 | 0.612 | `-0.247 [-0.364,-0.133]` | `-1.868` | `+0.221` |
| `Qwen3.5-9B` `Q063` Join | `1Tok-WarmFork` (串行/流水线) | `12.77s`/`10.62s` | `28.5%`/`35.5%` | `0.98×` | `0.71×` | `0.70×` | `4.92×` | 0.037 | 0.581 | `-0.250 [-0.369,-0.138]` | `-1.868` | `+0.224` |
| `gemini-decision-1` `Q000/007/039` | `B0` | `32.24s` | — | `1.00×` | — | `1.00×` | `1.00×` | 0.859 | 0.964 | `+0.000` | `+0.000` | `+0.000` |
| `gemini-decision-1` `Q000/007/039` | **`DM-MultiQ(3H)`** | **`12.32s`** | — | **`0.78×`** | — | **`0.79×`** | **`0.73×`** | **0.865** | **0.965** | `+0.002 [-0.018,+0.022]` | **`-0.047`** | `+0.023` |
| `gemini-decision-1` `Q063` Join | `B0` → `Shared-4B` | — | — | `0.63×` | — | `0.64×` | **`3.77×`** | `0.750→0.167` | `0.967→0.919` | `+0.016 [-0.003,+0.048]` | `+0.005` | `-0.050` |

- **D 侧关键诊断**：(1) `Qwen` 多谓词 Filter 上暖/冷 KV 差异仅 `14.50s → 12.40s`（`1.17×`），且按文档长度分桶（`<200` / `200–350` / `>350` tok）的 Warm KV 命中率为 `41.2% / 33.9% / 31.7%`（未随长度增加上升，证实混合 Mamba 槽位限制）；(2) `Q063` Join 即使改用零阻塞两阶段左锚点并发预热，墙钟（`10.62s`）与 KV%（`35.5%`）仍劣于 `1Tok-Cold`（`8.35s / 50.4%`）；(3) Cloud DM `DM-MultiQ(3H)` 在长文档 Filter 上干净胜出（`0.78×` 真实账单、`2.62×` 提速），但 `Shared-4B` 在稀疏非对称角色连接 `Q063` 上召回塌缩。

---

## 8. 冻结验证集 V 实证与优化器定性

### 8.1 冻结清单

- **冻结清单**：`scratch/op10_explore/val_frozen/frozen_val_manifest.json`（`manifest_sha256 = 0bfbf1e517af10ad...`），在读取任何 `V` 标签前锁定全部模板、两阶段流水线 Join 调度与评测切分（`V-record`: `Q000/007/039` `Qwen n=400 / Gemini n=200`；`V-query`: `Q030/031/032` `Qwen n=500 / Gemini n=200`；`V-query Join`: `Q066` `15×25=375` 对）。

### 8.2 `V-record` 与 `V-query` 冻结验证汇总

| 模型 / 验证任务 | 机制 | Wall | KV% | 计费/加权 Tok | 去缓存 EffTok | Tok/Corr | Tok/TP | F1 | AUC | $\Delta\mathcal{L}_{(1,1)}$ [95% CI] | $\Delta\mathcal{L}_{(5,1)}$ | $\Delta\mathcal{L}_{(1,5)}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Qwen3.5-9B` `V-record` `Q000/007/039` (`N=1200`) | `B0-GenXML` | `28.41s` | 34.3% | `1.00×` | `0.69×` | `1.00×` | `1.00×` | 0.813 | 0.853 | `+0.000` | `+0.000` | `+0.000` |
| `Qwen3.5-9B` `V-record` `Q000/007/039` (`N=1200`) | `1Tok-Cold` | `25.75s` | 19.8% | `0.96×` | `0.77×` | `0.97×` | `1.12×` | 0.774 | **0.955** | `+0.011 [-0.012,+0.033]` | `-0.013` | `-0.223` |
| `Qwen3.5-9B` `V-record` `Q000/007/039` (`N=1200`) | `1Tok-WarmFork` | **`22.53s`** | 36.0% | `0.96×` | `0.62×` | `0.97×` | `1.15×` | 0.764 | **0.956** | `+0.016 [-0.006,+0.038]` | `-0.013` | `-0.225` |
| `Qwen3.5-9B` `V-query` `Q030/031/032` (`N=1500`) | `B0-GenXML` | `23.16s` | **61.4%** | `1.00×` | `0.46×` | `1.00×` | `1.00×` | 0.155 | 0.785 | `+0.000` | `+0.000` | `+0.000` |
| `Qwen3.5-9B` `V-query` `Q030/031/032` (`N=1500`) | `1Tok-Cold` | `22.18s` | 28.8% | `0.94×` | `0.67×` | `0.88×` | `1.72×` | **0.364** | **0.986** | `-0.066 [-0.082,-0.050]` | `-0.373` | `-0.046` |
| `Qwen3.5-9B` `V-query` `Q030/031/032` (`N=1500`) | `1Tok-WarmFork` | `21.31s` | 37.4% | `0.94×` | `0.59×` | `0.88×` | `1.72×` | **0.364** | **0.985** | `-0.066 [-0.082,-0.050]` | `-0.373` | `-0.045` |
| `Qwen3.5-9B` `V-query` `Q066` (`N=375`) | `B0-GenXML` | `7.10s` | **66.1%** | `1.00×` | `0.38×` | `1.00×` | `1.00×` | 0.243 | 0.802 | `+0.000` | `+0.000` | `+0.000` |
| `Qwen3.5-9B` `V-query` `Q066` (`N=375`) | **`1Tok-Cold`** | **`5.22s`** | 63.0% | `0.98×` | **`0.37×`** | `0.90×` | `1.10×` | **0.364** | **0.944** | `-0.075 [-0.169,-0.017]` | `-0.683` | `+0.120` |
| `Qwen3.5-9B` `V-query` `Q066` (`N=375`) | `1Tok-WarmFork` | `5.96s` | 55.8% | `0.98×` | `0.44×` | `0.91×` | `1.47×` | 0.279 | 0.941 | `-0.067 [-0.156,-0.002]` | `-0.683` | `+0.115` |
| `gemini-decision-1` `V-record` `Q000/007/039` (`N=600`) | `B0` → **`DM-MultiQ(3H)`** | `32.8s→`**`12.5s`** | — | **`0.82×`** | — | **`0.82×`** | **`0.78×`** | `0.889→`**`0.887`** | `0.976→`**`0.975`** | `+0.005 [-0.013,+0.025]` | **`-0.055`** | `-0.005` |
| `gemini-decision-1` `V-query` `Q030/031/032` (`N=600`) | `B0` → `DM-MultiQ(3H)` | `30.9s→12.4s` | — | `0.93×` | — | `0.93×` | **`2.79×`** | `0.667→0.286` | `0.971→0.974` | `+0.003 [-0.003,+0.010]` | `+0.000` | `-0.002` |
| `gemini-decision-1` `V-query` `Q066` (`N=375`) | `B0` → **`Shared-4B`** | `21.8s→`**`7.9s`** | — | **`0.58×`** | — | **`0.58×`** | **`0.58×`** | `0.583→`**`0.636`** | `0.956→`**`0.968`** | `-0.005 [-0.032,+0.031]` | `-0.008` | `+0.029` |

### 8.3 面向后续查询优化器的最终定性

- **综合定性**：**分化可用（拆分为三项独立物理原语决策）**
  1. **云端 DM `DM-MultiQ`（长文档多谓词 Filter）与 `Shared-4B`（长左短右固定锚点 Join）——推荐启用**：真实降低账单 Token（`0.58–0.82×`）与墙钟延迟（`2.6–2.8×`），质量无损；**准入门槛**：共享文档长度须显著大于单头指令开销（$L_D > 1.5 \cdot L_{q,\mathrm{head}}$），避免在极短评论（`Q030/031/032` 仅省 7% 且极稀疏正例 `Tok/TP=2.79×`）或双长复杂角色连接（`Q063`）上无校准直出。
  2. **本地 LLM 单 token 概率读出（`1Tok`）——推荐作为通用底座**：以极低解码成本提供 `AUC = 0.944–0.986` 的连续校准概率（远胜硬文本 XML 生成的 `0.785–0.853`），须配 1D 阈值校准消除 `0.50` 偏保守召回偏移。
  3. **本地 LLM 混合 Mamba 架构上的 KV 分叉调度（`1Tok-WarmFork`）——常规文本下暂不推荐作为主优化算子**：在 `Qwen3.5-9B` + SemCEB 常规长度文本上，多谓词 Filter 仅获 `1.04–1.14×` 微弱墙钟收益，固定左锚点 Join 上反而慢于冷批处理（`5.96s vs 5.22s`）并带 `max|Δp|≈0.03–0.06` 状态漂移；仅在**纯 Transformer Attention 架构或超长共享文档（$>2000$ tokens）**时再重估启用。
