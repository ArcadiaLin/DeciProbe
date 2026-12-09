# OP-07：见证与反证双分支 noul 算子

> **状态**：已完成规范设计、D 探索与 V 冻结验证（**正式淘汰：被零增量 1D 校准 `B0-Cal` 全面支配**） | **对应提案**：[提案汇总 §1.7](../../../discussions/2026-11-30-physical-operator-zoo.md#7-见证与反证双分支-noul-算子)
> **适用逻辑算子**：存在缺失、模糊或字段矛盾证据的 Semantic Filter / Join（**质量增强型算子**，非纯降本算子） | **开发集 D**：`Q044`（Filter：标题数量与详情冲突）、`Q071`（`p×r` Join：缺件/质差且未预警） | **验证集**：V-record `Q044`、`Q071`；V-query `Q034`（Filter：评论标题与正文矛盾）、`Q098`（`p×r` Join：宣传用例失败）

---

## 1. 任务契约与设计思路

- **输入 / 输出**（固定原语义契约 $\mathcal S$，在原谓词真值上评价最终效用）：
  - **输入**：共享完整授权字段视图 $D$（Filter 为单条记录，Join 为保留左右身份的有序对 $(l, r)$）与目标谓词 $P$。
  - **输出**：两个独立 `noul` 问题分支的标量概率对 $(p^+, p^-) \in [0,1]^2$：
    - $E^+$（支持见证分支）：`$[D]$ 中存在明确支持 $P$ 成立的证据`；
    - $E^-$（明确反证分支）：`$[D]$ 中存在明确反驳或证伪 $P$ 的证据`；
    由此将单标量不确定性拆分为四个语义象限：**强支持**（高 $p^+$ 低 $p^-$）、**强反驳**（低 $p^+$ 高 $p^-$）、**信息缺失**（双低）与**证据冲突**（双高），再通过融合校准模型 $\hat{p}_{\mathrm{dual}} = f(p^+, p^-)$ 映射回最终二元判定。
- **结构前提与边界**：
  - **质量换成本定位**：OP-07 不减少 `[D]` 文本传输量，而是通过增加一个反证分支换取更低的高代价错误（如高精度权重 `(5,1)` 下的 FP 或高召回 `(1,5)` 下的 FN）与更优校准；因此**必须与“同源 D 集 1D 校准后的单分支 `B0-Cal`”公平对照**，防止把普通的 1D 阈值校准增益误归功于双分支结构。
  - **不替代真值定义**：两个证据分支的中间标签无独立真值，所有质量、损失与 `Tokens / Success` 均严格在原谓词最终结果上核算。
- **闭合路径与核心思路**：
  - 在云端原生 DM（`gemini-decision-1`）上，双分支共享单次 `input` 编码，仅增加 1 个 `noul` 问题头（理论成本增量仅 `+15%–30%`，远低于本地 LLM 的 `1.4–2.1×`），由此检验：当双分支边际代价压低至 `~1.2×` 时，其质量增益能否支撑正的净效用或更优的 `Tok/Corr` / `Tok/TP`。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline B0 与公平校准对照 B0-Cal"]
        B1["单次编码 [D] + 单头 noul -> 原始 p_0"] --> B2["Fair Control B0-Cal: D 集 1D Platt 校准 -> p_0_cal"]
    end
    subgraph OP["OP-07：Dual-noul（见证 E+ 与反证 E- 双分支）"]
        O1["DM: 单次编码 [D] + 2 个独立 noul 头 (E+, E-)"] --> O3["2D 交互融合校准 f(p+, p-) -> 最终风险决策"]
        O2["LLM: 共享 [D] 前缀连续 2 次前向 (Radix Cache)"] --> O3
    end
```

| 维度 | `B0`（单分支原始） | `B0-Cal`（Fair Control：同源 1D 校准） | `OP-07 Dual-noul`（云端 DM） | `OP-07 Dual-noul`（本地 LLM / Tacit） |
|---|---|---|---|---|
| 请求 / 前向次数 | 1 | 1 | **1**（单请求双头） | 2（共享前缀连续 2 次前向） |
| `[D]` 编码次数 | 1 | 1 | **1**（零额外正文 Token） | 2（LLM 享 Radix Cache 折扣） |
| 问题头数 | 1 | 1 | **2**（`e_pos`, `e_neg`） | 2 |
| 相对 `B0` Token 倍率 | `1.00×` | `1.00×` | **`~1.15–1.30×`** | `1.40–2.10×`（全量）/ `~1.15–1.35×`（未缓存） |
| 核心价值归因 | 基线 | 剥离纯 1D 阈值/Platt 校准收益 | **净反证信息增益**（若 $\Delta\mathcal{L}$ 优于 `B0-Cal`） | 同左，但边际成本显著更高 |

- **结构性附加代价**：增加第二分支指令开销（DM 约 `+15–30%`；本地 LLM/Tacit 需双倍前向请求），且 2D 融合模型存在跨谓词（`V-query`）校准漂移风险。

---

## 3. 提示词结构与跨模型实现

严格按 `R/E/U/G/P/B/D/O/A` 组织，复用 `B0` 完全相同的 `[P][B][D]` 共享前缀。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] Target condition P: <predicate_text>\n[B] <role_binding_and_allowed_cols>\n[D]\n<rendered_full_fields>",
  "questions": {
    "e_pos": {
      "type": "noul",
      "instructions": "[R] Judge whether [D] contains clear SUPPORTING EVIDENCE establishing target condition P.\n[E] Rely strictly on [D]. Look specifically for affirmative support satisfying every required part of P.\n[U] Absence of information does NOT count as supporting evidence.",
      "criteria": {
        "true_description": "[D] contains clear supporting evidence that establishes P.",
        "false_description": "[D] does not contain sufficient supporting evidence for P."
      }
    },
    "e_neg": {
      "type": "noul",
      "instructions": "[R] Judge whether [D] contains clear REFUTING or CONTRADICTING EVIDENCE that rules out target condition P.\n[E] Rely strictly on [D]. Output TRUE only when [D] explicitly contradicts a required part of P or confirms the opposite; mere missing information is NOT refuting evidence.\n[U] If [D] is silent or ambiguous without explicit contradiction, output FALSE.",
      "criteria": {
        "true_description": "[D] contains explicit refuting/contradicting evidence that rules out P.",
        "false_description": "[D] does not contain explicit refuting evidence (either supports P or is missing/ambiguous)."
      }
    }
  }
}
```

- **本地 `Tacit-9B`**：同构映射为两次 `kind="yes_no"` 前向（`e_pos` 与 `e_neg`）。

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- 共享相同 `SYSTEM` 与 `USER [P][B][D]` 前缀，同 worker 顺序发送 `[O] E+` 与 `[O] E-` 两次 `max_tokens=1, logprobs=20`（`<answer>` 读出 `TRUE/FALSE`），真实计量 `prompt_tokens` 与 `uncached_tokens`。

### 3.3 Reranker 与 Embedding 边界

- **原生不支持**：Embedding 与标量 Reranker 均无法按指令区分“明确反证”与“证据缺失”。

### 3.4 跨模型实现对照总表

| 模型类别 | 具体模型 | 双分支支持形态 | 相对 `B0` Token 增量 | 核心检验目标 |
|---|---|---|---|---|
| 云端原生 DM | `gemini-decision-1` | 单 `input` + 双 `noul` 头（1 请求） | 极低（`+15–30%`） | 在低增量下检验相对 `B0-Cal` 的净 AUC / F1 / 非对称损失增益 |
| 本地蒸馏 DM | `Tacit-9B` | 2 次 `yes_no` 前向 | 高（`~2.0×`） | 检验双分支是否带来足以抵消 $2\times$ 成本的高精度增益 |
| 本地自回归 LLM | `Qwen3.5-9B` | 2 次共享前缀前向（Radix Cache） | 中高（总 `~2.0×` / 未缓存 `~1.2×`） | 对比 `B0-Cal` 剥离 E07 混淆的 1D 校准红利 |
| Reranker / Embedding | `Qwen3-Reranker/Embed-8B` | 不支持 | — | 不适用 |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["输入完整授权视图 [D]"] --> DUAL["OP-07 前向: 同步输出 (p+, p-)"]
    DUAL --> FEAT["构造特征 z = [logit(p+), logit(p-), p+*p-, (1-p+)*(1-p-)]"]
    FEAT --> CAL["D 集拟合 Logistic 融合器 -> p_dual (对照 B0-Cal 1D 校准)"]
    CAL --> DEC{"按 (L_FP, L_FN) 取 Bayes 阈值 t* = L_FP/(L_FP+L_FN)"}
    DEC -->|"p_dual >= t*"| POS["提交 TRUE"]
    DEC -->|"p_dual < t*"| NEG["提交 FALSE"]
```

- **成本与净效用判据**：记单分支成本 $c_0$、双分支成本 $c_{\mathrm{dual}} = (1 + \delta)c_0$（云端 DM $\delta \approx 0.15\text{–}0.30$，本地全 Token $\delta \approx 1.0$）。OP-07 优于 `B0-Cal` 仅当：
  $$\mathcal{L}(\text{B0-Cal}) - \mathcal{L}(\text{Dual}) > \lambda \cdot \delta c_0$$
  或者在高错误权重 `(5,1)` / `(1,5)` 下提供显著统计提升（Bootstrap 95% CI 严格小于 0）且 `Tok/Corr` 或 `Tok/TP` 相对 `B0-Cal` 不恶化。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照与消融矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 组别 | 机制 | 作用 |
|---|---|---|
| `B0` | 同模型单分支原始 `noul` | 严格机制基线（各模型自身 `1.00×`） |
| `FC-B0Cal` | **`B0-Cal`**（同源 D 集 1D Platt 校准单分支） | **核心公平对照**：剥离 1D 校准增益，检验第二分支 $E^-$ 的净增量 |
| `OP-07-Heur` | 无监督双分支融合 `p_heur = p+ * (1 - p-)`（零校准） | 检验 `V-query` 跨谓词无需拟合时的双分支表现 |
| `OP-07-Cal` | 2D Logistic 融合 `[logit(p+), logit(p-), p+p-, (1-p+)(1-p-)]`（同题 / 池化 D 拟合） | 主候选机制，对比 `B0-Cal` 的 AUC、F1 及 `(1,1)/(5,1)/(1,5)` 损失差 |

### 5.2 优势区间与失效边界（经 D 探索与 V 冻结验证校准）

| 主轴 | 已验证结果 | 已验证失效边界与优化器规则 |
|---|---|---|
| **相对 `B0-Cal`（1D 校准）的净增量** | **全面证伪 E07 结论**：引入同源 `D_train` 1D Platt 校准的单分支公平对照 `B0-Cal`（零额外 Token）后，E07 在 `(5,1)` 上的大幅收益完全消失——`gemini-decision-1` 上 `Dual-Cal` 在 `V-record Q044`/`Q071` 与 `V-query Q034` 均劣于或无异于 `B0-Cal`（`Q044` 显著恶化 `dL11=+0.035 [+0.010,+0.065]`），仅在极长文 `Q098`（`Tok=1.16×`）出现统计不显著的 F1 微升 | **优化器硬规则：淘汰 OP-07**；对高精度 `(5,1)` / 校准需求，一律优先对单分支 `B0` 做零 Token 增量的 **1D 校准（`B0-Cal`）**，不额外支付反证分支开销 |
| **无监督双分支融合 `p+(1-p-)`** | 跨三模型灾难性失效 | 因反证分支 `p-` 在长文本中常与 `p+` 正相关（`Q044 gemini corr=+0.61`），`p+(1-p-)` 导致 `F1` 跌至 `0.000–0.038`（`Tok/TP = 55×` 至 `∞`） |
| **跨模型接口成本 $\delta$** | 即使云端 DM 单 `input` 双头将增量压至 `1.16–1.61×`，仍无法换回稳定净质量提升 | 本地 `Qwen3.5-9B` 与 `Tacit-9B` 全量成本高达 `1.98–2.43×`，且在 `V-query Q098` 发生跨谓词漂移致 `TP=0`（`Tok/TP=∞`） |

---

## 6. 历史探索审计（E07）

早期 E07 仅在 `Qwen3.5-9B` 上运行，**本规范不继承其结论**，并审计出最核心的协议缺陷：
1. **缺失 `B0-Cal` 公平对照（决定性缺陷）**：E07 将经过 `D_train` Logistic 校准的 `Dual-noul` 与**未校准的原始 `B0`** 直接对比，将在 `(5,1)` 上获得的 `-1.33` 损失下降归功于“双分支”，而完全未剥离普通 1D Platt 校准就能带来的同等增益；
2. **缺失云端 DM 单 `input` 双头评测**：未检验当额外开销从 `2.0×` 降至 `~1.2×` 时双分支是否具备净效用优势。

---

## 7. 开发集 D 初步探索实证（2026-12-01，非冻结验证）

在 `Q044`（`D_train[:200]` 拟合、`D_cal` 200 评测）与 `Q071`（`D_train` 200 拟合、`D_cal` 280 评测）上，**将各模型同源 1D 校准的 `B0-Cal` 设为 `1.00×` 与 $\Delta\mathcal{L}=0$ 公平基准**：

| 查询与模型 | $\mathrm{corr}(p^+, p^-)$ | 机制 | `Tok` | `Tok/Corr` | `Tok/TP` | F1 | AUC | $\Delta\mathcal{L}_{11}$ vs `B0-Cal` [95% CI] | $\Delta\mathcal{L}_{51}$ vs `B0-Cal` [CI] |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `Q044` (`gemini`) | `+0.61` | `B0-Cal (1D FC)` | **`1.00×`** | **`1.00×`** | **`1.00×`** | **0.779** | **0.947** | `0.0000` | `0.000` |
| `Q044` (`gemini`) | `+0.61` | `Dual-Cal (2D)` | `1.41×` | `1.55×` | `1.94×` | 0.610 | 0.923 | **`+0.0800 [+0.040,+0.125]`** | **`+0.125 [+0.070,+0.195]`** |
| `Q044` (`Qwen`) | `+0.29` | `Dual-Cal` vs `B0-Cal` | `2.25×` | `2.21×` | — | `0.085` vs `0.000` | `0.656` vs `0.592` | `-0.0100 [-0.040,+0.020]` | **`0.000 [0.000,0.000]`** |
| `Q071` (`gemini`) | `-0.27` | `Dual-Cal` vs `B0-Cal` | `1.29×` | `1.25×` | — | `0.091` vs `0.000` | `0.926` vs `0.897` | `-0.0321 [-0.096,+0.000]` | `-0.018 [-0.083,0.000]` |
| `Q071` (`Qwen`) | `+0.44` | `Dual-Cal` vs `B0-Cal` | `2.20×` | `2.21×` | `1.52×` | `0.788` vs `0.750` | `0.995` vs `0.987` | `+0.0036 [-0.035,+0.040]` | `-0.014 [-0.063,0.000]` |

---

## 8. 冻结验证实证（`V-record` & `V-query`，2026-12-01）

冻结清单 `frozen_val_manifest.json`（`sha256=51dd8caa2aec`）：`V-record`（`Q044` 200 条、`Q071` 288 对）使用同题 `D_train` 校准器；`V-query`（`Q034` 250 条、`Q098` 288 对）使用 `Q044+Q071` 池化校准器，全部与同源 `B0-Cal` 公平对照：

| 验证任务与模型 | 机制 | `Tok` | `Tok/Corr` | `Tok/TP` | `Tok/E[TP_P]` | F1 | AUC | $\Delta\mathcal{L}_{11}$ vs `B0-Cal` [95% CI] | $\Delta\mathcal{L}_{51}$ [CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `V-rec Q044` (`gemini`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `1.41×` | `1.00×` / `1.47×` | `1.00×` / `1.57×` | `1.00×` / `1.75×` | **0.812** / 0.737 | **0.954** / 0.929 | **`+0.0350 [+0.010,+0.065]`** | `+0.070 [0.000,+0.130]` |
| `V-rec Q044` (`Qwen`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `2.25×` | `1.00×` / `2.06×` | — | `1.00×` / `1.84×` | `0.000` / `0.258` | `0.672` / `0.687` | `-0.0650 [-0.105,-0.025]` | `0.000 [0.000,0.000]` |
| `V-rec Q071` (`gemini`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `1.28×` | `1.00×` / `1.30×` | `1.00×` / `1.34×` | `1.00×` / `1.31×` | **0.735** / 0.701 | **0.949** / 0.948 | `+0.0139 [-0.029,+0.068]` | `+0.021 [-0.079,+0.145]` |
| `V-rec Q071` (`Qwen`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `2.19×` | `1.00×` / `2.13×` | `1.00×` / `1.51×` | `1.00×` / `2.03×` | `0.540` / `0.667` | **0.911** / 0.886 | `-0.0243 [-0.094,+0.047]` | `+0.049 [-0.009,+0.173]` |
| `V-qry Q034` (`gemini`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `1.61×` | `1.00×` / `1.60×` | `1.00×` / `1.61×` | `1.00×` / `1.76×` | `0.333` / `0.400` | **1.000** / 0.996 | `-0.0040 [-0.019,+0.009]` | `+0.020 [0.000,+0.061]` |
| `V-qry Q098` (`gemini`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `1.16×` | `1.00×` / `1.16×` | `1.00×` / **`0.58×`** | `1.00×` / `0.84×` | `0.500` / `0.615` | `0.967` / `0.977` | `+0.0035 [-0.026,+0.039]` | `-0.003 [-0.020,0.000]` |
| `V-qry Q098` (`Qwen`/`Tacit`) | `B0-Cal` vs `Dual-Cal` | `1.00×` / `2.11–1.99×` | `2.12–1.94×` | **`∞`** | **`2.66–3.02×`** | `0.333/0.435` → **`0.000`** | `0.98` → `0.97` | 跨谓词漂移（TP 归零） | `0.000` |

### 8.1 面向优化器的冻结结论

**OP-07 正式淘汰**：一旦对单分支 `B0` 施加零额外 Token 的 1D 校准（`B0-Cal`），双分支 `Dual-noul` 在云端 DM（`1.16–1.61×`）与本地 9B 模型（`1.98–2.43×`）上均无法稳定击败 `B0-Cal`（在 `gemini Q044/Q071/Q034` 上反而退化或纯增成本，在 9B `Q098` 上因跨谓词漂移导致 `TP=0`）。优化器应将校准作为零成本后处理挂载于单分支 `B0`，不启用双分支反证前向。
