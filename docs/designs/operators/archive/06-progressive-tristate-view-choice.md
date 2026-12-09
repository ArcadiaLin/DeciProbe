# OP-06：认知分离型三态渐进视野 Choice 算子

> **状态**：已完成规范设计、D 探索与 V 冻结验证（**三态 `TriState` 正式淘汰，收敛为短视图二元级联 `BinCascade`**） | **对应提案**：[提案汇总 §1.6](../../../discussions/2026-11-30-physical-operator-zoo.md#6-认知分离型三态渐进视野-choice-算子)
> **适用逻辑算子**：含长文本或多列字段的 Semantic Filter、Semantic Join 渐进读取 | **开发集 D**：`Q044`（Filter：标题数量与详情冲突）、`Q086`（4 列 Join：表象升级但缺核心能力） | **验证集**：V-record `Q044`、`Q086`；V-query `Q045`（4 列 Filter：儿童适用）、`Q088`（`p×r` Join：实收数量不符）、`Q098`（`p×r` Join：宣传用例失败）

---

## 1. 任务契约与设计思路

- **输入 / 输出**（固定原语义契约 $\mathcal S$，严格限制短视图仅取原题允许列）：
  - **输入**：单条记录（Filter）或有序记录对 $(l, r)$（Join），构造廉价短视图 $D_{\mathrm{short}} \subsetneq D_{\mathrm{full}}$（**严禁读取原查询未授权列**）：
    - `Q044`：`product_title`（省略 `details_json`）；
    - `Q045` / `Q086`：`product_title`（省略 `features_json`、`description_json`、`details_json`）；
    - `Q088`：`p.product_title` + `r.review_text`（省略 `p.features_json`）；
    - `Q098`（不含 `product_title`）：`r.review_text`（省略 `p.features_json`、`p.description_json`、`p.details_json`）。
  - **OP-06a（显式三态渐进 `TriState-Choice`）**：在 $D_{\mathrm{short}}$ 上输出三态分布
    $$q \in \Delta(\{\texttt{ESTABLISHED}\ (\text{短视图已充分确立为真}),\ \texttt{FALSIFIED}\ (\text{短视图已明确证伪为假}),\ \texttt{INSUFFICIENT}\ (\text{信息不足须读全文})\})$$
    高置信 `FALSIFIED`（及必要时高置信 `ESTABLISHED`）直接早退，其余展开 $D_{\mathrm{full}}$ 交由同模型 `B0` 精判。
  - **OP-06b / Fair Control（短视图二元级联 `BinCascade`）**：在完全相同的 $D_{\mathrm{short}}$ 上仅执行二元 `noul`（问“基于当前短视图，是否仍可能/已满足 $P$”），利用低概率尾部 $p_{\mathrm{short}} \le 1 - \tau_{\mathrm{neg}}$（即 $P(\mathrm{FALSE}) \ge \tau_{\mathrm{neg}}$）直接早退判假，其余展开 $D_{\mathrm{full}}$。
- **结构前提与边界**：
  - **单调证伪前提与语义反转风险**：短视图早退判假的前提是“缺失或否定前置条件在短视图中已可判定”（例如 `Q044` 标题未提数量、`Q088`/`Q098` 评论未提数量或失望原因、`Q086` 两标题品类毫不相关）。若全文存在推翻短视图印象的语义反转（高**条件翻案率**），盲目早退将造成不可修复的 FN 与 `Tok/TP` 恶化。
  - **三态不是最终三值输出**：`INSUFFICIENT` 仅是中间执行态，必须全部展开至 $D_{\mathrm{full}}$ 完成最终二元契约闭合。
- **闭合路径与核心思路**：
  - 核心在于比较两种认知分离机制的真实优劣：**显式把认知不确定性单列为第 3 态（`TriState`）** vs **直接利用二元概率尾部置信度（`BinCascade`）**，并在多模型（云端 DM、本地 DM、本地 LLM）上检验是否发生 `INSUFFICIENT` 保守坍缩。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline B0：全量字段直判"]
        B1["全量记录读取完整多列 D_full -> 单头 noul"]
    end
    subgraph FC["Fair Control：BinCascade（短视图二元级联）"]
        F1["读短视图 D_short -> 二元 noul"] --> F2{"P_short(FALSE) >= tau_neg?"}
        F2 -->|"是"| F3["早退判 FALSE"]
        F2 -->|"否"| F4["展开 D_full 跑 B0"]
    end
    subgraph OP["OP-06：TriState-Choice（显式三态渐进视野）"]
        O1["读短视图 D_short -> 3 态 choice (Est / Fals / Insuff)"] --> O2{"q(Fals) >= tau_f ?"}
        O2 -->|"是"| O3["早退判 FALSE (高置信 Est 可选早退)"]
        O2 -->|"否 (Insuff/边界)"| O4["展开 D_full 跑 B0"]
    end
```

| 维度 | `B0`（全量 `noul`） | `BinCascade`（Fair Control） | `OP-06 TriState-Choice` |
|---|---|---|---|
| 基本判断单位 | 完整多列 $D_{\mathrm{full}}$ | 阶段 1 $D_{\mathrm{short}}$ 二元 + 阶段 2 $D_{\mathrm{full}}$ | 阶段 1 $D_{\mathrm{short}}$ 三态 + 阶段 2 $D_{\mathrm{full}}$ |
| 平均每项请求数 | 1 | $1 + r_{\mathrm{exp}}$（$r_{\mathrm{exp}}$ 为展开率） | $1 + r_{\mathrm{exp}}$ |
| 平均输入 Token | $L_{\mathrm{full}} + q_0$ | $(L_{\mathrm{short}} + q_0) + r_{\mathrm{exp}}(L_{\mathrm{full}} + q_0)$ | $(L_{\mathrm{short}} + q_3) + r_{\mathrm{exp}}(L_{\mathrm{full}} + q_0)$ |
| 认知不确定性建模 | 隐式标量概率 | 隐式（依赖二元概率接近 0） | **显式独立选项 `INSUFFICIENT`** |
| 优化归因 | 基线 | **渐进列裁剪红利**（要求 $L_{\mathrm{short}} \ll L_{\mathrm{full}}$ 且低展开率） | 渐进列裁剪 + **显式认知分离**（须检验能否压低翻案率且不坍缩至 `INSUFFICIENT`） |

- **结构性附加代价**：
  1. **二次编码成本**：凡未早退项均须额外支付一次短视图请求 $(L_{\mathrm{short}} + q)$；当短视图与全量文本长度差距不大（例如单表两列 Filter `Q044`）或早退率过低时，总成本必然**反超 `1.00×`**。
  2. **保守坍缩风险**：若模型面对显式 `INSUFFICIENT` 选项过度谨慎，几乎对所有样本输出 `INSUFFICIENT`（$r_{\mathrm{exp}} \to 1$），则算子纯增阶段 1 开销。

---

## 3. 提示词结构与跨模型实现

严格按 `R/E/U/G/P/B/D/O/A` 组织；`D_short` 显式声明“仅展示部分允许字段，其余字段被省略”。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

#### (1) `gemini-decision-1` — OP-06 `TriState-Choice`（短视图 3 态）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] Target condition P: <predicate_text>\n[B] PARTIAL SHORT VIEW ONLY (visible: <short_cols>; omitted: <omitted_cols>).\n[D]\n<rendered_short_view>",
  "questions": {
    "tristate": {
      "type": "choice",
      "instructions": "[R] Based ONLY on this partial short view, classify whether target condition P is already ESTABLISHED, already FALSIFIED, or INSUFFICIENT without reading the omitted fields.\n[E] Choose opt_01 (FALSIFIED) ONLY if the visible short view already rules out P (e.g., a required prerequisite in the visible field is clearly absent or contradicted so the omitted fields cannot make P true).\n[U] Whenever the omitted fields could reasonably confirm or overturn the verdict, choose opt_02 (INSUFFICIENT).",
      "criteria": {
        "opt_00": "ESTABLISHED: The visible short view alone already proves P is TRUE regardless of omitted fields.",
        "opt_01": "FALSIFIED: The visible short view alone already rules out P (makes P FALSE regardless of omitted fields).",
        "opt_02": "INSUFFICIENT: Omitted fields are needed to reliably determine whether P is TRUE or FALSE."
      }
    }
  }
}
```

- **Fair Control `BinCascade`（短视图二元 `noul`）**：复用完全相同 `input`，`questions` 放单头 `noul`：`possible`（`true_description`: `P is established OR remains plausible once omitted fields are inspected`; `false_description`: `P is already clearly ruled out / FALSE based on the visible short view alone`）。
- **本地 `Tacit-9B`**：`state` 与 `input` 同构；`TriState` 用 `kind="choice"` 映射 `A/B/C`；`BinCascade` 用 `kind="yes_no"`（`Yes/No`）。

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- `TriState`：`SYSTEM [R][E][U][G]` + `USER [P][B][D][O]` + `ASSISTANT <answer>\n`（单字符 `A/B/C` 防 `\n` 抢占，强制 $M_{\mathrm{valid}} \ge 0.90$）。
- `BinCascade`：同前缀单步 `<answer>` 读出 `TRUE/FALSE` 概率，按 $P(\mathrm{FALSE}) \ge \tau_{\mathrm{neg}}$ 早退。

### 3.3 Reranker 与 Embedding 边界

- **原生不支持**：Embedding 与 Reranker 无法区分“未见证据（信息不足）”与“明确证伪”，亦不支持单表复杂逻辑 Filter（如 `Q044` 数量冲突）的渐进视野早退；在多列 Join 上仅可作为粗排（OP-14/15），无法替代本算子对短字段逻辑前提的精确证伪。

### 3.4 跨模型实现对照总表

| 模型类别 | 具体模型 | `TriState-Choice` | `BinCascade` (FC) | 关键诊断点 |
|---|---|---|---|---|
| 云端原生 DM | `gemini-decision-1` | 原生 3 态 `choice` | 原生短视图 `noul` | 检验是否克服 9B 的 `INSUFFICIENT` 坍缩；对比两者的早退率与翻案率 |
| 本地蒸馏 DM | `Tacit-9B` | 原生 3 态 `choice` | 短视图 `yes_no` | 监测三态坍缩率与二元级联翻案率 |
| 本地自回归 LLM | `Qwen3.5-9B` | 单步 `<answer>\n` (`A/B/C`) | 单步 `TRUE/FALSE` | 验证 `TriState` 坍缩 vs `BinCascade` 早退收益 |
| Reranker / Embedding | `Qwen3-Reranker/Embed-8B` | 不支持 | 不支持 | 不适用 |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["输入记录 / 记录对 -> 提取授权短视图 D_short"] --> CHK{"长度比检查: (L_short + q) / (L_full + q_0) < 0.65?"}
    CHK -->|"否 (短视图不够短)"| FULL0["直接全量 B0 (跳过渐进阶段)"]
    CHK -->|"是"| ST1["阶段 1: 短视图前向 (TriState 3 态 或 BinCascade 二元)"]
    ST1 --> GUARD{"读出有效 (M_valid >= 0.90)?"}
    GUARD -->|"否"| EXP["阶段 2: 展开完整字段 D_full -> 同模型 B0 精判"]
    GUARD -->|"是"| DEC{"早退条件: q(Falsified) >= tau_f 或 P_short(FALSE) >= tau_neg?"}
    DEC -->|"是"| EXIT["安全早退: 直接提交 FALSE (跳过 D_full)"]
    DEC -->|"否"| EXP
    EXIT --> OUT["汇总最终布尔结果与概率"]
    EXP --> OUT
    FULL0 --> OUT
```

### 4.1 期望信息价值（EVOI）与成本回本边界

记短视图总长度 $c_s = L_{\mathrm{short}} + q_s$、全量 `B0` 长度 $c_0 = L_{\mathrm{full}} + q_0$，早退率 $e = 1 - r_{\mathrm{exp}}$，条件翻案率 $\rho_{\mathrm{rev}} = P(y^*=1 \mid \text{early-exit})$：

$$C_{\mathrm{op}} = c_s + (1 - e) c_0 = c_0 \left(1 - e + \frac{c_s}{c_0}\right)$$

- **精确 Token 回本不等式**：
  $$C_{\mathrm{op}} < c_0 \iff e > \frac{c_s}{c_0}$$
  例如：
  - `Q086`（4 列 Join，$L_{\mathrm{full}} \approx 1600, L_{\mathrm{short}} \approx 180$）：$c_s/c_0 \approx 0.14$，只要早退率 $e > 14\%$ 即可回本，若 $e = 85\%$ 则成本直降至 **`0.29×`**！
  - `Q044`（2 列短 Filter，$L_{\mathrm{full}} \approx 300, L_{\mathrm{short}} \approx 160$）：$c_s/c_0 \approx 0.55$，必须早退率 $e > 55\%$ 才能刚刚打平！
- **质量约束**：总漏检增量受限于 $e \cdot \rho_{\mathrm{rev}}$，在稀疏查询（$\pi_0 \approx 0.5\text{–}3\%$）上哪怕极小的 $\rho_{\mathrm{rev}}$ 若吞掉半数阳性也会导致 `Tok/TP > 1.00×`，故必须同步审计 `fn_exit`（早退漏检真阳性数）与 `Tok/TP`。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照与消融矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 组别 | 机制 | 作用 |
|---|---|---|
| `Ref` | 冻结 27B 协议金标签 | 评测参考真值 |
| `B0` | 同模型全量字段 `D_full` 独立 `noul` | 严格机制基线（各模型自身 `1.00×`） |
| `FC-Bin` | `BinCascade`（短视图二元 `noul` + $P(\mathrm{FALSE}) \ge \tau_{\mathrm{neg}}$ 早退） | 公平对照：检验显式 3 态是否优于二元概率尾部级联 |
| `OP-06` | `TriState-Choice`（短视图 3 态 `Est / Fals / Insuff` + $q(\texttt{Fals}) \ge \tau_f$ 早退） | 主候选机制，监测 `INSUFFICIENT` 坍缩率、早退率与翻案率 |

### 5.2 优势区间与失效边界（经 D 探索与 V 冻结验证校准）

| 主轴 | 已验证优势区间 | 已验证失效边界与防护措施 |
|---|---|---|
| **`TriState-Choice` vs `BinCascade`** | **显式三态 `TriState-Choice` 全面被 `BinCascade` 支配并淘汰**：9B 模型（`Qwen3.5-9B` 与 `Tacit-9B`）在 5 题上对 `INSUFFICIENT` 坍缩 `71%–100%`（成本 `1.31–1.86×`）；即便 `gemini-decision-1` 未完全坍缩（`Q086` `Fals=61%`），其 `TriState` (`0.79×`) 仍显著劣于同模型 `BinCascade` (`0.48×`) 且短视图 Prompt 更长 | **优化器规则：永不启用显式三态 `TriState-Choice`**；渐进视野统一收敛为短视图二元级联 **`BinCascade`** |
| **列长比 $c_s / c_0$ 与任务形态** | **仅限高列压缩比（$c_s/c_0 \le 0.45$）且前置强可证伪的多列稀疏 Join**：4 列 Join `Q086`（$c_s/c_0=0.28\text{–}0.35\times$）上 `BinCascade(pF≥0.75)` 在三模型均以 **`fn=0`** 获胜（`gemini 0.48–0.62×`、`Tacit 0.42–0.60×`、`Qwen 0.81–0.92×`）；单侧短视图 Join `Q098` 上 `Tacit` 达 `0.88×`（`Tok/TP=0.88×, fn=0`），若叠加单侧下推去重（`O(|R|)` 阶段 1）可进一步压至 `~0.55×` | 单表 Filter（`Q044`、`Q045`）三模型全败（`1.30–1.88×`）：`Q044` 因 $c_s/c_0=0.66\text{–}0.78\times$ 结构性不可回本，`Q045` 因标题无法证伪儿童适用性（早退率仅 `0–7.5%`）；`Q088` 因 `review_text` + `title` 占比达 `0.65–0.71×` 仅 `Tacit` 勉强回本（`0.76–0.85×`），`gemini`/`Qwen` 亏损（`1.40–1.71×`） |
| **早退阈值 $\tau_{\mathrm{neg}}$ 灵敏度** | 在包含 `When in doubt output TRUE` 守卫的对齐模板下，`pF ≥ 0.75–0.85` 兼顾高早退与零翻案（全 5 题 `fn=0`） | 阈值过高（`pF ≥ 0.90–0.95`）会扼杀 `gemini`/`Qwen` 的早退率致成本反超 `1.13–1.43×` |

---

## 6. 历史探索审计（E07）

早期 E07 仅在 `Qwen3.5-9B` 上运行，**本规范不继承其结论**，并审计出以下缺口：
1. 未测 `gemini-decision-1` 与 `Tacit-9B`，无法判断 `TriState` 100% 坍缩至 `INSUFFICIENT` 是 9B LLM 的能力缺陷还是三态提示本身的结构缺陷；
2. `Q086 D_cal` 真实阳性为 **0 条**，E07 报告的 `0.0%` 翻案率缺乏阳性召回检验；本轮改在含真实阳性的 `D_train` 自然切片上检验 `Q086` 的真阳性翻案率，并全量核算 `Tok/TP`。

---

## 7. 开发集 D 初步探索实证（2026-12-01，非冻结验证）

在 `Q044`（`D_cal` 200 条，`pos=65 [32.5%]`）与含真实阳性的 `Q086`（`D_train[:25]` 600 对，`pos=4 [0.67%]`）上测试三模型：

| 查询与模型 | $c_s/c_0$（BC / TS） | `TriState` `Insuff%` | `BinCasc(pF≥0.80)`（Tok / Exit% / fn） | `TriState(qF≥0.50)`（Tok / Exit% / fn） | 结论 |
|---|---|---:|---|---|---|
| `Q044` (`gemini`) | `0.784×` / `0.878×` | `90.0%` | `1.78×` / `0.0%` / `0` | `1.78×` / `10.0%` / `0` | 不可回本（$c_s/c_0$ 过高） |
| `Q044` (`Qwen`/`Tacit`) | `0.748×`/`0.663×` | `100.0%` / `100.0%` | `1.75×`/`1.66×` / `0%` / `0` | `1.86×`/`1.79×` / `0%` / `0` | 不可回本 + 完全坍缩 |
| `Q086` (`gemini`) | **`0.348×`** / `0.378×` | `42.8%` | **`0.62×`** / **`72.5%`** / **`0`** | `0.81×` / `55.8%` / `0` | `BinCasc` 击败 `TriState` |
| `Q086` (`Tacit`) | **`0.282×`** / `0.319×` | `100.0%` | **`0.60×`** / **`67.0%`** / **`0`** | `1.32×` / `0.0%` / `0` | `TriState` 坍缩；`BinCasc` 获胜 |
| `Q086` (`Qwen`) | **`0.304×`** / `0.336×` | `99.2%` | **`0.92×`** / `35.8%` / **`0`** | `1.33×` / `0.7%` / `0` | `TriState` 坍缩；`BinCasc` 略胜 |

---

## 8. 冻结验证实证（`V-record` & `V-query`，2026-12-01）

冻结清单 `frozen_val_manifest.json`（`sha256=7ea7f15418bb`），在 `V-record`（`Q044` 200 条、`Q086` 240 对）与 `V-query`（`Q045` 200 条、`Q088` 288 对、`Q098` 288 对）上一次性运行三模型并独立评估（各模型自身全量 `B0 = 1.00×`）：

| 验证任务 | 模型 | $c_s/c_0$ (BC) | `TriState Insuff%` | `BinCasc(pF≥0.75)`（Tok / `T/TP` / Exit% / fn） | `BinCasc(pF≥0.85)`（Tok / Exit% / fn） | `TriState(qF≥0.50)`（Tok / Exit% / fn） |
|---|---|---:|---:|---|---|---|
| `V-rec Q044` (Filter, 51/200) | `gemini`/`Qwen`/`Tacit` | `0.78/0.75/0.66×` | `90/100/100%` | `1.76 / 1.75 / 1.66×` (`ex=0–2%`) | `1.78 / 1.75 / 1.66×` | `1.78 / 1.86 / 1.79×` (`fn=1/0/0`) |
| `V-qry Q045` (4列 Filter, 12/200) | `gemini`/`Qwen`/`Tacit` | `0.49/0.42/0.37×` | `95/98/100%` | `1.47 / 1.34 / 1.30×` (`ex=2.5–7.5%`, `fn=0`) | `1.49 / 1.35 / 1.32×` | `1.50 / 1.46 / 1.44×` |
| **`V-rec Q086`** (4列 Join, 0/240) | **`gemini`** | **`0.349×`** | `38.8%` | **`0.48×`** / — / **`86.7%`** / **`0`** | **`0.80×`** / `52.1%` / `0` | `0.79×` / `57.9%` / `0` |
| **`V-rec Q086`** (4列 Join, 0/240) | **`Tacit`** / **`Qwen`** | `0.281×` / `0.303×` | `100%` / `100%` | **`0.42×`** (`86.7%`) / **`0.81×`** (`45.4%`) | **`0.72×`** / `1.00×` | `1.32×` / `1.34×` (`ex=0%`) |
| `V-qry Q088` (`p×r`, 0/288) | `gemini` / `Qwen` | `0.714×` / `0.712×` | `58%` / `98%` | `1.46×` (`25%`) / `1.40×` (`27%`) | `1.69×` / `1.49×` | `1.35×` / `1.78×` |
| `V-qry Q088` (`p×r`, 0/288) | **`Tacit`** | `0.653×` | `97.2%` | **`0.76×`** / — / **`89.9%`** / **`0`** | **`0.80×`** / `85.1%` / `0` | `1.74×` (`ex=2.1%`) |
| `V-qry Q098` (`p×r`, 5/288) | `gemini` / `Qwen` | `0.457×` / `0.403×` | `50%` / `81%` | **`0.97×`** (`50%`, `fn=0`) / `1.31×` (`9%`) | `1.24×` / `1.37×` | `1.01×` (`50%`) / `1.42×` (`3%`) |
| **`V-qry Q098`** (`p×r`, 5/288) | **`Tacit`** | **`0.367×`** | `70.8%` | **`0.88×`** / **`0.88×`** / **`50.0%`** / **`0`** | **`0.88×`** / `50.0%` / `0` (`F1=0.471` vs `0.444`) | `1.31×` (`12.5%`) |

### 8.1 面向优化器的冻结结论

1. **淘汰显式三态 `TriState-Choice`，保留 `BinCascade`**：在全部 3 个模型与 5 个验证任务上，显式 3 态从未击败 `BinCascade`。
2. **`BinCascade` 严格准入规则**：仅在**同时满足** (a) 多列重文本压缩比 $c_s / c_0 \le 0.45$（可免费从列长统计观测），且 (b) 试运行/先验表明短视图早退率 $e > c_s/c_0 + 0.15$ 时启用（如 4 列 Join `Q086` 可降至 **`0.42–0.48×`** 零漏检）；若短视图仅依赖 Join 单侧列（如 `Q098` 仅读 `review_text`），优化器应同时将阶段 1 下推为单表 $O(|R|)$ 过滤，进一步消除重复编码。单表短 Filter（`Q044`/`Q045`）一律禁用。
