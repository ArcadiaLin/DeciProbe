# OP-16：字段级 Diff 残差裁判算子（Field-Level Diff Residual Judge）

> **设计定位**：针对同构或模板化文本的配对自连接（Self-Join），在进入下游 DM/LLM 裁判之前，于 CPU 上执行纯确定性的字段级/句级 Diff 变换，将重复公共片段只保留一次（**无损差分 `LosslessDiff`**）或折叠删减（**残差压缩 `ResidualOnly`**），并可前置零成本自适应长度门控（**`AdaptiveDiff`**，仅当差分后净长度缩短时启用）。本算子不改变逻辑谓词，也不作为行级可缓存 Map，属于配对级输入压缩与注意力聚焦变换。

---

## 1. 任务契约与设计思路

### 1.1 输入输出契约与闭合路径

- **适用逻辑算子**：同构自连接（`products × products`），如近同描述比对（`Q089`）、详略比较（`Q064`）、多列升级/同款判定（`Q086`）、同用途异形态（`Q081`）、版本演进（`Q069`）。
- **输入**：有序记录对 $(D_a, D_b)$（保留字段名与左右身份 `p1 / p2`）与原谓词 $P$。
- **CPU 配对视图变换（两类变体 + 自适应门控）**：
  1. **`OP16-LosslessDiff`（无损字段/句级 Diff）**：逐字段对齐 $(D_a, D_b)$；对键值行（`- Key: Value`）做精确行级集合/顺序差分，对自由文本字段（`description_json`、`product_title`、`features_json`）用句子/短语序列差分（`SequenceMatcher`，最小共享块 $\ge 4$ 词，防止割裂停用词与否定词），输出 `[Shared Common (Both p1 & p2)]`（仅写一次）+ `[Left-Only (p1)]` + `[Right-Only (p2)]`。保留完整原文信息，严格可逆。
  2. **`OP16-ResidualOnly`（纯残差压缩）**：将 `Shared Common` 替换为紧凑占位符 `[Shared identical content omitted: k lines / c chars, overlap=ρ%]`，仅将 `Left-Only` 与 `Right-Only` 差异片段送入裁判模型。
  3. **`OP16-Adaptive`（零膨胀 CPU 长度门控）**：在 CPU 微秒级计算 $\Delta_{\mathrm{len}} = \text{len}(V_{\mathrm{diff}}) - \text{len}(V_{\mathrm{raw}})$；仅当实测重合度 $\rho_{\mathrm{ov}} \ge \tau_{\mathrm{ov}}$ 且 $\Delta_{\mathrm{len}} < 0$ 时输出 Diff 视图，否则原样直通 `Raw`（确保低重合对零膨胀、零语义风险）。
- **闭合路径**：配对变换视图送入同一目标模型（`gemini-decision-1` / `Tacit-9B` / `Qwen3.5-9B`）直接产出最终判定概率 $\hat p(a, b)$；若启用不确定回退，仅对低置信边界对回退重读 `Raw`。

### 1.2 结构前提与违背边界

1. **高文本重合前提（$\rho_{\mathrm{ov}} \gg 0$）**：Diff 的物理 Token 压缩上界受限于记录对真实的公共片段占比 $\rho_{\mathrm{ov}}$。若自连接未经前置召回/分桶（Blocking），随机商品对的真实重合度常趋近 `0%`，此时强制加壳 `[Shared]/[Left-Only]/[Right-Only]` 反而因头部标签导致 **Token 净膨胀**。
2. **上下文完整性前提**：`ResidualOnly` 隐含“公共部分不影响差异解释”的强假设。若谓词本身依赖公共部分确立前提（例如 `Q081`“相同用途但不同形态”、`Q086`“同款基础上的升级”、`Q089`“几乎逐字相同的描述”），或差分切碎了否定词/主语修饰语，删去公共段将直接扭曲语义。

---

## 2. 对比 Baseline 的优化来源与附加代价

```mermaid
flowchart LR
  subgraph B0["Baseline B0 (Raw Pair Direct)"]
    R0["Pair (D_a, D_b) Full Raw Text"] --> M0["Target Judge Model"] --> O0["Verdict p_hat(a,b)"]
  end
  subgraph OP16["OP-16: CPU Field/Sentence Diff + Judge"]
    R1["Pair (D_a, D_b)"] --> G1{"CPU Overlap Gate (len_diff < len_raw?)"}
    G1 -- "Low Overlap (Bypass)" --> M1["Target Judge (Raw)"] --> O1["Verdict p_hat(a,b)"]
    G1 -- "High Overlap" --> D1["CPU Diff: Shared(1x) + LeftOnly + RightOnly"]
    D1 --> M2["Target Judge (Diff / Residual View)"] --> O1
  end
```

### 2.1 优化来源与附加代价对照

| 维度 | `B0`（原文直判） | `OP16-LosslessDiff` | `OP16-ResidualOnly` | `OP16-Adaptive` |
|---|---|---|---|---|
| **Token 优化来源** | 无（公共片段发送 `2×`） | 公共片段由 `2×` 压至 `1×`，理论极限压缩比 $1 - \frac{1}{2}\rho_{\mathrm{ov}}$ | 公共片段由 `2×` 压至 `0×`，理论极限压缩比 $1 - \rho_{\mathrm{ov}}$ | 仅在高重合对触发压缩，低重合对严格 `1.00×` 零膨胀 |
| **调用次数变化** | `1.00×` | `1.00×`（不减少前向次数） | `1.00×` | `1.00×` |
| **结构性附加代价** | 无 | CPU Diff 耗时（`<0.5ms`/对）+ Diff 分区头开销 $L_{\mathrm{tag}} \approx 20\text{–}35$ tokens | 同左，另承担删去公共上下文的语义失真与翻案风险 | 同 `LosslessDiff`，但由长度门控自动屏蔽负收益对 |
| **可缓存性边界** | 无 | **配对依赖**，不可作为 $O(n)$ 行级视图缓存 | 配对依赖，不可行级缓存 | 配对依赖，适合接在 `OP-15` / Embedding 候选过滤之后 |

---

## 3. 提示词结构与跨模型实现（对齐 `prompt_structure.md`）

按九段结构，仅变换 `[D]` 段（`[R]/[E]/[U]/[P]/[O]/[A]` 与同模型 `B0` 完全一致，并在 `[U]` 补充一句视图说明：“`[Shared Common]` 中的内容同时存在于两条记录中”）：

| 模型类别 | 具体模型 | `[D]` 视图输入组织 | 公平对比基准 |
|---|---|---|---|
| **云端 DM** | `gemini-decision-1` | `noul` 请求 `input` 中将 `[D]` 替换为 `LosslessDiff` / `ResidualOnly` 文本，保留 `questions.verdict` 不变 | 同模型 `B0(Raw)` 标定 `1.00×` |
| **本地 DM** | `Tacit-9B` | `yes_no` 请求 `state` 替换为差分视图，`question` 不变 | 同模型 `B0(Raw)` 标定 `1.00×` |
| **本地 LLM** | `Qwen3.5-9B` | 单 token `Y/N` 读出，`user_prompt` 中 `[D]` 替换为差分视图 | 同模型 `B0(Raw)` 标定 `1.00×` |
| **Reranker / Embed** | `bge-reranker-v2-m3` / `Qwen3-Emb` | **结构不适用**：Bi-Encoder 需独立行向量，Cross-Encoder 需原对称句对 `(a, b)`，非对称 Diff 三段结构破坏预训练输入分布 | — |

---

## 4. 闭合执行流程、概率与成本模型

### 4.1 闭合执行流程图

```mermaid
flowchart TD
  In["Ordered Pair (D_a, D_b) + Predicate P"] --> Parse["CPU Field Parser (Align Shared Columns)"]
  Parse --> Diff["CPU Line/KV & Phrase(>=4w) Diff -> Common, LeftOnly, RightOnly"]
  Diff --> Check{"Adaptive Gate: len(V_diff) < len(V_raw)?"}
  Check -- "No (Low Overlap)" --> Raw["Use Raw (D_a, D_b)"] --> Judge["Downstream Target Judge"]
  Check -- "Yes (Net Compression)" --> Mode{"Variant: Lossless vs Residual?"}
  Mode -- "Lossless" --> VL["Build Common(1x) + LeftOnly + RightOnly"] --> Judge
  Mode -- "Residual" --> VR["Build [Common Omitted Meta] + LeftOnly + RightOnly"] --> Judge
  Judge --> Out["Calibrated Verdict p_hat(a, b)"]
```

### 4.2 成本与回本不等式

设单对原文总 Token 为 $c_0 = L_{\mathrm{hdr}} + L_a + L_b$，公共片段 Token 数为 $L_{\mathrm{com}} = \frac{1}{2}\rho_{\mathrm{ov}}(L_a + L_b)$，Diff 分区结构标签增量开销为 $L_{\mathrm{tag}}$（约 `20–35` tokens）：
- **`OP16-LosslessDiff` 单对净节省**：
  $$\Delta c_{\mathrm{lossless}} = L_{\mathrm{com}} - L_{\mathrm{tag}} > 0 \iff \rho_{\mathrm{ov}} > \frac{2 L_{\mathrm{tag}}}{L_a + L_b}.$$
  对于 `L_a + L_b ≈ 300–500` tokens 的商品对，**无损 Diff 仅在实测重合度 $\rho_{\mathrm{ov}} \gtrsim 12\%\text{–}20\%$ 时才能真正产生净 Token 缩减**；当 $\rho_{\mathrm{ov}} \approx 0\%$ 时反而净增 $+L_{\mathrm{tag}}$（`1.04–1.10×`）。
- **`OP16-ResidualOnly` 单对净节省**：
  $$\Delta c_{\mathrm{residual}} = 2 L_{\mathrm{com}} - L_{\mathrm{tag}} > 0 \iff \rho_{\mathrm{ov}} > \frac{L_{\mathrm{tag}}}{L_a + L_b},$$
  回本门槛减半（$\rho_{\mathrm{ov}} \gtrsim 6\%\text{–}10\%$），但须以留出集实测 $\Delta\mathcal{L} \le \varepsilon$ 为前提。
- **跨整表期望收益**：若工作负载中重合度满足 $\rho_{\mathrm{ov}} > \tau_{\mathrm{ov}}$ 的记录对占比为 $q_{\mathrm{hi}}$，且高重合对平均节省率为 $s_{\mathrm{hi}}$，则 `OP16-Adaptive` 的整表成本倍率为 $1 - q_{\mathrm{hi}} s_{\mathrm{hi}} \le 1.00\times$。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照实验矩阵

- **开发集 D**：
  - **自然全对切片（`D_cal`）**：`Q064`（详略比较，`380 pairs, pos=184`）、`Q086`（4 列升级假象，`380 pairs`）。
  - **高重合分桶诊断切片（全量 `D` 3,540 对中抽取真实高重合对 + 阳性对，绝不合成假文本）**：`Q089`（仅 2 个参考阳性、重合度 `80.2%`，**严格仅作诊断**）与 `Q086-Strat`（覆盖全部 `11` 个阳性及按 $\rho_{\mathrm{ov}}$ 分桶的真实对，共 `200` 对）。
- **冻结验证集 V**：`V-record`（`Q064 380 pairs`、`Q086 380 pairs`）+ `V-query`（`Q081` 同用途异形态 `380 pairs`、`Q069` 更新版本 `380 pairs`）。
- **三类下游模型**：云端 DM `gemini-decision-1`、本地 `Tacit-9B`、本地 `Qwen3.5-9B`（各自 `B0(Raw) = 1.00×`）。
- **机制对照**：`B0(Raw)` vs `OP16-LosslessDiff` vs `OP16-ResidualOnly` vs `OP16-Adaptive(Lossless)` vs `OP16-Adaptive(Residual)`。

### 5.2 优势区间假说与失效边界（经 §7/§8 实证校准）

1. **自然全对自连接的重合度稀缺主轴（确认主导瓶颈）**：
   - *实证结论*：在未经前置 Blocking 的 SemCEB 自然自连接（`Q064`/`Q086`/`Q081`/`Q069`）上，真实重合度均值仅 `0.0%–9.5%`（除 `Q069` 有 `14.7%` 落在 `[0.15, 0.21]` 外，其余三题 `≥0.15` 占比均为 `0.0%`）；全量启用 `LosslessDiff` 反致 Token 净膨胀（`1.000–1.037×`），即使启用 `Adap(ov≥0.15)` 端到端也仅得 `0.995–1.000×` 零收益。
2. **高重合近同对（前置召回/模板克隆后）的压缩主轴（窄优势区间确认）**：
   - *实证结论*：真实压缩仅在极高重合对出现——`Q086` `ov∈[0.15, 0.63]` 桶内 `Lossless 0.94× / Residual 0.86×`；`Q089` 近同模板对（`ov=0.80–0.87`）达 **`Lossless 0.83–0.86× / Residual 0.66–0.73×`**（Cloud DM 与 `Tacit-9B` 一致率 `100%`）。
3. **Diff 格式重组引发的模型分布偏移与误报爆炸主轴（实证新发现致命边界）**：
   - *边界 B3（确认并扩展）*：不仅 `ResidualOnly` 存在风险，**连无损 `LosslessDiff` 的 `[Shared]/[Only p1]/[Only p2]` 分区重组都会在本地 9B 模型上诱发灾难性误报爆炸**——`Qwen3.5-9B` 在 0% 重合的 `Q064` 上 `FP 63→125 (dL51=+0.821)`、在 `Q069` 上 `FP 3→194 (Agree 48.9%, dL51=+2.511)`；`Tacit-9B` 在 `Q081` 上 `FP 33→277 (Agree 34.2%, dL51=+3.195)`！仅云端 `gemini-decision-1` 保持较高格式鲁棒性（`Agree 93.9–100%`）。

---

## 6. 历史探索审计

E07 未独立实现 OP-16，本轮为首次跨三模型完整规范设计与实证核算；特别遵照协议，因 `Q089` 全量 `D` 仅含 `2` 个参考阳性（`V` 侧阳性亦极稀少），严格仅将 `Q089` 用作高重合模板压缩诊断，不单独支撑召回率结论。

---

## 7. 开发集 D 实证探索与效率核算

### 7.1 数据口径、真实重合度剖析与模型设置（严禁接触 V）

CPU 字段/键值/短语（$\ge 4$ 词）差分耗时极低（`0.13–0.21 ms/pair`）。对全量 `D`（`3,540` 对）先做真实文本重合度普查：`Q064` 均值 `0.001`（`>0.30` 为 `0.0%`）、`Q089` 均值 `0.000`（仅 2 个阳性对达 `0.802`）、`Q086`（4 列含 `details_json`）均值 `0.064`（`>0.30` 为 `0.0%`）。随后在自然全对 `Q064 (D_cal n=380, pos=184)`、真实高重合分层抽样 `Q086_strat (D n=200, 含全部 11 阳性 + 高重合真实对)` 及模板诊断 `Q089_diag (D n=60, 含 2 个 80% 重合阳性，严格仅作诊断)` 上评测 `CloudDM`、`Tacit-9B` 与 `Qwen3.5-9B`。

### 7.2 开发集跨三模型效率、质量与重合度分桶表

| 模型 | 数据集 (`ov_mean`) | 机制 | 与 `B0` 一致率 | Token 倍率 (`Tok/C` · `Tok/TP`) | F1 (`FP/FN`) | $\Delta\mathcal{L}_{(1,1)}$ [95% CI] | $\Delta\mathcal{L}_{(5,1)}$ / $\Delta\mathcal{L}_{(1,5)}$ | 高重合桶 `ov≥0.15` 压缩 (`Lossless / Residual`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CloudDM | `Q064` (`0.000`) | `Lossless / Residual` | `94.5%` | `1.020×` (`0.99×` · `0.94×`) | `0.852` (B0 `0.818`) | `-0.024` `[-0.05,0]` | `-0.003` / **`-0.139`** | `n=0`（全落 `[0,0.05)`） |
| CloudDM | `Q086_strat` (`0.054`) | `Lossless / Residual` | `100.0%` | `0.997× / 0.988×` | `0.000` (`AUC .930/.936`) | `0.000` `[0,0]` | `0.000` / `0.000` | `n=4`: **`0.939× / 0.865×`** (`Agree 100%`) |
| CloudDM | `Q089_diag` (`0.043`) | `Lossless / Residual` | `98.3% / 100%` | `1.018× / 1.014×` | `0.800 / 1.000` (B0 `1.0`) | `+0.017 / 0.000` | `+0.083 / 0.000` | `n=2(pos)`: **`0.861× / 0.726×`** (`Agree 100%`) |
| Tacit9B | `Q064` (`0.000`) | `Lossless / Residual` | `94.5%` | `1.028×` (`1.04×` · `1.02×`) | `0.866` (B0 `0.872`) | `+0.008` `[-0.01,+0.03]` | `+0.061` / `-0.013` | `n=0` |
| Tacit9B | `Q086_strat` (`0.054`) | `Lossless / Residual` | `100.0%` | `1.006× / 0.996×` | `0.000` | `0.000` | `0.000` / `0.000` | `n=4`: **`0.941× / 0.858×`** (`Agree 100%`) |
| Tacit9B | `Q089_diag` (`0.043`) | `Lossless / Residual` | `100.0%` | `1.029× / 1.024×` | `1.000` (B0 `1.000`) | `0.000` `[0,0]` | `0.000` / `0.000` | `n=2(pos)`: **`0.833× / 0.661×`** (`Agree 100%`) |
| Qwen9B | `Q064` (`0.000`) | `Lossless / Residual` | **`67.1%`** | `1.037×` (`1.44×` · `1.01×`) | **`0.638`** (B0 `0.758`, `FP 62→145`) | **`+0.208`** `[+0.13,+0.30]` | **`+1.082`** / `+0.166` | 格式偏移致灾难性误报 |
| Qwen9B | `Q086_strat` (`0.054`) | `Lossless / Residual` | `86.0% / 81.5%` | `1.010× / 1.000×` | `FP 0→21 / 30` | `+0.070 / +0.115` | **`+0.490 / +0.715`** | `n=4`: `0.946× / 0.863×` (`Agree 75%`) |
| Qwen9B | `Q089_diag` (`0.043`) | `Lossless / Residual` | `96.7% / 98.3%` | `1.035× / 1.030×` | `0.571 / 0.667` (B0 `0.800`) | `+0.033 / +0.017` | `+0.167 / +0.083` | `n=2(pos)`: `0.844× / 0.673×` (`Agree 100%`) |

### 7.3 开发集收敛决策与冻结配置

1. **字符短于原文≠Token 缩短**：在 `Q064` 上合并 `### p1/p2` 头部虽让字符长度在 `67.9%` 对上略减，但 Diff 说明语与 `[Only p1]/[Only p2]` 标记净增 `+11~+17 tokens`，导致实际 Token 反涨 `1.020–1.037×`。因此**必须以重合度 $\rho_{\mathrm{ov}} \ge 0.15$ 作为自适应 CPU 门控**（仅在真实重合桶 `ov ≥ 0.15` 才跨越标签开销回本）。
2. **冻结 Stage C 协议**：锁定 `Adap-Lossless(ov ≥ 0.15)` 与 `Adap-Residual(ov ≥ 0.15)`（并记录全量 `LosslessDiff` / `ResidualOnly` 与分桶诊断）写入 `frozen_val_manifest.json` 后执行一次前瞻验证。

---

## 8. 冻结验证集 V 前瞻验证与优化器最终结论

### 8.1 冻结验证结果（`V-record` `Q064/Q086` + `V-query` `Q081/Q069`，零调参）

| 模型 | 集合 · 查询 (`ov_mean` · `≥0.15%`) | 机制 | 一致率 | Token 倍率 (`Tok/C` · `Tok/TP`) | F1 (`FP/FN`) | $\Delta\mathcal{L}_{(1,1)}$ [95% CI] | $\Delta\mathcal{L}_{(5,1)}$ / $\Delta\mathcal{L}_{(1,5)}$ |
|---|---|---|---:|---:|---:|---:|---:|
| CloudDM | `V-rec · Q064` (`0.000` · `0%`) | `Lossless` / `Adap(≥.15)` | `93.9%` / `100%` | `1.015×` / `1.000×` (`TP 0.95/1.00×`) | `0.860` / `0.845` | `-0.008` / `0.000` | `+0.055` / **`-0.103`** |
| CloudDM | `V-rec · Q086` (`0.024` · `0%`) | `Lossless` / `Residual` / `Adap` | `100%` | `1.000× / 0.997× / 1.000×` | `FP=0` (`pos=0`) | `0.000` `[0,0]` | `0.000` / `0.000` |
| CloudDM | `V-qry · Q081` (`0.038` · `0%`) | `Lossless` / `Residual` | `96.1% / 95.3%` | `1.004× / 1.000×` (**`TP 0.42×`**) | **`0.522 / 0.511`** (B0 `0.286`) | `-0.008 / -0.005` | `+0.034,+0.047` / **`-0.082`** |
| CloudDM | `V-qry · Q069` (`0.095` · `14.7%`) | `Lossless` / `Residual` | `97.4% / 99.7%` | `1.001× / 0.994×` (`ov≥.15: .988/.970×`) | `0.000` (`FP 0→10/1`) | `+0.026 / +0.003` | **`+0.132`** / `+0.026` |
| CloudDM | `V-qry · Q069` (`0.095` · `14.7%`) | `Adap-L(≥.15)` / `Adap-R(≥.15)` | `98.9% / 100%` | `0.998× / 0.996×` | `0.000` (`FP 4/0`) | `+0.011 / 0.000` | `+0.053 / 0.000` |
| Tacit9B | `V-rec · Q064` (`0.000` · `0%`) | `Lossless` / `Adap(≥.15)` | `94.5%` / `100%` | `1.018×` / `1.000×` | `0.907` / `0.890` | `-0.018` / `0.000` | `-0.082` / `-0.029` |
| Tacit9B | `V-qry · Q081` (`0.038` · `0%`) | `Lossless` / `Residual` | **`34.2% / 47.6%`** | `1.009× / 1.004×` (`Tok/C 3.34/2.22×`) | **`0.168 / 0.199`** (B0 `0.530`, `FP 33→277`) | **`+0.626 / +0.492`** | **`+3.195 / +2.524`** |
| Tacit9B | `V-qry · Q069` (`0.095` · `14.7%`) | `Adap-L(≥.15)` / `Adap-R(≥.15)` | `99.7% / 99.5%` | `0.998× / 0.995×` (`ov≥.15: .988/.966×`) | `0.017` | `-0.003 / -0.005` | `-0.013 / -0.026` |
| Qwen9B | `V-rec · Q064` (`0.000` · `0%`) | `Lossless` / `Adap(≥.15)` | **`65.8%`** / `100%` | `1.027×` / `1.000×` (`Tok/C 1.33×`) | **`0.646`** (B0 `0.754`, `FP 63→125`) | **`+0.168`** `[+0.11,+0.23]` | **`+0.821`** / `+0.189` |
| Qwen9B | `V-rec · Q086` (`0.024` · `0%`) | `Lossless` / `Residual` | `98.4% / 92.6%` | `1.011× / 1.008×` | `FP 0→6 / 28` | `+0.016 / +0.074` | `+0.079 / +0.368` |
| Qwen9B | `V-qry · Q081` (`0.038` · `0%`) | `Lossless` / `Residual` | **`65.8%`** | `1.014× / 1.009×` (`Tok/C 1.19×`) | `0.144 / 0.175` (B0 `0.184`, `FP 100→140`) | **`+0.105`** / `-0.005` | **`+0.526`** / `+0.105` |
| Qwen9B | `V-qry · Q069` (`0.095` · `14.7%`) | `Lossless` / `Adap-L(≥.15)` | **`48.9%`** / `91.1%` | `1.013×` / `1.000×` | `FP 3→194` / `35` | **`+0.500`** / `+0.084` | **`+2.511`** / `+0.421` |

### 8.2 优化器准入与淘汰决策（**常规 SemCEB 自连接与本地 9B 全面禁用；仅限前置高重合 Blocking 后 Cloud DM 极窄启用**）

1. **常规未分桶自连接（SemCEB 基准）→ 全面禁用**：跨 `Q064/Q086/Q081/Q069` 四道冻结验证题，真实重合度过低（`ov_mean = 0.00–0.095`），全量 Diff 仅带来 Token 膨胀（`1.001–1.027×`），自适应门控 `Adap(ov≥0.15)` 亦仅得 `0.995–1.000×` 可忽略收益。
2. **所有本地 9B 模型（`Qwen3.5-9B` 与 `Tacit-9B`）→ 硬禁用**：`[Shared]/[Only p1]/[Only p2]` 分区重组严重破坏本地模型对配对记录的预训练校准分布，在 `Qwen3.5-9B`（`Q064 dL51=+0.821`, `Q069 dL51=+2.511`）与 `Tacit-9B`（`Q081 FP 33→277, dL51=+3.195`）上均触发灾难性误报爆炸。
3. **唯一残存极窄准入区间**：仅当工作负载经前置 Blocking（如 `OP-15` 或 Embedding 近邻召回）进入**高度模板克隆/近同副本集合（实测 CPU 重合度 $\rho_{\mathrm{ov}} \ge 0.40$，如 `Q089` 阳性对 `ov=0.80–0.87`）**且下游裁判为格式鲁棒的**强云端 DM** 时，才可按需触发 `OP16-LosslessDiff`（`0.83–0.86×`）或经留出一致性回归校验后触发 `ResidualOnly`（`0.66–0.73×`）。

