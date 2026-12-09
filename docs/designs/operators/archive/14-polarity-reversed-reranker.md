# OP-14：极性反转单侧风险受控 Reranker 候选（`polarity-reversed-reranker`）

> 算子定位：面向**否定类、缺失类与差异类** Filter/Join（如 `Q002` 未提尺寸、`Q007/Q040` 未提受众、`Q041` 未提保修、`Q067` 不同商品），将难以被跨编码器直接识别的否定谓词 $P$ 翻转为存在性对偶谓词 $P_{\mathrm{dual}}$（满足逻辑蕴含 $P_{\mathrm{dual}} \Rightarrow \neg P$），先用极廉价轻量级交叉编码器 Reranker（主测 `bge-reranker-v2-m3`, 568M；对照 `Qwen3-Reranker-8B`）对全量候选打分，**仅在高分端（强存在见证）执行单侧风险受控早退拒真**，其余未决项送下游原谓词裁判（`Qwen3.5-9B`、`Tacit-9B`、`gemini-decision-1`）精确闭合。

---

## 1. 任务契约与设计思路

### 1.1 输入输出契约与事件空间

- **输入**：否定/缺失/差异类原谓词 $P$、严格在相同证据规则 `[E]` 与缺失规则 `[U]` 下构造的存在性对偶谓词 $P_{\mathrm{dual}}$（满足 $P_{\mathrm{dual}}(x) \Rightarrow \neg P(x)$）、候选记录或记录对 $x \in \Omega$，以及下游主裁判模型 $M_{\mathrm{main}}$ 与风险权重 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$。
- **中间信号（对偶存在得分）**：轻量 Reranker 对 $(P_{\mathrm{dual}}, D_x)$ 输出标量相关性得分 $s_{\mathrm{dual}}(x) \in \mathbb{R}$，经开发集 `D_train` 单调映射为校准后的原谓词阳性条件概率 $\hat{p}_{\mathrm{orig}}(x) = \hat{P}(Y_{\mathrm{orig}}=1 \mid s_{\mathrm{dual}}(x))$（高 $s_{\mathrm{dual}}$ 对应极低 $\hat{p}_{\mathrm{orig}}$）。
- **单侧闭合输出**：
  - **高分端单侧早退拒绝**：若 $s_{\mathrm{dual}}(x) \ge t_{\mathrm{rej}}$（即极强存在见证），直接判原谓词 $\hat{y}(x) = 0$（$\hat{p}(x) = \hat{p}_{\mathrm{orig}}(x)$），跳过下游主裁判；
  - **其余全部送精判**：若 $s_{\mathrm{dual}}(x) < t_{\mathrm{rej}}$（低分或模糊），**严禁直接判真**，一律交由下游主裁判 $M_{\mathrm{main}}$ 按原谓词 $P$ 判定。

### 1.2 结构前提与违背处理

1. **严格单向逻辑蕴含前提（$P_{\mathrm{dual}} \Rightarrow \neg P$）**：对偶存在性成立必须逻辑推翻原谓词（例如“明确给出产品尺寸” $\Rightarrow$ “未提及尺寸”为假）；若只是泛相关性而非逻辑互斥，高分端早退将造成严重漏检（FN 飙升）。
2. **存在性高分端分离度前提**：Reranker 必须在 $P_{\mathrm{dual}}$ 上具备高分端低误拒率（即对偶排名 Top-$\alpha$ 集合中真实原谓词阳性率 $\mathrm{FNR}_{\mathrm{rej}} \ll \varepsilon$）；若原谓词几乎全阳（如 `Q067` “不同商品”，`pos ≈ 99%–100%`），理论上可安全剔除的“同款”对极少（$<1\%$），算子无压缩空间。
3. **相对下游模型的成本比前提（$c_{\mathrm{rr}} \ll c_{\mathrm{main}}$）**：Reranker 必须对全量 $100\%$ 候选打分，设相对单次主模型成本比为 $\kappa = c_{\mathrm{rr}} / c_{\mathrm{main}}$，剔除比例为 $\alpha \in [0, 1]$，则严格回本要求 $\alpha > \kappa$。因此 568M 的 `bge-reranker-v2-m3`（算力比 $\kappa \approx 0.06$）具备宽广回本域，而 8B 的 `Qwen3-Reranker-8B` 相对 9B 主模型（$\kappa \approx 0.89$）几乎不可能回本，仅在下游为超贵云端/27B 模型时才有意义。

---

## 2. 对比 Baseline 及原谓词 Reranker 的优化来源

```mermaid
flowchart LR
    subgraph B0["B0: Full Main Model on Original Negation P"]
        B1["100% candidates"] --> B2["Main Judge (Qwen3.5-9B / Tacit-9B / Cloud DM) on P"]
    end

    subgraph FC["Fair Control: Original-Predicate Reranker Prefilter"]
        F1["100% candidates -> BGE Reranker on raw negation P"] --> F2["Low-score reject (fails on negation!) -> Main Judge"]
    end

    subgraph OP14["OP-14: Polarity-Reversed One-Sided Risk-Controlled Reranker"]
        O1["Flip P -> Existence Dual P_dual"] --> O2["100% candidates -> Lightweight Reranker (568M BGE)"]
        O2 --> O3{"s_dual >= t_rej? (High-score witness, share alpha)"}
        O3 -- "Yes (low FN risk)" --> R1["Early Reject: y_hat = 0 (skip Main Judge)"]
        O3 -- "No (share 1 - alpha)" --> M1["Main Judge on Original P"]
    end
```

### 优化维度剥离表

| 维度 | `B0`（全量主裁判） | `Fair Control`（原否定谓词 Reranker） | `OP-14`（极性反转单侧早退） | 收益归因 |
|---|---|---|---|---|
| 否定词语义对齐 | 依赖主模型理解否定 | 跨编码器易将否定词与实体共现混淆，极性错位 | **翻转为存在性查询 $P_{\mathrm{dual}}$，对齐 Reranker 原生强项** | **质量/排序区分度来源** |
| 早退方向与安全边界 | 无早退 | 双向截断易在低分端漏判/误判 | **仅高分端单侧拒真**，低分端全交主模型 | **控制 FN 漏检上界** |
| 主模型调用削减 | `1.00×` | $(1-\alpha)$，但常因极性错位致 $\alpha$ 不可用 | **$(1 - \alpha) \cdot C_{\mathrm{main}}$** | **核心算力与 Token 压缩源** |
| 结构性附加代价 | 无 | 全量 Reranker 费 $\kappa C_{\mathrm{main}}$ | 全量 Reranker 费 $\kappa C_{\mathrm{main}}$ + `D` 校准阈值费 | 须按实测 GPU 秒与参数等价 Token 完整入账 |

---

## 3. 提示词结构与跨模型实现

1. **Reranker 端（主测 `bge-reranker-v2-m3` 568M；消融对照 `Qwen3-Reranker-8B`）**：
   - 输入严格遵守 [提示词基本结构规范](../../prompt_structure.md) 的 `Query + Passage` 结构，仅包含原查询允许列 `[D]`：
     - `Q002`（未提尺寸）$\to$ $P_{\mathrm{dual}}$：`The product details explicitly state the product's physical dimensions, size, or measurements (such as length, width, height, or inches).`
     - `Q007 / Q040`（未提受众）$\to$ $P_{\mathrm{dual}}$：`The product description explicitly states who the product is intended for, such as a specific target user, age group, skill level, or profession.`
     - `Q041`（未提保修）$\to$ $P_{\mathrm{dual}}$：`The product details explicitly provide a clear warranty duration or warranty coverage period.`
     - `Q067`（不同商品 Join）$\to$ $P_{\mathrm{dual}}$：`Both product descriptions describe the exact same product or identical item.`（输入为 `Left + Right` 拼接对）。
   - **公平对照 `Orig-RR`**：直接将原否定谓词 $P$ 送入同一 `bge-reranker-v2-m3`，比较原谓词 AUC 与对偶谓词 AUC（以 $1 - s_{\mathrm{dual}}$ 方向对齐原谓词阳性）。
2. **下游主裁判（同模型严格对照 `B0 = 1.00×`）**：
   - `Qwen3.5-9B`（单 token `Y/N` 读出，`1.00×`）；
   - `Tacit-9B`（`yes_no` 读出，`1.00×`）；
   - `gemini-decision-1`（利用 `Q007` 已有缓存 `noul` 读出，展示云端强模型上的协同效果）。
3. **跨规模成本核算口径**：因 568M `bge-reranker-v2-m3` 与 9B 模型参数量相差 `~16×`，除报告**主模型 Token 比**（`MainTok`）与**参数加权等价 Token 比**（$\mathrm{EqTok} = (1-\alpha) T_{\mathrm{main}} + \frac{0.568}{9.0} T_{\mathrm{rr}}$，且对 `Qwen3-Reranker-8B` 按 $\frac{8.0}{9.0}$ 加权）外，同时报告**实测 GPU 墙钟秒比**，杜绝将 568M 与 9B Token 按 1:1 混算或忽略 Reranker 成本。

---

## 4. 闭合执行流程、概率与成本模型

### 4.1 闭合执行流程

```mermaid
flowchart TD
    S0["Negation/Absence Predicate P & Candidates Omega"] --> S1["Construct Dual Existence Predicate P_dual (P_dual => not P)"]
    S1 --> S2["Run Lightweight Reranker on 100% of Omega -> scores s_dual"]
    S2 --> S3["Apply D-Frozen Threshold t_rej (chosen by FN risk bound epsilon / loss weights)"]
    S3 --> G1{"s_dual(x) >= t_rej?"}
    G1 -- "Yes (share alpha)" --> R1["One-Sided Early Reject: p_hat = p_cal(s_dual), y_hat = 0"]
    G1 -- "No (share 1 - alpha)" --> M1["Invoke Main Judge M_main on Original P"]
    M1 --> C1["Commit Main Judge posterior & decision at tau*"]
    R1 --> OUT["Assemble Final Query Result"]
    C1 --> OUT
```

### 4.2 风险受控阈值选择与回本不等式

- **阈值选择（严格仅在 `D_train` 拟合、冻结至 `D_cal` 与 `V`）**：
  - 将对偶分 $s_{\mathrm{dual}}$ 在 `D_train` 上用 1D Logistic（Platt）拟合原谓词阳性概率 $\hat{p}_{\mathrm{orig}}(x) = \sigma(a \cdot s_{\mathrm{dual}}(x) + b)$（预期 $a < 0$，即对偶分越高、原否定谓词为真概率越低）；
  - 给定单侧误拒风险上限 $\delta_{\mathrm{rej}} \in \{0.02, 0.05, 0.10\}$（或在非对称权重 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$ 下由期望风险决定），仅当 $\hat{p}_{\mathrm{orig}}(x) \le \delta_{\mathrm{rej}}$ 时早退判 `0`；
  - 对未知新谓词（`V-query Q041`）的**跨谓词零标签迁移**：直接迁移 `D_train` 跨题汇总的对偶分位数或全局 `bge` logit 阈值（如 $s_{\mathrm{dual}} \ge t_{\mathrm{global}}$），检验零标签跨谓词泛化时是否发生阈值漂移！
- **成本回本不等式**：
  $$\frac{C_{\mathrm{OP14}}}{C_{\mathrm{B0}}} = \kappa + (1 - \alpha) < 1 \iff \alpha > \kappa = \frac{c_{\mathrm{rr}}}{c_{\mathrm{main}}}.$$
  对 `bge-reranker-v2-m3` 相对 9B 主模型，$\kappa \approx 0.063$（参数等价 Token）且实测 GPU 时间比 $\kappa_{\mathrm{gpu}} \approx 0.03\text{–}0.06$，只需安全剔除 $\alpha > 7\%$ 即可净省成本；而对 `Qwen3-Reranker-8B` 相对 9B 主模型，$\kappa \approx 0.89$，须 $\alpha > 89\%$ 才回本。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照实验矩阵

- **开发集 D**：`Q002`（未提尺寸，极稀疏 `pos=2.5%`）、`Q007`（未提受众，稠密 `pos=64%`）、`Q040`（未清晰说明受众，`pos=63.5%`）、`Q067`（不同商品 Join，近全阳 `pos=100%`）。
- **冻结验证集 V**：`V-record`（`Q002`/`Q007`/`Q040` `V` `n=400`，`Q067` `V_25` `N=600`）；`V-query`（`Q041` 未提保修 `V` `n=400`）。
- **机制对照**：`B0`（全量主模型）、`Orig-RR + Main`（公平对照：原否定谓词直接送 BGE 预筛）、`OP14-BGE(δ ∈ {0.02, 0.05, 0.10})`、`OP14-BGE(Global-Logit)`（跨谓词零标签阈值）、以及 `D_cal` 消融 `OP14-QwenRR8B`（检验 8B Reranker 精度 vs 成本悖论）。

### 5.2 优势区间与失效边界（已由 §7/§8 实证校准）

1. **极性反转与改写方式主轴——【已验证核心机制并修正改写设计】**：
   - *已验证事实*：`bge-reranker-v2-m3` 对原否定谓词呈系统性极性倒置（Frozen V 原方向 `Orig(+s)` AUC：`Q002=0.001`、`Q041=0.013`、`Q007=0.203`、`Q040=0.231`），若不做极性翻转将直接误杀全部阳性。
   - *关键改写发现*：**极简去否定对偶（`MinDual`，仅删除 `"do not"`/`"does not"`）显著优于扩写同义词的冗长对偶**（`Q002 D_cal` AUC `1.000 vs 0.850`；`Q007` `0.788 vs 0.702`；`Q040` `0.730 vs 0.597`），在冻结 V 的 `Q002` 与 `V-query Q041` 上均达 **`AUC = 1.000`**。
2. **基率 $\pi_0$ × 谓词类型（显式缺失 vs 开放语义）主轴——【已验证清晰优势域与三类硬边界】**：
   - **压倒性优势区（稀疏显式字段缺失 `Q002`, $\pi_0=2.8\%$）**：`MinDual(d=0.05)` 在 `V-record` 上安全剔除 **`97.0%`** 记录且 **`fnR = 0`（零漏检）**，将等价 Token 压至 **`0.05–0.06×`**、实测 GPU 墙钟压至 **`0.05–0.10×`**，同时因拦截了 9B 误报而大幅拉升 F1（`Qwen 0.400→0.625`、`Tacit 0.710→0.957`）。
   - **硬边界 A（高阳性基率缺失 `Q041`/`Q067`, $\pi_0 = 99.3\%\text{–}100\%$）**：即便 `Q041` 的 `MinDual` AUC 高达 `1.000`，因可剔除的“含保修”阴性样本仅占 `0.75% < κ(6.3%)`，风控门控自动拒绝对其早退（`Rej=0%`），净亏 Reranker 成本（`EqTk=1.03–1.05×`）。
   - **硬边界 B（稠密开放语义否定 `Q007/Q040`, $\pi_0 = 72.5\%$, `AUC≈0.78–0.80`）**：BGE 易被泛泛措辞触发高分，高分端 Top-10% 仍混入 `10%–35%` 原阳性；在 $\delta \le 0.10$ 风控下有效剔除率仅 `0.0%–1.0%`，跨 `Qwen`/`Tacit`/`gemini` 均无法回本（`EqTk = 1.00–1.04×`）。
3. **跨谓词零标签阈值迁移边界——【已验证硬禁令】**：
   - 在 `D_cal` 上将 Filter 汇总全局 logit 阈值 `Global(t05)` 盲迁至 Join `Q067` 导致灾难性误拒 `81.1%`（`fnR=308/380`, `dL15=+4.05`）；而在 `V-query Q041` 上因基率极高安全保持 `0.0%` 剔除。**严禁跨谓词盲迁未校准的绝对 logit 阈值，必须结合小样本基率与分离度探测决定准入与阈值。**

---

## 6. 历史探索审计

E07 未独立实现并归档 OP-14 实证脚本，本轮为 OP-14 首次严格遵循双切分隔离、同模型效率双指标与跨谓词零标签泛化检验的完整核算。

---

## 7. 开发集 D 初步探索实证

### 7.1 `D_cal` 极性倒置与改写消融（`bge-reranker-v2-m3`, 568M）

| 查询（任务 / `D_cal` 基率 $\pi_0$） | 原方向 `Orig(+s)` AUC | 翻转 `Orig(-s)` AUC | 冗长对偶 `VerbDual(-s)` AUC | 极简去否定 `MinDual(-s)` AUC | `MinDual` Top-20% 拒真误杀率 |
|---|---:|---:|---:|---:|---:|
| `Q002` 未提尺寸 (`pos=5/200, 2.5%`) | `0.000` | `1.000` | `0.850` | **`1.000`** | **`0.000`** |
| `Q007` 未提受众 (`pos=128/200, 64.0%`) | `0.156` | `0.844` | `0.702` | `0.788` | `0.250` |
| `Q040` 未清晰提受众 (`pos=127/200, 63.5%`) | `0.234` | `0.766` | `0.597` | `0.730` | `0.400` |
| `Q067` 不同商品 Join (`pos=380/380, 100%`) | — | — | — | — | — |

### 7.2 `D_cal` 同模型效率与质量摘录（$\kappa_{\mathrm{BGE/9B}} = 0.063$，$\kappa_{\mathrm{BGE/DM}} = 0.020$）

| 模型 | 查询 | 机制 | Rej% | fnR | MainT | EqTk | Wall | Tok/Corr | Tok/TP | F1 | $\Delta\mathcal{L}_{(1,1)}$ [95% CI] | $\Delta\mathcal{L}_{(1,5)}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Qwen3.5-9B` | `Q002` | `B0` → **`OrigFlip(d=0.05)`** | `96.0%` | **`0`** | **`0.03×`** | **`0.07×`** | **`0.10×`** | `0.06×` | **`0.07×`** | `0.267→`**`0.571`** | **`-0.040 [-0.070,-0.015]`** | **`-0.790`** |
| `Tacit-9B` | `Q002` | `B0` → **`OrigFlip(d=0.05)`** | `96.0%` | **`0`** | **`0.03×`** | **`0.07×`** | **`0.06×`** | `0.06×` | **`0.07×`** | `0.556→`**`0.909`** | **`-0.035 [-0.065,-0.010]`** | **`-0.110`** |
| `gemini-decision-1` | `Q002` | `OrigFlip(d=0.05)` / `MinDual(d=0.05)` | `96.0%` / `96.0%` | `0` / `4` | `0.03×` / `0.04×` | **`0.04×`** / `0.05×` | — | **`0.04×`** / `0.05×` | **`0.04×`** / `0.27×` | **`1.000`** / `0.333` (`B0 0.909`) | `-0.005` / `+0.015` | `-0.110` / `+0.010` |
| `Qwen` / `Tacit` / `gemini` | `Q007` | `OP14-Dual(d=0.05)` | `0.0%` | `0` | `1.00×` | `1.04`/`1.04`/`1.01×` | `1.16`/`1.04`/`1.07×` | `1.01–1.04×` | `1.01–1.04×` | 同 `B0` (`DM 0.894`) | `+0.000` | `+0.000` |
| `gemini-decision-1` | `Q040` / `Q067` | `MinDual(d=0.05)` | `0.0%` / `0.0%` | `0` / `0` | `1.00×` | `1.01×` / `1.01×` | — | `1.01×` | `1.01×` | `0.812` / `1.000` (同 `B0`) | `+0.000` | `+0.000` |
| `Qwen` / `Tacit` | `Q067` | `OP14-Dual(d=0.05)` | `0.0%` | `0` | `1.00×` | `1.05×` | `1.17`/`1.04×` | `1.05×` | `1.05×` | 同 `B0` | `+0.000` | `+0.000` |
| `Qwen` / `Tacit` | `Q067` | `Global(t05)`（盲迁反例） | `81.1%` | **`308`** | `0.19×` | `0.24×` | `0.36`/`0.23×` | `1.14`/`1.28×` | `1.14`/`1.28×` | `0.997→0.319` | **`+0.805 [+0.660,+0.928]`** | **`+4.053`** |

- **开发收敛**：放弃冗长同义词对偶，锁定**极简去否定对偶 `MinDual`** 与 `D_train` 1D 风险校准，冻结验证集清单。

---

## 8. 冻结验证集 V 实证与优化器定性

### 8.1 冻结清单与 `V` 极性审计

- **冻结清单**：`scratch/op14_explore/val_frozen/frozen_val_manifest.json`（`manifest_sha256 = 5f01eb569a0eaa94...`，在读取任何 `V` 标签前锁定 `MIN_DUALS`、全部 `D_train` Platt 参数及 `V-query Q041` 的零标签迁移规则）。
- **冻结 `V` 极性审计**：
  - `Q002`（`V-record`, `pos=11/400`, `2.8%`）：`Orig(+s) = 0.001` $\to$ **`MinDual(-s) = 1.000`**；
  - `Q041`（`V-query`, `pos=397/400`, `99.3%`）：`Orig(+s) = 0.013` $\to$ **`MinDual(-s) = 1.000`**；
  - `Q007`（`V-record`, `pos=290/400`, `72.5%`）：`Orig(+s) = 0.203` $\to$ `MinDual(-s) = 0.777`；
  - `Q040`（`V-record`, `pos=290/400`, `72.5%`）：`Orig(+s) = 0.231` $\to$ `MinDual(-s) = 0.796`；
  - `Q067`（`V-record`, `pos=600/600`, `100%`）：无可剔除阴性。

### 8.2 `V-record` 与 `V-query` 冻结验证汇总

| 模型 | 查询（归属 / $\pi_0$） | 机制 | Rej% | fnR | MainT | EqTk | Wall | Tok/Corr | Tok/TP | F1 | $\Delta\mathcal{L}_{(1,1)}$ [95% CI] | $\Delta\mathcal{L}_{(5,1)}$ | $\Delta\mathcal{L}_{(1,5)}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Qwen3.5-9B` | `Q002` (`V-rec`, `2.8%`) | `B0` | `0.0%` | `0` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `0.400` | `+0.000` | `+0.000` | `+0.000` |
| `Qwen3.5-9B` | `Q002` (`V-rec`, `2.8%`) | **`MinDual(d=0.05)`** | **`97.0%`** | **`0`** | **`0.02×`** | **`0.05×`** | **`0.10×`** | **`0.05×`** | **`0.05×`** | **`0.625`** | **`-0.022 [-0.037,-0.010]`** | `+0.000` | **`-0.765`** |
| `Tacit-9B` | `Q002` (`V-rec`, `2.8%`) | `B0` | `0.0%` | `0` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `0.710` | `+0.000` | `+0.000` | `+0.000` |
| `Tacit-9B` | `Q002` (`V-rec`, `2.8%`) | **`MinDual(d=0.05)`** | **`97.0%`** | **`0`** | **`0.02×`** | **`0.06×`** | **`0.05×`** | **`0.05×`** | **`0.06×`** | **`0.957`** | **`-0.020 [-0.035,-0.007]`** | `+0.000` | **`-0.138`** |
| `gemini-decision-1` | `Q002` (`V-rec`, `n=400`) | `B0` → **`MinDual(d=0.05)`** | **`97.0%`** | **`0`** | **`0.03×`** | **`0.03×`** | — | **`0.03×`** | **`0.03×`** | **`0.957`** (同 `B0`) | **`+0.000 [0,0]`** | `+0.000` | **`-0.107`** |
| `Qwen` / `Tacit` | `Q007` (`V-rec`, `72.5%`) | `MinDual(d=0.05)` | `0.2%` | `0` | `1.00×` | `1.03×` | `1.14`/`1.03×` | `1.03×` | `1.03×` | `0.047`/`0.743` | `+0.000` | `+0.000` | `-0.003` |
| `gemini-decision-1` | `Q007` (`V-rec`, `n=400`) | `MinDual(d=0.05/0.10)` | `0.2%`/`1.0%` | `0` | `1.00`/`0.99×` | `1.01`/`1.00×` | — | `1.01`/`1.00×` | `1.01`/`1.00×` | `0.888`/`0.890` | `+0.000`/`-0.003` | `+0.000` | `-0.003`/`-0.007` |
| `Qwen` / `Tacit` / `gemini` | `Q040` (`V-rec`, `72.5%`) | `MinDual(d=0.05)` | `0.0%` | `0` | `1.00×` | `1.04`/`1.04`/`1.01×` | `1.14`/`1.03×`/— | `1.01–1.04×` | `1.01–1.04×` | `0.088`/`0.665`/`0.855` | `+0.000` | `+0.000` | `+0.000` |
| `Qwen` / `Tacit` / `gemini` | `Q041` (`V-qry`, `99.3%`) | `Global` / `SameCol(Q002)` | `0.0%` | `0` | `1.00×` | `1.03`/`1.03`/`1.01×` | `1.08`/`1.02×`/— | `1.01–1.03×` | `1.01–1.03×` | `0.281`/`0.997`/`0.991` | `+0.000` | `+0.000` | `+0.000` |
| `Qwen` / `Tacit` / `gemini` | `Q067` (`V-rec`, `n=600`) | `MinDual(d=0.05)` | `0.0%` | `0` | `1.00×` | `1.04`/`1.05`/`1.01×` | `1.13`/`1.03×`/— | `1.01–1.05×` | `1.01–1.05×` | `0.896`/`0.996`/`0.998` | `+0.000` | `+0.000` | `+0.000` |

### 8.3 面向后续查询优化器的最终定性

- **综合定性**：**条件强可用（极稀疏显式属性缺失类 Filter 的 20× 级预筛强算子）**；在其他否定场景下安全不触发并应由准入门槛提前跳过。
- **推荐模型 × 机制组合**：轻量级 **`bge-reranker-v2-m3`（568M，$\kappa \approx 0.06$）+ 极简去否定对偶 `MinDual` + `D` 校准单侧早退（$\delta \in [0.02, 0.05]$）** 串联任意下游主裁判（`Qwen3.5-9B` / `Tacit-9B` / `gemini-decision-1`）。
- **准入条件（可观测/可探测）**：
  1. 谓词为显式实体/属性缺失类否定（$P_{\mathrm{dual}} \Rightarrow \neg P$ 严格成立），采用**极简去否定改写**；
  2. 小样本探测同时满足：**低原阳性基率（$\hat{\pi}_0 \le 0.40$）**、**高对偶分离度（探针 `AUC ≥ 0.90`）** 及 **预期安全剔除率 $\hat{\alpha} > \max(0.10, 1.5\kappa)$**。
- **禁止启用边界**：高基率否定/差异查询（如 `Q041` $\pi_0=99.3\%$、`Q067` $\pi_0=100\%$）、开放语义否定（如 `Q007/Q040`，BGE 高分端误拒率 `10%–35%`）、重型 8B Reranker 搭配 9B 主模型（$\kappa=0.89$ 难回本），以及无校准跨谓词盲迁全局 logit 阈值。
