# Scoped LLM Judge Prompt 调整说明（`--mode think`）

> [归档说明](../../../../archive/README.md)　早期代码与命令以归档版本为准。

> 对应脚本：scripts/run_scoped_llm_judge.py（`experiments/semstats-semceb-sf1000/scripts/run_scoped_llm_judge.py`）\
> 单元测试：tests/test_scoped_judge.py（`experiments/semstats-semceb-sf1000/tests/test_scoped_judge.py`）\
> 谓词映射：configs/semceb_filter_predicates.json（`experiments/semstats-semceb-sf1000/configs/semceb_filter_predicates.json`）

---

## 1. 为什么要调整 Prompt 与推理模式

在 `products/run1` 的首轮基线测试中，沿用 SemStats 原生的 **无思考 + 单 token `0/1` 直出**（`enable_thinking: false, max_tokens: 1`）与原始 JSON 字符串拼接时，`eval_llm_scoped`（`qwen3.8-27b`）在多道简单题上出现了与 `gpt-5.4-nano` 参考真值的剧烈偏差。抽查 `verdicts_single.json` 与原始记录定位到 4 类具体问题：

1. **否定命题极性反转（最严重）**：如 Q012（*The details do not mention a newer version of the product*，真值 1,000，旧版估 32.8）。57 条抽样中有 53 条 `details_json` 完全未提新版本却被判为 `0`——无思考直出 `0/1` 且未显式绑定真值含义时，模型容易把“未提及”直接映射为 `0`。
2. **复合实体约束被浅层关键词带偏**：如 Q029（*The advertised product is a book about arts and crafts*，真值 7，旧版估 143.3）。模型将蜡烛染料、椴木板、布贴、钻石画套件误判为 `1`，原因是在大段无分隔文本下看到 `arts / crafts / DIY` 就忽略了核心约束 `is a book`。
3. **原始 JSON 字符串噪声与嵌套字段误读**：如 Q010（*ranked within the top 500 best sellers in its category*，真值 58，旧版估 0.0）。SemCEB 原生 parquet 列 `features_json`、`description_json`、`details_json` 为序列化 JSON 字符串（含大量 `["..."]` 与 `\"` 转义），其中 `Best Sellers Rank` 包含大类与细分品类两层嵌套字典。在 `sf1000` 全量 1,000 条商品上，这 3 列 100% 为合法规整 JSON，可无损转为自然文本/键值对列表。
4. **严格条件核对与主观宽松度偏差**：如 Q045（*suitable for use by children under 10*，真值 7，旧版估 170.3）及跨字段一致性判断（Q044），无思考模式难以逐条核对约束。

---

## 2. 新旧配置与 Prompt 对照

| 维度 | 旧版（`--mode binary`） | 新版（`--mode think`） |
| :--- | :--- | :--- |
| **思考模式** | `enable_thinking: false` | `enable_thinking: true`（SGLang `--reasoning-parser qwen3`） |
| **生成上限** | `max_tokens: 1`（修复时 `8`） | `max_tokens: 768`（含思考 + 结论；截断时自动触发 `enable_thinking: false, max_tokens: 16` 修复并记入 `format_repairs.jsonl`） |
| **输出格式** | 裸字符 `0` / `1` | 固定标签 `<answer>TRUE</answer>` / `<answer>FALSE</answer>`（正则提取最后一个标签） |
| **条件与数据组织** | `raw_filter.format(**fields)` 单段拼接 | `[Condition]` + `[Record Fields]`（按列分块 `### Label (col)`）+ `[Task]` |
| **JSON 列渲染** | 原始 JSON 字符串 | 无损转可读格式：`features_json` → 要点列表；`description_json` → 段落换行；`details_json` → `Key: Value`（嵌套字典两格缩进展开） |

### 2.1 新版 System Prompt（通用、查询无关）

```text
You are a precise data-filtering judge.
Given a filter condition and the specific record fields referenced by the query, decide whether the record satisfies the condition.

Rules:
1. Base your decision strictly on the provided record fields. Do not assume facts not supported by the fields.
2. Check every constraint in the condition carefully (entity type, numeric thresholds, comparisons, and cross-field requirements).
3. Pay special attention to NEGATION conditions (e.g., "does not mention X", "not for kids"):
   - If the condition states that X is NOT mentioned and the provided fields indeed do not mention X, then the condition is SATISFIED -> output TRUE.
   - Only output FALSE if the condition is violated.
4. Keep your reasoning concise (at most 2-3 short steps), then end your final response with exactly one tag:
   <answer>TRUE</answer>
   or
   <answer>FALSE</answer>
```

### 2.2 新版 User Prompt 模板

```text
[Condition]
{clean_condition}

[Record Fields]
### {col_label} ({col_name})
{rendered_field_value}

[Task]
Does the record above satisfy the [Condition] based strictly on the provided [Record Fields]?
End with <answer>TRUE</answer> or <answer>FALSE</answer>.
```

---

## 3. 重点题目渲染示例（去 JSON 外壳 + 结构化分块）

### 案例 1：Q012（否定命题 — `details_json`）

```text
[Condition]
The details do not mention a newer version of the product.

[Record Fields]
### Details (details_json)
- Product Dimensions: 4.1"L x 1.1"W
- Item Weight: 0.634 ounces
- Manufacturer: LANGFON
- Item model number: cutting dies-10pcs
- Best Sellers Rank:
  - Arts, Crafts & Sewing: 250258
  - Scrapbooking Die-Cuts: 4476
- Date First Available: May 21, 2020
- Material: Carbon Steel

[Task]
Does the record above satisfy the [Condition] based strictly on the provided [Record Fields]?
End with <answer>TRUE</answer> or <answer>FALSE</answer>.
```

### 案例 2：Q029（复合实体约束 — 多列分块）

```text
[Condition]
The advertised product is a book about arts and crafts.

[Record Fields]
### Title (product_title)
Yaley Concentrated Candle Dye .75oz Blocks-Purple

### Description (description_json)
Yaley-Concentrated Candle Dye- After your wax is completely melted, shave some of the dye blocks into the melted wax and stir well...

### Details (details_json)
- Product Dimensions: 0.7 x 2.5 x 4.8 inches
- Item model number: 110000D-79
- Best Sellers Rank:
  - Arts, Crafts & Sewing: 451144
  - Candle Making Dyes: 101
- Item Weight: 0.353 ounces

### Features (features_json)
- To get an idea of the color concentration, place a few drops of wax onto a piece of white paper
- The wax will immediately set up and give you an idea of the color of your candle

[Task]
Does the record above satisfy the [Condition] based strictly on the provided [Record Fields]?
End with <answer>TRUE</answer> or <answer>FALSE</answer>.
```

---

## 4. 使用方式

```bash
cd experiments/semstats-semceb-sf1000
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
uv run python scripts/run_scoped_llm_judge.py \
  --config configs/products_sf1000.yaml \
  --plans workspace/products_sf1000/runs/run1/estimates/eval_mlp/plans_single.json \
  --queries data/products/queries/single.json \
  --records data/products/corpus/records.jsonl \
  --out workspace/products_sf1000/runs/run1/estimates/eval_llm_scoped_think \
  --mode think --max-tokens 768
```

---

## 5. `products/run1` 实测对照与后续架构改进计划（提案）

### 5.1 实测结果摘要（同一 `plans_single.json`，30 题 / 1,411 次去重判定）

| 方法 | 无符号 p50 | 无符号 p90 | 无符号 p95 | 无符号 max | 无符号 mean | 无符号 geo | 非零真值估成 0 | 耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval_mlp`（SemStats 5-fold MLPJudge） | 29.92 | 845.40 | 984.90 | 1000.00 | 190.68 | 31.27 | 16 / 29 | ~1s |
| `eval_llm_scoped`（无思考 `0/1` + 原始 JSON） | 2.89 | 20.86 | 27.72 | 58.00 | 7.79 | 4.03 | 6 / 29 | ~140s |
| `eval_llm_scoped_think`（思考 + 去 JSON + `TRUE/FALSE`） | 3.16 | **11.18** | **13.33** | 63.00 | **6.65** | **3.66** | 7 / 29 | 1,348s |

关键观测事实：
- **Judge 底座显著改善**：`p90/p95` 砍半（Q012 `30.49 → 1.01`，Q029 消除染料/木板误判为书，Q038 `3.07 → 1.04`）；平均输出 199 completion tokens/次，吞吐约 `1.05 req/s`（30/1,411 次触发 768 token 截断并经自动修复成功提取）。
- **跨模型真值分歧显著**：对 23 道未剪枝题（`cand=1000`）做精确二项检验，13/23 与 `gpt-5.4-nano` 在抽样方差内一致（`p >= 0.05`），另有 10/23 存在统计显著分歧（9 题 `p < 0.001`，如 Q040/Q007/Q039/Q016/Q045 的主观宽严标准，及 Q010/Q017/Q013/Q037/Q044 的结构化口径差异）。
- **剩余主要算法瓶颈**：① `MLPJudge` 在 OOD 谓词上静态阈值崩塌；② Top2Vec 主题树在 23/30 题退化为全表、在 Q000（真值 462）误剪枝为 `cand=79`；③ 低选择率查询在粗糙分层下仍出现 7/29 题零命中；④ 思考模式吞吐较慢，在线每题盲抽 50–60 条成本偏高。

### 5.2 后续基数估计基础架构改进计划（待下一阶段实施）

为脱离原版 SemStats 的束缚并构建可供算子联合优化使用的基础基数估计算法，后续拟按以下 4 点联动改进（本轮暂不实施）：

1. **列级无损 Embedding 代理（替代整行编码 + Top2Vec 主题树）**
   - 对各文本列（先去 JSON 外壳）分别离线编码；查询时按引用列路由计算余弦相似度，毫秒级生成每行代理分数 `s_i`，免去离线 LLM 建树与大规模训练标注。
2. **连续分位数软分层 + 两阶段 Neyman 自适应抽样**
   - 按 `s_i` 将全表划分为 $H=4$–$5$ 个互斥且覆盖 100% 全表的分位数层（保留补集层，从数学上杜绝 Q000 类误剪枝）。
   - 将单题 LLM 预算控制在 `B = 30`–`40` 次：阶段 A 每层少量探索，阶段 B 按 $N_h \hat{\sigma}_h$ 自动加密高方差/高命中层（同时适配正相关与否定类负相关查询，缓解稀有事件零命中）。
3. **在线控制变量 / 代理校准无偏估计**
   - 在已抽样的 `B` 条思考模式 LLM 判定上，结合代理分数 `s_i` 构造控制变量/差值校正估计器：
     $$\hat{C} = \sum_{i=1}^{N} \hat{y}_i + \sum_{h=1}^{H} \frac{N_h}{n_h} \sum_{i \in S_h} (y_i - \hat{y}_i)$$
     保证即使代理模型 OOD 或存在系统偏移仍严格无偏，并输出估计标准误（不确定度）供后续算子联合优化使用。
4. **双口径评测与思考成本控制**
   - 在进一步精简思考上限（对比 `max_tokens=384` vs `512`）的同时，建议在 `products sf1000` 上并行记录 **同源 `qwen3.8-27b` Oracle 真值**（纯净衡量算法自身误差）与 **SemCEB 官方 `gpt-5.4-nano` 真值**（外部基线对照）。
