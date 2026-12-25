# E2 SemCEB 同源标注数据集概览（Full 89-Query Preview）

> [归档说明](../../../../archive/README.md)　早期代码与命令以归档版本为准。本地输入及原始运行文件未随报告发布。

> 数据来源：E2 同源标注完整产物 `experiments/e02-semceb-oracle/outputs/dataset/filter_labels.parquet`、`experiments/e02-semceb-oracle/outputs/dataset/join_labels.parquet`、`experiments/e02-semceb-oracle/outputs/dataset/query_summary.csv`、`experiments/e02-semceb-oracle/data/manifest.json`、`experiments/e02-semceb-oracle/outputs/dataset/dataset_manifest.json` 与 `outputs/dataset/semceb_compat/ground_truth_cache_qwen3.8-27b_sf*.json`；对照基线为官方仓库 utndatasystems/SemCEB（`references/repos/SemCEB`） 的 `ground_truth_cache_gpt-5.4-nano_sf{10,100,1000}.json`。\
> 标注模型与冻结配置：`qwen3.8-27b`（thinking mode，`temperature=0.0`，`max_tokens=1024`，独立 4-rule Filter/Join Prompt `e2_v1_4rules`，运行指纹 `71794a8b33a97cb2`）。官方原始负载概览另见 `references/datasets/semceb/semceb_dataset_preview.md`。

---

## 1. 底层数据表与 E2 冻结切片口径

E2 严格对齐 SemCEB `loader.py` 的嵌套切片逻辑（`seed=42` 打乱商品后取前 `SF` 件商品并外键关联其全部评论），在保留统一单列主键 `doc_id` 的同时，完整保留 SemCEB 官方复合主键列以实现双向兼容：

| 冻结切片表 | 切片行数 | 主键列（E2 / 官方兼容） | 涉及的纯文本查询字段 |
| :--- | :---: | :--- | :--- |
| `products_sf1000` | **1,000** | `doc_id` (`prod_{i:04d}_{parent_asin}`)<br>官方：`parent_asin` | `product_title`、`subtitle`、`author`、`description_json`、`features_json`、`details_json`（无损清洁文本渲染） |
| `reviews_sf1000` | **10,335** | `doc_id` (`rev_{file_row_number:07d}_{asin}`)<br>官方：`asin`, `user_id`, `parent_asin`, `timestamp_ms` | `review_title`、`review_text`、`rating`、`verified_purchase`、`user_id`、`helpful_vote` |
| `products_sf100` | **100** | 同上（严格为 `products_sf1000` 前 100 行） | 同上 |
| `reviews_sf10` | **173** | 同上（对应 `products_sf100` 前 10 件商品的全部评论） | 同上 |
| `reviews_sf100_strat100` | **100** | 同上（从 `reviews_sf100` 961 行按 `asin` 比例最大余数分层抽样，覆盖全部 68 件有评商品，`seed=42`） | 同上 |

**全量 89 题 5 类切片规模与完成状态**：

| Slice | 阶段 | 左表 × 右表 | 单题候选量 | 题数 | 总标注量 | 耗时 / 均速 | 平均 KV Cache 命中率 | 校验状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `filter_products` (`sf1000`) | Phase 1 | `1,000 × -` | 1,000 | 30 | 30,000 | 1.77 h / 4.70 req/s | 43.3% | **100% 完整** |
| `filter_reviews` (`sf1000`) | Phase 1 | `10,335 × -` | 10,335 | 19 | 196,365 | 6.40 h / 8.52 req/s | 65.6% | **100% 完整** |
| `join_products_products` (`sf100`) | Phase 2 | `100 × 100` | 10,000 | 20 | 200,000 | 16.82 h / 3.30 pair/s | 58.3% | **100% 完整** |
| `join_products_reviews` (`sf100 × strat100`) | Phase 2 | `100 × 100` | 10,000 | 18 | 180,000 | 12.98 h / 3.85 pair/s | **74.1%** | **100% 完整** |
| `join_reviews_reviews` (`sf10`) | Phase 2 | `173 × 173` | 29,929 | 2 | 59,858 | 3.11 h / 5.34 pair/s | 65.3% | **100% 完整** |
| **合计** | **全量** | — | — | **89** | **666,223** | **41.09 h / 4.50 /s** | — | **`complete=true` (0 缺失 / 0 非法)** |

---

## 2. 查询负载总体分布（共 89 道纯文本题）

| 维度 | Semantic Filter（49 题，剔除 13 道图像题） | Semantic Join（40 题，全部为纯文本） |
| :--- | :--- | :--- |
| **表子类** | `products` 纯文本：**30**（30,000 行）<br>`reviews` 纯文本：**19**（196,365 行） | `products ⋈ products`：**20**（200,000 对）<br>`products ⋈ reviews`：**18**（180,000 对）<br>`reviews ⋈ reviews`：**2**（59,858 对） |
| **官方 `type` 划分** | Simple：39 / Complex：10 | Simple：23 / Complex：17 |
| **选择率范围（E2）** | `products`: `0.00%`（3 题为 0）～ `100.00%`（Q012）<br>`reviews`: `0.02%`（Q019/Q026）～ `18.85%`（Q035） | `p⋈p`: `0.00%`（3 题为 0）～ `98.62%`（Q067）<br>`p⋈r`: `0.00%`（4 题为 0）～ `48.26%`（Q100）<br>`r⋈r`: `0.10%`（Q093）～ `2.02%`（Q091） |
| **与官方 `gpt-5.4-nano` 绝对差** | `products`: 均值 **12.28 pp**（中位 2.40 pp）<br>`reviews`: 均值 **2.35 pp**（中位 0.61 pp） | `p⋈p`: 均值 **14.02 pp**（中位 1.44 pp）<br>`p⋈r`: 均值 **15.84 pp**（中位 7.50 pp）<br>`r⋈r`: 均值 **8.73 pp** |
| **修复与完整率** | 初始触发修复 1,225 条；186 条 repair 截断已 100% 补齐 | 初始触发修复 12,104 条；731 条 repair 截断已 100% 补齐 |

> [!NOTE]
> **与官方 `gpt-5.4-nano` 缓存对比中的关键质量发现**：
> 1. **Filter 客观结构化题高度对齐 Python 精确真值**：
>    - **Q010**（品类畅销榜前 500）：Python 精确解析任一品类 `<=500` 为 **346** 行；E2 `Qwen3.8-27B` 标出 **346 (34.60%)** 零误差，而官方 `gpt-5.4-nano` 仅标出 **58 (5.80%)**。
>    - **Q037**（制造商与品牌同名）：全表仅 742 行同时包含两字段（大小写无关精确匹配 446 行）；E2 标出 **451 (45.10%)**，而 `gpt-5.4-nano` 标出 **811 (81.10%)**（超出字段同时存在的行数上限）。
>    - **Q007 / Q040**（近义否定谓词）：E2 分别标出 **67.80%** 与 **67.10%**（高度自洽，仅差 0.70 pp），而 `gpt-5.4-nano` 为 19.50% vs 7.00%。
> 2. **Join 反对称序关系与跨表指代显著更严谨**：
>    - **Q064**（严格反对称序：“商品 1 描述比商品 2 更详细”）：在 `100 × 100` 笛卡尔积上数学上界严格 `< 49.5%`；E2 标出 **47.13% (4,713)** 符合偏序性质，而 `gpt-5.4-nano` 标出 **87.85% (8,785)**（大量正反配对同时判 TRUE）。
>    - **Q069**（反对称版本序：“商品 1 是商品 2 的更新版本”）：E2 标出 **1.21% (121)**，而 `gpt-5.4-nano` 标出 **55.60% (5,560)**（超过 50% 上界）。
>    - **Q065**（“评论是否明确指代该商品”）：在 `100 × 100` 跨表笛卡尔积中真实外键配对仅 ~1%；E2 标出 **3.74% (374)**，而 `gpt-5.4-nano` 标出 **56.22% (51,212 / 96,100)**。
>    - **Q093**（`r⋈r` 同 `user_id` 高赞评论）：E2 标出 **0.10% (30 / 29,929)**，符合真实同用户稀疏度，而 `gpt-5.4-nano` 标出 **3.80% (1,137)**。
> 3. **多道清晰语义题两模型高度一致**：如 **Q012**（`100.0%` vs `100.0%`）、**Q041**（`99.4%` vs `99.3%`）、**Q062**（`1.83%` vs `1.97%`）、**Q067**（`98.62%` vs `98.15%`）、**Q087**（`0.05% (5)` vs `0.05% (5)`）。

---

## 3. Semantic Filter 全部 49 道纯文本问题

> 真值列为 **`qwen3.8-27b`（E2）** 在嵌套 `sf10` / `sf100` / `sf1000` 下的 **选择率 (基数)**，并附官方 **`gpt-5.4-nano` (`sf1000`)** 对照及差值（`Δ = Qwen − nano`，单位百分点 `pp`）。\
> 类型缩写：`S` = Simple Base-Table Predicate，`C` = Complex Base-Table Predicate。

### 3.1 `products` 纯文本过滤（30 道，`sf1000` 共 1,000 行）

| ID | 类型 | 引用列 | 谓词类别 | `sf10` (Qwen) | `sf100` (Qwen) | **`sf1000` (Qwen)** | `sf1000` (nano) | 差异 (pp) | 问题概要与英文原谓词 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Q000** | S | `description_json` | equality | 20.0% (2) | 28.0% (28) | **23.1% (231)** | 46.2% (462) | -23.10 | 寻找手工纸艺（制卡/剪贴簿/模切等）工具或材料：*I am looking for tools or materials for handmade paper crafts, especially card making, scrapbooking, die cutting, embossing, stenciling, or decorative paper projects.* |
| **Q001** | S | `description_json` | equality, negation | 0.0% (0) | 2.0% (2) | **2.9% (29)** | 3.4% (34) | -0.50 | 明确说明不适合儿童的商品：*Products that are explicitly not for kids based on their product description* |
| **Q002** | S | `details_json` | equality, negation | 0.0% (0) | 1.0% (1) | **2.3% (23)** | 6.3% (63) | -4.00 | 属性中未提及商品尺寸：*The product properties do not mention the product's dimensions* |
| **Q005** | S | `features_json` | lexical | 0.0% (0) | 3.0% (3) | **3.9% (39)** | 3.6% (36) | +0.30 | 特性文本包含至少一个 emoji 字符：*The following text contains at least one emoji character* |
| **Q007** | S | `description_json` | negation | 30.0% (3) | 70.0% (70) | **67.8% (678)** | 19.5% (195) | +48.30 | 描述未说明目标受众：*The product description does not say who the product is intended for* |
| **Q008** | S | `features_json` | negation | 100.0% (10) | 99.0% (99) | **98.8% (988)** | 97.5% (975) | +1.30 | 特性未提及是否包含替换装（refills）：*The features do not mention whether refills are included* |
| **Q009** | S | `features_json` | ordinal | 10.0% (1) | 6.0% (6) | **5.1% (51)** | 4.3% (43) | +0.80 | 包装重量小于 1 磅：*The package weight is less than one pound* |
| **Q010** | S | `details_json` | ordinal | 40.0% (4) | 33.0% (33) | **34.6% (346)** | 5.8% (58) | +28.80 | 品类畅销榜排名前 500：*The product is ranked within the top 500 best sellers in its category* |
| **Q011** | S | `details_json` | ordinal | 0.0% (0) | 3.0% (3) | **0.9% (9)** | 1.1% (11) | -0.20 | 重物（重量超过 10 磅）：*The details describe a heavy product weighing more than ten pounds* |
| **Q012** | S | `details_json` | temporal | 100.0% (10) | 100.0% (100) | **100.0% (1,000)** | 100.0% (1,000) | 0.00 | 详情未提及该商品的新版本：*The details do not mention a newer version of the product* |
| **Q013** | S | `details_json` | ordinal | 20.0% (2) | 34.0% (34) | **44.8% (448)** | 66.5% (665) | -21.70 | 薄型物品（厚度小于 1 英寸）：*The dimensions describe a thin item less than one inch thick* |
| **Q014** | S | `description_json` | ordinal | 10.0% (1) | 5.0% (5) | **3.9% (39)** | 6.7% (67) | -2.80 | 提供超过 12 种颜色可选：*The product offers more than a dozen colors to choose from* |
| **Q015** | S | `description_json` | lexical | 0.0% (0) | 6.0% (6) | **6.5% (65)** | 7.8% (78) | -1.30 | 描述中使用“闪耀/珠光”类色彩词汇：*The description uses shimmering color language* |
| **Q016** | S | `description_json` | lexical | 10.0% (1) | 34.0% (34) | **36.7% (367)** | 13.6% (136) | +23.10 | 描述给出了进一步提升产品效果或用法的方法：*The description gives a method to further improve the product's effect or usage* |
| **Q017** | S | `details_json` | ordinal | 10.0% (1) | 18.0% (18) | **16.5% (165)** | 3.5% (35) | +13.00 | 包含组件列出超过 10 个独立物件：*The included components list more than ten separate items* |
| **Q028** | S | `title`, `desc`, `details`, `features` | equality | 0.0% (0) | 1.0% (1) | **0.6% (6)** | 1.0% (10) | -0.40 | 可用于木材的胶水：*The advertised product is some type of glue that can be used for wood* |
| **Q029** | S | `title`, `desc`, `details`, `features` | equality | 0.0% (0) | 0.0% (0) | **0.1% (1)** | 0.7% (7) | -0.60 | 关于艺术与手工的书籍：*The advertised product is a book about arts and crafts* |
| **Q036** | S | `details_json` | temporal | 10.0% (1) | 8.0% (8) | **11.1% (111)** | 13.1% (131) | -2.00 | 2010 年前首次发布/上市的 2000 年代早期商品：*The product details suggest this is an early-2000s product, first published or made available before 2010.* |
| **Q037** | S | `details_json` | equality | 50.0% (5) | 49.0% (49) | **45.1% (451)** | 81.1% (811) | -36.00 | 制造商与品牌同名：*The product details say the manufacturer and brand are the same name.* |
| **Q038** | S | `description_json` | equality | 20.0% (2) | 20.0% (20) | **21.5% (215)** | 18.1% (181) | +3.40 | 描述称解决了某个现实使用限制并给出具体用例：*The product description says it fixes a real-world use-case limitation and gives a concrete use case.* |
| **Q039** | S | `description_json` | lexical | 20.0% (2) | 14.0% (14) | **13.5% (135)** | 83.1% (831) | -69.60 | 描述用热情促销语气大力鼓励购买或尝试：*The product description energetically encourages the user to buy it or try it, using an enthusiastic promotional tone.* |
| **Q040** | S | `description_json` | negation | 30.0% (3) | 71.0% (71) | **67.1% (671)** | 7.0% (70) | +60.10 | 描述未清楚说明目标用户（与 Q007 措辞相近但加了 clearly）：*The product description does not clearly say who the product is intended for.* |
| **Q041** | S | `details_json` | negation | 100.0% (10) | 99.0% (99) | **99.4% (994)** | 99.3% (993) | +0.10 | 详情未提供明确的保修时长或范围：*The product details do not provide a clear warranty duration or coverage period.* |
| **Q044** | C | `product_title`, `details_json` | equality, negation, ordinal | 30.0% (3) | 29.0% (29) | **30.8% (308)** | 12.7% (127) | +18.10 | 标题声称具体件数，但详情未确认或与之矛盾：*The product title asserts a specific quantity (e.g., a number of pieces, items, or units), but the product details do not confirm or are inconsistent with that quantity.* |
| **Q045** | C | `title`, `features`, `desc`, `details` | equality, ordinal | 20.0% (2) | 6.0% (6) | **5.4% (54)** | 0.7% (7) | +4.70 | 综合所有信息判断适合 10 岁以下儿童使用：*Based on all available product information, the product is suitable for use by children under 10.* |
| **Q046** | C | `product_title`, `features_json` | ordinal | 30.0% (3) | 17.0% (17) | **12.1% (121)** | 14.9% (149) | -2.80 | 标题或特性中提及件数/数量大于 50：*The product listing mentions a specific piece count or item count greater than 50, either in the title or features.* |
| **Q050** | C | `title`, `features`, `desc`, `details` | temporal, negation | 0.0% (0) | 0.0% (0) | **0.0% (0)** | 0.8% (8) | -0.80 | 可在裁剪后立刻涂于织物毛边防脱线、保持柔软可缝纫且不留可见污渍（织物防脱边胶）：*The product can be applied along the raw cut edges of a fabric piece immediately after cutting, in order to stop the threads from fraying or unraveling during handling, while remaining flexible enough that the treated edge can still be sewn through cleanly with a needle and thread, and without leaving a visible stain or color change on the fabric surface that would show in the finished piece.* |
| **Q056** | C | `title`, `desc`, `details`, `features` | equality | 0.0% (0) | 0.0% (0) | **0.0% (0)** | 0.0% (0) | 0.00 | 浅灰色填缝底漆，足够厚以遮盖 3D 打印层纹：*I am looking for a filling primer with light gray color. If possible, the filler should be sufficiently thick to cover up layers visible from a 3D printer.* |
| **Q057** | C | `title`, `desc`, `details`, `features` | equality | 0.0% (0) | 0.0% (0) | **0.0% (0)** | 0.7% (7) | -0.70 | 可给塑料恐龙化石复制品上色使其像博物馆展品的喷漆：*I am looking for some spray paint that I can use to color dinosaur fossil replicas out of plastic such that they look like from a museum.* |
| **Q058** | C | `title`, `desc`, `details`, `features` | equality | 0.0% (0) | 1.0% (1) | **0.1% (1)** | 0.1% (1) | 0.00 | 3D 打印机耗材/辅助材料：*Is the following product some supplementary material for a 3D printer?* |

---

### 3.2 `reviews` 纯文本过滤（19 道，`sf1000` 共 10,335 行）

| ID | 类型 | 引用列 | 谓词类别 | `sf10` (Qwen) | `sf100` (Qwen) | **`sf1000` (Qwen)** | `sf1000` (nano) | 差异 (pp) | 问题概要与英文原谓词 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Q006** | S | `review_text` | equality | 0.58% (1) | 0.73% (7) | **1.12% (116)** | 1.28% (131) | -0.16 | 评论提及物流问题：*The product review mentions a problem with shipping.* |
| **Q018** | S | `review_text` | temporal | 0.00% (0) | 0.10% (1) | **0.03% (3)** | 0.07% (7) | -0.04 | 评论提及运输超过一周：*The review mentions that shipping took more than a week* |
| **Q019** | S | `review_text` | temporal | 0.00% (0) | 0.00% (0) | **0.02% (2)** | 0.03% (3) | -0.01 | 评论提及运输超过两周：*The review mentions that shipping took more than two weeks* |
| **Q020** | S | `review_title`, `review_text` | equality | 0.00% (0) | 0.00% (0) | **0.08% (8)** | 0.09% (9) | -0.01 | 评论提及商品从未送达：*The review mentions the product never arrived* |
| **Q021** | S | `review_title`, `review_text` | equality | 0.00% (0) | 0.21% (2) | **0.09% (9)** | 0.25% (26) | -0.16 | 评论提及商品有问题但商家迅速补发/更换：*The review mentions a problem with the product, but that the product was swiftly replaced by the company* |
| **Q022** | S | `review_title`, `review_text` | equality | 0.00% (0) | 0.73% (7) | **0.41% (42)** | 0.81% (84) | -0.41 | 评论提及发错颜色：*The review mentions that a product with the wrong color was delivered* |
| **Q023** | S | `review_title`, `review_text` | equality | 0.00% (0) | 0.73% (7) | **0.46% (48)** | 0.75% (78) | -0.29 | 评论提及发错数量：*The review mentions that a the wrong quantity of the product was delivered* |
| **Q024** | S | `review_title`, `review_text` | equality | 1.73% (3) | 0.94% (9) | **0.82% (85)** | 2.17% (224) | -1.34 | 评论提及收到破损商品：*The review mentions that a broken product was delivered* |
| **Q025** | S | `review_title`, `review_text` | equality | 0.58% (1) | 0.83% (8) | **0.77% (80)** | 1.38% (143) | -0.61 | 买来作为旧产品升级且对提升满意：*The review mentions that the person bought this product as an upgrade from a previous product, and was satisfied with the improvement* |
| **Q026** | S | `review_title`, `review_text` | negation | 0.00% (0) | 0.10% (1) | **0.02% (2)** | 0.20% (21) | -0.18 | 买来作为旧产品升级但对升级不满意：*The review mentions that the person bought this product as an upgrade from a previous product, and was not satisfied with the upgrade* |
| **Q030** | S | `review_text` | negation | 4.05% (7) | 2.29% (22) | **1.57% (162)** | 14.18% (1,466) | -12.62 | 总体夸赞质量但称不适合自己具体情况：*The review praises the product quality overall, but says it is not suitable for the reviewer's particular situation.* |
| **Q031** | S | `review_text` | ordinal | 0.00% (0) | 0.83% (8) | **0.61% (63)** | 5.68% (587) | -5.07 | 认为好用但性价比偏低（价格太贵）：*The review says the product is good or useful, but its price is too high compared with the value received.* |
| **Q032** | S | `review_text` | ordinal | 0.58% (1) | 1.46% (14) | **0.99% (102)** | 3.04% (314) | -2.05 | 称本品不错但明确点名或描述了更好的替代品：*The review says this product is good, but explicitly names or describes a better alternative.* |
| **Q033** | S | `verified_purchase`, `review_text` | negation | 1.16% (2) | 0.83% (8) | **1.07% (111)** | 3.66% (378) | -2.58 | 已验证购买且明确表示不推荐该商品：*The review is from a verified purchase and clearly says not to recommend the product.* |
| **Q034** | S | `review_title`, `review_text` | negation | 1.16% (2) | 1.14% (11) | **0.77% (80)** | 3.55% (367) | -2.78 | 评论标题与正文主要情感或主张矛盾：*The review title contradicts the main sentiment or claim in the review text.* |
| **Q035** | S | `review_text` | equality | 27.75% (48) | 19.25% (185) | **18.85% (1,948)** | 8.26% (854) | +10.59 | 将该商品用作个人物品/设备的辅助配件：*The review says the product is used as an auxiliary item for the user's own personal belonging or setup.* |
| **Q047** | C | `review_text` | temporal | 2.89% (5) | 2.60% (25) | **2.68% (277)** | 2.78% (284) | -0.10 | 评论提及特定场合、季节或节日（圣诞/生日/手工集市等）作为购买或使用背景：*The review references a specific occasion, season, or holiday as the context for purchasing or using the product (e.g., Christmas, a birthday, a craft fair).* |
| **Q048** | C | `review_text` | temporal | 2.31% (4) | 2.50% (24) | **1.05% (109)** | 2.04% (208) | -0.98 | 评论描述商品起初好用但随时间推移性能退化：*The review describes a product that started out well but degraded over time* |
| **Q049** | C | `review_text` | equality, negation | 6.94% (12) | 4.99% (48) | **3.63% (375)** | 8.30% (848) | -4.68 | 评论对产品的优点和缺点均有详尽描述：*The review contains extensive descriptions about both positive and negative aspects of the product* |

---

## 4. Semantic Join 全部 40 道问题（Q062–Q101）

> 类型缩写：`S` = Simple Join，`C` = Complex Join。\
> `products ⋈ products` 与官方 `sf100` 完全同表同规模（10,000 对）；`reviews ⋈ reviews` 与官方 `sf10` 完全同表同规模（29,929 对）；`products ⋈ reviews` 在 E2 中使用 `sf100 × strat100`（10,000 对，右表按 `asin` 分层覆盖全部 68 件有评商品），表中与官方 `sf100`（96,100 对）的选择率并列参考。

### 4.1 `products ⋈ products` 商品自连接（20 道，`sf100` 共 10,000 对）

| ID | 类型 | 左右引用列 | 谓词类别 | `sf10` (Qwen) | **`sf100` (Qwen)** | `sf100` (nano) | 差异 (pp) | 问题概要与英文原谓词 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Q062** | S | `p1.desc`, `p2.desc` | equality | 14.00% (14) | **1.83% (183)** | 1.97% (197) | -0.14 | 两商品用于完成基本相同的手工任务：*The two products are intended to accomplish essentially the same crafting task.* |
| **Q063** | S | `p1.desc`, `p2.desc` | equality | 1.00% (1) | **3.07% (307)** | 42.39% (4,239) | -39.32 | 商品 1 提供手工材料，商品 2 提供可配合该材料使用的工具：*The first product primarily provides crafting materials and the second product primarily provides tools that could be used with those materials.* |
| **Q064** | S | `p1.desc`, `p2.desc` | ordinal | 44.00% (44) | **47.13% (4,713)** | 87.85% (8,785) | -40.72 | 商品 1 的描述比商品 2 更详细具体：*The first product description is more detailed and specific than the second product description.* |
| **Q067** | S | `p1.desc`, `p2.desc` | negation | 90.00% (90) | **98.62% (9,862)** | 98.15% (9,815) | +0.47 | 两段描述似乎在描述不同的商品：*The two product descriptions appear to describe different products.* |
| **Q068** | S | `p1.details`, `p2.details` | temporal | 13.00% (13) | **6.17% (617)** | 4.74% (474) | +1.43 | 两商品似乎在同一年发布：*Both products appear to have been released in the same year.* |
| **Q069** | S | `p1.details`, `p2.details` | temporal | 0.00% (0) | **1.21% (121)** | 55.60% (5,560) | -54.39 | 商品 1 似乎是比商品 2 更新的版本：*The first product appears to be a newer version than the second product.* |
| **Q070** | S | `p1.desc`, `p2.desc` | lexical | 53.00% (53) | **40.77% (4,077)** | 0.10% (10) | +40.67 | 两描述使用相似的手工主题关键词（如 pencil/sewing/model 等）：*Both product descriptions use similar craft-topic keywords, such as pencil, sewing, model, color, frame, blade, or organizer.* |
| **Q075** | S | `p1.desc`, `p2.desc` | lexical | 98.00% (98) | **66.35% (6,635)** | 26.06% (2,606) | +40.29 | 两商品描述具有相似风格或主题（如美术用品/缝纫工具/模型套件等）：*The two product descriptions have a similar style or topic, such as both being about art supplies, sewing tools, model kits, organizers, lights, or decorative items.* |
| **Q079** | S | `p1.features`, `p2.features` | equality | 10.00% (10) | **1.85% (185)** | 1.39% (139) | +0.46 | 两商品在特性中提及相似型号或品类用语，暗示相同用途：*The two products mention similar model or product-type language in their features, suggesting the same use.* |
| **Q080** | S | `p1.details`, `p2.details` | equality | 4.00% (4) | **0.40% (40)** | 1.10% (110) | -0.70 | 两商品详情中的原产国相同：*The two products have the same country of origin in their details.* |
| **Q081** | S | `p1.{desc,details}`, `p2.{desc,details}` | spatial | 12.00% (12) | **4.84% (484)** | 49.58% (4,958) | -44.74 | 描述暗示用途相同，但标注尺寸或物理形态差异很大：*The descriptions suggest the same use, but the listed dimensions or physical form are very different.* |
| **Q082** | S | `p1.desc`, `p2.desc` | lexical | 11.00% (11) | **2.35% (235)** | 0.91% (91) | +1.44 | 两商品描述了相似的色彩风格或表面质感：*The two products describe a similar color style or visual finish.* |
| **Q083** | S | `p1.desc`, `p2.desc` | equality | 17.00% (17) | **4.59% (459)** | 6.35% (635) | -1.76 | 两描述提及相同的目标用户或职业（如 artist/crafter/teacher 等）：*Both product descriptions mention the same intended user or profession, such as artist, crafter, teacher, sewer, model maker, or hobbyist.* |
| **Q084** | S | `p1.{features,details}`, `p2.{features,details}` | lexical | 26.00% (26) | **15.91% (1,591)** | 5.83% (583) | +10.08 | 两商品共享显著的材料或组件关键词（如 tin/blade/brush/thread 等）：*The two listings share a distinctive material or component keyword, such as tin, blade, brush, thread, frame, paper, or pencil.* |
| **Q085** | C | `p1.{desc,details}`, `p2.{desc,details}` | equality, ordinal | 0.00% (0) | **0.00% (0)** | 0.58% (58) | -0.58 | 描述的是同一商品，但商品 1 包含的件数更少：*The first product description describes the same product as the second product description, but the first product comes with fewer pieces.* |
| **Q086** | C | `p1.{title,desc,features,details}`, `p2.{...}` | equality | 0.00% (0) | **0.29% (29)** | 0.10% (10) | +0.19 | 商品 2 乍看是商品 1 的升级/更全版本，但缺少商品 1 具有的关键能力、材料或组件：*The second product appears at first to be an upgrade or more complete version of the first product, but the product information suggests it lacks an important capability, material, or component that the first product has.* |
| **Q087** | C | `p1.{title,features}`, `p2.{title,features}` | equality | 0.00% (0) | **0.05% (5)** | 0.05% (5) | 0.00 | 商品 1 是专门配合商品 2 使用的耗材或替换装（如笔芯配笔、线配针）：*The first product is a consumable or refill that is specifically designed to be used with the second product (e.g., ink for a pen, thread for a needle, powder for a marker).* |
| **Q089** | C | `p1.{title,desc}`, `p2.{title,desc}` | equality, negation | 0.00% (0) | **0.03% (3)** | 0.75% (75) | -0.72 | 商品描述几乎逐字相同，但标题不同：*Products with extremely similar (almost word-by-word or even verbatim the same) product descriptions, but different titles.* |
| **Q090** | C | `p1.{title,desc}`, `p2.{title,desc}` | equality | 0.00% (0) | **0.00% (0)** | 2.27% (227) | -2.27 | 针对商品 1，商品 2 是其适用于工业或专业用途的另一变体：*For this product, there exists another variant that is suitable for industrial or professional use.* |
| **Q096** | C | `p1.{author,title,desc,features}`, `p2.{...}` | equality | 0.00% (0) | **0.00% (0)** | 0.02% (2) | -0.02 | 同一作者/品牌售卖两款面向同一手工场景的商品，其一为套装，另一为单件/替换装/配件：*Which author sells two products that appear to target the same craft use case, but one listing is a kit or bundle while the other is a single component, refill, or accessory?* |

---

### 4.2 `products ⋈ reviews` 跨表连接（18 道，`sf100 × strat100` 共 10,000 对）

| ID | 类型 | 左右引用列 | 谓词类别 | **`sf100×strat100` (Qwen)** | `sf100` (nano, 96.1k 对) | 差异 (pp) | 问题概要与英文原谓词 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **Q065** | S | `p.desc`, `r.review_text` | equality | **3.74% (374)** | 56.22% (51,212) | -52.48 | 判断该评论是否明确指代该商品：*Determine if the following review text clearly refers to the product.* |
| **Q066** | S | `p.desc`, `r.review_text` | equality | **3.44% (344)** | 54.25% (52,137) | -50.81 | 评论描述的使用场景与商品描述匹配：*The review describes a use case that matches the product description.* |
| **Q071** | S | `p.details`, `r.review_text` | negation | **15.40% (1,540)** | 6.03% (5,792) | +9.37 | 评论抱怨缺少组件或质量差，且商品详情中未明确预警：*The review complains about a missing component or weak quality that the product listing does not explicitly warn about.* |
| **Q072** | S | `p.desc`, `r.review_text` | negation | **7.18% (718)** | 23.56% (22,642) | -16.38 | 评论给出负面评价，而商品描述呈正面宣传：*The review gives a negative verdict while the product listing presents the product positively.* |
| **Q073** | S | `p.desc`, `r.review_text` | temporal | **1.80% (180)** | 2.63% (2,532) | -0.83 | 评论描述了随时间推进的使用步骤序列（如组装、上色、换刀片等）：*The review describes a sequence of use over time, such as assembling, painting, changing a blade, or using the product after setup.* |
| **Q074** | S | `p.desc`, `r.review_text` | lexical | **8.85% (885)** | 17.93% (17,226) | -9.08 | 评论与商品描述共享明确的主题关键词：*The review and the product listing share a clear topic keyword, such as sewing, pencils, butterfly, model, colors, blade, or organizer.* |
| **Q076** | S | `p.title`, `r.review_text` | lexical | **0.00% (0)** | 0.01% (8) | -0.01 | 寻找评论称该商品对 3D 打印有用的商品：*I am looking for a product where the review mentions that the product is useful for 3D printing.* |
| **Q077** | S | `p.title`, `r.review_text` | temporal, equality | **0.00% (0)** | 2.23% (2,144) | -2.23 | 寻找评论称因质量好而复购的商品：*I want to find products where the review mentions that the reviewer bought this product again because of its good quality.* |
| **Q078** | S | `p.desc`, `r.review_text` | negation | **0.02% (2)** | 3.41% (3,273) | -3.39 | 评论暗示商品描述中提及的某种用途其实不好用、会浪费产品价值：*The review suggests that a use case mentioned in the product description is not actually a good use and would waste the product's value.* |
| **Q088** | C | `p.{title,features}`, `r.review_text` | ordinal | **0.05% (5)** | 3.25% (2,959) | -3.20 | 评论提及实际收到的数量与商品页宣传的数量不符（偏多或偏少）：*The reviewer mentions a quantity they received that differs from the quantity advertised in the product listing (either more or fewer).* |
| **Q092** | C | `p.{title,desc}`, `r.{title,text,rating,verified_purchase}` | equality | **30.97% (3,097)** | 1.04% (999) | +29.93 | 最高评分的已验证购买评论赞扬或推荐该商品：*I want to find products where a verified-purchase review with the highest rating praises or recommends the product.* |
| **Q094** | C | `p.subtitle`, `r.{title,text}` | equality | **0.00% (0)** | 0.77% (744) | -0.77 | 评论指出商品副标题（subtitle）具有误导性：*Find products where a review mentions that the product subtitle is misleading.* |
| **Q095** | C | `p.{title,desc}`, `r.{title,text}` | equality | **0.06% (6)** | 0.21% (205) | -0.15 | 评论强调将该商品与另一商品一起买是最佳选择：*I want to buy a product where a review highlights that buying it together with another product is the best option.* |
| **Q097** | C | `p.features`, `r.review_text` | equality | **7.55% (755)** | 68.77% (66,084) | -61.22 | 评论突出强调商品某一项正面特性而忽略了其他大多数特性：*The review emphasizes one specific positive feature of the product, while ignoring most other product features.* |
| **Q098** | C | `p.{features,desc,details}`, `r.review_text` | negation | **0.93% (93)** | 10.15% (9,757) | -9.22 | 评论称尝试了商品页宣传的用例但结果令人失望并给出具体原因：*The review says the reviewer tried a use case advertised by the listing, but the result was disappointing and gives a specific reason.* |
| **Q099** | C | `p.{features,desc,details}`, `r.review_text` | equality, negation | **0.00% (0)** | 1.43% (1,375) | -1.43 | 评论称产品质量不错，但说明书或商品页描述在实际使用中难以理解：*The review says the product quality is good, but the instructions or listing are hard to understand for actual use.* |
| **Q100** | C | `p.{features,desc,details}`, `r.review_text` | negation | **48.26% (4,826)** | 19.52% (18,763) | +28.74 | 评论提及了商品页未描述的特性、行为或限制：*The review mentions a feature, behavior, or limitation that is not described in the listing.* |
| **Q101** | C | `p.{features,desc,details}`, `r.review_text` | equality | **0.04% (4)** | 5.96% (5,732) | -5.92 | 评论推荐该商品作为送亲友的好礼物，且该推荐可被商品页列出的特性/细节/组件/用例支撑：*The review recommends the product as a good gift for family or friends, and that recommendation is supported by a listed feature, detail, component, or use case.* |

---

### 4.3 `reviews ⋈ reviews` 评论自连接（2 道，`sf10` 共 29,929 对）

| ID | 类型 | 左右引用列 | 谓词类别 | **`sf10` (Qwen)** | `sf10` (nano) | 差异 (pp) | 问题概要与英文原谓词 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **Q091** | C | `r1.review_text`, `r2.review_text` | equality, ordinal | **2.02% (605)** | 15.78% (4,723) | -13.76 | 两条评论描述了相同的罕见用法或具体产品问题，但措辞明显不同：*I want to find two reviews that describe the same unusual product use case or the same specific product problem, but use noticeably different wording.* |
| **Q093** | C | `r1.{user_id,title,text}`, `r2.{user_id,title,text,helpful_vote}` | equality, ordinal | **0.10% (30)** | 3.80% (1,137) | -3.70 | 查找来自“在其他评论中获得过 helpful votes 的同一用户”的评论（因更可信）：*I want to find reviews from users who have received helpful votes on their other reviews, because those users may be more trustworthy.* |

---

## 5. 最终产物与审计清单

| 产物 | 路径 | 规模 / 校验摘要 |
| :--- | :--- | :--- |
| **Filter 全量 `0/1` 标签表** | `experiments/e02-semceb-oracle/outputs/dataset/filter_labels.parquet` | 226,365 行（49 题），SHA256 `83004086...` |
| **Join 全量 `0/1` 标签表** | `experiments/e02-semceb-oracle/outputs/dataset/join_labels.parquet` | 439,858 行（40 题），SHA256 `94b249c6...` |
| **89 题汇总统计表** | `experiments/e02-semceb-oracle/outputs/dataset/query_summary.csv` | 89/89 题 `complete=True`，0 缺失 / 0 非法 / 0 损坏行 |
| **数据集与运行指纹清单** | `experiments/e02-semceb-oracle/outputs/dataset/dataset_manifest.json` | `complete: true`，统一运行指纹 `71794a8b33a97cb2...`（总计 4.7 MB） |
| **原始完整审计日志** | `outputs/raw/Q*.jsonl` | 保留全部 666,223 对每次 `initial` / `repair` / `repair_extended` 完整 `reasoning_content`、`content` 与独立 usage（共 974 MB） |
| **SemCEB 官方兼容导出** | `outputs/dataset/semceb_compat/` | 全部 89 个逐题阳性 Parquet（`query_results/`）+ 4 份官方格式 `ground_truth_cache_qwen3.8-27b_sf{10,100,1000,100_strat100}.json` |
