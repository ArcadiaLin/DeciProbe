# Main4 全额查询中原有来源与新增来源的表现

Workload A · U_bal · test · 2026-12-24 事后汇总 · [各名额与六档预算 CSV](D-vs-B-cohorts.csv) · [来源与单题热图](D-vs-B-sources.html)

以下为默认 DeciProbe（D）减自适应批量逐项对照（B）的归一化效用差，正值表示 D 更高。按五种子配对、来源内谓词等权、跨来源等权，最后六档预算等权。参考用 9B 逐项判断，外部用来源标签。胜出数按六档均值严格为正计，仅作描述。

**原有五来源合计 −0.00320，新七来源合计 −0.05837，十二来源总均值 −0.03538。** 历史八题以 Main4 统一协议重放。原有来源新增的五题全部在参考效用上领先，且四题的外部差也为正。

## 分组

| 范围 | 来源数 | 题数 | 参考领先来源 | 参考领先题 | 参考 D−B | 外部 D−B |
|---|---:|---:|---:|---:|---:|---:|
| 原有五来源的历史八题 | 5 | 8 | 4 | 5 | −0.01974 | −0.06561 |
| Movie 与 ESCI 新增五题 | 2 | 5 | 2 | 5 | +0.08727 | +0.03648 |
| 全新七来源十四题 | 7 | 14 | 1 | 5 | −0.05837 | −0.02116 |
| 原有五来源含新增题 | 5 | 13 | 4 | 10 | −0.00320 | −0.05279 |
| 全部新增十九题 | 9 | 19 | 3 | 10 | −0.02600 | −0.00835 |
| 全部十二来源 | 12 | 27 | 5 | 15 | −0.03538 | −0.03434 |

前三行按冻结的谓词分组，第四行与第三行按来源划分，覆盖全体且互不重叠。历史八题和同源新增五题共享 Movie、ESCI，不能把六行相加。

## 分来源

| 来源 | 类型 | 仅历史题参考差 | 同源新增题参考差 | 该来源全部题参考差 | 该来源全部题外部差 |
|---|---|---:|---:|---:|---:|
| BioDEX | 原有 | +0.04628 | — | +0.04628 | −0.07176 |
| Enron | 原有 | −0.26914 | — | −0.26914 | −0.29088 |
| ESCI | 原有 | +0.04769 | +0.13287 | +0.11157 | +0.04367 |
| FEVER | 原有 | +0.07239 | — | +0.07239 | +0.05268 |
| Movie | 原有 | +0.00406 | +0.04167 | +0.02287 | +0.00233 |
| AG News | 新增 | — | — | −0.01989 | −0.04005 |
| Amazon–Google | 新增 | — | — | −0.06809 | −0.08433 |
| BANKING77 | 新增 | — | — | −0.05011 | −0.02217 |
| DBLP–Scholar | 新增 | — | — | −0.06952 | −0.03872 |
| GoEmotions | 新增 | — | — | −0.02211 | +0.08292 |
| MultiEURLEX | 新增 | — | — | −0.19662 | −0.05490 |
| PubMedQA | 新增 | — | — | +0.01775 | +0.00909 |

## 分谓词

| 类型 | 来源 | 谓词 | 参考 D−B | 外部 D−B |
|---|---|---|---:|---:|
| reuse | Movie | `movie_positive` | +0.01139 | −0.00035 |
| reuse | Movie | `movie_negative` | −0.00326 | −0.01177 |
| reuse | FEVER | `fever_supports` | +0.07153 | +0.04867 |
| reuse | FEVER | `fever_refutes` | +0.07326 | +0.05669 |
| reuse | Enron | `enron_entity` | −0.30286 | −0.34634 |
| reuse | Enron | `enron_pipeline` | −0.23542 | −0.23542 |
| reuse | ESCI | `esci_exact` | +0.04769 | −0.01205 |
| reuse | BioDEX | `biodex_reaction` | +0.04628 | −0.07176 |
| new_predicate | Movie | `movie_same` | +0.02663 | +0.00458 |
| new_predicate | Movie | `movie_opposite` | +0.05670 | +0.01686 |
| new_predicate | ESCI | `esci_substitute` | +0.00929 | −0.00175 |
| new_predicate | ESCI | `esci_complement` | +0.06078 | +0.03301 |
| new_predicate | ESCI | `esci_irrelevant` | +0.32853 | +0.15548 |
| new_source | AG News | `ag_business` | −0.01989 | −0.04005 |
| new_source | GoEmotions | `go_gratitude` | −0.01784 | +0.01231 |
| new_source | GoEmotions | `go_grief` | +0.15556 | +0.07778 |
| new_source | GoEmotions | `go_emotion` | −0.20404 | +0.15869 |
| new_source | BANKING77 | `bank_intent` | −0.05011 | −0.02217 |
| new_source | MultiEURLEX | `eurlex_topic` | +0.08879 | −0.02231 |
| new_source | DBLP–Scholar | `dblp_scholar` | −0.06952 | −0.03872 |
| new_source | Amazon–Google | `amazon_google` | −0.06809 | −0.08433 |
| new_source | MultiEURLEX | `eurlex_100159` | −0.75610 | −0.30926 |
| new_source | MultiEURLEX | `eurlex_100148` | −0.50473 | −0.01816 |
| new_source | MultiEURLEX | `eurlex_100147` | +0.09650 | +0.02911 |
| new_source | MultiEURLEX | `eurlex_100156` | +0.09246 | +0.04613 |
| new_source | PubMedQA | `pqa_yes` | −0.04567 | −0.03514 |
| new_source | PubMedQA | `pqa_maybe` | +0.08118 | +0.05333 |

CSV 中 limit=all、10、100 分别为全额与两种定额。unit=cohort 为分组，source 为来源，task 为单题。reuse 为历史八题，new_predicate 为同源新增五题，new_source 为全新七来源，old_all 为原有五来源全部题，expanded 为全部新增题，all 为全体。重复汇总行不应再混合平均。

来源分组取自 `experiments/main4/configs/protocol.yaml`。五种子配对差来自 `runs/main4/adaptive-pointwise-v1/analysis/with-core/paired.json`，逐项与 `cells.csv` 核对。补充 B 在看到主表后单独冻结，分组不提供独立验证或显著性结论。

配对文件 SHA-256 为 `35b4cc66a013e57a45771fd6748141f132384c6fc7545481cdcc0a190c5ac2b8`。
