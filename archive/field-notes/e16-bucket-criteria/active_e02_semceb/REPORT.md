# E16 Report: Bucket Criteria & 5-Tier T-Decision-1 Selection (`active_e02_semceb`)

- Generated: `2026-12-11T02:53:09.058137+00:00`
- Unified DM Protocol: `D2_famB_g5` across all 5 tiers (`0.8B / 2B / 4B / 9B / 27B`)
- BioDEX Slice: `250` articles (`25,000` pairs, 50/50 cal/test)
- SemCEB Regression Reference: `e02_qwen38_27b` (12 D queries: 5 D-explore cal / 7 D-confirm test)

## 1. Single-Bucket 5-Tier Ladder (Test Split, Equal-Family Mean across 6 Primary External Families)

| Tier | AUC | `U_bal` | `U_hp` | `U_hr` | `U_htp` | Mean Card-ms/item |
|---|---:|---:|---:|---:|---:|---:|
| `0.8B` | 0.9085 | +0.1952 | +0.0507 | +0.1085 | +0.8474 | 15.99 |
| `2B` | 0.9220 | +0.2194 | +0.0835 | +0.1452 | +0.8774 | 25.82 |
| `4B` | 0.9325 | +0.2464 | +0.1353 | +0.1859 | +0.9121 | 62.22 |
| `9B` | 0.9332 | +0.2524 | +0.1405 | +0.1884 | +0.9163 | 99.33 |
| `27B` | 0.9421 | +0.2558 | +0.1572 | +0.1907 | +0.9200 | 332.75 |

## 2. SemCEB Development Regression (7 Unseen D-Confirm Queries, Pooled Cal Calibrator)

| Tier | AUC | `U_bal` | `U_hp` | `U_hr` | `U_htp` | Mean Card-ms/item |
|---|---:|---:|---:|---:|---:|---:|
| `0.8B` | 0.8466 | -0.0997 | -0.1832 | -0.2776 | +0.1541 | 4.60 |
| `2B` | 0.8914 | -0.1083 | -0.1665 | -0.2254 | +0.1591 | 6.81 |
| `4B` | 0.9447 | -0.0269 | -0.1058 | -0.2829 | +0.1974 | 14.73 |
| `9B` | 0.9502 | +0.0122 | -0.0815 | -0.1189 | +0.2975 | 24.45 |
| `27B` | 0.9721 | +0.0269 | -0.0279 | -0.1379 | +0.2961 | 83.40 |

## 3. Top Bucketing Criteria on Test Split (Passing `var_share >= 0.10` & `> rand_q975`)

| Criterion | Mean `var_share` | Clustering Pass Families (≥2 req) | Families | 2B→9B Upg Pass | 0.8B→27B Upg Pass |
|---|---:|---:|---|---:|---:|
| `bge_m3_cos__quantile__k4` | 0.1880 | 5 | enron,esci,fever,movie,rotowire | 2 | 1 |
| `keyword_overlap__zero_bucket_then_quantile__k4` | 0.1665 | 4 | biodex,enron,esci,fever | 1 | 2 |
| `bge_m3_cos__quantile__k3` | 0.1634 | 4 | enron,esci,fever,movie | 1 | 1 |
| `keyword_overlap__zero_bucket_then_quantile__k3` | 0.1459 | 4 | biodex,enron,esci,fever | 1 | 0 |
| `keyword_overlap__quantile__k4` | 0.1299 | 3 | biodex,esci,fever | 1 | 2 |
| `bge_m3_cos__quantile__k2` | 0.1220 | 3 | esci,fever,movie | 1 | 1 |
| `bm25__zero_bucket_then_quantile__k4` | 0.1301 | 2 | biodex,enron | 1 | 2 |
| `tfidf_cos__zero_bucket_then_quantile__k4` | 0.1215 | 2 | biodex,enron | 2 | 1 |
| `bm25__zero_bucket_then_quantile__k3` | 0.1129 | 2 | biodex,enron | 1 | 2 |
| `tfidf_cos__zero_bucket_then_quantile__k3` | 0.1078 | 2 | biodex,enron | 0 | 1 |
| `keyword_overlap__quantile__k3` | 0.1068 | 2 | esci,fever | 1 | 1 |
| `bm25__quantile__k4` | 0.0934 | 2 | biodex,enron | 1 | 2 |

## 4. Pool Selection Summary (Cal-Selected → One-Shot Test Evaluation, 6 Primary Families × 4 Budgets)

| Category | Pool | Mode | Cal `U_bal` | Test `U_bal` | Test `U_hp` | Test `U_hr` | Test `U_htp` |
|---|---|---|---:|---:|---:|---:|---:|
| Best 2-Tier | `0.8B+2B` | `single_bucket` | +0.2169 | +0.2090 | +0.0782 | +0.1183 | +0.8618 |
| Best 2-Tier | `0.8B+2B` | `bucketed` | +0.2211 | +0.2117 | +0.0801 | +0.1240 | +0.8665 |
| Best 3-Tier | `0.8B+2B+9B` | `single_bucket` | +0.2293 | +0.2238 | +0.1126 | +0.1404 | +0.8837 |
| Best 3-Tier | `0.8B+2B+9B` | `bucketed` | +0.2341 | +0.2265 | +0.1168 | +0.1438 | +0.8854 |
| All 5 Control | `0.8B+2B+4B+9B+27B` | `single_bucket` | +0.2320 | +0.2261 | +0.1182 | +0.1423 | +0.8857 |
| All 5 Control | `0.8B+2B+4B+9B+27B` | `bucketed` | +0.2376 | +0.2288 | +0.1206 | +0.1455 | +0.8875 |

- **Third-tier cal gain (`best_3_bk - best_2_bk`)**: `+0.01292` (threshold `0.005`) → **Selected pool size: `three_tier` (`0.8B+2B+9B`)**

## 5. Paired Cluster Bootstrap Contrasts on Test (1,000 Resamples by Shared Source Group)

| Contrast | Test Δ`U_bal` | 95% CI | Two-sided p |
|---|---:|---|---:|
| `(0.8B+2B, bucketed) - (0.8B+2B, single_bucket)` | +0.00276 | [+0.00200, +0.00471] | 0.0000 |
| `(0.8B+2B+9B, bucketed) - (0.8B+2B+9B, single_bucket)` | +0.00276 | [+0.00135, +0.00438] | 0.0020 |
| `(0.8B+2B+4B+9B+27B, bucketed) - (0.8B+2B+4B+9B+27B, single_bucket)` | +0.00268 | [+0.00118, +0.00439] | 0.0040 |
| `(0.8B+2B+9B, bucketed) - (0.8B+2B, bucketed)` | +0.01480 | [+0.01324, +0.01875] | 0.0000 |
| `(0.8B+2B+9B, single_bucket) - (0.8B+2B, single_bucket)` | +0.01481 | [+0.01341, +0.01912] | 0.0000 |
