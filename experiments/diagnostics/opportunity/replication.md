# 复算说明

> [归档说明](../../../archive/README.md)　早期代码与命令以归档版本为准。

[报告](README.md) · [推导](theory.md) · 查看页（`tmps/v3-opportunity/index.html`）

## 取数范围

本目录在独立的 `tmps/` 工作区中。所有计算均是已阅开发材料上的临时事后诊断。没有调用模型、读取保留集、再跑策略、修改冻结参数或提交到生产仓。主目录的 V3 源文件和本地 `runs` 不打包。查看 `index.html` 和 CSV 无需它们，重新核算需要下列原始产物与相同源码。

| 输入 | 用途 |
|---|---|
| `runs/v3-unified-A-20261225-r1` | 逐档、两档奇偶分配的完整静态菜单，含 cal 和 test 聚合与返回摘要 |
| `runs/v3-unified-C-20261225-r2` | 逐题策略、估计、预审和已选测试路径的锁 |
| `runs/v3-unified-report-20261225-r2` | C 的各程序、对照和主表 |
| `runs/v3-unified-model-choice-20261225-r1` | M 中已冻结的分层与停扫上限程序 |
| `runs/main4/portable-a-v1/bundle` | 与原 A、C 相同的候选、公开顺序、S0 读出、校准映射、参考和金标 |
| `runs/calibration/hardware-cost-surface-v2` | 每档每种实际批宽卡秒报价，按调用向上取整到 ns |

原始来源与随机种子见 [manifest.json](data/manifest.json)，含主仓基准提交、快照、曲面版本和输入摘要。该提交不能单独标识工作树里未提交的实验源文件，复算还会核对 A、C 清单记录的逐文件散列。分析源码、依赖版本和表格摘要见 [checksums.json](data/checksums.json)。M 使用其原有两阶段锁。五个种子为 20261211 至 20261215。当前分析的合成核验另固定三组本地随机数种子，见 `checks.py`。

已执行的 A–C 对照以各自 [PROTOCOL](../../unified/PROTOCOL.md)、[C](../../unified/C.md) 和 [M](../../unified/MODEL_PROTOCOL.md) 为准。这里拆出的限制档位、最强固定档、移除参考档、边界错选率、最坏保证和分歧键补全都属于事后问题，不能改写当时的选择。禁止将事后最优、测试集参考或金标送回规划器。

## 在仓库根目录复算

以下只读上表原有产物。运行时用新目录，保留既有证据。不需要服务端和访问令牌。Python 3.12、NumPy、SciPy、PyArrow 采用主仓锁定版本。

```bash
export PYTHONPATH=".:tmps/v3-opportunity"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
d=$(mktemp -d /tmp/deciprobe-opportunity.XXXXXX)
uv run --locked python tmps/v3-opportunity/run.py --out "$d/data"
uv run --locked python tmps/v3-opportunity/verify.py "$d/data"
diff -rq tmps/v3-opportunity/data "$d/data"
uv run --locked ruff check --no-respect-gitignore tmps/v3-opportunity
uv run --locked ruff format --check --no-respect-gitignore tmps/v3-opportunity
```

也可直接对现有数据执行 `uv run --locked python tmps/v3-opportunity/verify.py tmps/v3-opportunity/data`。只检查微型数学例子时用 `uv run --locked python tmps/v3-opportunity/checks.py`。不要使用 `python -O`，会跳过断言。

`view/build.py` 用标准库将本目录 `data/` 中的已校验数据和 `view/report.html` 打包到 `index.html`。本地浏览器直接打开，不发网络请求。复算表格不需要重新生成页面。若更换依赖或线性规划库，浮点候选和有理包络末位可能变化，须重新核对结论和数值夹逼。

## 表格导航

| 表 | 统计单位与关键列 |
|---|---|
| [A_value](data/A_value.csv) | `tiers_vs_08` 为择一单档相对于 0.8B，`stripe_vs_singles` 为加奇偶交替，`all_vs_pool` 为加入其余档位。`pool=all` 是主诊断 |
| [A_quality](data/A_quality.csv) | 三档预算的逐项覆盖。`pick` 为预选，`best` 为事后合格最便宜方案，`base` 限单档。没有实际完成的程序不可当低成本解 |
| [routing_by_task](data/routing_by_task.csv) · [routing](data/routing.csv) | `T0123` 依次为 0.8B、2B、4B、9B。`both` 同时允许词法序与随机序。`best` 按指定口径事后挑排序，`locked` 的排序只用 cal。`ref_vs_best` 是预选与固定档上包络之差。`gold_vs_ref_champ` 是相同输出相对参考表现最好的已定序固定档的金标差。`on_ref_max_vs_locked` 允许参考最优并列按金标最有利破平 |
| [C_identification](data/C_identification.csv) | 全 756 格的预审与已测覆盖、估值和锁摘要。预审通过后没有重算被拒方案的合法性证明 |
| [C_value](data/C_value.csv) | 全池和受限池各自的预选与实绩，只覆盖无质量线的四个场景。`tested` 是测试程序数，`eligible` 是通过预审数 |
| [C_quality](data/C_quality.csv) · [C_quality_arms](data/C_quality_arms.csv) | 有损失线的三类情境，预测与实际分列。`value` 省费用负秒，联合用每千项效用。缺值表示无相应证据，不能填零 |
| [C_families](data/C_families.csv) | `leave_out` 仅移除已测库中带此族名的完整程序，再取最优。不同族可共享机制，不等于删除底层原语 |
| [C_alignment](data/C_alignment.csv) | `gold_gap` 即参考精确最优仍至少损失的金标值。`gold_tie_width` 是参考并列的金标跨度。`ref_to_gold` 是达到金标最优的最小参考让步 |
| [C_common](data/C_common.csv) | 全部四档、所有已测程序的共同未知位。效用为每查询总值。`p5_min_lo` 是每位最多翻转 5 个百分点时的机会下界，`p100` 表示完全未知。`fixed` 为单条稳健程序优势的正部，`pure_regret` 限定确定地选一条程序 |
| [C_tests](data/C_tests.csv) · [C_witnesses](data/C_witnesses.csv) | C 的固定程序对和单程序质量判定。关联键为 task、case、contrast。左右顺序见 first、second。质量判定用整数损失线的中点差 |
| [model_tests](data/model_tests.csv) · [model_witnesses](data/model_witnesses.csv) | A 与 M 的固定输出对。关联键为 task、cell、contrast。`selected` 逐端按 cal 选择，`frontier` 只在严格正空间格中给出一对事后代表。M 不补跑落选程序 |
| [physical](data/physical.csv) · [reach](data/reach.csv) | 每项价的乐观放松和真实参考表上的效用上限。`comparator_potential` 是相对预选基线的上界余量。`baseline_potential` 改为已测最佳基线。`static_witness` 是已测静态见证 |
| [robust](data/robust.csv) | 无额外可识别性时加强的最坏期望保证。`room_vs_ref` 为相对纯参考排批的省费比例上界。`room_vs_cheap` 的对手加入有保证的混排。`residual_50` 为半价目标下未核验项的平均损失必要上限 |

### 统一读法

- `G` 是事后最优值差，`G_hat` 是预测表最优值差。`R`、`R_base` 分别为扩展库和基线库的选择损失，`net` 为预选实绩差，`above_best_baseline` 为超越事后最佳基线的量。`win_eta`、`half_eta` 和 `top_eta` 分别针对严格获胜、拿到一半空间、精确最优，给出独立误差盒的单方案严格临界半径。`repair` 描述沿本次误差方向的临界修复比例，边界要另看破平。
- 效用差按每千项或 LIMIT 每查询报告，但 `C_common`、`C_tests`、`model_tests` 都保留每查询原始效用。`d` 为整数总差，除以 `scale` 得 `difference`。`common + new + removed` 与 `supply + correction` 各自等于同一完整效用差。
- `lower_k` 与 `upper_unique` 夹住给定事后间隔下最少新增的不同参考键数。若两侧不能同时达到这个间隔则不填。`lower_ns` 与 `upper_ns` 夹住同实验下最低硬预算，以整纳秒计。`strict_upper_unique` 是不假定间隔的充分上限。`ticket_four_threshold` 是具体抽签法只看四签能保证 5% 错选率的最小双侧分辨间隔，空值表示没有这样的双侧间隔。`worst_risk4` 是等权层给出的四次检验风险下界，缺失不等于无风险。
- `lower_h` 和 `lower_l` 为两个相容环境中的有利键数，`lower_n` 为相应层大小。`lower_prev` 和 `lower_risk` 是最小样本量前一位和该位的精确风险转十进制值。`lower_k` 取各层最大，费用下界另取最大，可来自不同层。单个键按候选身份记，若可证明若干键共享同一参考回执，需要先合并。
- 已有 A 只记录有序返回摘要。`models.py` 只对命名的程序对按已存队列、前缀和映射还原返回身份，并逐次核对摘要。C 和 M 直接读取已存索引。抽样检验、共同规律分析和静态见证均不产生额外执行回执。

## 核验

[核验输出](verification.txt)包括 1,925 个等错判定与最不利先验独立对账、450 个穷举补全问题、7,680 个预测插值问题、330 个有理排列顶点与线性规划包络对账、5,202 组逐子集费用检查。另逐条核对 A 的 103,680 条静态记录与汇总、C 三阶段锁、表格摘要、机会恒等式以及固定 2B 的 LIMIT 反例。核验的是实现一致性及所述有限命题，没有把开发数据重新标成独立实验。
