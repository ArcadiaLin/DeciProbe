# Main4 Workload A 结果与复现索引

> [归档说明](../../../../archive/README.md)　本地输入及原始运行文件未随报告发布。

2026-12-23 UTC · 冻结协议 `main4-protocol-v1` · 默认配置 `main_optimizer` · CPU 回放 `replay-a-v2`

**同预算下，默认 DeciProbe 在全额查询的六档参考效用均高于固定批量主对照 A，均值差 +0.06091。允许逐项基线自适应批量后，对 B 的均值差为 −0.03538。** 两组全额比较都没有单格通过预定的区间和多重检验。当前结果支持进一步研究逐波重估与分区的条件收益，尚不足以宣称全面超过强逐项基线。所有差值均为归一化效用单位，不能读作相对提升百分比或实机加速比。

- [主表及 95% 区间](../by-utility/U_bal/primary.md) · [全部预算与对照](../by-utility/U_bal/primary.csv) · [每题花费](../by-utility/U_bal/costs.csv) · [Movie 外部评分](../by-utility/U_bal/movie.csv)
- 补充 B 每格对比（`runs/main4/adaptive-pointwise-v1/analysis/with-core/primary.csv`） · [D 与 B 各来源、各题热图](../cohorts/D-vs-B-sources.html) · [逐种子数值](../cohorts/D-vs-B-sources.csv) · [A/B/C/D 对比均值](batch.csv)
- [四组权重](weights.csv) · [辅助比较均值](auxiliary.csv) · [逐格数值和检验](auxiliary-grid.csv) · [效用下限](floors.csv) · 静态与异构计划搜索（`runs/main4/replay-a-v2/analysis/U_bal/hindsight/search-summary.csv`）
- 资源和验收汇总（`runs/main4/final-a-v1/summary.json`） · 逐阶段审计（`runs/main4/provenance-a-v1/replay-audit.csv`） · 停止原因与轨迹摘要（`runs/main4/provenance-a-v1/replay-audit.json`） · 发证结果（`runs/main4/provenance-a-v1/certificate-summary.csv`）
- [在另一台主机重放](../portable.md) · 两种重放包校验和（`runs/main4/portable-a-v1/SHA256SUMS`） · 9,720 条 A/B/C/D 核对值（`runs/main4/final-a-v1/expected.jsonl.gz`） · 核对脚本（`runs/main4/final-a-v1/check_replay.py`）

## 跨机核对

单纯查表可选 `main4-tables-a-v1.zip`，约 113.3 MiB。用原系统重放选 `main4-cpu-a-v1.zip`，约 185.7 MiB，已含全部轻量表。两种包都与本结果包独立。建议使用 Linux 和 Python 3.12。包内无权重、原始长文本、Python 环境或安装轮子。只应向有相应数据访问权限的主机提供。金标与未派发的分数只能用于离线核验，付费视图按原规则解锁。

将 CPU 包和结果包解压到同一父目录。先在独立的虚拟环境中执行下面的命令。

```bash
cd main4-cpu-a-v1
python -m pip install -r runtime/requirements.txt
python verify.py --tables
python replay_one.py --task enron_entity --arm all --out check-enron
python ../main4-results-a-v1/final-a-v1/check_replay.py --all check-enron
```

默认是 0.15×、全额和种子 20261211。A、B、C、D 的 9B 参考原始效用应分别为 17、18、5、1。四项核对成功后会显示 `OK, matched 4 saved summaries`。`--out` 需要新目录。只跑 D 时两处分别改为 `--arm D` 和去掉核对命令的 `--all`。命令中的 `--all` 要求每个查询和种子四臂齐全。

核对脚本使用 Python 标准库，读取结果目录中的 `*.summary.json`，覆盖 27 题 × 6 档预算 × 3 个名额 × 5 个种子 × 4 臂，限于 test、U_bal 和主成本曲面。检查冻结版本、所选臂、返回顺序哈希、两类原始效用、派发量、波数、花费、停止原因和审计结果。浮点费用使用绝对或相对误差 1e−10，CPU 时间不参与。文件只用于核验已冻结输出。它不覆盖其他臂，也不代替逐波审计。

本机已独立解压验证，27 题的特征、金标与观测快照共 81 个文件可逐字节恢复。12 次逐波往返核验（`runs/main4/provenance-a-v1/portable-roundtrip.json`）另含静态 S1 和 S2 示例。已核对波内请求与响应、判断、返回、账本和离线评分。解压自检（`runs/main4/provenance-a-v1/portable-smoke.json`）还验证了不完整四臂和返回哈希被改动时会报错。尚未在目标主机执行。

## 实验口径

12 个来源，27 个谓词，cal 193,177 个候选，test 225,625 个候选。逐项参考固定 tdec_9b，D2_famB_g5，阈值 0.5，平局判正，见证使用 scoped。外部金标独立评估，BioDEX 的外部监督限于部分词表，两个 DeepMatcher 来源按对切分，实体可跨切分共享。主表执行预算为同题同切分 tdec_0p8b 固定宽度 32 逐项全扫估算卡秒的 0.15、0.30、0.60、1.00、2.00 和 3.50 倍。外加的分区、调优和发证预算均为零。默认启用冻结 Platt 映射和执行中合格配对的局部 MAP 校准。未加购锚点。

| 代号 | 策略与选择方式 |
|---|---|
| A | 固定批量 32。4 个随机逐项、4 个 BM25 逐项、3 个置信带级联和 2 个交错级联，在 cal 按题、预算、名额、权重预选 |
| B | 同一组逐项与级联队列，允许选择 1、4、8、16、32、64 的批量，独立在 cal 预选。看过 A 与 D 后批准并单独冻结的补充实验 |
| C | DeciProbe 固定批量 32，核心消融 `abl_fixed_batch_w32` |
| D | 默认 DeciProbe，启用分区、方向、选档、结构试探、分组、升级、逐波重估、执行配对校准、自适应批量等 |

预选比较 cal 五种子平均参考效用，平局先按平均实际执行费更低，再按声明顺序。`probe_then_freeze_w3` 作为第 14 个可部署对照单列。B 有 179/486 格改变了所选基础臂。保留 A 的选择只放开批量的 B_A 可从 补充明细（`runs/main4/adaptive-pointwise-v1/analysis/with-core/paired.json`） 查看。

每题计算五个配对执行种子 20261211 至 20261215 的平均原始效用差，除以该评估目标的可满足供给。全额分母为正例数，有限名额分母为 K 与正例数的较小者。零供给项单列。先同来源内对正供给任务等权，再对正供给来源等权。每档预算内配对，下面的跨档均值只做描述。使用 1,000 次来源聚簇自助重采样、种子 20261213、95% 区间和 BH-FDR 0.05。主对照和补充 B 各按各自 18 格参考比较校正。辅助比较在各阶段内校正。没有对这些跨档均值、事后分组或外部标签差值作显著性声明。

## 主结果

| 名额 | D−A 参考 | D−A 外部 | D−B 参考 | D−B 外部 | D−固定随机 0.8B 参考 |
|---|---:|---:|---:|---:|---:|
| 全额 | +0.06091 | +0.02916 | −0.03538 | −0.03434 | +0.62060 |
| 10 | +0.01440 | −0.43450 | +0.04296 | −0.26102 | +0.72791 |
| 100 | −0.01372 | −0.14631 | −0.01866 | −0.13943 | +0.79396 |

- 全额参考效用六档均值约为 A 0.31203、B 0.40833、C 0.30832、D 0.37294。D−C 为 +0.06462，C−A 为 −0.00371。在 D−B 中，三档紧预算均值 −0.07273，后三档 +0.00196。把半在线探测后冻结方案也纳入 cal 候选池时，D 对该 14 臂辅助对照均值为 −0.00335。
- U_bal 的 D−A 与 D−B 各自仅 K=100、3.5× 的参考差通过检验，分别为 +0.02099、+0.02367。同格的外部效用差均为负。D−B 的外部差在 18 格均为负。参考一致性提升不能直接推出外部质量提高。
- 12 个来源中 5 个的全额 D−B 参考均值为正。ESCI、FEVER、Movie、PubMedQA 的参考和外部差同时为正。BioDEX 参考 +0.04628，外部 −0.07176。Enron 与 MultiEURLEX 的参考差分别为 −0.26914、−0.19662。完整来源保留，分来源结果为探索性证据。
- U_hp、U_hr、U_htp 独立用 cal 预选固定批量主对照后，全额参考均值差分别 +0.04991、+0.13424、+0.09967，外部差分别 −0.12746、+0.15240、+0.07679。这三组权重均无参考格通过各自校正。不同权重改变效用单位。

## 机制与边界

1. **核心消融**。全额查询的 D 减去单项消融，关闭逐波重估为 +0.06307，关闭分区为 +0.05749，关闭升级为 +0.02883，关闭分组为 −0.00252，关闭局部校准为 +0.00174。逐波重估在 0.15、0.60、1.00、3.50× 通过校正。分区在 0.15、0.30× 通过，升级在 2.00、3.50× 通过。关闭分组的全额差没有通过。消融包含调度、选档和后续证据变化，不能把差值全部归因于影子价格，也不能把各差值相加当作整体收益。
2. **实际触发**。2,430 条默认 U_bal test 轨迹中，1,767 条有升级，1,264 条在正式扫描或分组中使用多个档位。206 条实际执行约简，共有 S1 7,687 次、S2 19,335 次，占 5,059,612 个物理请求的 0.53%，另有 8,232 次分组试探。选档（`runs/main4/replay-a-v2/analysis/U_bal/tiers.json`）和约简（`runs/main4/replay-a-v2/analysis/U_bal/reductions.json`）按轨迹和请求量分别统计。紧预算全额查询的 326 条可明确区分最高密度桶的多桶轨迹中，226 条选对最密桶。首轮正式扫描集中在估计最密桶，实际命中还受方向、长度和成本筛选影响。详见分区诊断（`runs/main4/replay-a-v2/analysis/U_bal/partition-audit.json`）。
3. **计划空间**。事后用五种子平均参考效用选计划，全额下最优 13 个固定逐项与级联方案均值 0.33434，加入 32 套静态约简后 U_S 为 0.40161，162 格中 56 格严格提高。异构计划与静态集合取并集，在查询的共同预算和名额下搜索，U_P 为 0.40288，另有 9 格提高。增量分别 +0.06727 和 +0.00127。它们刻画已搜索计划的潜力，使用事后信息。U_P 包含全部 U_S，未穷尽所有异构调度。两组搜索使用固定批量 32，均不含自适应批量的 B。U_A 为在线 D 的 0.37294，`D_online` 是 D−U_S。详见逐格计划（`runs/main4/replay-a-v2/analysis/U_bal/hindsight/search-cells.csv`）。
4. **扩展与迁移**。扩展结果按变体减 D。全额时分数派发均值 +0.01285，无格通过。增量名额算法与主方案 2,430 对、375,038 波的调度与结果相符，有限名额的汇总引擎 CPU 时间减少 5.3%，全额与定额合并后基本持平。见等价核对（`runs/main4/replay-a-v2/analysis/U_bal/extensions/incremental-equivalence.json`）。排除本来源校准数据后，全额下降 0.12755，三档紧预算和 3.50× 通过校正。见校准来源审查（`runs/main4/replay-a-v2/analysis/U_bal/transfer/sources-verified.json`）。
5. **预算制度**。在支持 BGE 的 11 题上，全额下额外 0.15× 或 0.50× 分区预算相对 D 的均值差分别 −0.03289、+0.00222。分区与执行共享相同总额时，四档均值 −0.05917，0.60× 和 1.00× 的负差通过。共享 5% 调优池为 −0.00530，额外 8 个锚点的方案为 +0.00703。后者另计锚点数量。单纯成本最小化的全额查询在三档容限上共有 405 次预测满足下限，实际仅 214 次满足。双约束和定额的逐档达标数保留在 [floors.csv](floors.csv)。预测不能当作保证。
6. **冻结后发证**。1,620 次有限 K 的 D 输出各应用 4 个容限、3 档预算、10 个发证种子，结果保持冻结。194,400 次中 174,480 次实际达标，163,338 次获证，其中 156,870 次无需额外请求。本次未发现错误发证或发证超支。另计模拟审计费 8,018.17 卡秒。各容限的试验共享底层输出，不视为独立样本。核验摘要（`runs/main4/provenance-a-v1/certificate-audit.json`）
7. **成本模型**。主回放使用冻结的 A800 波次成本曲面。以 0.8B、160 tokens 为例，批量 32 到 64 的原始单请求价格降幅为 2.57%，曲面降幅为 56.2%。短输入宽度 32 的高测值经单调拟合影响邻近长度，历史交叉核对中没有宽度 32 的观测。固定单价下 D 相对主回放的全额差为 −0.05951，单价也会改变选批和调度。已有证据不足以把批量对比解释为实机吞吐收益。见原始样本与曲面（`runs/main4/replay-a-v2/analysis/U_bal/surface-32-64.csv`）和交叉核对（`runs/main4/replay-a-v2/analysis/U_bal/surface-grid-audit.json`）。

## 覆盖、费用与异常

- 采集计划（`runs/main4/collect-a/plan.json`）、最终验证（`runs/main4/collect-a/verify_final.json`）与冻结产物（`runs/main4/collect-a/freeze.json`）核对一致。六张 A800、四档模型、108 个模型与题目分片。1,675,208 次 S0、1,560,684 次 S1 和同数 S2 全部实测。42,556 个单成员占位组不产生实测请求。39,992 个批次，6,567,678,000 tokens，实测 257,407.70 卡秒，约 71.50 卡时。无失败、未结算批次或超窗，最大长度 18,612，窗口 32,768。全部 418,802 个候选都有有效 9B 逐项参考。按卡与模型分解（`runs/main4/collect-a/resources.json`） · 覆盖审计（`runs/main4/collect-a/coverage.json`） · 采集后清理（`runs/main4/collect-a/post_collection_check.json`）
- 19 个阶段记录合计 618,105 条回放，含 167,670 条 cal 与 450,435 条 test。主表四组权重各自 cal 34,020 条、test 36,450 条。补充 B 两个切分各 31,590 条。核心消融 31,590，静态约简 77,760，异构计划 120,960，扩展 17,010，预算制度 11,145，迁移 2,430，漂移压力 9,720，固定单价 2,430。发证另计。已核对全部轨迹文件、检查点、校准来源和 2,430 个逐格预选结果，无缺失查表。完整轨迹约 62.21 GB，保留在运行主机。
- 回放自 2026-12-22 01:16 至 2026-12-23 17:03 UTC，跨度约 39.78 小时，包含中断和阶段间隔。部分任务并行，阶段用时相加为 45.28 小时。成功阶段记录的 worker CPU 合计 898.92 核时，另一个口径为各条引擎 CPU 合计 749.25 核时，二者有重叠。前者不含中断前未完整记录的开销、旧版本尝试及分析工作。发证另耗墙钟 740.74 秒、CPU 约 4.67 核时。回放执行费总计 28,927,906.45 **模拟卡秒**，分区 4,667.33 模拟卡秒，调优 7,684.90 模拟卡秒及另计 18,344 个锚点。禁止将模拟费用计入采集实耗。U_bal 全额 162 格中 D 和 A 的逐格平均 CPU 时间中位数为 3.88 秒和 0.30 秒，执行费中位数为 31.55 与 31.56 模拟卡秒。没有测量在线端到端延迟。
- U_bal 主表 test 全部 36,450 条审计通过，零预算超支。18 条有 103 项未履行核验义务，含 D 的 7 条 42 项。所有阶段共 54,640 条有 2,946,839 项未履约报告，主要集中在静态约简（`runs/main4/replay-a-v2/analysis/U_bal/static-obligations.json`）与异构计划（`runs/main4/replay-a-v2/analysis/U_bal/partition-obligations.json`）。这两个阶段没有发现靠未核验见证直接返回的项。所有未履约均保留。
- 超支和警告集中于经验残差叠加漂移的压力测试（`runs/main4/replay-a-v2/analysis/U_bal/stress/caps.json`）。9,720 条中有 232 条出现账本超支事件，219 条最终超上限。漂移 1.15 下 D 与完整尾波重求解分别 39、48 条，1.25 下分别 64、68 条。294 条轨迹合计 299 条警告，含 80 条试探上限警告。压力测试的效用差比较同一漂移下两种策略，超支结果未剔除。
- 初版 cal 在只有延后升级可选时出现空序列错误。修复后换用全新 `replay-a-v2` 目录，旧版未计入。U_htp 的 cal 一次意外中断，原因未能确定。复用同一身份下已核验的 1,748 个检查点完成续跑，没有重复计数。中断记录（`runs/main4/provenance-a-v1/U_htp-interruption.json`）

## 复现完整 CPU 试验

单题复现只需上面的命令。下列命令仅供需要重建整套 CPU 结果时使用，会生成大量新数据。请使用独立解压的 CPU 包，从其顶层开始，安装 `runtime/requirements.txt`。首次完整还原额外需要约 3 GiB。完整运行还需为轨迹、检查点与发证输出预留空间，单轨迹文件合计已超过 62 GB。`jobs` 为示例并发，可按目标主机内存和 CPU 调整。原运行以 24 个主 worker 为主，补充 B 使用 5 个。结果包独立存放，不要将原结果复制到新运行目录。

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python restore.py --all
cd runtime
jobs=4

run_main4_primary() {
    python -m experiments.main4.replay --jobs "$jobs" --objective "$1"
    python -m experiments.main4.analyze --objective "$1"
    python -m experiments.main4.cost_diagnostics --objective "$1"
    python -m experiments.main4.primary_report --objective "$1"
}
run_main4_primary U_bal
python -m experiments.main4.group_usage --jobs "$jobs"
python -m experiments.main4.tier_usage --jobs "$jobs"
python -m experiments.main4.replay --stage core --jobs "$jobs"
python -m experiments.main4.diagnostics core
python -m experiments.main4.adaptive_pointwise --jobs "$jobs"
python -m experiments.main4.adaptive_pointwise_report --with-core
python -m experiments.main4.replay --stage static --jobs "$jobs"
python -m experiments.main4.replay --stage partition --jobs "$jobs"
python -m experiments.main4.diagnostics hindsight
for stage in extensions regimes transfer stress fixed_cost
do
    python -m experiments.main4.replay --stage "$stage" --jobs "$jobs"
    python -m experiments.main4.diagnostics "$stage"
done
python -m experiments.main4.certificates --jobs "$jobs"
for objective in U_hp U_hr U_htp
do
    run_main4_primary "$objective"
done
```

原生 runner 会核验冻结身份并复用已完成且一致的检查点。上述顺序用于串行复现，生产时部分独立步骤有重叠。输出在 `runtime/runs/main4/replay-a-v2/` 和 `runtime/runs/main4/adaptive-pointwise-v1/`。CPU 包提供运行代码与配置。结果包保留主身份清单（`runs/main4/replay-a-v2/manifest.json`）、补充身份清单（`runs/main4/adaptive-pointwise-v1/manifest.json`）、分区搜索范围（`runs/main4/replay-a-v2/partition-search.json`）、校准选择、配对差和验证文件。`provenance-a-v1/` 另有当时的代码归档和离线核验脚本，部分脚本需要原运行主机的逐条轨迹或采集文件。小型结果包没有逐条轨迹、全量中间文件或原始观测。原主机仍保留这些产物。主表四组权重各 486 份逐任务、逐预算、逐名额的 test 汇总随包提供，在 `replay-a-v2/analysis/权重名/` 中按 `任务-b预算_k名额.json` 查找，`kNone` 对应全额。

| 版本 | SHA-256 |
|---|---|
| 观测快照 | `89161660caed0c911d601bfb528ab0c7581c42d3c3561c421708d1da6315ad79` |
| 主重放 | `0fa631566ff34972388ac38ec4a743808cfffee5e036f96abdf0672068ed9aab` |
| 补充 B | `a0d43f0c2cf5b2dcaa9f0c292b7903883119e1294c53d55914e874e99fdf90ae` |

配置验证（`runs/main4/provenance-a-v1/final-validate.log`）覆盖 76 个不同策略臂。回归测试（`runs/main4/provenance-a-v1/final-pytest.log`）共 570 项通过。实验代码与交付脚本的 Ruff 检查（`runs/main4/provenance-a-v1/final-ruff.log`） · 最终 GPU 状态（`runs/main4/provenance-a-v1/final-gpu.log`）。原主表相对于 A 的结果与补充 B 必须并列解释。未进行工作负载 B、C 的补采、未冻结比较或在线实机矩阵。上文的策略 B、C 均指 Workload A 内的批量对照。

五份早期临时分析脚本在扩大 Ruff 检查范围时另有 19 条导入顺序、文件管理及写法提示，保留原始记录（`runs/main4/provenance-a-v1/archived-helper-ruff.log`）。这些脚本不参与采集、策略、统计主表或跨机重放。为保留当时的文件哈希，未改写历史脚本。
