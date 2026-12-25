# Main4 Workload A 离线重放

本包覆盖 12 个来源、27 个谓词、193,177 条 cal 和 225,625 条 test 候选。所有概率均保留原始双精度数值。无需模型、GPU、服务进程或原始长文本。只能重放已采集的请求，不能在包内新增谓词或改写分组。

## 从这里开始

- 轻量版与完整版都有 `tables/`、`metadata/`、`read_tables.py` 和 `verify.py`。自行实现策略或查表时可用轻量版。
- 完整版另有 `runtime/`、`native/`、`restore.py` 和 `replay_one.py`。直接重放原 DeciProbe 或校准预选基线时用完整版。两版的六张数据表完全相同，任选其一即可。
- 解压到独立的可写目录中，进入解压后的目录。推荐 Linux、Python 3.12，使用虚拟环境。在另一台机器上可按下列命令安装依赖。依赖未打包，离线主机需预备相应的 wheel 或已有环境。两种用法各自安装对应的依赖即可。

### 直接读表

```bash
python -m pip install -r requirements.txt
python verify.py --tables
python read_tables.py --task esci_irrelevant --split test --tier tdec_2b --seed 20261211
```

`verify.py` 默认只核对随包文件的 SHA-256。加 `--tables` 会校验全部候选、切分、排序、分桶、金标、观测及预算基准。`read_tables.py` 展示查表和成本估算方法，不代表正式策略的执行轨迹。自定义代码可导入 `read_table`，返回 Arrow Table。

```python
from read_tables import read_table, SURFACE
task = "fever_supports"
domain = read_table("candidates", task, "test")
tier = "tdec_0p8b"
s0 = read_table("s0", task, "test", tier)
groups = read_table("groups", task, "test")
reduced = read_table("reductions", task, "test", tier)
cost = SURFACE.call_cost(tier, "S0", 512, wave_size=32)
```

### 用原系统重放单个查询（完整版）

```bash
python -m pip install -r runtime/requirements.txt
python verify.py
python replay_one.py --task enron_entity --mult 0.15 --limit all --seed 20261211 --arm all --out check-enron
python replay_one.py --task movie_same --mult 0.15 --limit 10 --arm D
python replay_one.py --task enron_entity --mult 1 --seed 20261215 --arm sred_S2_k8_rand_0p8b
```

首次重放自动只恢复该题，后续校验通过即可复用。输出目录必须为新目录，省略 `--out` 只输出摘要。保留轨迹时 `*.json.gz` 为原生轨迹，`*.summary.json` 含完整的离线评分。此入口限定 test、U_bal、wave_surface 和主网格。可用 `--arm A`、`B`、`C`、`D`、`all`，也可传入基线、核心消融、静态约简和扩展臂的原 ID。查询脚本逐条执行审计，冻结结果后才调用离线评测。

| 方案 | 原版本中的含义 |
|---|---|
| A | 固定批量 32 的 13 个逐项方案，按 cal 的 5 种子平均参考效用预选 |
| B | 同一组逐项方案允许自适应批量，在 cal 上独立预选 |
| C | DeciProbe 固定批量 32 |
| D | 默认 DeciProbe，含自适应批量、分区、逐波重估、升级、分组和执行配对校准 |

第一条查询的 9B 参考效用应依次为 A 17、B 18、C 5、D 1。D 应派发 81 个请求、返回 21 项，估算花费约 0.809506 卡秒。此例只供检查安装。CPU 计时、Git 信息和机器路径无需相同。原系统尝试读取 Git 版本，解压目录没有 Git 仓库时可能打印 `not a git repository`，此时版本记为 unknown，核对 `audit_ok`、返回集哈希和下述身份标识即可。

如需让原始 runner 使用所有数据，可先运行下列命令。完整恢复约需额外 3 GiB。默认单进程，内存足够时可加 `--jobs 2`。表格不需要预先恢复即可直接查阅。

```bash
python restore.py --all
```

该命令在 `runtime/runs/main4/workload-a-v1/` 还原每题的快照、特征和金标，并用原 runner 校验冻结身份。已有同名且内容不同的文件会触发错误。原配置里引用的原始数据构建路径仅供追溯，包内没有原始文本或模型。不要运行采集命令。还原全部后可在 `runtime/` 下用随包代码运行 CPU 测试。

## 表与连接键

| 文件 | 行数 | 含义 |
|---|---:|---|
| `tables/tasks.csv` | 54 | 每题每切分的规模、组数、三类物理请求数、预算基准 `basis_gpu_s` |
| `tables/candidates.parquet` | 418,802 | 候选 ID、来源键、共享端局部编号、免费特征、可用分桶和 5 个种子的排序 |
| `tables/s0.parquet` | 1,675,208 | 每个候选 × 4 档，`prob_true`、`raw_ge_05`、`prompt_tokens` |
| `tables/groups.parquet` | 432,727 | 冻结组、所属桶、申请组大小、实际人数、原序成员与付费要求 |
| `tables/reductions.parquet` | 1,560,684 | 每实测组 × 4 档，每行同时含一条 S1 和一条 S2 观测以及各自的 token 数 |
| `tables/paid_features.parquet` | 273,584 | 11 题可付费的 BGE-M3 余弦相似度、桶和整表费用 |
| `tables/eval_gold.parquet` | 418,802 | 离线金标 `label`、切分单元 `split_unit`、独立的 9B 逐项参考 `reference_9b` |

- 候选键为 `(task, split, cid)`，分组键为 `(task, split, gid)`。查观测再加 `tier`。局部整数按题内快照顺序从 0 编号，在单个 split 内可以不连续。外部键和候选字符串可能跨题重复。不要把不同题的分数、金标或互补谓词拼作同一查询的先验。
- `members` 为原序 cid 列表，引用同一题同一切分的候选。`requested_k` 为 4 或 8，尾组可较小。`size=1` 的 42,556 组仅作占位，`has_observation=false`，无 S1/S2 实测或费用。其余 390,171 组各有 4 档 × 2 次观测。总物理请求数为 1,675,208 + 2 × 1,560,684 = 4,796,576。成员顺序和内容必须保持不变。
- S0 和 S1 为二元分布，正类概率分别为 `prob_true`、`p_group_positive`，负类为 1 减去正类。`raw_ge_05` 是原始概率 ≥ 0.5 的判断。主参考固定为 tdec_9b、D2_famB_g5、阈值 0.5、相等判正。其余档位在正式策略中还经过校准和结果集决策。
- S2 的 `choice_probs` 依次为无阳性、恰好第 1 项阳性、…、恰好第 n 项阳性、至少两项阳性。`choice_index` 为从 0 起算的最大概率位置，平局取首个。它只表示最大项。原系统先用门限判断闭组、唯一见证或展开，唯一见证仍须同档 S0 确认后才可返回。组成员已经有的逐项判断要保留。S1 与 S2 各自计费，支付其一不能读取另一项。
- `random_rank_<seed>`、`bm25_rank_<seed>` 均为从 0 开始的序号，升序读取。随机顺序先按 candidate_id 排序，再用 Python Random(seed) 洗牌。词法顺序按 BM25 降序，同分按该随机序。关键词、其他特征和反向扫描可用相应得分与同一随机序计算。`feature_position` 仅用于还原原始特征表行序。`shared_group` 是 Join 共享侧的局部编号，Filter 为空。
- `bm25_bucket`、`keyword_bucket` 和 `bge_bucket` 记录按 cal 边界计算的归属。特征不可用时可能为空。实际可用的组以 `groups` 为准，cal 只采集单桶。付费 BGE 只能在支付费用后向在线策略提供。支付样本费不能解锁 `requires_bge=true` 的整组。全表费按每题一次计，不能把每行重复的 `full_fee_gpu_s` 累加。
- 使用 `metadata/catalog/` 里的 cal Catalog 作为冻结先验。仅让策略看到已派发且计费的观测，未购买的分数只能保留在后端。金标和 9B 全域参考只作离线评估。BioDEX 外部监督仅覆盖部分词表，DeepMatcher 两个来源按对切分，有跨切分共享实体。详见 `metadata/protocol.yaml` 和 `metadata/tasks_meta.json`。
- 主回放按实际发出的同档请求数计算批量，调用 `SURFACE.call_cost(tier, kind, tokens, wave_size)` 逐请求结算。不同档位分别计数。预算基准以同题同切分 0.8B 固定批量 32 逐项全扫的估算卡秒为 1×。这些成本是 A800 曲面估算，不能当作另一台机器的实测延迟。

## 校验和适用边界

`metadata/versions.json` 保存模型顺序、参考规则、种子及三个版本标识。`metadata/acquisition.yaml` 给出原始谓词、操作类型与字段绑定。`metadata/selection-A.json` 和 `selection-B.json` 保存两套独立的 cal 预选。完整包另外保留原生快照恢复所需的输入摘要、观测质量和采集费率。安装指定版本的 PyArrow 是字节级恢复原有 Parquet 的条件。

交付前已逐文件验证 27 题原生恢复，并用 12 条查询核对逐波轨迹、返回项、账本、未履约项及两类效用。测试没有在目标机器上执行。包中含真实候选标识、模型观测和外部标签，适合在拥有相应数据访问权限的主机间传输。没有将包对外发送。

