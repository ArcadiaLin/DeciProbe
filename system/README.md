# 语义查询优化器与开发重放

从仓库根目录运行。环境使用 Python 3.12+ 和根目录的 uv 锁文件。历史实验各自的环境保持独立。

```bash
uv sync --locked
uv run --locked pytest -q
```

合成回归用例只依赖代码。真实数据回归需要本地 `runs/e16-bucket-criteria/active_e02_semceb` 和 `runs/e17-operator-structure`。没有 E17 产物时测试会标记跳过。整个流程无需模型服务。

## 用两条自定义数据跑通

```python
from eval import load_custom_bundle
from eval.metrics import evaluate
from system.contracts import QueryContract
from system.layer3.policies import StaticGroups, StaticS0
from system.runner import run, export_trace, verify_trace

rows = [{"candidate_id": "a", "label": 1}, {"candidate_id": "b", "label": 0}]
points = [
    {"candidate_id": "a", "tier": "t", "prob_true": 0.82, "prompt_tokens": 200},
    {"candidate_id": "b", "tier": "t", "prob_true": 0.12, "prompt_tokens": 200},
]
groups = [
    {
        "tier": "t",
        "structure": "S2",
        "group_key": "g",
        "member_item_ids": ["a", "b"],
        "choice_probs": [0.02, 0.96, 0.01, 0.01],
        "prompt_tokens": 150,
    }
]
bundle, truth = load_custom_bundle(rows, points, groups, rates={"t": 20.0})
contract = QueryContract(budget=0.01, limit=1)
policy = StaticGroups("t", "S2", k=2)
out = run(contract, policy, bundle)
base = run(contract, StaticS0("t"), bundle)
print(out.returned, out.cost, evaluate(out, truth, reference=base))
assert out.returned == ("a",) and out.cost == 0.007
export_trace(out, "replay.json")
verify_trace("replay.json", policy, bundle)
```

第一波只判断组。第二波确认成员 a。费率按每百万输入 Token 的卡秒给出，判组和核验共 350 Token。轨迹含合同、组件参数、原生观测、依赖、每波预留和结算、输出变化与未核验项。复查时需要原动作表和相同的组件配置。

## 输入边界

`eval.load_custom_bundle` 与 `eval.load_e16_e17_bundle` 在离线侧读取文件，先投影允许进入系统的字段，再交给 `system/layer2/backends/loaders/`。两者都返回独立的 `(ReplayBundle, EvalTruth)`。仅将前者交给 `run`。策略只能取得动作目录与已付费历史。控制器和后端之间的访问控制基于接口隔离，插件应当来自可信代码。

各张自定义表可分别传入记录列表、按列组织的字典、DataFrame、JSONL 或 Parquet 路径。每个包只含一个候选域。各列的约定如下。

| 表 | 输入 |
|---|---|
| candidates_df | 唯一的 `candidate_id`。可选原文 `text`、先验 `prior`、有序 `entity_keys`。传入 `feature_columns` 显式选择可在线读取的数值特征。仅离线使用 `label` 和 `group_id` |
| s0_df | `candidate_id, tier, prob_true, prompt_tokens`。每个候选至少覆盖一档，静态逐项所选档位应完整 |
| groups_df | `tier, structure, group_key, member_item_ids, prompt_tokens`。S1 另给 `p_group_positive`，S2 另给 `choice_probs`，依次为空组、各位置唯一为正、多阳性。尾组用 `requested_k` 保留原目标大小 |
| entities_df | 每档每个 `entity_key` 的 `tier, probs, prompt_tokens`。提供五档原始向量。候选的一或两个 `entity_keys` 按原顺序引用。计费使用新物化的不同实体 |
| rates | `{tier: card_seconds_per_million_tokens}`。可用 `(tier, structure, k)` 键单独覆盖，S0 和 S4 取 k=0 |

## 复现开发结果

```python
from eval import load_e16_e17_bundle
from eval.metrics import evaluate, frozen_proxy
from system.contracts import QueryContract
from system.layer3.policies import StaticGroups, StaticS0
from system.runner import run

b, y = load_e16_e17_bundle("semceb_Q068", split="test", tiers=["tdec_4b", "tdec_9b"])
q = QueryContract()
trial = run(q, StaticGroups("tdec_4b", "S2", k=4), b)
baseline = run(q, StaticS0("tdec_4b"), b)
ref = run(q, StaticS0("tdec_9b"), b)
print(trial.cost / baseline.cost)
print(evaluate(trial, y, reference=baseline, proxy=frozen_proxy(ref)))
```

这里的配对差以同档 S0 为参照，代理差以冻结 9B 硬判定为参照。全量对照在运行后独立执行，费用和观测不会写入另一条路径。E16/E17 默认用校准侧拟合的 Platt 系数。Q063、Q064 使用内部实体切分，BioDEX 限于前 250 篇。外部任务中分组只覆盖部分桶时，静态分组对未覆盖区域执行同档 S0，整条查询的费用会和分组切片表不同。

## 切换策略和公式

`run` 可以接受组件实例、注册名或包含 `name` 和构造参数的字典。下面的 YAML 可用 `run(q, bundle=b, **registry.from_yaml(path))` 装配，`registry` 来自 `system.runner`。

```yaml
policy:
  name: ProbeThenFreeze
  tier: tdec_4b
  structure: S2
  k: 4
  seed: 20261211
  fraction: 0.1
  cap: 32
  max_ratio: 0.95
partitioner: SinglePartition
s2_gate: {name: SelectiveVerifyGate, theta0: 0.90, theta1: 0.95}
estimator: FrozenPlatt
```

- `ProbeThenFreeze` 用整组试探，退出时复用已经付费的 S0。`StaticScore` 需要通过 `admissions={"S4": "一维可比的依据"}` 显式准入。分区切开冻结组时，不重排成员或合成新观测。
- `AdaptiveWaveJoint` 对当前分区的可用结构和档位逐波重估成本。可用 `Option(tier, structure, k, utility=..., paired_delta=..., thresholds=...)` 给出候选，或注入 `PlanForecaster`。估计指当前继续执行至结束的总效用。默认回退概率 0.25、退出成本比 1.0 及上述试探门槛均为开发参数。
- `QueryContract` 可设 `budget`、`utility_floor` 或 `epsilon`，两种效用条件互斥，可分别与预算组合。数值按总效用计。相对分支只需配对差，固定集合可用 `estimate_plan` 估计。静态策略通过 `forecast=Plan(...)` 传入预测。效用约束缺少估计时报告未知。单纯预算模式若没有效用预测，自适应策略按估算成本选择，这一路径仅用于验证调度。
- 费用来自历史速率，重放只检查模拟余额。可用 `evaluate` 与 `summarize` 分别记录离线约束结果和所有运行的违约统计。缺失评测标签的项单列为 unknown，效用计数只覆盖已标注子集。实机硬预算、选择性证书与完整验证集均未在此阶段检验。

## 用同一份计划跑对照和消融

把下面的开发示例保存为本地 YAML，运行 `uv run --locked python -m eval.study plan.yaml runs/local-smoke`。输出目录必须是新目录。示例只用于检查接口，预算、阈值和策略都没有冻结为正式实验配置。

```yaml
data: {task_id: semceb_Q064, tiers: [tdec_2b, tdec_9b]}
forecast:
  training: [{task_id: semceb_Q064, tiers: [tdec_2b, tdec_9b]}]
  samples: 8
  seed: 20261212
query: {budget: 1, wave_size: 32, weights: U_bal}
grid: [{limit: 10}, {limit: null}]
static: [s0]
arms:
  s0:
    policy: {name: StaticS0, tier: tdec_2b}
  probe:
    policy: {name: StaticScore, tier: tdec_2b}
    controls:
      admissions:
        - {target: S4, mode: probe, probe_tier: tdec_2b, sample_size: 2}
  joint:
    policy:
      name: GlobalWaveJoint
      options:
        - {tier: tdec_2b}
        - {tier: tdec_2b, structure: S4}
        - {tier: tdec_9b}
      forecaster: $forecast
    admissions: {S4: 开发用一维顺序对照}
    audit_reserve: 0.25
    audit: {tier: tdec_9b, target: hard, epsilon: 1, delta: 0.05, seed: 42}
comparisons:
  - {trial: probe, baseline: s0, target: S4, endpoints: manifest, seed: 42}
premise: [{tier: tdec_2b}, {tier: tdec_9b}]
```

`eval.study.execute` 按计划枚举查询契约，先冻结各条路径，再执行完整逐项参照。每个单元保留结果、逐波轨迹、发证抽样记录和单列的参照费用。根目录保留代码版本、工作树状态、配置和输入摘要。多次独立复现实验要分别指定种子、`repeat` 和输出目录。自定义数据在 `data` 下使用 `load_custom_bundle` 的参数。若给出自定义训练切片，需用 `forecast.independent: true` 明确其独立性，入口还会拒绝候选 ID 重叠的切片。E16/E17 预测训练只读 `cal`，无本地校准行的查询应显式指定其他独立训练任务。

### 论文各实验对应的接口

| 章节 | 入口和主要输出 |
|---|---|
| §5.3 前提 | `premise` 逐档报告原始和已注册校准结果。外部模型只接收离线的 `{model, protocol, scores, card_seconds}`，其中 `scores` 为候选 ID 到概率的 JSON 文件路径。不同读出各自单列。|
| §5.4 适用域 | `RuntimeControls` 支持 `declared`（须有 `basis`）、`probe`、`deny`。闭包使用 `closure: {kind: equivalence, pair_map: manifest}` 或 `strict_order`。自定义配对直接传映射。精确组目标按 `S2:tdec_4b:4` 指定。对照查询的独立性质结论只传入 `comparisons[].property_holds`。支持按实体双向或按样本簇配对重采样，区间条件于冻结选集。|
| §5.5 录取、复核、审计 | `RawProbability`、`FrozenPlatt` 和包装策略的 `OnlineCalibrationPolicy` 可做校准对照。后者用付费的参考档读数拟合，`CrossPartitionPolicy` 检验桶间传导。`eval.branches.compare_actions` 核对付费前缀后比较可重放动作及其诱发的核验。`spot_audit` 处理运行中的熔断与修复。冻结后由 `system.runner.audit_frozen` 发证，`eval.report.certificate_summary` 按全部重复计算错误发证频率及区间。|
| §5.6 全额 | 用命名的 `arms` 明确指定静态、`BandCascade`、`ProxyCascade`、`ProbeSelectFreeze`、`TierFirstThenStructure` 和联合策略。每个消融只改变相应组件。可用 `eval.forecast.fit_cascade` 在独立校准侧按预先给定的配对容限选择最低成本的阈值或置信带。事后最优只在 `static` 指定的可行配置中选择。`paired_family` 对同一实验单元按任务聚簇并做 BH 校正。|
| §5.7 定额 | `QuotaScan` 支持随机、代理或输入顺序，以及 `full`、`heuristic`、`deterministic`、`statistical`。确定性停机需要有效的未扫项分数上界特征。统计停机只适用于固定逐项读数的均匀随机前缀，在预设阈值上界定未扫竞争项数。两者都不保证真实标签精度。|

### 如何解释估计与费用

- `GlobalWaveJoint` 按波在全部活跃分区间比较。用 `forecaster: $forecast` 比较续跑方案，用 `valuer: {name: EmpiricalVOI, forecast: $forecast, mode: one_step}` 比较单个动作。另两种排序是 `risk` 和 `perfect`。显式 `upgrade_order` 允许已付费 S0 升级。可用 `shortlist` 限制每个选项每波估值的动作数，该限制会改变搜索空间。双侧 S4 的首个实体通常没有立即收益，可指定 `score_seed_tier` 支付一次启动探针。`simulate_closure` 在复制的状态上逐分支传播，适合小规模诊断。
- 续跑预测假定剩余各桶均采用同一选项，未覆盖项走 S0，下一波可改选。有限 K 按分数直方图估算名额，绝对效用中的目标数量采用同均值二项分布近似。相对容限直接预测两种返回收益之差。共享相关性、分布漂移和回退支出都会造成误差。缺少可用预测时保留未知状态。预测通过不保证实际达标。
- `setup_cost` 与预留的 `audit_reserve` 从判别预算中扣除。发证还可用未花掉的余额。硬代理审计按分层随机排列、超几何区间和逐前缀风险分配控制重复查看。有限 K 默认只抽查返回集，`full_domain: true` 可同时核验漏项。软代理限于有限 K，使用保守的返回集遗憾界。所有证书只针对冻结的逐项代理。抽查熔断的失配率仅是运行诊断。
- `replay_estimate` 使用冻结费率。实机接口 `system.layer2.backends.measured.LocalDM` 需要按冻结协议编码的本地请求、独占 GPU 和逐档端口，按档串行计批次墙钟，失败同样结算。该模式依靠预测预留，可能超支。`BoundedDM` 需要外部执行器能在给定卡秒内完成或确认取消，违背上界即记录失败。可用 `captured_bundle` 和 `CapturedPath` 复核同一路径，改批次需要新的计量。开发重放和模拟后端测试均不能替代实机验证。

查询内校准的 Poisson 抽样若超过预算设定的样本量，会再均匀抽取一次。拟合权重使用两阶段概率的乘积，轨迹分开保留第一阶段、计划样本与实际拟合分母。对未响应样本的修正依赖层内可交换性，若失败概率与判别结果相关，校准仍可能偏差。`global_shift` 与 `linear_logit` 先用其他桶估计传入先验，再用当前桶的观测更新一次。
