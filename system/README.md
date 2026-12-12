# CPU 重放原型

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
