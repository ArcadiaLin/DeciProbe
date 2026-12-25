# Semantic physical execution cost lab

当前目标是比较执行方式、建立可检验的资源模型并推导选择算法。不是端到端查询优化系统，也不以基数准确率替代连接结果质量。开发与验证查询在 `config/pilot-v1.json` 中于调用前固定；所有结果属于探索性证据。

```bash
uv sync --project experiments/e03-physical-cost
cd experiments/e03-physical-cost
.venv/bin/python -m unittest -v
.venv/bin/python semceb_pilot.py prepare --output ../../runs/physical-cost/pilot-v1-development
.venv/bin/python semceb_pilot.py run --output ../../runs/physical-cost/pilot-v1-development
.venv/bin/python analyze.py ../../runs/physical-cost/pilot-v1-development
# 独立任务验证：先 prepare；分析时使用开发轮冻结的预测器。
.venv/bin/python semceb_pilot.py prepare --split validation --output ../../runs/physical-cost/pilot-v1-validation
.venv/bin/python semceb_pilot.py run --output ../../runs/physical-cost/pilot-v1-validation
.venv/bin/python analyze.py ../../runs/physical-cost/pilot-v1-validation --training ../../runs/physical-cost/pilot-v1-development
```

根 `.env` 的已知 Gemini 配置键由客户端读取，不进入输出。每轮有独立环境锁、输入文本、输入表校验和、标签参照快照、完整请求计划、源码哈希、Git revision、请求意图与原始响应。`prepare` 拒绝覆盖，`run` 核验源码及计划并支持续跑。失败尝试同样保留，自动重试为零；中断的未决网络尝试需要显式核对，不能当作未调用重发。

比较相同逻辑任务的逐项 noul、共享左／右输入的 fan-out noul、完整真假配置 choice，以及全块共享输入。逐项与 fan-out 的 input 及每道 question 保持一致，便于隔离打包效果。跨布局比较则同时改变字段位置；报告必须区分两者。Choice 覆盖所有 2^k 配置，通过边缘化恢复各任务分数；这只保证编码可恢复，不保证模型预测等价。k=4 为 16 个配置，不是 4 个互斥候选。

每次真实重复绕过客户端结果缓存；单独的 cache replay 不发 HTTP，不把历史推理 Token 和耗时当作本轮成本。服务端缓存不可控，因此不称为冷缓存实验。字段缺失表示未知，不填零；实际单价和计费规则未确认前 USD=null。相同 usage 不一定说明实际底层计算相同。

资源预测器是可解释的四特征非负线性模型，使用共享 input 字符数、questions JSON 字符数、question 数及常数项预测服务报告的输入 Token。预测器不解释为真实 Tokenizer、费用或质量模型。先检查按查询留出误差，再在独立查询上验证。

`partition_dp` 是有序判定项上的带整数风险预算最短路：在有限候选动作、固定顺序、固定缓存状态、成本与风险可加的条件下精确。风险预算的统计有效性由外部提供；算法本身不产生质量保证。分析中的 measured-cost oracle 使用事后已知成本、无质量约束，只是受限动作空间中的诊断下界。测试以穷举验证其最优性，并验证完整 Choice 编码的可恢复性和非法响应拒绝。

`star_planner.py` 进一步把“开启左右共享调用、将每条必需边分给其中一端”的可加成本问题化为一次 s-t 最小割。开启成本、方向相关的分支成本允许不同；仅适用于单星形容量足够、固定输入布局且没有缓存交互的情况。150 个随机小图逐一穷举全部方向验证结果。它不保证模型预测、质量或全局矩形覆盖最优。

后续的机制与算法验证命令：

```bash
# 失败记录保留；显式补测每个缺失 live observation 一次。
.venv/bin/python recover.py ../../runs/physical-cost/pilot-v1-development
.venv/bin/python structural.py ../../runs/physical-cost/pilot-v1-development
.venv/bin/python structural.py ../../runs/physical-cost/pilot-v1-validation
# 新目录，拒绝覆盖。以下成本模型检查与前瞻选择有不同证据地位。
.venv/bin/python probe_joint_scaling.py ../../runs/physical-cost/pilot-v1-development ../../runs/physical-cost/joint-crossover-v1
.venv/bin/python verify_star_plan.py ../../runs/physical-cost/pilot-v1-development ../../runs/physical-cost/mincut-verification-v1
.venv/bin/python predict_star_plan.py ../../runs/physical-cost/pilot-v1-development ../../runs/physical-cost/pilot-v1-validation ../../runs/physical-cost/predicted-mincut-v1
.venv/bin/python verify_overhead.py ../../runs/physical-cost/pilot-v1-validation ../../runs/physical-cost/overhead-confirmation-v1
.venv/bin/python summarize.py ../../runs/physical-cost
```

`structural.py` 用双问题观测反推共享成本，并测试四问题的可加性；不把这些有成本的标定当作免费。`verify_star_plan.py` 核验按已测组件求出的模型最优计划，属于事后机制验证。`predict_star_plan.py` 只读取开发轮系数和验证输入，不读验证响应或标签；运行前保存计划再请求，属于跨查询的前瞻成本选择。两者均不提供质量保证。

`verify_overhead.py` 先冻结开发轮事后发现的模板开销公式，再在独立查询的 k=3/5/7 上测试；不修改第一版输入量预测器。最新机制、数值结果与边界集中写在[讨论文档](../../../discussions/semantic-join-physical-optimization-design.md) §7.5–7.8。

公开[模型定价](https://aistudio.google.com/docs/models/gemini-decision-1#pricing)已于 2026-11-29 核对：付费标准价为每百万输入 Token 0.10 美元，输出零 Token。`summarize.py` 单列该标价情境下已知用量的美元估算，实际支付仍为 null；失败用量未知的部分不默认免费。来源快照、URL 与哈希保存在开发轮产物。多个独立探测轮可有短时重叠，不把累计单请求耗时当成总墙钟时间，也不据此主张延迟优势。

外部来源：SemCEB <https://github.com/utndatasystems/SemCEB>，本轮实际 commit 记录于 manifest。E2 渲染与标签协议来自 `../e02-semceb-oracle/`，没有改动或向正在打标的服务追加负载。
