# DeciProbe · 跨契约与跨模型池对照

[冻结条件](PROTOCOL.md) · [C 的比较清单](C.md) · [统一入口与适用边界](../../system/optimizer/README.md) · [开发集结果](../../docs/experiments/unified/RESULTS.md)

本目录只运行 CPU 回放。使用已经看过的 27 个谓词，检验同一物理条件下契约如何改变模型选择、强基线何时能保留、扩展程序何时值得执行。A 的测试集包络刻画有限库能提供的机会。B 是带条件反馈的完整程序选择器。C 检验依靠授权统计和已付回执能兑现多少机会。所有比较都区分 9B 参考、外部金标和硬件 v2 的模拟费用。

还可以看 [模型分化与换挡的充要条件](../../docs/experiments/unified/MODEL_CHOICE.md) 和 [事后附加比较的范围](MODEL_PROTOCOL.md)。该比较在 A–C 完成后单独锁定，保留所有原比较。

## 代码版本和复现

[当时的结果与表格](../../docs/experiments/unified/README.md)对应 2026-12-25 的开发树。原始协议中的 V3 是当时的实现名称。整理后模块路径和源码摘要已经改变。下列命令仅适用于新目录及新输出。精确复核旧锁请[恢复原树](../../archive/README.md)，在副本中按原始版本的说明操作。新旧锁不混用。A 和 C 的独立核查逐项匹配迁移后的源码清单。A 的 `--output` 省略时写入本次运行下的 `audit.json`，已有文件不会覆盖。

以下为完整实验流程，当前仓库的单元回归与汇总表检查均不需要运行这些命令。

从项目根目录运行。需要项目锁定环境、Main4 便携包和对应的 A800 v2 价表。使用 [protocol.py](protocol.py) 中的本地路径。缺文件、摘要不符、档位或候选身份改变应终止。不会为缺失项触发任何推理。输出目录均须新建，脚本不覆盖已完成产物。示例使用 8 个独立工作进程，进程数不改变决策。

~~~bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
A=runs/v3-unified-A-fresh
C=runs/v3-unified-C-fresh
R=runs/v3-unified-report-fresh
D=runs/v3-unified-diagnostics-fresh
T=runs/v3-unified-routing-fresh

uv run --locked python -m experiments.unified.surfaces --out "$A" --jobs 8
uv run --locked python -m experiments.unified.audit_surfaces --run "$A" --output "$A/audit.json"
uv run --locked python -m experiments.unified.explore "$A" "$A/explore.html"

uv run --locked python -m experiments.unified.competition cal --out "$C" --jobs 8
uv run --locked python -m experiments.unified.competition plan --out "$C" --jobs 8
uv run --locked python -m experiments.unified.audit_competition --phase plan --run "$C" --out "$C/plan-audit.json" --jobs 8
uv run --locked python -m experiments.unified.competition test --out "$C" --jobs 8
uv run --locked python -m experiments.unified.audit_competition --phase test --run "$C" --out "$C/audit.json" --jobs 8
uv run --locked python -m experiments.unified.results "$C" "$R" --jobs 8
uv run --locked python -m experiments.unified.dashboard "$R" "$R/dashboard.html"
uv run --locked python -m experiments.unified.attribution "$A" "$C" "$D" --jobs 8
uv run --locked python -m experiments.unified.routing_audit "$C" "$T"
~~~

只在相同清单、代码、Git 版本和上游锁下续跑。C 的 cal 阶段用 --resume，plan 和 test 自动检查已完成格并保留中断轨迹。清单含代码文件摘要和基础提交。运行时间写入报告，因此重跑的文件摘要无需相同。核对时应比较输入、预算、注册菜单、预选、付费轨迹、返回与评分。保留首个失败的错误日志和路径，排除错误后另用新目录。

### 可选的模型分化诊断

需要上面的 A 和 R。第一条命令只根据已授权 cal 选择。第二条只对锁定的选择读取开发集回执，第三条独立复算，最后一条生成对照表及离线交互图。不得把新对手的事后分析写回 A 或 C。

~~~bash
M=runs/v3-unified-model-choice-fresh
V=runs/v3-unified-model-report-fresh
uv run --locked python -m experiments.unified.model_choice cal "$A" "$M" --jobs 8
uv run --locked python -m experiments.unified.model_choice test "$A" "$M" --jobs 8
uv run --locked python -m experiments.unified.audit_model_choice "$M" "$M/audit.json" --jobs 8
uv run --locked python -m experiments.unified.model_report "$M" "$R" "$V"
~~~

M 的 cal.csv 每行给出某任务、契约、排序、规则和档位安排下合格的最优停止上限。utility、bill、read、supply 为五个种子的总和，target 为每个种子共同的可满足阳性数，bill 单位为纳秒。pairs.csv 比较所有模型对，pool 等于 0123 的行取所有两档方案中的冠军。vs_pool 表示与本池最佳单档比较，vs_four 表示与全部四个单档的最佳者比较。档位串保留前导零。selection.json 为冻结选择，test.csv 为逐种子实绩，side 等于 both 时同一选择只执行一次。V 的 comparison.csv 按种子平均，费用为卡秒，availability 与 correction 之和是参考效用差。c_vs_selected 的左侧是原 C 预选，base_only 表示只有附加选择过线。

## 如何阅读产物

| 文件 | 单位 | 内容 |
|---|---|---|
| A 的 cal.csv 与 test.csv | 题 × 契约 × 帽 × 程序 | 固定档与交替分配，实际费用、直接判断数、两套效用、过线种子数 |
| A 的 selection.json | 题 × 契约 × 帽 × 池 | 测试开始前选定的程序 |
| A 的 pools.csv 与 frontiers.csv | 同上，后者含各不被支配点 | 预选、同池事后最优与全档事后最优，前沿用参考效用与卡秒 |
| C 的 cal/ | 来源 × 情境 × 池 | 各程序逐种子全路径、未预留原因与统计估计。未使用金标 |
| C 的 plan/ | 题 × 情境 × 池 | 公开输入摘要、授权来源、注册与排除、资格、预留、主比较与诊断清单 |
| C 的 test/ | 题 × 情境 × 池 | 独立开账的每条已锁定路径和冻结评分 |
| C 的 *.jsonl.gz | 一行一条路径 | 波为 [原语, 档位, 用途, 局部索引, 实费纳秒, 后续预留纳秒]，另含路由事件与冻结输出索引 |
| 报告 cells.csv | 756 格 | 主比较、未决与达标情况、费用、实际请求一致性、同一冻结结果的参考与金标 |
| 报告 arms.csv | 实际执行的程序 | 校准预测、实绩、触发、档位、分组、调优、停止、单策略执行 CPU 与墙钟 |
| 报告 controls.csv | 双方均获准的诊断对照 | 同一契约内对比不同合法程序，不产生新的在线决策 |
| 报告 pools.csv | 题 × 情境 × 双档池 | 四档实际选择减双档实际选择。费用负差代表四档省费。只有一边过线时单列 |
| 报告 summary.csv | 情境 × 池 × 汇总方式 | 按题或按来源等权，另报去除 BioDEX。胜负仍是题数 |
| 诊断 loss.csv | 有质量线的预选程序 × 种子 | 按最终证据拆分配对损失，给出相容参考补全的最坏值。双方同程序只计一条 |
| 诊断 witnesses.csv | 有质量线的格子 | 同池、同帽、同质量线下 A 有多少程序实际过线。programs 仅供事后解释 |
| 诊断 checks.json | 全部重合静态路径 | 分情境给出 A 与 C 完全一致的条数及产物摘要 |
| 路由 routing.csv | 冷启动主策略 × 种子 | 只记新项扫描的档位和同分排序顺序，停止时检查余额是否还能买至少一个新批次 |
| 路由 checks.json | 全部冷启动主路径 | 测试锁、路径数和产物摘要 |

[routing_audit.py](routing_audit.py) 在锁定的公开菜单上，只检查冷启动无名额上限的路径。逐档逐宽求新项中最便宜的 w 项的总价，再取所有批次的最小值。余额不小于该值等价于存在能买下的一批新项。它不证明继续扫描有正收益。方向变更只计算带入实际新项派发的排序规则。该规则参与同分排序，不能据此断言某个具体候选一定因它入选。

[attribution.py](attribution.py) 只读取已经封存的轨迹。它对齐同一前缀执行、同一排序与相同停规的程序，逐种子检查预算、已付费用、返回身份和两套评分。A 中的逐项全覆盖也是 C 逻辑全覆盖的合法见证。失约分析以整题所有未核验参考位可自由变化为前提，最坏损失仅适用无名额上限、参考档已读项按原判定保留的情况。诊断不重派请求或回写选择。

名额正例基数为可满足的数目 M，有 K 时取 min(M, K)。令其为 H，四类误报权重以协议为准，效用为 2TP − FP 权重 × FP − H。负效用允许出现。U* 栏表示除以 H 的效用，H = 0 时保留原值并跳过归一化。外部召回按全域 M 计。质量容限比较总的参考配对损失。主表双方达标后才计胜负。节费率按同一题基线费用为分母，零费用不强行定义比率。

程序名字尾部的 0、1、2、3 表示 0.8B、2B、4B、9B。Stripe 两位数字为共同队列奇偶位的档位，Capped 的箭头表示条件升级。Mixed 的 group 表示可考虑分组，程序是否真的使用了组要查 S1/S2 次数。Adaptive/value 只给购买资格，实际调优次数查看 anchor。一次提出新方向并不等于实际改换下一次扫描。报告把方向建议、实派新项换档、升级、核验分开记录。

## 独立核验

[check_path.py](check_path.py) 在每条轨迹冻结后核对物理执行。[audit_surfaces.py](audit_surfaces.py) 和 [audit_competition.py](audit_competition.py) 独立复算前沿、锁和评分。C 的汇总还逐路径调用 [离线评分器](../../eval/scoring.py)比较两套口径。独立核验不证明估计假设正确，不把校准上界当成实机资源保证。新增单元与合成测试在[当前测试目录](../../tests/optimizer/)。
