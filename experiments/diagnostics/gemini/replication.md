# 如何复核

在 DeciProbe 项目根目录操作。下列命令不调用云端、不读取密钥、不启动 GPU，不写入主仓代码。需要本机已有 Main4 开发数据、A 回放结果、v2 硬件曲面和本次新增回执。源码和汇总表保存在 tmps/v3-gemini，原始候选和逐项回执只保存在本机的 runs 目录。

## 直接核验

~~~bash
export PYTHONPATH=.:tmps/v3-gemini
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" USE_TORCH=0 USE_TF=0 HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
uv run --locked python -m pytest -q -p no:cacheprovider tmps/v3-gemini/test_pilot.py
uv run --locked ruff check --no-respect-gitignore tmps/v3-gemini/*.py
uv run --locked ruff format --no-respect-gitignore --check tmps/v3-gemini/*.py
uv run --locked python tmps/v3-gemini/audit.py
uv run --locked python tmps/v3-gemini/replay.py
~~~

audit.py 不导入本次拟合、选策、评分、回放或适配器代码。它从 Parquet 重建键对齐、排序与阈值，检查拟合的一阶最优性、选策估值、返回集、金标及旧参考效用。check_base.py 另对原始 Step A 的 2,640 条单档路径检查切分、价格和返回哈希。集合级与逐项收益还由 transfer.py 再做差分对账。

replay.py 在临时目录只复制必需输入，重建公开队列、提取配对教师、冻结选择、冻结返回集和重算表格，逐字节核对现有锁、结果、主表、附录和事后诊断。早期版本会把生成的附录也链接到临时目录，无法独立验证附录本身。最终核对已取消所有链接，分别在全新目录重跑真实回执与负对照。可加 --cached-queues 复用已核验的排批。以下负对照替换为本地 9B 和 4B 的教师副本，使用合成的评估目标。与 9B 相同的教师必须选出完全相同的程序。

~~~bash
uv run --locked python tmps/v3-gemini/replay.py --negative-control --cached-queues
~~~

## 输入与边界

- 构建时主仓 HEAD 为 920b145f25f22a801b1fe35970fca79a9ddff789。工作树有此前未提交的 V3 代码。仅记录 HEAD 无法重建该版本，输入身份和实际使用的源码摘要另存于 provenance.json。
- runs/main4/workload-a-v1 的 acquisition.yaml、inputs 和 snapshot 绑定 D2_famB_g5 的实际渲染。runs/main4/portable-a-v1/bundle 是四档逐项分数、候选与离线答案来源。运行原生 system.acquisition plan 的输入为本次运行下的 local.yaml，只请求 S0，结果见 local-plan.json。
- runs/calibration/hardware-cost-surface-v2 是本地模拟价格。runs/v3-unified-A-20261225-r1 是历史固定程序核对来源。选取相同批宽、预算和种子，未改老结果。
- runs/v3-gemini-teacher-20261225-a1/plan.json 和 index.json 定义校准键和已授权的请求，ledger.jsonl 记录预留、结算、耗时与响应指纹。原始传输内容只在私有运行目录内，未写入交付包。响应只保存结构化概率、可用的置信度、状态、计费、时延和哈希。服务端未固定可记录的检查点，重复付费访问无法保证与冻结回执相同。
- 采集脚本 collect.py 默认只读检查。付费分支与 CPU 重放完全隔离，且以固定清单、源文件哈希、首个有效响应及账本去重保护。复现时不要重新采集，不要删除旧账本。
- 冻结顺序为 cal 的 choices/lock.json，加上 three_tier.json，之后生成 returns/lock.json。scoring.py 和 transfer.py 只在返回冻结后读取金标。附加负对照早期复核的标签入口不一致，错误被逐项恒等式抓到，修复后全程使用合成评分并加了读取保护。问题仅在离线核对，在此之前已锁定合同、样本与估值方法。

## 表格入口

| 文件 | 核查内容 |
|---|---|
| [完整附录](appendix.md) | 主要均值、逐题变化、选档、样本量与局限 |
| [费用](data/fees.csv) · [来源与分区](data/inventory.csv) | 真实云调用、输入 token、持有预留、分区主键 |
| [直接判断](data/teachers.csv) · [模型错误交集](data/pairs.csv) | 仅共同 cal 锚点，直接准确率、纠错与引错、相关性 |
| [四档汇总](data/comparison.csv) · [逐题分解](data/change.csv) | 同量 matched、原始 catalog、全量教师 all9 三种视角 |
| [控制组](data/policies_summary.csv) · [逐题控制组](data/policies.csv) | 校准来源与估值来源相同的方案、原始 Catalog、只恢复 9B 排序、未校准读数 |
| [完整路由](data/routed.csv.gz) · [全部程序](data/fixed.csv.gz) | 包含交叉更换估值教师的结果。program 中 lexical 为词法降序，random 为固定的随机顺序，all 为独立全扫。末位 0 到 3 代表四个本地档位 |
| [同档全扫](data/student_summary.csv) · [逐题](data/student.csv) | 不改变扫描覆盖时的阈值与名额效应 |
| [三档汇总](data/narrow_summary.csv) · [逐题](data/narrow.csv) | 去除 9B 特征与执行，panel 为三维回归估值，sample 为样本直接估值 |
| [锚点敏感性](data/stability.csv) · [新增与移除](data/transfer.csv) · [概率误差](data/brier.csv) | 四组 64 点稳定性、集合差异、同档重标定误差 |

程序级和附录中的 u 为冻结后的外部金标效用，u_9 为同一输出在旧判据下的效用。两者按各自的全域阳性总数确定常数。mean、delta 与 net 是两套完整方案之差，单位随契约变化。upper 表示共享阈值事后诊断，best_route 表示给定映射时八个静态程序的事后最优值。都禁止在线读取。费用与收益不能跨单位求和。
