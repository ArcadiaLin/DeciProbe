# 第七轮复算和验收记录

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

总览（`round7/README.md`） · 交付标准（`round7/GOAL.md`） · V3 设计抉择（`round7/V3.md`） · 逐机制对照（`round7/mechanisms.md`） · 核验器（`round7/verify.py`）

2026-12-24，独立理论仓从 `5b09cec` 开始，主仓接口为 `e8b72c1b7bd56a7fcb6300a7a6888f657109b87e`。全部证明和合成例子在本地 CPU 运行。八组理论检查与两组冻结聚合检查可在独立仓运行。可选的三组分别对照交互页、Main4 小域路径和离散报价。核验范围为 T143–T169、两张 15 项机制表和它们与前轮接口的衔接。数值核对能发现反例及实现错误，一般性结论仍以各节证明为依据。

## 1　从独立仓复算

在 `tmps/deciprobe-theory-20261223/` 下，使用带标准库的 Python 3.11 或 3.12。不要关闭断言。无需模型、主仓、旧虚拟环境或网络。

```bash
python3 -B round7/verify.py
python3 -B -m round7.closure --budget 5 --limit 2 --risk worst --private-coins --reliability 3/4 --floor 115/256
python3 -B -m round7.grounding.explorer --html > ../deciprobe-theory-round7.html
```

第一条预期 `PASS 10 checks. Main4 not requested`。加 `--verbose` 打印子程序完整日志。第二条预期 `OPTIMAL_IN_T167`、命中期望 $115/256$、期望费 $197/48$、路径费上限 5。仅将预算改成 4 时得到 `INFEASIBLE_IN_T167`。使用 `--risk equal` 得到相同最优值，两方向对称性和私人随机化的条件见 T167（`round7/closure/README.md`）。第三条从[冻结聚合](estimates.md)生成自含 HTML。可选 `python3 -B round7/verify.py --node` 用本地 Node.js 对照 2,850 个页面决策及 75 组临界区间。交互页没有模型调用。

## 2　从匹配的主仓复算

需受信任的主仓和原 `runs/main4/portable-a-v1/bundle`，只复算开发范围。实用环境为项目 Python 3.12.13、NumPy 2.5.5、PyArrow 26.0.1、pytest 9.2.0、Ruff 0.17.7、Node.js 24.11.1。以下从 DeciProbe 主目录运行。若使用归档的独立克隆，将 `T` 改为其 `deciprobe-theory-20261223` 绝对路径，保留 `--project-root` 指向匹配的主仓。

```bash
T="$PWD/tmps/deciprobe-theory-20261223"
.venv/bin/python -B "$T/round7/verify.py" --main4 --project-root "$PWD" --node --verbose
.venv/bin/ruff format --check --no-cache "$T/round7"
.venv/bin/ruff check --no-cache "$T/round7"
PYTHONPATH="$T:$PWD" .venv/bin/python -B -m pytest -q -p no:cacheprovider -W error "$T/round6/validation"
```

合并检查预期 `PASS 13 checks. Main4 verified`。第六轮回归单列，**846 项通过**。两轮都未接入正式服务。复算器将每组放在单独进程，设置 `PYTHONHASHSEED=0`、禁写字节码，限定时间，检查退出码、诊断输出及非空标准输出。无 `--main4` 时不挂主仓搜索路径。入口另验本轮本地文件链接、表格列数、代码及公式围栏、定理编号和机制编号。未核验远端链接可用性。

### 数据和结算分界

- [预先限定的抽取口径](scope.md) 登记于 `4cb3036`。冻结协议为 `D2_famB_g5`，9B 直接原分 $\ge 0.5$ 作参考。快照、A800 价表及完整聚合的 SHA-256 见[复算表](tables.md)。只用 `cal`，不向在线策略提供未付回执、测试答案或外部标签。
- 每个谓词原序前 32 个校准身份的真实请求长度，配冻结目录的分档增量，计算 $27\times3\times5=405$ 个首判格。收益为模型估计，费用为模拟报价。独立仓只提供[必要聚合](estimates.md)，主仓模式逐项比对聚合和复算表。
- 五个小域各八个原组。面板共 720 笔，30,622,485,251 模拟卡纳秒。条件回退的比较从已购面板重构。五次原生 R6 查询独立开账，87 笔、17 波、1,926,116,942 模拟卡纳秒，四次空返。二者隔离，均不构成强基线胜负比较。
- [追加的静态整波口径](prices/scope.md) 登记于 `9dc4e52`，只使用可见长度与目录。每题八波，预算取两张指定账单中点。以两半清单独立核对[整数菜单结果](prices/tables.md)。均价分解和取整压力检查是事后诊断，不增加回执。
- [同价复核](contrast.md)是见到配对结果后的补充。把目录估值、同面板价格、同面板判别分开替换，在本地核查 15 格、60 个价格门槛。另用临时本地 Chrome 页面做 20 个操作断言，含零阳性、切换两种来源、三处临界点两侧和恢复原价。页面自动化算术对照可用 `--node` 重做。
- 所有卡纳秒均属模拟账。测量误差、稳态与尾批价格、分布迁移、失败上界仍需重验。没有新 GPU 调用、全量消融、正式实验或实机收益结论。

## 3　主要独立对照

| 程序 | 核对方法与覆盖 |
|---|---|
| T143–T146（`round7/complexity/verify.py`） | 3,344 个显式实例，530 张图、1,590 次名额反演，2,100 次前沿估值。对照未压缩历史与端点世界，另测星形、匹配、完整块和有限宽度 |
| T147–T150（`round7/statistics/verify.py`） | 测量多面体顶点、4,096 个付一键比较、1,216 个筛查最优值、485,376 个有序回执路径见证。保留 69 与 70、80 仍不够的精度边界 |
| T151–T154（`round7/baseline/verify.py`） | 独立块和分数放松，35,840 组前缀容量，2,187 个参考级联例，768 个达标费用前缀。另查 20,000 个块只访问 64 个的上界 |
| T155–T158（`round7/control/verify.py`） | 450 个反馈树问题，仿射与一般收益各 1,320 个程序库，3,200 个规划选项。保留深度 4 上界 15、可达 14 的反例 |
| T159–T162（`round7/guarantees/verify.py`） | 逐历史恒等式、840 个运输比较、8,928 个核与路线组合、34,336 个质量角点、11,520 个中断集合 |
| T163–T164（`round7/grounding/verify.py`） | 在全部转折点和相邻区间复核容限选择及污染式，重建已购面板，独立核对每波实扣。页面另用 JS 对照（`round7/grounding/check_page.py`） |
| T165–T166（`round7/prices/verify.py`） | 383 个可行与 117 个不可行整数问题，65 个势函数实例、3,320 个可行波。覆盖一次性迭代输入和不重新核证就改价的错误 |
| T167（`round7/closure/verify.py`） | 原始回执递推不依赖短程序。36 组完整前沿、717 条质量线、19,584 条付费路径。另逐个潜在世界比较事前混合与首败才抛币的全部路径分布，复核方向信号失准和 17 个显式混合律 |
| T168–T169（`round7/individual/verify.py`） | 不压缩身份的反馈递推对照类型表及上界。818 组费用和区间，955 次最低费交换，2,268 个子集阈值，784 个双上限差距，66 个紧比例 |

## 4　标准输出摘要

以下为项目 Python 3.12.13 运行各组时的标准输出行数与 SHA-256，按 UTF-8、LF 换行，包含末尾换行。它们用于追踪这次复算。跨版本文本格式变化时先对照 `--verbose` 和断言，不能仅凭摘要宣称数学正确。独立模式跳过末两项，缺省不运行 `grounding.check_page`。

```text
complexity                12 lines  64f8d1551b27151b397c444afa37994b99bd3a213f3862ddf5376d77c8c5f6d3
statistics                15 lines  963932fe88aa05a583a6180819721ec8af46c13b373f033dc9600ac389acf9ba
baseline                  17 lines  bdb321076ec8708c648cb7bb7855243cc9d2f23f7ef41a2c07914bda688aff31
control                    3 lines  3e42051dd471ac11bed134b00632a3c7a3f49060b2a5ba65fa7ca84897ed2ec5
guarantees                 5 lines  0464d1bcb92f7327d9d5cde0d3022aeb742a81cdb66b1a15be144cd82a4c5151
prices.verify              3 lines  97e28a5166089255d96410e0e4da12b055fb49024c88ac85ca6c4a9de0e9f8fb
closure.verify             3 lines  506dbf1505ffe35565fb43d2f73d04fc30cdd819cf158a105d5d05e15277cc8a
individual.verify          3 lines  eeba05e8e7c0c56d6d107ff84a7d126c6e3d77aa7f4647323998bf0cba87db13
grounding.explorer         1 lines  8c89fc83daa0622e36f34df9020cdd468e404f77b60c1e5e826ac5d1b77bdbfe
grounding.contrast         1 lines  4caba4cd0231b2adfc08372853ef2323bfe43b6b814274ca912ac9408bf7b321
grounding.check_page       1 lines  18854083c6f3da062960b6466bb77340352825375508d533bad175d59dc1f2e3
grounding.verify           1 lines  283c1bf3f67d965218b4fe18ff6aa5b3c2db4d3c69dcbba10ea905f794f6f716
prices.curves              1 lines  28506ddb80515b7a5335a7b918f3d53a2bf44c9036fab4d8975016ee3e9fa558
```
