# DeciProbe 理论证明工作区

**第七轮 T143–T169 · 何时值得改计划** [理论总览](deciprobe-theory-20261223/round7/README.md) · [V3 设计抉择](deciprobe-theory-20261223/round7/V3.md) · [逐机制验收](deciprobe-theory-20261223/round7/mechanisms.md) · [参数与接口](deciprobe-theory-20261223/round7/parameters.md) · [四档分化与路径](deciprobe-theory-20261223/round7/grounding/README.md) · [复算入口](deciprobe-theory-20261223/round7/verification.md)

**第六轮 T124–T142 · DM 条件下的物理计划选择** [系统结构与三张表](deciprobe-theory-20261223/round6/README.md) · [运行一条查询](deciprobe-theory-20261223/round6/run.md) · [进度](deciprobe-theory-20261223/round6/GOAL.md) · [真实资料与核验](deciprobe-theory-20261223/round6/verification.md) · [27 题可用统计](deciprobe-theory-20261223/round6/theory/support.md) · [证明索引](deciprobe-theory-20261223/round6/theory/core.md)

**第五轮 T95–T123 · 可执行的 CPU 研究系统** [从校准信息到执行冻结](deciprobe-theory-20261223/round5/decision-guide.md) · [运行入口](deciprobe-theory-20261223/round5/run.md) · [系统结构与三张总表](deciprobe-theory-20261223/round5/README.md) · [目标与进度](deciprobe-theory-20261223/round5/GOAL.md) · [门控与算法归属](deciprobe-theory-20261223/round5/mechanisms.md) · [验收示例](deciprobe-theory-20261223/round5/acceptance/README.md)

[第四轮 T65–T94 总览](deciprobe-theory-20261223/round4/README.md) · [可运行的选择器](deciprobe-theory-20261223/round4/optimizer.md) · [机制适用条件](deciprobe-theory-20261223/round4/applicability.md) · [选择所需的最少信息](deciprobe-theory-20261223/round4/decision-rank.md)

[查询契约与 27 个谓词的对应关系](deciprobe-theory-20261223/query-contracts.md) 汇总六类场景、成对比较及预算和质量的优先级。

这里是 `DeciProbe/tmps/` 中的独立本地 Git 仓库。首个版本保存 T0–T37、原始任务书、经验简报和核对记录。已完成[第二轮 T38–T54](deciprobe-theory-20261223/round2/summary.md) 和[第三轮 T55–T64](deciprobe-theory-20261223/round3/README.md)。[第四轮目标](deciprobe-theory-20261223/round4/GOAL.md) 由查询契约与实际能力构造物理计划空间。有限条件下能自动求解的部分和需要补充统计、偏好或执行保证的部分均给出判据。

## 接手顺序

第七轮是当前理论入口。先读 [V3 设计抉择](deciprobe-theory-20261223/round7/V3.md)，再用以下命令从独立仓根目录验证证明，生成可在本地打开的交互页。默认只需 Python 标准库，附带的聚合表无需访问主仓。

```bash
(cd deciprobe-theory-20261223 && python3 -B round7/verify.py)
(cd deciprobe-theory-20261223 && python3 -B -m round7.grounding.explorer --html > ../deciprobe-theory-round7.html)
```

第六轮仍是通用 CPU 研究宿主。它与主仓 `e8b72c1` 的执行接口和 Main4 模板配套，使用主仓的 Python 环境。可先从 DeciProbe 根目录运行一条合成查询，无须 GPU 或外部数据。

```bash
export PYTHONPATH="$PWD/tmps/deciprobe-theory-20261223:$PWD"
.venv/bin/python -B -m round6 demo route --trace | .venv/bin/python -B -m round6 check
```

前五轮的证明、独立校核和交接入口保留如下。

1. 第五轮先读[系统使用说明](deciprobe-theory-20261223/round5/decision-guide.md)和[接口约定](deciprobe-theory-20261223/round5/interfaces.md)。进入 `deciprobe-theory-20261223/round5/` 执行 `python3 -B -m acceptance.round_trip`，查看同一校准汇总下的条件派发、实际结算和冻结。用 `python3 -B verify.py --all` 复算 58 组第五轮和 59 组前四轮的独立 CPU 检查。
2. 对照[第四轮结论](deciprobe-theory-20261223/round4/README.md)和[旧定理适用性复核](deciprobe-theory-20261223/round4/inheritance.md)。在本仓库根目录运行 `python3 -B deciprobe-theory-20261223/round4/verify.py --all` 可复算第四轮及前三轮的独立检查。
3. 读[证明汇总 §五](deciprobe-theory-20261223/proof-status.md)和[核对表 §3](deciprobe-theory-20261223/proof-audit.md)，先复核五候选例子。T0–T37 包含定义、反例、特例和综合结论，引用时以核对表的适用条件为准。
4. 读[经验简报](deciprobe-theory-20261223/theory-grounding-brief.md)最新版本，特别是约简成本、误关、批量和核验条件。比较工作树与基准版本时保留用户正在修改的内容。
5. 按需查阅原证明。[第二轮任务](GOAL.md) 聚焦单组择时，[第三轮目标](deciprobe-theory-20261223/round3/GOAL.md) 检验哪些初始条件足以自行选择策略。

| 原材料 | 主要用途 |
|---|---|
| [T0–T10](deciprobe-theory-20261223/proofs.md) · [T11–T18](deciprobe-theory-20261223/selection-theory.md) | 效用、分支成本、最优递推、可识别性和统计误差 |
| [T19–T27](deciprobe-theory-20261223/coverage-and-utility.md) · [T28–T31](deciprobe-theory-20261223/unified-model.zh.md) | 覆盖、硬资源、可执行策略、计数压缩 |
| [T32](deciprobe-theory-20261223/scan-or-verify.md) · [T33–T37](deciprobe-theory-20261223/contract-synthesis.md) | 直扫与复核、参考迁移、偏好区间、基线保证 |
| [原任务书](appendix/DeciProbe-proof-brief.md) · [早期小例](appendix/deciprobe_exact.py) · [第一轮复算](deciprobe-theory-20261223/round1-checks.md) | 推导背景、可复核 CPU 小例及对应日志 |
| [实现核对](deciprobe-theory-20261223/implementation-map.md) · [机制取舍](deciprobe-theory-20261223/decisions.md) | 旧工作树与历史回放。`checks.py` 依赖旧环境和轨迹，不能在独立仓库中直接复现 |

## 版本与边界

- 2026-12-23 整理，关联 DeciProbe 主项目版本 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`。原稿中指向 `../../paper/`、`../../docs/`、`../../system/` 的链接需要主项目。简报的旧机器绝对路径可按项目内相对路径查找，缺失时标为待核对。
- 初始简报 SHA-256 为 `f25be19b6b4b7a5393350e56e7bd2758500dbe3579fe2a32b0ca14d840636837`，末节为 §10.5。后续若有新增表格，应记录实际使用的版本与口径。
- 主项目忽略 `tmps/`，单独检出主项目不会带上这里的证明。其他 agent 可以共用此目录。第七轮交付文件 `deciprobe-theory-round7.bundle` 包含本仓库主分支，不含外部数据、环境或生产代码。在目标 `tmps/` 尚不存在的新工作区运行 `git clone -b main deciprobe-theory-round7.bundle tmps`。归档不进入自身的 Git 历史，后续修改不会自动同步。历史文件 `deciprobe-theory-round6.bundle` 截至第六轮，`deciprobe-theory-round5.bundle` 截至第五轮，`deciprobe-theory-t94.bundle` 截至第四轮，`deciprobe-theory-baseline.bundle` 只包含首个提交。
- 从 DeciProbe 根目录运行下列只读命令。若当前已在 `tmps/`，去掉 `-C tmps`。本轮用户已授权在本仓库编写代码和本地提交。使用英文提交说明，不推送。

```bash
git -C tmps status --short --branch --untracked-files=all
git -C tmps log --oneline -5
git -C tmps diff HEAD -- deciprobe-theory-20261223/theory-grounding-brief.md
```
