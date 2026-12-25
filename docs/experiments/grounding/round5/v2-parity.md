# T95 的 V2 逐波对照

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

合成夹具（`round5/acceptance/v2_parity.py`） 分别运行 第五轮执行器（`round5/engine/running.py`） 和主仓库 `system/v2/controller.py` 的 `Engine.run`。V2 使用真实的策略、门控、证据库、准入索引和账本。两端共用同一份公开请求定义，各自决定派发，后端只返回这波已发键的合成读出。V2 的 `ReplayBundle.observations` 为空。核对有序请求键、回执与失败、每波和累计费用、返回集增删、冻结结果的顺序及停止原因。组分支由新执行器实际欠下的核验位置反推，另核对被关成员。

## 一致范围

- 两档分别收费 1、2，执行预算 24，固定批价。低档沿用单位 Platt，高档为参考，分数恰为 $1/2$ 判阳。命中得 1，误报扣 1，漏报扣 0，允许零收益项入选。无额外覆盖、调优、动态校准和尾部加价。低档分数取能在 V2 此映射下精确回到原值的二进制分数。
- 固定与级联（`round5/engine/plans.py`） 对照 `system/v2/policies.py` 的 `FixedTierPolicy` 和 `BandCascadePolicy`。六项、固定低档或高档、串行或交错升级，分别取输入序、种子 31 的随机序、模拟 BM25 降序，批宽 1、2、3，名额 1、2 或无限。全部直查键可派发。置信带 $[1/4,3/4)$ 为两端共同给定。含端点、同分、低档失败和升级失败。交错策略在输入序、宽 2、名额 1 时第 4 波同时升级 d 和初查 e，不能拿 e 的本波读出提前改序。
- `StaticReductionPolicy` 只对照一个反序双成员新组、无限名额、波宽 2、同档直查保证有效的情形。S1 在 $1/2$ 开组。S2 的 none 须严格超过 $1/2$ 才关闭，单项获胜且与 none 合计达到 $3/4$ 则只核验该项。六例依次为 none、none 并列且恰等阈值、第一和第二位置获胜且恰达合计阈值、multi、读出失败。两种门失败都必须付费并全验。

- 再用 `v2_queue` 对照 216 个边界组合。四种逐项策略、输入序、波宽 1–3，名额 0、1 或无限，预算 0、1、3、6、9、13。原控制器在零名额时立即停，超款时逐次裁掉队尾并按剩余批宽重报。直接运行不带这个适配器的串行升级，零名额、宽 2、余额 24 时仍会花 14。接入后原行为和费用逐波对齐。若另外要求逐项覆盖，零名额即停可能被契约拒绝。

## 三处不能直接替换

| 合成变化 | V2 | 未接队列适配的第五轮严格执行 |
|---|---|---|
| 固定低档，宽 2，余额 1 | 裁成一次直查 | 整波拒绝，未付费 |
| S1 失败，宽 1，余额 3 | 核验不占普通请求名额，第二波验两项 | 物理上限含核验，共三波 |
| S1 失败，宽 2，余额 2 | `lock_min` 允许先发，最后一项未履约 | 展开可能欠两项，派发前拒绝 |

差异来自 V2 的 `controller.py` 中 `_plan_wave`、`_followup_amount`、`_apply_group` 和第五轮的 整波报价与清债证明（`round5/engine/guards.py`）。第一行已通过逐项队列适配。后两行保留原语义差异，不能把强制清债语义记作原有基线。对照未覆盖缺键、重叠组、多组混波、分区或先探后冻结，也不能外推到真实硬件。

## 复算

主仓库版本 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`，Python 3.12.14。在主仓库根目录执行。只克隆 `tmps` 缺少 V2 源码与依赖，不能单独执行这项交叉核对。

```bash
.venv/bin/python -B tmps/deciprobe-theory-20261223/round5/acceptance/v2_parity.py
```

```text
pointwise 108 runs 472 waves
S1 closed open open
S2 close expand one one expand expand
zero quota and tail prices 216
cap=1 fixed: V2 trimmed to one, strict refused entire wave
w=1 failed gate: V2 waves 1+2, strict waves 1+1+1
cap=2 failed gate: V2 unfulfilled=1, strict refused before dispatch
```
