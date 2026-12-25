# Main4 的局部物理请求

[适配器](portable.py)把授权的 `cal` 小域投影成原生 V2 类型。运行端持有整个 `CalSlice`，策略侧可见 `bundle`、`catalog`、`bucket_specs` 与 `surface`。`bundle.observations` 始终为空。只有执行端在预留后才调用 `backend.execute(actions)`。与第五轮 [T99](../../round5/06-runtime/portable.md) 相同，这一边界依赖受信任的控制器和不可变数据包，不能防御任意 Python 代码。

## 固定资料及预检

主仓版本为 `e8b72c1`，使用 `runs/main4/portable-a-v1/bundle` 完整包及同版本 `system/hardware_cost.py`。只需查估值时可单独调用 `load_catalog(task)` 和 `load_surface()`，不打开逐项或分组表。

| 检查 | 约束 |
|---|---|
| 身份 | 完整包校验清单、版本、快照清单、四档模型身份、判定协议、Catalog 和价表文件逐一核对。参考固定为 `tdec_9b`、`D2_famB_g5`、原分数 ≥ 0.5。Catalog 来源限相同任务的 `cal`，仅用模型判断 |
| 公开范围 | `first_cids(task, n)` 取原序前 n 个有效切分身份。`first_group(task, k)` 取原序首个具有观察资格且实长为 k 的免费单桶组，返回 `gid, cids`。这两步不看分数。调用方也可直接给定有序的局部编号 |
| 小域 | `open_cal(task, cids, gids=())` 最多登记 64 项和 32 个不同组。为每项登记四档 S0，为指定组登记四档 S1 与 S2。组长 4 或 8，接受原有合法尾组。跨域、缺行、单例、重复、非法共享侧、付费组、零长度和超窗拒收 |
| 访问路径 | `Candidate.candidate_id` 为原始候选字符串，按入参 cids 排列。免费特征限 `bm25`、`keyword_overlap`、`total_char_len`、`constraint_cnt`、`tfidf_cos` 的可用值。冻结目录可带离线特征切点，公开 `bucket_specs` 只交付免费特征。此投影不注册 BGE 采购、BGE 值或派生组 |
| 请求绑定 | 只从 `native/restore_data.parquet` 取渲染摘要。沿用 `bundle/restore.py` 的身份公式和 `system/layer2/acquisition/snapshot.py` 的映射，绑定档位对应的模型身份、任务、切分、原语、原组键、原序成员、申请宽度、桶、渲染摘要和选项次序。完整指纹进入 `ActionSpec.fingerprint`。单看 V2 的短键不足以跨查询复用 |
| 计费 | `ActionSpec.cost` 只提供 32 宽名义报价。同一波内先按档位计总请求数，再按档位、原语、长度、实际批宽求每笔费用。A800 曲面给出确定性模拟卡秒。实机时延、失败上界和硬件保证需要单独验证 |

包内 Parquet 每张表在会话使用时绑定到同一文件，检查设备、文件标识、大小及修改时间。先检查 `SHA256SUMS` 自身的固定摘要，再核验打开的元数据与成本实现。运行中没有对混合切分的整张 Parquet 做全文件摘要，依赖可信的已核验交付物。指纹按包内渲染摘要重建，不能独立证明原文渲染正确。轻量包缺少原生指纹材料，不在本接口支持范围。

## 执行约束

1. 一份会话用于一条查询。新查询另取一份后端。控制器可通过 `backend.claim()` 显式绑定，直接调用首波也会占用。主机在派发前检查本波及未清义务的预算。
2. 后端逐项核对登记内容，重复、未登记、篡改或已消费的请求使整波拒发。通过检查后先把整波费用计入 `spent` 并标记 `used`，再按实际派发顺序返回回执。后端只做物理去重及计费。资格、组内依赖、同档核验和账户分配属于控制器。
3. 每次逐键投影都限制任务、`cal`、身份和适用档位，S0、S1、S2 计费后分别只取 `prob_true`、`p_group_positive` 和 `choice_probs`。S2 保留 none、原序各位置与 multi，同 V2 按总和绝对容差 `1e-6` 验证，不重归一化。空回执记作 `PAID_EMPTY`。坏键、坏分布、文件支持失约使同一档位和原语的批内投影全部无效，记作 `SUPPORT_FAILURE`，保留费用。任何失败都不能推作阴性。
4. Arrow 会在受信任后端解码同一行组的底层页。给调用层的记录始终经过严格过滤，若无法排除其他行组则拒绝读取。若需要物理字节隔离，应另提供预切分请求服务。适配器从不向策略交付未派发的原始回执。

## 验证与证据范围

主仓根目录运行合成核验。用临时表构造同编号异切分、原序组和错键，核对预检无分数、跨档合批价格、泄漏拒收、派发后付费失败和会话绑定。

```bash
PYTHONPATH=tmps/deciprobe-theory-20261223:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tmps/deciprobe-theory-20261223/round6/validation/test_portable.py
```

另做一次固定小切片的原生接口核验。取 BioDEX 的 `cal` 首个四人原组，在 1 个模拟执行卡秒内发一笔配对结构试探，包含 0.8B S2 和同档全组四项 S0。试探不依赖读出，无随机选样。未购买 S1 或 9B。仅校验物理回执、费用和原生向量维数。Catalog 与本切片有来源重叠，没有独立的比较或收益证据。以下命令会显式派发这五个请求。

```bash
PYTHONPATH=tmps/deciprobe-theory-20261223:. .venv/bin/python -B - <<'PY'
from math import fsum
from round6.adapters.portable import first_group, open_cal
from system.v2.costs import CostModel
from system.v2.layer2 import Executor, Request

task = "biodex_reaction"
gid, cids = first_group(task, 4)
s = open_cal(task, cids, gids=(gid,))
assert not s.backend.used and not s.bundle.observations
tier = "tdec_0p8b"
wave = tuple(a for a in s.bundle.actions if a.tier == tier and a.kind in ("S2","S0"))
assert len(wave) == 5 and wave[-1].kind == "S2"
price = CostModel(s.surface).wave(wave)
reserve = fsum(price.values())
assert 0 < reserve <= 1
print("registered",len(s.bundle.actions),"used",len(s.backend.used),"reserve",reserve)
req = [
    Request(a, "probe_group" if a.k else "probe_pair", predicted=price[a.key],
            fresh=tuple(range(4)) if a.k else (), extra=True, probe_id=wave[-1].key)
    for a in wave
]
s.backend.claim()
paid = Executor(s.backend,s.catalog.gates).execute(req)
assert all(r.valid and r.charge == price[r.request.action.key] for r in paid)
assert fsum(r.charge for r in paid) == s.backend.spent == reserve
assert len(paid[-1].probs) == 6
print("paid",len(s.backend.used),"settled",s.backend.spent)
PY
```

2026-12-24 实际输出如下。

```text
registered 24 used 0 reserve 0.1312880477820207
paid 5 settled 0.1312880477820207
```

原快照版本为 `89161660caed`，该任务 Catalog 为 `e26120ac835a`，硬件曲面为 `2f2df19ab440`，请求投影为 `47be892c673e`，此处仅列摘要前缀。整条记录不含原始分数、候选文本或外部标注。
