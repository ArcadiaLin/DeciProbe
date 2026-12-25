# T99 的 Main4 局部回放适配器

[portable.py](portable.py) 通过 [统一执行器](../engine/running.py) 派发，权限限定在一题的 `cal` 小投影。[portable_check.py](portable_check.py) 只用合成行和固定模拟曲面。开发时核对了主仓库 `runs/main4/portable-a-v1/README.md` 的“表与连接键”、`bundle/read_tables.py`、`bundle/restore.py` 中的身份映射、`bundle/hardware_cost.py` 和五张输入表的 Arrow 列名与类型。合成脚本不读数据。文末另列一次真实校准切片的有限核对。独立克隆 `tmps` 不含 Main4 表和曲面。

## 可见性与使用条件

1. 可信调度端给出已验证的包版本、谓词、操作、该题内明确授权的原始 `cid` 有序元组和档名。至多 32 项、4 个不同 `gid`、波宽至多 32，便于局部核查。这是适配器范围。紧凑位置 $i$ 指向 `session.cids[i]`，同分按原 `candidate_id`。Join 以 `shared_group` 为共享侧、候选标识为另一侧的局部占位，不据此推理非共享实体关系。主参考为 `tdec_9b` 的 `D2_famB_g5`，原始分数大于等于 0.5 判阳。非参考档默认原分数，若要对齐实际 Catalog，须显式传入 `calibrate(tier, i, raw)` 及冻结的 `mapping_id`，返回整数或 `Fraction`。默认值不主张校准有效性。
2. 每档为授权域注册全部 S0。可选的 `Group(gid, members, requested_k, bucket_id, tier, kind)` 使用原始 cid 顺序，按 `gid` 核对申请宽度、实长、桶、成员、付费要求和观测资格。只接受 4 或 8 的合法尾组及完整组。未授权成员、单例、重复物理请求、错档、缺键、超窗和零 token 都拒绝。元数据缺口在构造时拒绝整个指定投影。Join 组还必须共享同一端。不要把缺口记为负例。
3. 调度端持有 `Session`、读表器及任何私有登记。程序只收 `Frame` 和按需复制的公开信息 `session.metadata(frame)`，后者列出 token 数和当时已公开的组身份。不要把读表器、会话、未付的组名单或真实分数传给策略。此处验证可信进程内的接口约束，不提供对恶意 Python 代码的沙箱。每个会话只准执行一次。假设整个查询中包、曲面、映射和读取接口保持不变。
4. `Arrow` 按题、`cal`、精确键集合及适用档位过滤，只投影连接键与白名单列。匿名假表也须返回完全相同的列集并通过逐键唯一性校验。预检只读身份、合法性、长度和启用 BGE 时的整表单价。执行器预留后由后端逐票核对作用域、协议、版本、轮次和有序请求。S0、S1、S2 分别只取 `prob_true`、`p_group_positive`、完整 `choice_probs`。同行另一种门的读出、`choice_index`、全域参考和金标都不在该次投影内。Parquet 可能在后端解码同一行组中不匹配的行，接口只接收过滤后的结果。若过滤连一个行组都无法排除，直接拒绝，不退回全表读取。若环境要求连同一页上的无关物理字节都不能触达，需另给预隔离的键值服务。
5. `certified_s0=False` 为缺省。此时不以未来直查必成功担保展开。只有独立确认所列 S0 的有效回执保证后，才可声明 `True`。已发请求的数据库空值 `None` 表示计费失败，组失败展开，同档直查失约则中止。缺行、重复行或坏列不是已知的空值。派发后查表违反契约会保留整波模拟账单并报告 `SUPPORT_FAILURE`。物理清债证明只在所给保证成立时有效。

## 回执与授权边界

- 派发前按当前公开表重建有序 `Request` 元组，和 T95 的 `Ticket.requests` 一起复核整张票据。票据失配时不查读出列。通过验证的原生值由 T95 的 `canonical` 统一转成 `Fraction`，再按原顺序更新历史。
- 除 `None` 外，S2 必须是原生 `list` 或 `tuple`，恰有实际组员数加两个位置，按 none、各原序成员、multi 排列。空向量、错长、字典和集合都中止并保留模拟费用，不能触发普通失败回退。各元素和总和还须通过 T95 的概率检查。
- 同一 `gid` 的桶、申请宽度、原序成员和付费要求在所有档位与原语间必须一致。初次登记只查免费组。付清 `FULL` 后才把私有登记与所有已见身份对照。有冲突即中止，保留此次物化费用，不向程序发布任何部分解锁结果。
- BGE 每次购买样本或全域时检查有限 binary64 余弦值。合法域为 $[-1,1]$，默认绝对舍入容差为零。可在首次购买前以 `BGE(..., cosine_error=...)` 指定有依据的精确整数或 `Fraction` 容差 $0 \le e < 1$，写入报价版本。只接收 $|x| \le 1+e$，保留原值。例中 $2^{-52}$ 容许越过端点一个浮点间隔。默认及此例都拒绝 $1.2$ 与 $-1.2$。

## T99.1　原生门限、定价与边界

`Budget(..., units=UNITS)` 的四账以模拟 A800 卡纳秒为单位。对 `HardwareCostSurface.call_cost` 的 binary64 卡秒结果逐请求精确转为有理数，乘 $10^9$ 后向上取整。每个请求舍入误差小于 1 卡纳秒。静态模式 `mode="static"` 固定曲面宽度 `static_width`，默认 32。按波模式 `mode="wave"` 按同波同档的实际总请求数计价，跨 S0、S1、S2 合并计宽，不跨档。两者都直接使用原曲面代码，包括 S2 乘数。静态价没有使用采集费率。模拟预留与结算遵守同一整数规则，无法证明实机费用上界。无 BGE 时会话把逐键表封装为 `WidthFees(..., by_tier=True)`，供 [T121](../04-applicability/menu-regret.md) 使用。带 BGE 的边际价格仍需由已付状态计算。会话在开始前检查仍为原绑定的物理板。

门限输入为 binary64 的 `(theta_open, theta0, theta1)`，默认 `(0.5, 0.9, 0.95)`，使用前应核对冻结配置。读出保留每个 binary64 的精确分数，不重归一化。S2 向量和的绝对误差上限默认 $10^{-10}$，超限则报告支持失约。包内 `verify.py` 的全表核验使用 `isclose(..., abs_tol=1e-6)`，比这里的默认值宽。只有核实实际协议后才可显式放宽 `choice_error`。不能承诺包中每个向量都被这个局部接口接受。S1 及 S2 的 none 直接按原门限比较。S2 见证条件还要复刻 V2 的一次加法舍入。给定正门限 $x$，令 $m$ 为 $x$ 与其前一浮点数的中点。按最近值、平局取偶舍入时，精确和超过 $m$ 即达标，恰等时看中点向哪边舍入。若舍向下，改用 $m+2^{-1075}$ 作闭门限，因为两个非负 binary64 数的精确和必为 $2^{-1074}$ 的整数倍。零门限单独处理。合成例中 $0.2$ 与 $0.75$ 的前一浮点数相加，精确和小于机器中的 $0.95$，浮点加法却恰达标。

BGE 需要外给可信的原题 `cal` 全域人数 $N$，不能拿局部项数代填。无可信人数就不注册 BGE。原题整表单价 $C$ 只取一次，核对投影中重复单价相同。沿用主仓库 `system/v2/controller.py` 的 `pay_feature_sample` 与 `pay_feature_full` 思路。每次只发一个视图请求，购入 $j$ 个不同样本时累计费用为 $\lceil 10^9 Cj/N\rceil$，收费取前后差。样本 `sample(i)` 仅返回该项相似度。局部域小于 $N$ 时拒绝全域物化。域已证完整且显式开通 `BGE(N, full=True, private=...)` 时，`FULL` 补收至 $\lceil 10^9 C\rceil$，复用已购值，返回全域有序分数及桶编码，后半段可用 `bucket_name` 还原。只有这次付清才登记依赖组。即使所有样本已买，也要显式发出余额为零的全域请求。包说明中 `cal` 仅采单桶，本实现的付费组解锁仅有合成证据。

## 最小核对步骤

先明确哪一张账或哪个分支会改变选择。只需判定最坏展开是否付得起时，到第 2 步就停。

1. 在主仓库已授权的局部范围里，冻结版本、题名、若干原始 cid、档名和最多一个已有的免费原序组。提前确定有无直查有效性保证，固定价格模式、波宽、预算、门限与结果口径。不要按读出挑例。
2. 从 `round5/` 使用下列接口。统一入口校验同一会话和类型，须用 `engine.portable` 与 `engine.projected` 的完整模块名。曲面类来自 `bundle/hardware_cost.py`，由调度端导入并以 `HardwareCostSurface.load(bundle / "metadata/surface")` 校验加载。只评估计划时，用公开 `frame` 生成候选，再用 `protect(session.board, frame, wave)` 检查预留，无需真实读出。

```python
from engine.portable import Arrow, Session, UNITS
from engine.guards import protect
from physical import Bill, Budget, Query

q = Query(Budget(Bill(exec=cap_ns), units=UNITS), k=1)
session = Session(
    Arrow(bundle),
    surface,
    snapshot=version,
    task=task,
    split="cal",
    op=op,
    cids=approved_cids,
    tiers=approved_tiers,
    query=q,
    width=2,
    groups=approved_groups,
    certified_s0=direct_certified,
)
frame = session.board.frame()
```

3. 只有问题仍需局部观测且已获授权时，才执行 `session.run(plan)`。复核票据请求顺序、当波账单、门后欠账、同档直查和冻结结果。不能把局部结果当作全题、测试或线上收益。

## 独立合成核验

从第五轮目录运行 `python3 -B -m engine.portable_check`。有 PyArrow 时还用内存 Parquet 验证行组剪枝、列隔离和拒绝全扫描。没有 PyArrow 则只运行标准库假表核验。两条路径输出相同。

```text
scope, order, tier, columns, singleton, overflow and missing keys: refused
wave mixed bill 62500000 unpaid S2 reads 0
static mixed bill 19531250 unpaid S2 reads 0
S2 rounded tie: verify 22, invalid: verify 22 17, missing/duplicate: halt
BGE sample N=10: 12500000, full N=4: 31250000 + 93750000, no early unlock
S2 positions and ticket binding: strict, canonical receipts: exact
conflicting gid: halted at full purchase, no partial unlock
cosine bounds: ±1 accepted, one ulp requires tolerance, ±1.2 rejected
threshold comparisons 9252 distinct projection refusals 4
```

`ProjectionError.code` 区分 `UNOBSERVED` 缺表或键、`INELIGIBLE_GROUP` 组身份不合格、`BAD_LENGTH` 零长度、`CONTEXT_OVERFLOW` 超窗和其他投影错误。派发后若后端发现缺行等故障，`session.incident` 留下波编号与失败类，执行器保留整波模拟实耗。已知的计费无效回执 `None` 按门控回退，欠验和停止仍由 06 检查。S2 门限数值核验用种子 951 以及零、极小数、常见门限和相邻浮点数，共比较 9,252 次。

## 实际接入记录

**待决问题。** 当前冻结快照能否组成合法的 Join 组？若该域需要逐项参考，固定批价和实际宽度曲面有无可能给出不同的硬预算判断？在同一票据下，能否仅揭示已购键并复核冻结规则？

[局部核对入口](../acceptance/cal_slice.py)固定 Main4 `portable-a-v1` 的 `biodex_reaction`、`cal`、首个公开 `gid=0` 原序组。4 项，单桶，无 BGE，唯一档位 9B。候选身份、共享侧、成员、观测资格、长度和报价是预检输入。逐项长度为 2211、2211、2211、2215，S1 和 S2 为 2317、2460。快照版本 `89161660…ad79`，脚本固定版本、参考协议及曲面源码和数据摘要。未执行全表校验或完整恢复，不能替包提供全表保证。单题按一个行组存储，底层可解码同页非目标行，隔离后端仅交付经过 `cal` 和精确键过滤的白名单列。

| 单位为模拟 A800 卡纳秒 | 逐项最优 | 至少两波逐项的费用下界 | 全部单发 | S1 单发 | S2 单发 |
|---|---:|---:|---:|---:|---:|
| 固定 32 宽 | 651261657 | 651261657 | 651261657 | 170941721 | 182008977 |
| 实际波宽 | 662072137 | 669674825 | 680831065 | 177764117 | 188055146 |

[分批界](../05-optimizer/reference.md)只读取收费表。预算在 $[651261657,662072137)$ 内时，固定口径可支付的全查在实际波宽下不可支付。价格单位和舍入规则参与结论。若需要先判组再同档全验，组不能和任何组员同波，模拟最坏费用还要加上该组的单发费用。

**执行口径。** 预检后按最便宜完整直接波冻结执行上限 662072137，`LIMIT 1`，只返 9B 直接阳性，尽力执行。没有外加硬成功声明。接口如期对零遗憾事前保证返回 B2，另用 T95 执行一波四项直接，预留不依赖未来成功。波后 4 项均有效，按 0.5 相等判正逐项核对本域输出。整次执行只取回 4 个付费参考分数，S1、S2 只询价，未请求读出。没有取用测试观测、金标或独立全域参考，未核对外部准确率。没有将候选、分数或原始结果写入独立仓库。

在本轮目录用含 PyArrow 的 Python 运行 `python -B -m acceptance.cal_slice` 默认只检查元数据。只有显式添加 `--settle` 才派发上述唯一小波。常规验收不重复调这个入口。以下是该次运行输出。

```text
static best direct 651261657 split lower 651261657 singles 651261657 S1 S2 170941721 182008977
wave best direct 662072137 split lower 669674825 singles 680831065 S1 S2 177764117 188055146
preflight score reads 0 S0 success B2
cal waves 1 paid S0 4 paid S1/S2 0 settled 662072137 known 4 reference rule OK
```

结果只验证了读出隔离、版本、批价与账务路径。缺少硬支持或已校准的联合统计时，不能据此推荐真实任务上采用 S0、S1 或 S2。
