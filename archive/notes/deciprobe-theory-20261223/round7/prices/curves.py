"""Static price-only development check. A fresh projection supplies no scores."""

from bisect import bisect_right
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from sys import argv

from round6.adapters.portable import TIERS, _digest, first_cids, open_cal
from round6.runtime.ledger import NS
from round7.grounding.tariffs import NAMES, direct, endpoints
from round7.grounding.tariffs import quote as invoice
from round7.grounding.verify import fingerprint

from system.v2.costs import CostModel
from system.v2.data import WORKLOAD_TASKS

from .packing import Point, exact, quote


def split_oracle(rows, cap):
    def sums(table):
        return [
            (sum(p.cost for p in subset), sum(p.gain for p in subset)) for subset in product(*table)
        ]

    left = sums(rows[:4])
    best = []
    fees = []
    for c, g in sorted(sums(rows[4:])):
        fees.append(c)
        best.append(max(g, best[-1]) if best else g)
    return max(
        (g + best[bisect_right(fees, cap - c) - 1] for c, g in left if fees[0] <= cap - c),
        default=None,
    )


def run(task):
    sl = open_cal(task, first_cids(task, 32))
    assert not sl.bundle.observations and not sl.backend.used
    meta = direct(sl, 4, "bal")
    costs = CostModel(sl.surface)
    columns = []
    for t in TIERS:
        wave = [x for x in sl.bundle.actions if x.tier == t and x.kind == "S0"]
        assert [x.members for x in wave] == [(x.candidate_id,) for x in sl.bundle.candidates]
        g, c = meta["points"][t]
        points = [Point(invoice(costs, wave[j : j + 4]), 4 * g) for j in range(0, 32, 4)]
        assert sum(pt.cost for pt in points) == 32 * NS * c
        columns.append(points)
    rows = tuple(zip(*columns, strict=True))
    fixed = [(sum(p.cost for p in choices), sum(p.gain for p in choices)) for choices in columns]
    cap = (fixed[1][0] + fixed[2][0]) // 2
    same = max((v, -c, i) for i, (c, v) in enumerate(fixed) if c <= cap)
    best = exact(rows, cap)
    assert best.value == split_oracle(rows, cap)
    # Post-hoc decomposition. Same tier counts with any assignment of waves.
    flat = (tuple(Point(Q(c, 8), Q(v, 8)) for c, v in fixed),) * 8
    uniform = exact(flat, cap).value
    assert same[0] <= uniform <= best.value
    assert uniform == split_oracle(flat, cap)
    relaxed = exact(flat, cap + 32).value
    # Joint envelope for removing per-request ceilings AND recomputing the midpoint.
    # Rounded total of a route differs by <32, midpoint by (-32,1) ns.
    contracted = exact(rows, cap - 32).value
    expanded = exact(flat, cap + 33).value
    assert contracted == split_oracle(rows, cap - 32) <= best.value
    assert expanded == split_oracle(flat, cap + 33) >= relaxed
    supported = []
    for row in rows:
        prices = endpoints({j: (p.gain, Q(p.cost)) for j, p in enumerate(row)})
        supported.append([row[j] for j in prices])
    restricted = split_oracle(supported, cap)
    assert restricted is None or restricted == exact(supported, cap).value <= best.value
    cheap = quote(rows, cap)
    bounded = quote(rows, cap, levels=128)
    assert best.value >= bounded.witness.value >= cheap.witness.value
    assert best.value <= min(bounded.upper, bounded.scale_upper or bounded.upper)
    assert best.value >= same[0] and all(
        j in ids for j, ids in zip(best.actions, cheap.survivors, strict=True)
    )
    assert not sl.backend.used and not sl.backend.spent
    return {
        "projection": dict(sl.bundle.provenance)["projection"],
        "catalog": sl.catalog.version,
        "cards": fixed,
        "prices": [[x.cost for x in r] for r in rows],
        "fixed": same,
        "cap": cap,
        "cost": best.cost,
        "actions": best.actions,
        "value": best.value,
        "mean": uniform,
        "relaxed": relaxed,
        "contracted": contracted,
        "expanded": expanded,
        "supported": restricted,
        "dual": cheap.upper,
        "price": cheap.price,
        "round": cheap.witness.value,
        "safe": bounded.witness.value,
        "work": bounded.work,
        "survive": sum(map(len, bounded.survivors)),
    }


def render():
    data = {task: run(task) for task in sorted(WORKLOAD_TASKS)}
    assert len(data) == 27
    rows = list(data.values())
    nbetter = sum(x["value"] > x["fixed"][0] for x in rows)
    nmiss = sum(x["supported"] is None or x["supported"] < x["value"] for x in rows)
    nround = sum(x["round"] == x["value"] for x in rows)
    nclose = sum(x["dual"] == x["value"] for x in rows)
    nsafe = sum(x["safe"] == x["value"] for x in rows)
    pruned = sum(32 - x["survive"] for x in rows)
    nmean = sum(x["mean"] > x["fixed"][0] for x in rows)
    nspread = sum(x["value"] > x["mean"] for x in rows)
    nrobust = sum(x["value"] > x["relaxed"] for x in rows)
    joint = sum(x["contracted"] > x["expanded"] for x in rows)
    out = [
        "# 固定八波的离散换档核对",
        "",
        "[登记口径](scope.md) · [结论](README.md) · [重算](curves.py)",
        "",
        (
            f"27 个局部估值问题中，整波换档在 {nbetter} 个上严格超过同波形的最佳统一档。"
            f"只保留各波单价支持点会在 {nmiss} 个上漏掉原最优值或无法完成。"
            f"价格上界与离散最优相等 {nclose} 个，快速取整命中 {nround} 个，加入缩放递推后命中 {nsafe} 个。"
            f"单波可付性及严格差额合计裁掉 {pruned} / 864 个选项。没有读取目标回执，所有收益均为模型增量。"
        ),
        "",
        (
            f"事后再把每档八个波价替成各自均价，{nmean} 个仍有混用档位的收益。"
            f"恢复各波真实长度带来的模拟价差，{nspread} 个可再严格提高。"
            f"给均价方案额外放宽 32 个模拟卡纳秒后，仍有 {nrobust} 个保留这种差异。"
            f"另把波价上限收紧 32、均价上限放宽 33，有 {joint} 个通过双侧检验。"
        ),
        "",
        (
            "上限和最优费用按模拟卡纳秒。八波栏按派发次序给出一条精确见证，档位单位 B。"
            "改善为相对最佳统一档的总期望增量。波价差贡献为其中超出均价可实现值的部分。其余四个差距依次为只留价格支持点的损失、价格上界余量、快速取整损失、加入缩放递推后的损失，均相对全菜单离散最优。空集记 ×。λ 为内生价格，单位为效用 / 模拟卡秒。显示值舍入，判等用分数。"
        ),
        "",
        "| 谓词 | 上限 | 最优费用 | 统一档 | 八波 | 改善 | 波价差贡献 | 支持点损失 | 上界余量 | 取整损失 | 缩放损失 | λ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, x in data.items():
        g = x["value"]
        tiers = " ".join(NAMES[TIERS[j]] for j in x["actions"])
        cells = [t, x["cap"], x["cost"], NAMES[TIERS[x["fixed"][2]]], tiers]
        gaps = [
            g - x["fixed"][0],
            g - x["mean"],
            (None if x["supported"] is None else g - x["supported"]),
            x["dual"] - g,
            g - x["round"],
            g - x["safe"],
            x["price"] * NS,
        ]
        cells.extend("×" if gap is None else f"{float(gap):.6g}" for gap in gaps)
        out.append("| " + " | ".join(map(str, cells)) + " |")
    out.extend(["", "未舍入聚合记录摘要为 `" + _digest(fingerprint(data)) + "`。", ""])
    return "\n".join(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    result = render()
    if argv[1:] == ["--print"]:
        print(result, end="")
    elif result != Path(__file__).with_name("tables.md").read_text():
        raise ValueError("quote-only result changed")
    else:
        print("discrete static quotes 27 verified, no dispatch")
