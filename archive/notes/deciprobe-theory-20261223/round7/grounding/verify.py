"""Compare the reproducible, local calibration ledger including unrounded values."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from sys import argv

from round6.adapters.portable import SNAPSHOT, TIERS, _digest

from .explorer import estimates
from .paths import TASKS, panels
from .tariffs import NAMES, PROFILES, WIDTHS, all_curves, codes


def fingerprint(x):
    if isinstance(x, dict):
        return sorted((str(k), fingerprint(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return [fingerprint(v) for v in x]
    return str(x) if isinstance(x, Q) else x


def verify(rows, sample):
    assert len(rows) == 27 and set(sample) == set(TASKS)
    assert len({v["surface"] for v in rows.values()}) == 1
    for row in rows.values():
        assert len(row["points"]) == len(PROFILES) * len(WIDTHS)
        for (label, _), r in row["points"].items():
            p = r["points"]
            ref = p[TIERS[-1]][0]
            th = {Q(0), *((ref - g) / ref for g, _ in p.values())}
            for tol in th | {(x + y) / 2 for x in th for y in th}:
                if tol < 0:
                    continue
                ok = {t: c for t, (g, c) in p.items() if ref - g <= ref * tol}
                chosen = {
                    t for t, (x, y) in r["floor"].items() if x <= tol and (y is None or tol < y)
                }
                assert chosen == {t for t, v in ok.items() if v == min(ok.values())}
            assert r["rates"] == row["points"][label, 32]["rates"]
            assert set(r["safe"]) <= set(r["leaders"])
            i = r["leaders"][0]
            a, f = PROFILES[label]
            for j, e in r["shift"].items():
                edge = r["density"][i] - r["density"][j]
                worst = min(
                    (a if y else -f) * (x / p[i][1] - z / p[j][1])
                    for x, y, z in product(range(2), repeat=3)
                    if (i != TIERS[-1] or x == y) and (j != TIERS[-1] or z == y)
                )
                assert 0 <= e <= 1 and (1 - e) * edge + e * worst == 0
                assert not e or (1 - e / 2) * edge + e / 2 * worst > 0
    for task, pair in sample.items():
        if not pair:
            continue
        t, s = pair
        assert rows[task]["catalog"] == s["catalog"] and rows[task]["surface"] == s["surface"]
        assert s["rows"] == s["groups"] * 4 <= 32 and s["paid"] == 18 * s["groups"]
        for _, profiles in s["direct"].values():
            for label, (tp, fp, fn, u) in profiles.items():
                a, f = PROFILES[label]
                assert tp + fn == s["ref"] and u == tp - f * fp - (a - 1) * fn
        for g in s["gates"].values():
            b = g["branches"]
            assert g["verified"] == 4 * (b.get("open", 0) + b.get("expand", 0)) + b.get("one", 0)
            assert (g["ratio"] < 1) == (g["critical"] > 1)
            assert sum(b.values()) == s["groups"]
        assert t["spent"] == sum(w[-1] for w in t["waves"]) and t["returned"] <= 3


def factor(x):
    if x is None:
        return "∞"
    return f"{float(x):.4f}" if x else "—"


def report(rows, sample):
    lines = []
    add = lines.append

    def entry(*cells):
        add("| " + " | ".join(map(str, cells)) + " |")

    def table(title, *labels):
        add("\n" + title + "\n")
        entry(*labels)
        add("|" + "---|" * len(labels))

    def tiers(fn):
        return " / ".join(fn(t) for t in TIERS)

    add("# 开发核查复算表\n")
    add("[口径](scope.md) · [推导与解释](README.md) · [核验程序](verify.py)\n")
    add(
        "快照 `"
        + SNAPSHOT
        + "`。价表 `"
        + next(iter(rows.values()))["surface"]
        + "`。完整聚合数据摘要 `"
        + _digest(fingerprint((rows, sample)))
        + "`。"
    )
    add("\n## 1　首判估值")
    table(
        "列出 0.8B / 2B / 4B / 9B 各有多少题的单位模拟卡秒增量最高。稳定数只计允许目录压缩误差后仍能确认最大值的谓词。",
        "效用",
        "同档宽度",
        "各档领先数",
        "稳定数 / 27",
    )
    for label in PROFILES:
        for w in WIDTHS:
            points = [r["points"][label, w] for r in rows.values()]
            counts = Counter(codes(v["leaders"]) for v in points)
            assert not any("/" in key for key in counts)
            entry(
                label,
                w,
                tiers(lambda t, counts=counts: str(counts[NAMES[t]])),
                sum(bool(v["safe"]) for v in points),
            )
    table(
        "每格依次按宽度 1 → 4 → 8 → 16 → 32 列收益密度最高的档位。☆ 表示压缩界不足以确认。末列为均衡、宽 32 时单独改变每档均价的临界乘数。— 表示没有正的翻转点。",
        "任务",
        "均衡",
        "高精",
        "高召回",
        "0.8 / 2 / 4 / 9 临界乘数",
    )
    for task, row in rows.items():

        def chain(label, row=row):
            cells = [row["points"][label, w] for w in WIDTHS]
            return " → ".join(codes(r["leaders"]) + ("" if r["safe"] else "☆") for r in cells)

        entry(
            task,
            *(chain(label) for label in PROFILES),
            tiers(lambda t, row=row: factor(row["points"]["bal", 32]["switch"][t])),
        )
    table(
        "宽 32、均衡。G 是相对空返的每项增量，C 为每项模拟卡秒乘 1000。支持区间给出资源单价 λ（效用 / 卡秒）。质量栏为各最低价首判开始可取的归一化损失容限，不列容限至少为 1 时可选的空动作。末列为 T163 的附加敏感性计算，存在允许的污染分布使另一档在该比例追平收益密度。",
        "任务",
        "G（四档）",
        "C（四档）",
        "λ 支持区间（四档）",
        "起始容限 → 档位",
        "污染临界值",
    )
    for task, row in rows.items():
        r = row["points"]["bal", 32]

        def support(t, r=r):
            if t not in r["price"]:
                return "—"
            l, h = r["price"][t]
            return f"[{float(l):.3g}, {float(h):.3g}]"

        entry(
            task,
            tiers(lambda t, r=r: f"{float(r['points'][t][0]):.5f}"),
            tiers(lambda t, r=r: f"{1000 * float(r['points'][t][1]):.3f}"),
            tiers(support),
            "、".join(
                f"{float(lo):.4f} → {NAMES[t]}"
                for t, (lo, hi) in sorted(r["floor"].items(), key=lambda z: z[1][0])
                if t != "stop"
            ),
            f"{float(min(r['shift'].values())):.4%}",
        )

    add("\n## 2　离线配对小样")
    table(
        "同一份已付回执按全额返回重算三种效用。每格按 TP / FP / FN / U 排列，依据同面板参考档。费用为模拟卡纳秒。",
        "任务",
        "项数",
        "档位",
        "单波费用",
        "均衡",
        "高精",
        "高召回",
    )
    for name, pair in sample.items():
        if pair is None:
            entry(name, 0, "无合格原组", "—", "—", "—", "—")
            continue
        _, s = pair
        for tier, (cost, pf) in s["direct"].items():
            entry(name, s["rows"], tier, cost, *[" / ".join(map(str, pf[k])) for k in PROFILES])
    table(
        "按参考门控的原序回执重建一次判组加一次合并核验的费用。临界乘数只作用于组请求总价。",
        "任务",
        "结构",
        "分支计数",
        "复核项",
        "漏参考阳 / 总阳",
        "组费",
        "复核费",
        "总费 / 直判费",
        "临界乘数",
    )
    for name, pair in sample.items():
        if not pair:
            continue
        _, s = pair
        for kind, g in s["gates"].items():
            entry(
                name,
                kind,
                "、".join(f"{k}×{v}" for k, v in sorted(g["branches"].items())),
                g["verified"],
                f"{g['missed']} / {s['ref']}",
                g["gate"],
                g["fallback"],
                f"{g['ratio']:.5f}",
                f"{g['critical']:.5f}",
            )
    add("\n## 3　各一次独立执行")
    table(
        "配对和独立执行各自收费，单位为模拟卡纳秒。轨迹列依次为动作、档位、原语、请求数。上限均只对该条执行有效。",
        "任务",
        "面板独立支出",
        "执行上限",
        "执行实耗",
        "波次",
        "返回项",
        "终止",
    )
    for name, pair in sample.items():
        if not pair:
            continue
        t, s = pair
        chain = " → ".join(
            phase + " " + "+".join(f"{a}B {k}×{n}" for a, k, n in acts)
            for phase, acts, _ in t["waves"]
        )
        entry(name, s["spent"], t["budget"], t["spent"], chain, t["returned"], t["status"])
    table(
        "下面为各任务面板投影、执行键序列和目录的 SHA-256 前 16 位。",
        "任务",
        "投影",
        "执行",
        "Catalog",
    )
    for name, pair in sample.items():
        if pair:
            t, s = pair
            entry(name, t["projection"][:16], t["keys"][:16], s["catalog"][:16])
    return "\n".join(lines) + "\n"


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    rows, sample = all_curves(), panels()
    verify(rows, sample)
    if Path(__file__).with_name("estimates.md").read_text() != estimates(rows, TIERS):
        raise ValueError("offline aggregate inputs changed")
    result = report(rows, sample)
    if argv[1:] == ["--print"]:
        print(result, end="")
        return
    if Path(__file__).with_name("tables.md").read_text() != result:
        raise ValueError("development ledger changed, inspect --print")
    paid = sum(pair[1]["paid"] for pair in sample.values() if pair)
    waves = sum(len(pair[0]["waves"]) for pair in sample.values() if pair)
    print(
        "tariff cells",
        15 * len(rows),
        "paid calibration calls",
        paid,
        "route waves",
        waves,
        "verified",
    )


if __name__ == "__main__":
    main()
