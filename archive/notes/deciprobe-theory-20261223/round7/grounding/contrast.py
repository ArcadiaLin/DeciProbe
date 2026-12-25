"""Post-hoc T163 sensitivity calculation from the paid, aggregate tables only."""

from fractions import Fraction as Q
from itertools import combinations, pairwise, product
from pathlib import Path
from sys import argv

HERE = Path(__file__).resolve().parent
WEIGHTS = ((2, 1), (2, 5), (6, 1))
TIERS = ("0.8", "2", "4", "9")


def attach(index, source):
    # Read only the 20 published S0 aggregate rows. No individual identities.
    block = source.split("## 2　离线配对小样")[1].split("按参考门控")[0]
    groups = {}
    for line in block.splitlines():
        if not line.startswith("| ") or "| 32 |" not in line:
            continue
        name, n, t, cost, *reports = line[2:-2].split(" | ")
        assert name in index and n == "32" and int(cost) > 0
        cohort = groups.setdefault(name, {})
        assert t in TIERS and t not in cohort
        vals = []
        for report, (a, f) in zip(reports, WEIGHTS, strict=True):
            tp, fp, fn, u = map(int, report.split(" / "))
            assert min(tp, fp, fn) >= 0 and tp + fp + fn <= 32
            gain = a * tp - f * fp
            assert u == gain - (a - 1) * (tp + fn)
            if t == "9":
                assert fp == fn == 0
            vals.append((tp + fn, str(Q(gain, 32))))
        cohort[t] = cost, vals
    assert len(groups) == 5
    for name, cells in groups.items():
        assert set(cells) == set(TIERS)
        counts = {n for _, vals in cells.values() for n, _ in vals}
        assert len(counts) == 1
        gains = [[cells[t][1][p][1] for t in TIERS] for p in range(3)]
        index[name]["panel"] = {"g": gains, "c": [cells[t][0] for t in TIERS], "n": counts.pop()}


def density(g, c):
    return [x / y for x, y in zip(g, c, strict=True)]


def leader(ds):
    high = max(ds)
    return "空" if high <= 0 else "、".join(t for t, x in zip(TIERS, ds, strict=True) if x == high)


def blend(u, v, x):
    return [(1 - x) * a + x * b for a, b in zip(u, v, strict=True)]


def interval(u, v, i):
    """Closed interval on which i beats or ties all alternatives, including stop."""
    lo, hi = Q(0), Q(1)
    for a, b in zip([*u, 0], [*v, 0], strict=True):
        left, right = u[i] - a, v[i] - b
        if left < 0 and right < 0:
            return None
        if left < 0:
            lo = max(lo, -left / (right - left))
        if right < 0:
            hi = min(hi, left / (left - right))
    return (lo, hi) if lo <= hi else None


def envelope(u, v):
    """Cross-check via all intersections of the four lines and the zero line."""
    ranges = [interval(u, v, i) for i in range(4)]
    knots = {Q(0), Q(1)}
    for (a, b), (x, y) in combinations(zip([*u, 0], [*v, 0], strict=True), 2):
        if a - x != b - y:
            t = (a - x) / (a - x - b + y)
            if 0 < t < 1:
                knots.add(t)
    seq = sorted(knots)
    changes = []
    for t in sorted(knots | {(a + b) / 2 for a, b in pairwise(seq)}):
        vals = blend(u, v, t)
        best = max(0, *vals)
        active = [i for i, z in enumerate(vals) if z == best]
        assert active == [i for i, h in enumerate(ranges) if h and h[0] <= t <= h[1]]
        if best > 0 and len(active) > 1 and t in knots:
            changes.append(t)
    return changes


def scale_limit(gains, costs, i):
    """Exclusive positive price limit for strict leadership throughout a box.

    0 indicates no positive solution, None indicates no finite ceiling.
    """
    if min(g[i] for g in gains) <= 0:
        return Q(0)
    return min(
        (
            g[i] * c[j] / (c[i] * g[j])
            for g, c in product(gains, costs)
            for j in range(len(g))
            if j != i and g[j] > 0
        ),
        default=None,
    )


def check_scale(gains, costs):
    assert all(x > 0 for c in costs for x in c)
    out = []
    for i in range(4):
        lim = scale_limit(gains, costs, i)
        out.append(lim)
        checks = [(Q(1), lim is None or lim > 1)]
        if lim:
            checks += [(lim / 2, True), (lim, False), (2 * lim, False)]
        for s, ok in checks:
            # Direct maximization on a grid including corners, without ratio algebra.
            strict = True
            for x, y in product((Q(0), Q(1, 4), Q(1, 2), Q(3, 4), Q(1)), repeat=2):
                gc = blend(*gains, x)
                cc = blend(*costs, y)
                cc[i] *= s
                ds = density(gc, cc)
                strict &= ds[i] > max([Q(0), *ds[:i], *ds[i + 1 :]])
            assert strict == ok
    return out


def report(index):
    rows = []
    cuts = []
    for task, rec in index.items():
        if "panel" not in rec:
            continue
        panel = rec["panel"]
        a, b = costs = tuple([Q(x) for x in c] for c in (rec["c"][-1], panel["c"]))
        for p, label in enumerate(("均衡", "高精", "高召回")):
            u, v = gains = tuple([Q(x) for x in g[p]] for g in (rec["g"], panel["g"]))
            old, before, after = density(u, a), density(u, b), density(v, b)
            points = envelope(before, after)
            cuts.extend(points)
            limits = check_scale(gains, costs)

            def show(x):
                return "∞" if x is None else f"{float(x):.4f}" if x else "—"

            rows.append(
                " | ".join(
                    [
                        "",
                        task,
                        label,
                        str(panel["n"]),
                        leader(old),
                        leader(before),
                        leader(after),
                        "、".join(f"{float(x):.6f}" for x in points) or "—",
                        " / ".join(map(show, limits)),
                        "",
                    ]
                ).strip()
            )
    assert len(rows) == 15
    return "\n".join(rows), cuts


def verify(index):
    text, cuts = report(index)
    assert text in (HERE / "contrast.md").read_text()
    assert len(cuts) == 3
    assert scale_limit([[Q(1), Q(-1)], [Q(1), Q(0)]], [[Q(1), Q(1)]] * 2, 0) is None
    assert scale_limit([[Q(1), Q(1)], [Q(0), Q(1)]], [[Q(1), Q(1)]] * 2, 0) == 0
    # The two simultaneous endpoints can agree while an interior point flips.
    g = [[Q(13, 16), Q(3, 4)], [Q(13, 16), Q(1, 4)]]
    c = [[Q(1), Q(1)], [Q(3), Q(1)]]
    for t in (Q(0), Q(1, 2), Q(1)):
        first, second = density(blend(*g, t), blend(*c, t))
        assert (first > second) == (t != Q(1, 2))
    assert scale_limit(g, c, 0) == Q(13, 36)


if __name__ == "__main__":
    from .explorer import data

    items = data()
    if argv[1:] == ["--print"]:
        print(report(items)[0])
    elif not argv[1:]:
        verify(items)
        print("T163 paid slices, 15 contrasts and 60 joint price limits verified")
    else:
        raise SystemExit("option: --print")
