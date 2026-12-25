"""Optional JavaScript vs exact Python cross-check. No network or snapshot."""

from fractions import Fraction as Q
from itertools import combinations, product
from json import loads
from subprocess import run

from .explorer import data, page

CASES = (
    (2, 100, 60),
    (0, 1, 0),
    (1, 64, 100),
    (2, 45, 500),
    (3, 200, 1000),
)
WEIGHTS = (0, 56, 57, 250, 457, 458, 500, 750, 793, 794, 1000)
JS = """
function output(v,e){
    const bar=mul(v[3].g,Q(BigInt(1000-e),1000n));
    console.log(JSON.stringify([
        best(v,"d").map(r=>r.i),
        best(v.filter(x=>cmp(x.g,bar)>=0),"c",-1).map(r=>r.i),
        v.filter(x=>support(x,v)!=="无").map(r=>r.i)]));
}
for(const rec of Object.values(table)){
    for(let p=0;p<3;p++) for(let w=0;w<5;w++) for(const [a,s,e] of cases)
        output(points(rec,p,w,a,s),e);
}
for(const rec of Object.values(table)) if(rec.panel){
    for(let p=0;p<3;p++) for(const eta of weights) for(const [a,s,e] of cases)
        output(points(rec,p,4,a,s,eta),e);
}
for(const rec of Object.values(table)) if(rec.panel){
    const show=([a,b])=>String(a)+'/'+String(b);
    for(let p=0;p<3;p++) for(const [a,s] of cases)
        console.log(JSON.stringify(intervals(rec,p,a,s).map(x=>[x.i,show(x.lo),show(x.hi)])));
}
"""


def expected(rec, p, w, a, s, e, eta=None):
    g = list(map(Q, rec["g"][p]))
    prices = rec["c"][w]
    if eta is not None:
        panel = rec["panel"]
        prices = panel["c"]
        g = [(u * (1000 - eta) + Q(y) * eta) / 1000 for u, y in zip(g, panel["g"][p], strict=True)]
    g.append(Q(0))
    c = [int(x) * (s if j == a else 100) for j, x in enumerate(prices)] + [0]
    valid = {i: v for i, v in enumerate(c) if g[i] * 1000 >= g[3] * (1000 - e)}
    density = [g[i] / c[i] for i in range(4)] + [Q(0)]
    cuts = {Q(0)} | {
        (g[i] - g[j]) / (c[i] - c[j])
        for i, j in product(range(5), repeat=2)
        if c[i] > c[j] and g[i] >= g[j]
    }
    winners = set()
    for x in cuts:
        values = [g[i] - x * c[i] for i in range(5)]
        winners.update(i for i, z in enumerate(values) if z == max(values))
    return [
        [i for i, x in enumerate(density) if x == max(density)],
        [i for i, x in valid.items() if x == min(valid.values())],
        sorted(winners),
    ]


def extrema(rec, p, a, s):
    panel = rec["panel"]
    fees = [int(x) * (s if j == a else 100) for j, x in enumerate(panel["c"])]
    lines = [(Q(u) / c, Q(v) / c) for u, v, c in zip(rec["g"][p], panel["g"][p], fees, strict=True)]
    lines.append((Q(0), Q(0)))
    knots = {Q(0), Q(1)}
    for (x, y), (u, v) in combinations(lines, 2):
        if x - u != y - v:
            t = (x - u) / (x - u - y + v)
            if 0 < t < 1:
                knots.add(t)
    support = {}
    for t in sorted(knots):
        values = [x * (1 - t) + y * t for x, y in lines]
        for i in range(4):
            if values[i] == max(values):
                support.setdefault(i, []).append(t)
    return {i: (min(ts), max(ts)) for i, ts in support.items()}


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    source = page().split("<script>")[1].split("function paint")[0]
    source += f"\nconst weights={list(WEIGHTS)},cases={[list(row) for row in CASES]};\n" + JS
    out = run(["node", "-"], input=source, capture_output=True, text=True, check=True, timeout=30)
    outputs = [loads(x) for x in out.stdout.splitlines()]
    records = data().values()
    cases = list(product(records, range(3), range(5), CASES))
    paired = [rec for rec in records if "panel" in rec]
    panels = list(product(paired, range(3), WEIGHTS, CASES))
    end = len(cases) + len(panels)
    for result, (rec, p, w, scenario) in zip(outputs[: len(cases)], cases, strict=True):
        assert result == expected(rec, p, w, *scenario)
    for result, (rec, p, weight, scenario) in zip(outputs[len(cases) : end], panels, strict=True):
        assert result == expected(rec, p, 4, *scenario, eta=weight)
    for result, (rec, p, choice) in zip(
        outputs[end:], product(paired, range(3), CASES), strict=True
    ):
        intervals = {i: (Q(lo), Q(hi)) for i, lo, hi in result}
        assert intervals == extrema(rec, p, *choice[:2])
    print(
        "explorer JavaScript checked against rational choices",
        end,
        "and interval diagrams",
        len(outputs) - end,
    )


if __name__ == "__main__":
    main()
