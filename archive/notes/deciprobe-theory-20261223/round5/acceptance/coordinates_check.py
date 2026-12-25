"""T117. Independent affine recombination checks and public query regressions."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

from engine.coordinates import Coordinates
from engine.explain import describe
from engine.wire import parse, sample
from engine.workflow import Work, compare, optimize
from optimizer import _extremes


def mesh():
    rng = Random(117)
    trials = vertices = decompositions = 0
    for n in range(1, 6):
        for _ in range(10):
            rows = []
            for _ in range(2):
                a = tuple(rng.randint(-4, 4) for _ in range(n))
                v = F(sum(a), n)
                rows.append((a, v - F(rng.randrange(5), 3), v + F(rng.randrange(5), 2)))
            vs = _extremes(n, rows)
            axes = Coordinates(vs, rows, False)
            trials += 1
            vertices += len(vs)
            for start in (*vs, (F(1, n),) * n):
                weights = axes.weights(start)
                assert sum(weights) == 1 and min(weights) >= 0
                assert sum(w > 0 for w in weights) <= n
                for j in range(n):
                    assert sum(weights[k] * vs[k][j] for k in range(len(vs))) == start[j]
                decompositions += 1
            for z in range(8):
                # Known feasible via a different convex combination and a permuted
                # list of vertices. Check random affine objective values directly.
                w = [rng.randrange(1, 20) for _ in vs]
                point = tuple(
                    sum(v[i] * p for v, p in zip(vs, w, strict=True)) / sum(w) for i in range(n)
                )
                direction = tuple(rng.randint(-20, 20) for _ in range(n))
                reverse = replace(axes, vertices=vs[::-1])
                q = reverse.weights(point)
                score = sum(
                    q[i] * sum(x * y for x, y in zip(direction, v, strict=True))
                    for i, v in enumerate(reverse.vertices)
                )
                assert score == sum(x * y for x, y in zip(direction, point, strict=True))
                assert sum(x > 0 for x in q) <= n
                decompositions += 1
    print("affine polytopes", trials, "vertices", vertices, "decompositions", decompositions)


def query(p, by_row, constraint, *, weighted=True):
    d = sample()
    hyp = d["hypotheses"]
    if constraint is not None:
        hyp["summaries"] = constraint
    hyp["source"]["kind"] = "envelope"
    for i, row in enumerate(hyp["rows"]):
        row["mass"] = [] if by_row else [1 - i, i]
    if weighted:
        d["target"]["prior"] = [str(p), str(1 - p)]
    else:
        d["target"] = {"risk": "worst", "priorities": ["utility", "cost"], "randomize": True}
    d["restrict"] = {"disabled_keys": ["view"]}
    return parse(d)[0]


def plans():
    work = Work(None)
    counts = bad = cuts = 0
    for i, by_row in product(range(9), (False, True)):
        p = F(i, 8)
        truth = max(p, 1 - p)
        exact = optimize(query(p, False, None), work=work)
        assert exact.lower == truth
        for limits in ([], [[[1, 0], str(p), str(p)]], [[[1, 0], str(p / 2), str((1 + p) / 2)]]):
            t = query(p, by_row, limits)
            # compare() reuses the already compiled model for the second language.
            for job in (t, t.bind()):
                r = optimize(job, work=work)
                assert r.lower == r.upper == truth
                data = describe(r)
                assert data["contract"]["prior"] == (p, 1 - p)
                assert data["model"]["coordinate_order"] == (
                    "input rows" if by_row else "input columns"
                )
                if p != F(1, 2):
                    assert data["predicted"]["tickets"][0]["first"]["keys"] == (
                        f"S0.0.{int(p < F(1, 2))}",
                    )
                cheaper = optimize(job, work=Work(0))
                assert cheaper.ready and cheaper.lower <= truth <= cheaper.upper
                cuts += 1
            counts += 1
        if i != 4:
            try:
                optimize(query(p, by_row, [[[1, 0], "1/2", "1/2"]]), work=work)
            except ValueError as error:
                assert "input prior" in str(error)
                bad += 1
            else:
                raise AssertionError("out-of-range mixture accepted")
    print("input priors", counts, "bounded selections", cuts, "inconsistent rejected", bad)


def multivariate():
    # Raw and row probabilities differ from the number of generated vertices.
    d = sample()
    h = d["hypotheses"]
    h["source"]["kind"] = "envelope"
    h["rows"][0]["mass"] = [0, 1, "1/2"]
    h["rows"][1]["mass"] = [1, 0, "1/2"]
    h["summaries"] = [[[1, 0, 0], "1/10", "1/2"]]
    d["target"].update(prior=["1/5", "7/10", "1/10"], epsilon="1/4")
    t, w = parse(d)
    x = compare(t, work=w, kinds=("view",))
    assert x.enabled.lower == 1 and x.disabled.lower == F(3, 4)
    assert x.gain == (F(1, 4),) * 2
    assert len(x.enabled.result.graph.model.axes.vertices) == 4
    strict = replace(t, target=replace(t.target, epsilon=F(1, 5)))
    y = compare(strict, work=w, kinds=("view",))
    assert y.disabled.status == "PROMISE_CONFLICT" and y.enabled.ready
    envelope = optimize(query(None, True, [[[1, 0], "3/4", 1]], weighted=False), work=Work(None))
    assert envelope.lower == F(3, 4)
    print("3 generators 4 vertices, value of view 1/4, stricter quality infeasible without view")


if __name__ == "__main__":
    mesh()
    plans()
    multivariate()
