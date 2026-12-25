"""Deterministic small-model and complexity witnesses for T143–T146.

Tests use direct finite scenario recursion or vertex enumeration as independent
references. No real data, production imports, GPU calls, randomness or I/O.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache, reduce
from itertools import combinations, product
from math import comb, prod
from operator import or_

if __package__:
    from .adaptive import plan, run_stars, star_value
    from .join import forecast, split_bound, static_upper
    from .probe import choose
    from .sampling import ModelSampler
else:
    from adaptive import plan, run_stars, star_value
    from join import forecast, split_bound, static_upper
    from probe import choose
    from sampling import ModelSampler


def raises(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError("expected exception")


def direct_probe(rows, d, k):
    """All legal histories, including spending a low-tier call after several misses."""
    signals = sorted({z for z, _, _ in rows})
    all_actions = tuple(range(d))

    def hit(remaining, i):
        return sum(w for _, y, w in remaining if y & (1 << i))

    def scan(remaining, actions, t, enabled):
        return max(
            hit(remaining, i)
            + best(
                tuple(row for row in remaining if not row[1] & (1 << i)),
                tuple(j for j in actions if j != i),
                t - 2,
                enabled,
            )
            for i in actions
        )

    def buy(remaining, actions, t):
        return sum(
            best(tuple(row for row in remaining if row[0] == z), actions, t - 1, False)
            for z in signals
        )

    @cache
    def best(remaining, actions, t, enabled):
        if t < 2 or not remaining or not actions:
            return 0
        return max(
            scan(remaining, actions, t, enabled), buy(remaining, actions, t) if enabled else 0
        )

    b = 2 * k + 2
    scores = (
        best(rows, all_actions, b, False),
        buy(rows, all_actions, b),
        scan(rows, all_actions, b, True),
    )
    best.cache_clear()
    return scores


def inspect_probe(rows, d, k):
    no, now, first = direct_probe(rows, d, k)
    for mode in (False, True):
        result = choose(rows, d, k, exact=mode)
        union = sum(1 << j for j in result.no_probe.columns)
        assert len(set(result.no_probe.columns)) == len(result.no_probe.columns) <= k + 1
        assert sum(w for _, y, w in rows if y & union) == result.no_probe.lo
        for (low, high), opt in zip(
            ((result.no_probe.lo, result.no_probe.hi), result.now, result.scan),
            (no, now, first),
            strict=True,
        ):
            assert low <= opt <= high
            if mode:
                assert low == high
        if result.decision == "MUST_PROBE_FIRST":
            assert now > first
        elif result.decision == "SKIP_SUFFICES":
            assert no >= now
        elif result.decision == "PROBE_STRICTLY_USEFUL_DELAY_OK":
            assert first == now > no
        elif result.decision == "PROBE_STRICTLY_USEFUL_TIMING_OPEN":
            assert now > no
        else:
            assert result.decision == "UNDECIDED" and not mode
        if len(result.after) <= 2 and k <= 2 and now > no:
            assert now > first
        for z, c in result.after.items():
            cell = [(bits, w) for tag, bits, w in rows if z == tag]
            all_lists = tuple(combinations(range(d), min(k, d)))
            for i, bound in enumerate((*c.first, c.best)):
                route = bound.columns
                assert len(set(route)) == len(route) <= k and (i == d or route[0] == i)
                union = sum(1 << j for j in route)
                assert sum(w for y, w in cell if y & union) == bound.lo
                truth = max(
                    sum(w for y, w in cell if any(y >> j & 1 for j in sub))
                    for sub in all_lists
                    if i == d or i in sub
                )
                assert bound.lo <= truth <= bound.hi
                if mode:
                    assert bound.lo == truth
    return choose(rows, d, k).decision


def probes():
    counts = Counter()
    for n in range(1, 4):
        for signs in ((0, 1, 0), (2, 1, 0)):
            for masks in product(range(1 << n), repeat=3):
                for k in range(1, n + 1):
                    rows = tuple(zip(signs, masks, (2, 3, 1), strict=True))
                    counts[inspect_probe(rows, n, k)] += 1
    special = ((0, 1, 1), (0, 2, 1), (0, 4, 1), (1, 8, 1), (1, 16, 1), (1, 32, 1))
    for common in (False, True):
        rows = tuple((z, y | (64 if common and y in (1, 8) else 0), w) for z, y, w in special)
        assert direct_probe(rows, 7, 3) == ((5, 6, 6) if common else (4, 6, 5))
        inspect_probe(rows, 7, 3)
    raises(ValueError, choose, ((0, 8, 1),), 3, 2)
    padded = 0
    # Cover decision before padding, then all paid first branches after padding.
    for m in range(1, 4):
        for d in range(2, 4):
            for sets in combinations(range(1 << m), d):
                for k in range(2, d + 1):
                    yes = any(reduce(or_, s) == (1 << m) - 1 for s in combinations(sets, k))
                    slots = [x | (1 << (m + i)) for x in sets for i in range(k)]
                    n = len(slots)
                    rows = [(1, (1 << n) - 1, 2)]
                    for j in range(k + 1):
                        backup = 1 << (n + j)
                        rows.append((0, backup, 1))
                        for u in range(m + k):
                            hit = sum(1 << i for i, s in enumerate(slots) if s >> u & 1)
                            rows.append((1, backup | hit, 1))
                    result = choose(rows, n + k + 1, k, exact=True)
                    assert result.no_probe.lo == result.mass - 2
                    assert result.scan == (result.mass - 2,) * 2
                    if yes:
                        assert result.now == (result.mass - 1,) * 2
                        assert result.decision == "MUST_PROBE_FIRST"
                    else:
                        assert result.now[1] <= result.mass - 3
                        assert result.decision == "SKIP_SUFFICES"
                    padded += 1
    print(
        "T143 histories",
        sum(counts.values()),
        sorted(counts.items()),
        "timing",
        2,
        "padded",
        padded,
    )


def endpoint_rows(left, right, edges):
    """Expand all hidden vertices explicitly. No independence between edge bits assumed."""
    scores = tuple(F(x) for x in (*left, *right))
    rows = defaultdict(int)
    for bits in product((0, 1), repeat=len(scores)):
        mass = prod(
            p.numerator if b else p.denominator - p.numerator
            for b, p in zip(bits, scores, strict=True)
        )
        if mass:
            y = sum(1 << e for e, (i, j) in enumerate(edges) if bits[i] and bits[len(left) + j])
            rows[y] += mass
    return rows


def optimal(rows, n, b, k):
    """Exact Bellman on paid positive/negative histories for arbitrary S0 graphs."""
    ys = tuple(rows)
    active = sum(1 << i for i in range(len(ys)))
    columns = tuple(sum(1 << j for j, y in enumerate(ys) if y >> i & 1) for i in range(n))

    @cache
    def weight(mask):
        return sum(rows[y] for j, y in enumerate(ys) if mask >> j & 1)

    @cache
    def solve(mask, cols, t, slots):
        if not mask or not cols or not t or not slots:
            return 0
        answer = 0
        for i in range(n):
            if not cols >> i & 1:
                continue
            positive = mask & columns[i]
            if not positive:
                continue
            unused = cols ^ (1 << i)
            score = weight(positive)
            score += solve(positive, unused, t - 1, slots - 1)
            score += solve(mask ^ positive, unused, t - 1, slots)
            answer = max(answer, score)
        return answer

    flex = solve(active, (1 << n) - 1, b, k)
    solve.cache_clear()
    weight.cache_clear()
    fixed = max(
        sum(w * min(k, sum(y >> i & 1 for i in subset)) for y, w in rows.items())
        for subset in combinations(range(n), min(b, n))
    )
    return F(fixed, sum(rows.values())), F(flex, sum(rows.values()))


def graph_hardness():
    cases = restores = bisections = 0
    half = F(1, 2)
    for side in (1, 2, 3):
        domain = tuple(product(range(side), repeat=2))
        fair = [half] * side
        for mask in range(1 << len(domain)):
            edges = tuple(e for j, e in enumerate(domain) if mask >> j & 1)
            rows = endpoint_rows(fair, fair, edges)
            total = 1 << (2 * side)
            misses = rows[0]
            hit = F(total - misses, total)
            assert forecast(fair, fair, edges, 1).expected_hits == hit
            calls = forecast(fair, fair, edges, 1).expected_calls
            full = fair + [half]
            with_last = forecast(full, full, edges + ((side, side),), 1)
            assert with_last.expected_calls - calls == 1 - hit
            cases += 1
            for k in (2, 3, 4):
                shift = F(0)
                for t in range(k):
                    graph = edges + tuple((i, i) for i in range(side, side + t))
                    probs = fair + [half] * t
                    value = forecast(probs, probs, graph, k).expected_hits
                    shift += comb(k - 1, t) * 4**t * (-3) ** (k - 1 - t) * value
                assert (k - shift) * total == misses
                restores += 1
            if not edges or side > 2:
                continue
            # Compare the first class against a single expensive independent edge.
            # Solve the actual K=1 finite graph by all feasible static subsets.
            lo, hi = 0, total
            while lo < hi:
                t = (lo + hi) // 2
                q = F(2 * t + 1, 2 * total)
                ext = endpoint_rows(fair + [q], fair + [1], edges + ((side, side),))
                m = len(edges)
                src = max(sum(w for y, w in ext.items() if y & s) for s in range(1, 1 << m))
                alt = sum(w for y, w in ext.items() if y >> m)
                assert src != alt
                if src > alt:
                    lo = t + 1
                else:
                    hi = t
            assert lo == total - misses
            bisections += 1
    print("T144 graphs", cases, "quota inversions", restores, "first-action recoveries", bisections)
    # One-sided degree-two reduction from ordinary independent sets.
    vertices = 4
    domain = tuple(combinations(range(vertices), 2))
    for shape in range(1 << len(domain)):
        original = tuple(e for i, e in enumerate(domain) if shape >> i & 1)
        count = sum(
            all(not bits[i] or not bits[j] for i, j in original)
            for bits in product((0, 1), repeat=vertices)
        )
        clones = (vertices + 1) * len(original)
        incidence = tuple(
            (v, i * (vertices + 1) + k)
            for i, e in enumerate(original)
            for k in range(vertices + 1)
            for v in e
        )
        zero = forecast([half] * vertices, [half] * clones, incidence, 1).pmf[0]
        assert zero * (1 << (vertices + clones)) % (1 << (vertices + 1)) == count
    print("T144 incidence reductions", 1 << len(domain))


def enumerate_draws(sampler):
    """Enumerate every integer dispatch of the sampler without a pseudo-RNG."""

    class Need(Exception):
        pass

    law = defaultdict(F)

    def branch(prefix, mass):
        data = iter(prefix)

        def draw(n):
            try:
                return next(data)
            except StopIteration as exc:
                raise Need(n) from exc

        try:
            value = sampler.draw(draw)
        except Need as ask:
            n = ask.args[0]
            for u in range(n):
                branch(prefix + (u,), mass / n)
            return
        law[value] += mass

    branch((), F(1))
    assert sum(law.values()) == 1
    return law


def sampling_checks():
    checks = 0
    domain = tuple(product(range(2), repeat=2))
    for left, right in (
        ((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2))),
        ((F(0), F(2, 3)), (F(1, 3), F(1))),
    ):
        for mask in range(16):
            edges = tuple(e for i, e in enumerate(domain) if mask >> i & 1)
            rows = endpoint_rows(left, right, edges)
            for k in range(5):
                sampler = ModelSampler(left, right, edges, k)
                law = enumerate_draws(sampler)
                true = F(
                    sum(w * min(k, y.bit_count()) for y, w in rows.items()), sum(rows.values())
                )
                assert sum(z * p for z, p in law.items()) == true
                var = sum((z - true) ** 2 * p for z, p in law.items())
                if 0 < k < len(edges):
                    assert var <= F(len(edges) - k, k) * true**2
                else:
                    assert var == 0
                checks += 1
    test = ModelSampler((1,), (1, F(1, 2)), ((0, 0), (0, 1)), 1)
    eps, risk = F(1, 2), F(1, 4)
    assert test.schedule(eps, risk) == (3, 64)
    raises(OverflowError, test.estimate, eps, risk, lambda n: 0, max_samples=191)
    assert test.estimate(eps, risk, lambda n: 0, max_samples=192) == F(3, 4)
    print("T144 model draw laws", checks)


def frontier_checks():
    left = (F(1, 2), F(2, 3))
    right = (F(1, 3), F(3, 4), F(1, 2))
    edges = tuple(product(range(2), range(3)))
    rows = endpoint_rows(left, right, edges)
    ok = outside = 0
    for code in product((-1, 0, 1), repeat=6):
        paid = tuple((*edges[i], y) for i, y in enumerate(code) if y >= 0)
        ids = tuple(i for i in reversed(range(len(edges))) if code[i] < 0)
        todo = tuple(edges[i] for i in ids)
        keep = {
            y: w
            for y, w in rows.items()
            if all(x < 0 or x == y >> i & 1 for i, x in enumerate(code))
        }
        if not keep:
            raises(ValueError, forecast, left, right, todo, 1, paid=paid)
            outside += 1
            continue
        for k in (0, 1, 2, None):
            out = forecast(left, right, todo, k, paid=paid)
            cap = min(len(todo), k) if k is not None else len(todo)
            dist, calls = [0] * (cap + 1), 0
            for y, w in keep.items():
                hits = 0
                for i in ids:
                    if hits >= cap:
                        break
                    calls += w
                    hits += y >> i & 1
                dist[hits] += w
            assert out.pmf == tuple(F(z, sum(keep.values())) for z in dist)
            assert out.expected_calls == F(calls, sum(keep.values()))
            assert out.evidence_probability == F(sum(keep.values()), sum(rows.values()))
            ok += 1
    n = 500
    chain = tuple(e for i in range(n) for e in ((i, i), (i + 1, i)))
    left, right = [F(1, 2)] * (n + 1), [F(1, 2)] * n
    data = forecast(left, right, chain, 8, width_limit=2)
    a, c = 0, 1
    for _ in range(len(chain) + 3):
        a, c = c, a + c
    assert data.pmf[0] == F(a, 1 << (len(chain) + 1))
    assert data.max_bag == 2 and sum(data.pmf) == 1
    raises(OverflowError, forecast, left, right, chain[::2] + chain[1::2], 8, width_limit=2)
    raises(ValueError, forecast, left, right, chain[:1] * 2, 1)
    raises(ValueError, forecast, left, right, chain[:1], 1, paid=((0, 0, 1),))
    raises(ValueError, forecast, left, right, ((0, -1),), 1)
    print(
        "T145 forecasts",
        ok,
        "outside",
        outside,
        "path edges, width, cells, transitions",
        len(chain),
        data.max_bag,
        data.peak_states,
        data.transitions,
    )
    cases, cuts, unresolved = 0, 0, 0
    left = (F(1, 2), F(2, 3))
    right = (F(1, 3), F(1, 2), F(2, 5))
    for mask in range(1 << len(edges)):
        base = tuple(e for j, e in enumerate(edges) if mask >> j & 1)
        rows = endpoint_rows(left, right, base)
        for k in (0, 1, 2, 3, 6):
            target = F(sum(w * min(k, y.bit_count()) for y, w in rows.items()), sum(rows.values()))
            for order in (base, base[::2] + base[1::2]):
                for width in (2, 3, 4):
                    interval = split_bound(left, right, order, k, width=width)
                    assert interval.lower <= target <= interval.upper
                    assert interval.max_bag <= width
                    cases += 1
                    cuts += interval.segments > 1
                    unresolved += interval.lower < interval.upper
    print("T145 split bounds", cases, "cut", cuts, "open", unresolved)


def policy_mass(policy, rows, edges):
    labels = {e: i for i, e in enumerate(edges)}
    total = 0
    for y, w in rows.items():
        seen = []

        def observe(i, j, seen=seen, y=y):
            seen.append((i, j))
            return y >> labels[i, j] & 1

        ids = range(policy.budget)
        run = policy.run(ids, ids, edges, observe)
        assert run.status == "STOP"
        assert run.calls == tuple(seen)
        assert len(run.calls) == len(set(run.calls)) <= policy.budget
        assert tuple(e for e in run.calls if y >> labels[e] & 1) == run.returned
        assert len(run.returned) <= policy.quota
        total += w * len(run.returned)
    return F(total, sum(rows.values()))


def compact_relaxation(b, k, p, q):
    """Independent uncompressed action-shaped recursion, all four actions eligible."""

    @cache
    def v(t, a, c, done):
        if not t or done >= k:
            return F(min(done, k))
        result = F(done)
        for i, j in product((0, 1), repeat=2):
            if (i == 0 and not a) or (j == 0 and not c) or (not (i or j) and a * c == done):
                continue
            w = p**i * q**j
            result = max(
                result, (1 - w) * v(t - 1, a, c, done) + w * v(t - 1, a + i, c + j, done + 1)
            )
        return result

    value = v(b, 0, 0, 0)
    v.cache_clear()
    return value


def stars():
    cases = paths = 0
    for b in range(1, 4):
        for p, q in ((F(1, 2), F(1, 2)), (F(1, 3), F(2, 3))):
            for forest in (True, False):
                graph = tuple(
                    (i, j + i * b if forest else j) for i, j in product(range(b), repeat=2)
                )
                rows = endpoint_rows([p] * b, [q] * (b * b if forest else b), graph)
                for k in range(1, b + 1):
                    target = star_value(b, k, p, q)
                    fixed, flex = optimal(rows, len(graph), b, k)
                    assert fixed <= target <= flex
                    if k >= 2:
                        z = p * q
                        tail = sum(
                            comb(b - 2, t) * z**t * (1 - z) ** (b - 2 - t) for t in range(k - 1)
                        )
                        assert flex - fixed >= z * (q - z) * tail > 0
                    if forest:
                        assert target == flex
                    total = 0
                    for y, weight in rows.items():

                        def observe(i, j, y=y, graph=graph):
                            return y >> graph.index((i, j)) & 1

                        r = run_stars(b, k, graph, observe)
                        assert r.status == "STOP" and len(r.calls) <= b
                        assert len({j for _, j in r.calls}) == len(r.calls)
                        assert tuple(e for e in r.calls if observe(*e)) == r.returned
                        total += len(r.returned) * weight
                        paths += 1
                    assert F(total, sum(rows.values())) == target
                    cases += 1
    for b in range(2, 42, 2):
        for k in (1, b // 2, b):
            p, q = F(1, b), F(1, 2)
            assert star_value(b, k, p, q) >= F(k, 20)
    for b in (8, 16, 32, 64):
        for k in (1, 2, 4):
            p, q = F(1, b**2), F(b - 1, b)
            value = star_value(b, k, p, q)
            lower = (1 + (k - 1) * q) * F(b - k + 1, b) * (1 - p * q) ** (b - k)
            assert value / (b * p * q) >= lower
    assert star_value(2, 2, F(3, 4), F(1, 4)) < plan(2, 2, F(3, 4), F(1, 4)).expected_hits
    raises(ValueError, run_stars, 2, 1, [(0, 0), (1, 1)], lambda i, j: 1)
    assert run_stars(1, 1, [(0, 0)], lambda i, j: None).status == "UNSUPPORTED"
    print("T146 stars", cases, "paths", paths, "gap checks", 60)


def posterior_checks():
    """Directly condition all paid sign patterns, including later activated endpoints."""
    edges = tuple(product(range(2), range(3)))
    half = F(1, 2)
    checks = strict = 0
    for left, right in (
        ((half, half), (half, half, half)),
        ((F(2, 3), F(1, 4)), (F(1, 3), F(2, 5), F(4, 5))),
        ((F(0), F(1)), (half, F(1), F(1))),
    ):
        rows = endpoint_rows(left, right, edges)
        for code in product((-1, 0, 1), repeat=6):
            keep = {
                y: w
                for y, w in rows.items()
                if all(x < 0 or x == y >> i & 1 for i, x in enumerate(code))
            }
            if not keep:
                continue
            yes = tuple(e for i, e in enumerate(edges) if code[i] == 1)
            used = tuple(e for i, e in enumerate(edges) if code[i] >= 0)
            a, c = {i for i, _ in yes}, {j for _, j in yes}
            old_l, old_r = {i for i, _ in used} - a, {j for _, j in used} - c
            for i, (x, z) in enumerate(edges):
                if code[i] >= 0:
                    continue
                upper = (1 if x in a else left[x]) * (1 if z in c else right[z])
                actual = F(sum(w for y, w in keep.items() if y >> i & 1), sum(keep.values()))
                assert actual <= upper
                if x not in old_l and z not in old_r:
                    assert actual == upper
                strict += actual < upper
                checks += 1
    fair = [half] * 2
    after = forecast(fair, fair, [(0, 1), (1, 1)], 2, paid=((0, 0, 0), (1, 0, 1)))
    assert after.evidence_probability == F(1, 8) and after.pmf == (half, half, 0)
    both = forecast(fair, fair, [(0, 1), (1, 1)], 2, paid=((0, 0, 0), (1, 0, 0)))
    assert both.pmf[2] == F(1, 10) and both.expected_hits == F(2, 5)
    print("T146 conditional bounds", checks, "strict", strict, "ratio checks", 12)


def matching_checks():
    half = F(1, 2)
    domain = tuple(product(range(3), repeat=2))
    count = recovered = 0
    for left, right in (
        ((half,) * 3, (half,) * 3),
        ((half, 1, 1), (1, half, 1)),
        ((F(1, 3), F(2, 3), F(1, 3)), (F(2, 3), F(1, 3), F(0))),
    ):
        for mask in range(1 << len(domain)):
            edges = tuple(e for i, e in enumerate(domain) if mask >> i & 1)
            for b in range(1, 4):
                bound, top, found = static_upper(left, right, edges, b, 1)
                raw, _, naive = static_upper(left, right, edges, b, 1, resolve_ties=False)
                assert bound == raw and len(top) == min(b, len(edges))
                best = sorted((left[i] * right[j] for i, j in edges), reverse=True)[:b]
                assert sorted((left[i] * right[j] for i, j in top), reverse=True) == best
                assert found == any(
                    len({i for i, _ in s}) == len(s) == len({j for _, j in s})
                    and sorted((left[i] * right[j] for i, j in s), reverse=True) == best
                    for s in combinations(edges, len(top))
                )
                assert found == (len({i for i, _ in top}) == len(top) == len({j for _, j in top}))
                recovered += found and not naive
                count += 1
    print("T146 matching witnesses", count, "recovered by ties", recovered)


def orientation_checks():
    graph = tuple(product(range(2), repeat=2))
    forward, swapped = F(3, 4), F(1, 4)
    a = endpoint_rows((forward,) * 2, (swapped,) * 2, graph)
    c = endpoint_rows((swapped,) * 2, (forward,) * 2, graph)
    assert sum(a.values()) == sum(c.values()) == 256
    frontier = set()
    for first in range(4):
        rest = set(range(4)) - {first}
        for miss, hit in product(rest, repeat=2):
            pair = []
            for rows in (a, c):
                reward = 0
                for y, w in rows.items():
                    first_bit = y >> first & 1
                    second = hit if first_bit else miss
                    reward += w * (first_bit + (y >> second & 1))
                pair.append(reward)
            frontier.add(tuple(pair))
    assert (123, 99) in frontier and (99, 123) in frontier
    assert max(map(sum, frontier)) == 222
    assert max(min(x) for x in frontier) == 99
    for rows in (a, c):
        assert optimal(rows, 4, 2, 2) == (F(96, 256), F(123, 256))
    print("T146 direction policies", 36, "pure maximin", 99, "mixed", 111, "oracle", 123)


def adaptive_checks():
    half = F(1, 2)
    tiny = blocks = programs = relax = 0
    for left, right in (
        ((half, half), (half, half, half)),
        ((F(2, 3), F(1, 4)), (F(1, 3), F(2, 5), F(4, 5))),
        ((F(0), F(1)), (half, F(1), F(1))),
    ):
        domain = tuple(product(range(2), range(3)))
        for shape in range(1 << len(domain)):
            edges = tuple(e for i, e in enumerate(domain) if shape >> i & 1)
            rows = endpoint_rows(left, right, edges)
            for b in range(1, 4):
                for k in range(1, b + 1):
                    fixed, flex = optimal(rows, len(edges), b, k)
                    hi, _, matched = static_upper(left, right, edges, b, k)
                    policy = plan(b, k, max(left), max(right))
                    assert fixed <= hi and (not matched or fixed == hi)
                    if k >= min(b, len(edges)):
                        assert fixed == hi
                    elif all(0 < x < 1 for x in (*left, *right)):
                        assert matched == (fixed == hi)
                    assert fixed <= flex <= policy.expected_hits and flex <= k * fixed
                    if k == 1:
                        assert fixed == flex
                    tiny += 1
    for p, q in ((half, half), (F(2, 3), F(1, 4)), (F(1, 4), F(2, 3)), (F(1), half), (F(0), F(1))):
        for b in range(1, 5):
            edges = tuple(product(range(b), repeat=2))
            left, right = [p] * b, [q] * b
            rows = endpoint_rows(left, right, edges)
            for k in range(1, b + 1):
                opt = plan(b, k, p, q)
                fixed, flex = optimal(rows, len(edges), b, k)
                assert (
                    flex == opt.expected_hits and fixed == static_upper(left, right, edges, b, k)[0]
                )
                assert flex == policy_mass(opt, rows, edges)
                if k >= 2 and 0 < p < 1 and 0 < q < 1:
                    z = p * q
                    tail = sum(comb(b - 2, j) * z**j * (1 - z) ** (b - 2 - j) for j in range(k - 1))
                    assert flex - fixed >= z * (max(p, q) - z) * tail > 0
                blocks += 1
                programs += len(rows)
            varied_l, varied_r = left[:], right[:]
            varied_l[-1] = F(1, 3)
            varied_r[0] = F(4, 5)
            lo = plan(b, b, min(varied_l), min(varied_r))
            hi = plan(b, b, max(varied_l), max(varied_r))
            rows = endpoint_rows(varied_l, varied_r, edges)
            fixed, flex = optimal(rows, len(edges), b, b)
            assert lo.expected_hits <= policy_mass(lo, rows, edges) <= flex <= hi.expected_hits
            programs += len(rows)
    for p, q in ((half, half), (F(4, 5), F(2, 7)), (F(2, 5), F(9, 10))):
        for b in range(1, 10):
            for k in range(1, b + 1):
                assert plan(b, k, p, q).expected_hits == compact_relaxation(b, k, p, q)
                relax += 1
    opt = plan(2, 2, half, half)
    assert opt.expected_hits == F(9, 16)
    assert plan(2, 1, half, half).expected_hits == F(7, 16)
    assert plan(0, None, half, half).expected_hits == 0
    assert plan(2, 0, half, half).expected_hits == 0
    raises(OverflowError, plan, 1000, None, half, half, state_limit=100)
    raises(ValueError, opt.run, (0, 1), (0, 1), ((0, 0),), lambda i, j: 1)
    assert (
        opt.run((0, 1), (0, 1), product(range(2), repeat=2), lambda i, j: None).status
        == "UNSUPPORTED"
    )
    # A proof by the product model never grants direct evidence. Force a
    # contradictory negative on the first known-positive cross edge.
    conflict = plan(8, 8, half, half)
    seen_left, seen_right = set(), set()

    def observe(i, j):
        old = i in seen_left and j in seen_right
        seen_left.add(i)
        seen_right.add(j)
        return int(not old)

    path = conflict.run(range(8), range(8), product(range(8), repeat=2), observe)
    assert path.status == "UNSUPPORTED" and len(path.calls) == len(path.returned) + 1
    h = 8
    count = h * h
    p = F(1, h)
    alpha = 1 - (1 - p * p) ** count
    tail = sum(comb(count, t) * p**t * (1 - p) ** (count - t) for t in range(h // 2, count + 1))
    assert alpha >= F(1, 2) and tail >= F(1, 2)
    # Lower bound on E[TP] of the four-stage list with b=K=4h².
    lower = alpha * tail**2 * (1 + h + h * h // 4)
    assert lower > 4
    demo = plan(32, 8, F(1, 3), F(2, 3))
    print("T146 graph caps", tiny, "full blocks", blocks, "paths", programs, "relaxations", relax)
    print("T146 b=32 K=8 states", len(demo.action), "optimal expected hits", demo.expected_hits)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    probes()
    graph_hardness()
    sampling_checks()
    frontier_checks()
    stars()
    posterior_checks()
    matching_checks()
    orientation_checks()
    adaptive_checks()


if __name__ == "__main__":
    main()
