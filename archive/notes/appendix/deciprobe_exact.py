#!/usr/bin/env python3
"""DeciProbe small exact example. Run with Python 3.9+ (standard library).
All probabilities and utilities use Fraction. No model calls or user data.
The solver sees posteriors, never the hidden witness. It implements the
restricted toy protocol in DeciProbe-proof-brief.md, not production S2.
"""
from fractions import Fraction as F
from functools import lru_cache
from time import perf_counter
from math import comb

ZERO = F(0)
ONE = F(1)


def check(condition, description):
    if not condition:
        raise AssertionError(description)


def solve(n, m, accuracy):
    """Exactly one true record, n candidates, m units; D costs 1, W costs m-1."""
    a = F(accuracy)
    check(2 <= m < n and F(1, n) <= a <= 1, "outside theorem domain")
    wrong = (1 - a) / (n - 1)
    # State: posterior, budget, witnessed positive via D, can still request W.
    root = ((F(1, n),) * n, m, False, True)

    def stop(state):
        return ONE if state[2] else -ONE  # U = 2*TP-1, K=1, no false returns

    def actions(state):
        p, b, confirmed, unused = state
        if confirmed or not b:
            return
        for i, prob in enumerate(p):
            if prob == 0:  # already checked or known impossible
                continue
            hit = tuple(F(j == i) for j in range(n))
            branches = [(prob, (hit, b - 1, True, unused))]
            if prob < 1:
                miss = tuple(ZERO if j == i else x / (1 - prob)
                             for j, x in enumerate(p))
                branches.append((1 - prob, (miss, b - 1, False, unused)))
            yield 'D' + str(i + 1), branches
        if unused and b >= m - 1:
            branches = []
            for z in range(n):
                joint = tuple(x * (a if j == z else wrong) for j, x in enumerate(p))
                mass = sum(joint)
                if mass:
                    post = tuple(x / mass for x in joint)
                    branches.append((mass, (post, b - m + 1, False, False)))
            yield 'W', branches

    def values(state, continuation):
        yield 'stop', stop(state)
        for name, branches in actions(state):
            check(sum(w for w, _ in branches) == 1, "kernel not normalized")
            check(all(sum(s[0]) == 1 and 0 <= s[1] < state[1] for _, s in branches),
                  "invalid posterior or cost")
            yield name, sum(w * continuation(s) for w, s in branches)

    @lru_cache(None)
    def optimal(state):
        return max(value for _, value in values(state, optimal))

    @lru_cache(None)
    def greedy_action(state):
        # Deterministic tie-break by listing order: stop, D1...Dn, W.
        return max(values(state, stop), key=lambda item: item[1])[0]

    @lru_cache(None)
    def greedy_value(state):
        name = greedy_action(state)
        if name == 'stop':
            return stop(state)
        branches = dict(actions(state))[name]
        return sum(w * greedy_value(s) for w, s in branches)

    @lru_cache(None)
    def accumulated_gap(state):
        # One-step deviation against the optimal continuation, along greedy paths.
        name = greedy_action(state)
        local = optimal(state) - dict(values(state, optimal))[name]
        check(local >= 0, "negative Bellman action gap")
        if name == 'stop':
            return local
        return local + sum(w * accumulated_gap(s)
                           for w, s in dict(actions(state))[name])

    v = optimal(root)
    g = greedy_value(root)
    gap = accumulated_gap(root)
    q = dict(values(root, optimal))
    # Independent, closed-form calculations are only used for tests.
    check(v == 2 * max(F(m, n), a) - 1, "optimal value differs from theorem")
    check(q['D1'] == g == 2 * F(m, n) - 1, "direct plan value")
    check(q['W'] == 2 * a - 1, "group followed by verification")
    check(gap == v - g, "performance difference identity")
    check(greedy_action(root) == 'D1', "one-step rule should prefer D")
    best = [verb for verb, value in [('D', q['D1']), ('W', q['W'])] if value == v]
    return '/'.join(best), v, g, gap, optimal.cache_info().currsize


def other_checks():
    # Same marginal prevalence, three distributions of J in a 10-item group.
    k, p, rho = 10, F(1, 10), F(3, 10)
    for name, dist in [
        ('cluster', {0: 1-p, k: p}),
        ('iid', {j: comb(k, j)*p**j*(1-p)**(k-j) for j in range(k+1)}),
        ('spread', {1: ONE})]:
        check(sum(dist.values()) == 1 and sum(j*w for j,w in dist.items()) == k*p,
              "bad group distribution")
        expected = rho + sum(w for j,w in dist.items() if j > 0)
        check(expected == rho + 1 - dist.get(0, ZERO), "S1 cost identity")
        print(f"S1 {name:7} expected cost ratio = {expected}")
    # Perfect information with fixed outside option mu in [0,A].
    A, Fp = 2, 1
    p, mu = F(2, 5), F(1, 2)
    gain = lambda x: max(ZERO, A*x - Fp*(1-x) - mu)
    evpi = p*gain(ONE) + (1-p)*gain(ZERO) - gain(p)
    check(evpi == min(p*(A-mu), (1-p)*(Fp+mu)), "perfect verification bound")
    print("perfect verification bound =", evpi)


def main():
    started = perf_counter()
    print("n m  accuracy best  V*  Vgreedy  gap  cached_states")
    cases = [(4, 3, a) for a in [F(5, 8), F(3, 4), F(7, 8), ONE]]
    cases.extend([(3, 2, F(1, 3)), (5, 2, F(2, 5)), (6, 4, F(5, 6))])
    for n, m, a in cases:
        print(n, m, a, *solve(n, m, a))
    other_checks()
    print(f"PASS: {len(cases)} tiny instances; elapsed {perf_counter()-started:.4f}s")


if __name__ == '__main__':
    main()
