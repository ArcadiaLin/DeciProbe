"""T85.6. Synthetic design only. No pilot.run integration or dispatch.

All-clean adoption is certain. A separately declared cap may allow a nonzero
probability of missing the requested net savings even in that clean population.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

from sample_game import Game


def _fraction(x):
    if type(x) not in (int, F) or not 0 <= x <= 1:
        raise ValueError("explicit rational probability in [0, 1] required")
    return F(x)


@dataclass(frozen=True)
class Frontier:
    risk: F
    strong: F
    unrestricted: F
    clean_loss: F
    kappa: F
    # Deliberately not an executable sample_plan. Entries are (size, probability).
    sizes: tuple[tuple[int, F], ...]

    def required_clean_loss(self, threshold):
        """Smallest all-clean risk cap compatible with a requested worst risk."""
        target = _fraction(threshold)
        if target >= self.strong:
            return F(0)
        if target < self.unrestricted:
            return None
        return (1 - target / self.strong) / self.kappa


def frontier(game, *, clean_cap):
    """Solve T85.6 for one explicit all-clean risk cap. At least one group remains."""
    if type(game) is not Game:
        raise TypeError("expected sample_game.Game")
    clean_cap = _fraction(clean_cap)
    N, r = game.N, game.r
    D, last = N - r, min(N - 1, game.cap)
    if last <= D:
        old = game.solve()
        v = old.lower
        return Frontier(v, v, v, F(0), F(0), tuple((n, p) for p, n in old.parts))

    a = max(0, D - game.L)
    size = D - a + 1
    den = comb(N, last)
    q = tuple(F(comb(j + r - 1, last), den) for j in range(a, D + 1))
    diag = tuple(F(comb(j + r - 1, j), comb(N, j)) for j in range(a, D + 1))

    def right(i):
        j = a + i
        v = diag[i]
        for t in range(1, min(r, size - i)):
            v *= F(r - t, N - j - t + 1)
            yield i + t, v

    # Forward substitution for the original positive dual.
    y = [F(1)] * size
    for i in range(size):
        y[i] /= diag[i]
        for j, v in right(i):
            y[j] -= y[i] * v
    assert min(y) > 0
    S = sum(y)
    kappa = 1 - sum(y[i] * q[i] for i in range(size))
    assert 0 < kappa < 1
    unrestricted = 1 / (S + kappa)
    charged = min(clean_cap, unrestricted)
    risk = (1 - kappa * charged) / S

    # Backward substitution for equal risk on all retained non-clean rows.
    p = [risk - charged * z for z in q]
    for i in reversed(range(size)):
        p[i] = (p[i] - sum(v * p[j] for j, v in right(i))) / diag[i]
    assert min(p) > 0 and sum(p) + charged == 1
    policy = tuple((a + i, v) for i, v in enumerate(p))
    if charged:
        policy += ((last, charged),)
    return Frontier(risk, 1 / S, unrestricted, charged, kappa, policy)


def _small():
    """Original full LP. Count avoiding subsets without the triangular identities."""
    from robust import _vertices

    checks = improved = 0
    for n in range(1, 5):
        samples = [tuple(combinations(range(n), j)) for j in range(n)]
        for r in range(1, n + 1):
            D = n - r
            for L, cap in product(range(n + 2), range(n + 1)):
                game = Game(n, r, L, cap)
                table = []
                for j, subsets in enumerate(samples[: cap + 1]):
                    row = []
                    for k in range(n + 1):
                        # Bad indices are [0,k). They are all missed or all open.
                        violates = k > L or n - j - k < r
                        count = sum(violates and all(i >= k for i in s) for s in subsets)
                        row.append(-F(count, len(subsets)))
                    table.append(tuple(row))
                clean = table[: D + 1]
                extra = table[D + 1 :]
                for eps in (0, F(1, 20), F(1, 3), 1):
                    # Vertices of the simplex subject to total extra mass <= eps.
                    options = list(clean)
                    if eps == 1:
                        options.extend(extra)
                    elif eps:
                        for x, y in product(clean, extra):
                            options.append(
                                tuple((1 - eps) * u + eps * v for u, v in zip(x, y, strict=True))
                            )
                    value = _vertices((0,) * (n + 1), options)
                    answer = frontier(game, clean_cap=eps)
                    assert answer.strong == game.solve().upper
                    assert answer.risk == value
                    assert (answer.risk < answer.strong) == bool(eps and extra)
                    assert answer.clean_loss <= eps
                    assert answer.required_clean_loss(answer.risk) == answer.clean_loss
                    assert answer.required_clean_loss(0) is None
                    assert answer.required_clean_loss(answer.strong) == 0
                    losses = [-sum(p * table[j][k] for j, p in answer.sizes) for k in range(n + 1)]
                    assert max(losses) == value and losses[0] == answer.clean_loss
                    checks += 1
                    improved += value < answer.strong
    print("original LP checks", checks, "strict improvements", improved)


def _paths():
    """Enumerate paid synthetic outcomes. Every action gets a separate charge."""
    N, c, g, d, width, M, cap = 4, 3, 1, 1, 2, 2, 3
    r, reserve = (N * g + d + c - 1) // c, N * (c + g)
    game = Game(N, r, M // width, cap)
    # (gate outcome, direct count). None is a failed gate.
    cells = ((False, 0), (True, 1), (None, 2), (False, 1), (False, 2))
    paths = 0
    for eps in (0, F(1, 10), 1):
        design = frontier(game, clean_cap=eps)
        peak = F(0)
        for world in product(cells, repeat=N):
            error = F(0)
            for n, p in design.sizes:
                assert n < N and n * g <= cap
                for sample in combinations(range(N), n):
                    spent = 0
                    kept = 0
                    adoption = True
                    for i in sample:
                        opened, positives = world[i]
                        adoption &= opened is False and not positives
                        spent += g + c
                        kept += positives
                    for i in range(N):
                        if i in sample:
                            continue
                        opened, positives = world[i]
                        if adoption:
                            spent += g
                        if not adoption or opened is not False:
                            spent += c
                            kept += positives
                    missed = sum(v for _, v in world) - kept
                    assert spent <= reserve
                    if not adoption:
                        assert missed == 0 and spent == N * c + n * g
                    elif missed > M or N * c - spent < d:
                        error += p / comb(N, n)
                    paths += 1
            if world == (cells[0],) * N:
                assert error == design.clean_loss
            peak = max(peak, error)
        assert peak == design.risk
        print("clean cap", eps, "actual clean loss", design.clean_loss, "worst", peak)
    print("paid synthetic paths", paths)


def _examples():
    smallest = frontier(Game(2, 2, 0, 1), clean_cap=1)
    assert smallest.sizes == ((0, F(1, 3)), (1, F(2, 3)))
    print("two groups", smallest.strong, smallest.unrestricted)
    example = frontier(Game(39, 2, 0, 38), clean_cap=1)
    assert example.required_clean_loss(F(1, 20)) == F(1, 20)
    assert example.sizes == ((37, F(19, 20)), (38, F(1, 20)))
    gain = sum(p * ((39 - n) * 20 - 39) for n, p in example.sizes)
    assert gain == 0
    print("39 groups", example.strong, example.unrestricted, "mean clean saving", gain)


if __name__ == "__main__":
    _small()
    _paths()
    _examples()
