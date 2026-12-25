"""T85.5. Exact minimax sample sizes for clean-only adoption after a paired pilot.

The game uses counts alone. No population labels are inputs. The dense T71
master and the exhaustive tests are for small games. The fast method uses a
positive triangular system, optional central window and optional band limit.
"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb, lcm

from robust import robust


def _integer(n, lo=0):
    if type(n) is not int or n < lo:
        raise ValueError("out-of-range integer")
    return n


def _avoid(N, n, k):
    return F(comb(N - k, n), comb(N, n))


def _falling(rho, width):
    f = [1]
    for t in range(1, width):
        f.append(f[-1] * (rho - t))
    return f


@dataclass(frozen=True)
class Design:
    parts: tuple[tuple[F, int], ...]
    lower: F
    upper: F
    interval: tuple[int, int]
    band: int


@dataclass(frozen=True)
class Game:
    N: int
    r: int  # required number of avoided full-group direct calls
    L: int  # number of worst-case all-positive groups tolerable
    cap: int  # max paired groups affordable at the gate fee

    def __post_init__(self):
        if _integer(self.N, 1) < _integer(self.r, 1):
            raise ValueError("clean adoption physically impossible")
        _integer(self.L)
        _integer(self.cap)

    @property
    def b(self):
        return min(self.cap, self.N - self.r)

    @property
    def a(self):
        return min(self.b, max(0, self.N - self.r - self.L))

    @property
    def E(self):
        # Also handles a cap below the quality-limited plateau.
        return min(self.N - self.r, self.b + self.L)

    @property
    def rho(self):
        return self.N - self.E

    def q(self, n):
        return _avoid(self.N, n, self.E + 1 - n)

    def _outside(self, u, v):
        # Majorize omitted sums of reciprocal diagonals by geometric series.
        def tail(first, size, ratio):
            assert 0 <= ratio < 1
            return min(size, 1 / (1 - ratio)) / self.q(first)

        N, rho = self.N, self.rho
        z = F(0)
        if self.a < u:
            z += tail(u - 1, u - self.a, F(rho + u - 2, N - u + 2))
        if v < self.b:
            z += tail(v + 1, self.b - v, F(N - v - 1, rho + v + 1))
        return z

    def solve(self, *, width=None, band=None):
        """Use at most width sample sizes and band diagonals. None means all."""
        N, rho = self.N, self.rho
        w = self.b - self.a + 1
        if width is not None:
            w = min(w, _integer(width, 1))
        u = min(self.b - w + 1, max(self.a, (self.E + 2 - w) // 2))
        v = u + w - 1
        s = min(w, rho)
        if band is not None:
            s = min(s, _integer(band, 1))
        f = _falling(rho, s)
        z = [0] * w
        scale = 1
        for i in reversed(range(w)):
            z[i] = scale - sum(f[t] * z[i + t] for t in range(1, min(s, w - i)))
            assert z[i] > 0
            if i:
                scale *= u + i + rho - 1
        counter = 1
        for i in range(w):
            z[i] *= counter
            counter *= N - (u + i)
        total = sum(z)
        parts = tuple((F(x, total), u + i) for i, x in enumerate(z))
        val = self.q(u) * scale / total
        lower = 1 / (1 / val + self._outside(u, v))
        upper = val
        if s < min(w, rho):
            ratio = F(comb(rho - 1, s), comb(u + s + rho - 1, s))
            upper = min(max(self.q(u), self.q(v)), val / (1 - ratio))
        return Design(parts, lower, upper, (u, v), s)

    def frontier(self):
        """Yield (probe cap, optimal risk) for all effective caps 0..b."""
        N, rho, a, b = self.N, self.rho, self.a, self.b
        risk = F(1)
        for n in range(a):
            yield n, risk
            risk *= F(N - n - self.L - 1, N - n)
        assert risk == self.q(a)
        s = min(b - a + 1, rho)
        f = _falling(rho, s)
        z = [0] * s
        left = right = 1
        total = 0
        for i in range(b - a + 1):
            n = a + i
            if i:
                left *= n + rho - 1
                right *= N - n + 1
                total *= n + rho - 1
            y = right - sum(f[t] * z[(i - t) % s] for t in range(1, min(s, i + 1)))
            assert y > 0
            z[i % s] = y
            total += y
            yield n, risk * left / total

    def t71(self, *, calls=None):
        """Independent small-game formulation. The row index j means k=E+1-j."""
        a, b, rho = self.a, self.b, self.rho

        def column(n):
            v = [F(0)] * (b - a + 1)
            z = -self.q(n)
            for j in range(n, max(n - rho, a - 1), -1):
                v[j - a] = z
                z *= F(rho - 1 - (n - j), j + rho - 1) if j else 0
            return tuple(v)

        def oracle(weights):
            # Row j contributes only to columns j..j+rho-1.
            loss = [F(0)] * len(weights)
            for j, w in enumerate(weights, a):
                if not w:
                    continue
                z = w * self.q(j)
                for n in range(j, min(b + 1, j + rho)):
                    loss[n - a] += z
                    z *= F(rho - 1 - (n - j), self.N - n)
            best = a + loss.index(min(loss))
            return column(best), best

        middle = max(a, min(b, (self.E + 1) // 2))
        return robust(
            (0,) * (b - a + 1),
            oracle,
            seed=((column(middle), middle),),
            max_calls=calls,
        )

    def risk(self, parts):
        """Reprice an arbitrary externally supplied law on affordable sample sizes."""
        weights = {}
        for p, n in parts:
            if _integer(n) > self.b or type(p) not in (F, int) or p <= 0:
                raise ValueError("invalid probability or unaffordable sample size")
            weights[n] = weights.get(n, F(0)) + p
        if sum(weights.values()) != 1:
            raise ValueError("need a normalized distribution")

        def start(n):
            return min(self.L, self.N - self.r - n) + 1

        jumps = sorted({start(n) for n in weights})
        risks = [F(0)] * len(jumps)
        N = self.N
        for n, p in weights.items():
            previous = None
            for i in range(bisect_left(jumps, start(n)), len(jumps)):
                k = jumps[i]
                if k > N - n:
                    break
                if previous is None or k != previous + 1:
                    z = p * _avoid(N, n, k)
                else:
                    z *= F(N - n - previous, N - previous)
                previous = k
                risks[i] += z
        return max(risks)

    def draw(self, parts, risk, randbelow):
        """Validate the actual law before spending or drawing any random number."""
        if type(risk) not in (F, int) or not 0 <= risk < 1:
            raise ValueError("invalid risk")
        parts = tuple((p, n) for p, n in parts)
        if self.risk(parts) > risk:
            raise ValueError("sample plan exceeds risk allowance")
        den = lcm(*(p.denominator for p, _ in parts))
        ticket = randbelow(den) if den > 1 else 0
        if _integer(ticket) >= den:
            raise ValueError("invalid random draw")
        for p, n in parts:
            ticket -= int(p * den)
            if ticket < 0:
                return n
        raise AssertionError("invalid distribution")


def _small():
    # Independent LP: all affordable n including dominated choices, all k.
    # Count violating subsets directly rather than using the avoidance formula.
    from itertools import combinations

    from robust import _vertices

    checks = 0
    truncated = 0
    for N in range(1, 6):
        subsets = [tuple(combinations(range(N), n)) for n in range(N)]
        for r in range(1, N + 1):
            for L in range(N + 2):
                curve = dict(Game(N, r, L, N).frontier())
                for b in range(N - r + 1):
                    game = Game(N, r, L, b)
                    costs = []
                    for n, sample in enumerate(subsets[: b + 1]):
                        row = []
                        for k in range(1, N + 1):
                            violated = k > L or (N - n - k) < r
                            count = sum(violated and all(i >= k for i in s) for s in sample)
                            row.append(-F(count, len(sample)))
                        costs.append(row)
                    answer = _vertices((0,) * N, costs)
                    sol = game.solve()
                    dual = game.t71()
                    assert sol.lower == sol.upper == answer == curve[b]
                    assert dual.lower == dual.upper == game.risk(sol.parts) == answer
                    assert dict(map(reversed, dual.parts)) == dict(map(reversed, sol.parts))
                    fixed = min(-min(col) for col in costs)
                    assert (fixed > answer) == (game.b > game.a)
                    for limit in (0, 1):
                        early = game.t71(calls=limit)
                        assert (early.lower or 0) <= answer <= early.upper == game.risk(early.parts)
                    for w in range(1, b + 2):
                        for s in range(1, r + 1):
                            early = game.solve(width=w, band=s)
                            assert early.lower <= answer <= game.risk(early.parts) <= early.upper
                            truncated += 1
                    checks += 1
    print("full LP and T71 checks", checks, "band/window checks", truncated)


def _paths():
    from itertools import combinations, product

    from pilot import Pool, run

    game = Game(4, 2, 1, 2)
    plan = game.solve().parts
    risk = F(3, 10)
    assert plan == ((F(2, 5), 1), (F(3, 5), 2))
    peak = F(0)
    cases = 0
    p = Pool(4, 2, 3, 1, 1)

    def execute(world, parts, draw, budget=16):
        return run(
            (p,),
            budget=budget,
            probe_cap=2,
            min_gain=1,
            misses=2,
            risk=risk,
            randbelow=draw,
            gate=lambda h, i: (None if world[i] == 1 else False, 1),
            direct=lambda h, i: ((int(world[i] in (1, 2)),) * 2, 0 if world[i] == 3 else 3),
            sample_plan=parts,
        )

    for world in product(range(4), repeat=4):
        base = sum(3 for x in world if x != 3)
        wrong = F(0)
        for prob, n in plan:
            for sample in combinations(range(4), n):
                pool = list(range(4))
                # One representative integer ticket and ordering per event.
                tickets = [0 if n == 1 else 2]
                for i in sample:
                    j = pool.index(i)
                    tickets.append(j)
                    pool[j] = pool[-1]
                    pool.pop()
                it = iter(tickets)
                out = execute(world, plan, lambda _, it=it: next(it))
                assert out.sample == (n,) and out.pilot_extra == n and out.spent <= 16
                assert len({x[:3] for x in out.trace}) == len(out.trace)
                assert out.spent == sum(x[3][1] for x in out.trace)
                assert bool(out.selected) == all(world[i] == 0 for i in sample)
                missed = 2 * sum(x in (1, 2) for x in world) - len(out.returned)
                if out.selected:
                    assert out.gain_lower >= 1 and out.missed_upper <= 2
                    if base - out.spent < out.gain_lower or missed > out.missed_upper:
                        wrong += prob / comb(4, n)
                else:
                    assert missed == 0 and out.spent == base + n
                cases += 1
        peak = max(peak, wrong)
    assert peak == risk

    def no_draw(_):
        raise AssertionError("unexpected sample")

    clean = (0,) * 4
    assert execute(clean, plan, no_draw, 15).spent == 12
    for bad in ((), ((1, 0),), ((1, 2),), ((1, 3),), ((1.0, 1),), ((2, 1), (-1, 2))):
        try:
            execute(clean, bad, no_draw)
        except ValueError:
            continue
        raise AssertionError("invalid law accepted")
    print("paired paths", cases, "peak", peak, "invalid plans rejected", 6)


def _examples():
    game = Game(8, 2, 3, 4)
    sol = game.solve()
    assert sol.lower == sol.upper == F(5, 126)
    assert sol.parts == ((F(4, 9), 3), (F(5, 9), 4))
    fixed = min(game.risk(((1, n),)) for n in range(5))
    assert fixed == F(1, 14)
    early = game.t71(calls=1)
    print("N=8 fixed", fixed, "mixed", sol.upper, "T71 first call", early.lower, early.upper)
    print("risk by cap", " ".join(str(v) for _, v in Game(8, 2, 3, 8).frontier()))
    large = Game(25000, 2501, 1000, 25000)
    truncated = large.solve(width=256, band=8)
    assert truncated.upper < truncated.lower * (1 + F(1, 50_000_000))
    print("N=25000 interval", truncated.interval, "band", truncated.band, "relative gap < 2e-8")


if __name__ == "__main__":
    _small()
    _paths()
    _examples()
