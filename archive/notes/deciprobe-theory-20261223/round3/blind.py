"""T63. No statistical input. Exact small-case adversaries and executable scan."""

from fractions import Fraction as F
from itertools import combinations
from math import comb


def blind_scan(size, limit, budget, price, randbelow, direct):
    """T63 only. direct(i) charges 'price' and reveals one reliable binary bit."""
    if any(type(i) is not int or i < 0 for i in (size, limit, budget, price)) or not price:
        raise ValueError("invalid contract")
    n = min(size, budget // price)
    if not n or not limit:
        return ()
    start = randbelow(size) if n < size else 0
    if type(start) is not int or not 0 <= start < size:
        raise ValueError("invalid rotation")
    out = []
    for j in range(n):
        i = (start + j) % size
        if direct(i):
            out.append(i)
            if len(out) == limit:
                break
    return tuple(out)


def check():
    count = 0
    for size in range(1, 8):
        for n in range(size + 1):
            for k in range(1, size + 1):
                worst = F(0)
                h = min(n, k)
                for m in range(size + 1):
                    for positives in combinations(range(size), m):
                        utility = sum(
                            len(blind_scan(size, k, n, 1, lambda _, s=s: s, positives.__contains__))
                            for s in range(size)
                        )
                        worst = max(worst, min(h, m) - F(utility, size))
                # Independent hypergeometric average on the adversarial layer.
                hits = sum(j * comb(h, j) * comb(size - h, n - j) for j in range(h + 1))
                assert worst == h - F(hits, comb(size, n)) == F(h * (size - n), size)
                count += 1
    print("T63 rotations", count)


def protection():
    # Every deterministic two-step scan, including a stop, on a 4-item domain.
    # Return all hits up to K; dropping hits cannot help the comparison.
    events = range(16)
    actions = range(4)
    for k in (1, 2):
        baseline = [min(k, (y & 3).bit_count()) for y in events]
        covered = 0
        for i in actions:
            rest = [j for j in actions if j != i] + [None]
            for on_hit in rest:
                for on_miss in rest:
                    value = []
                    for y in events:
                        h = (y >> i) & 1
                        j = on_hit if h else on_miss
                        value.append(min(k, h + (((y >> j) & 1) if j is not None else 0)))
                    if all(u >= b for u, b in zip(value, baseline)):
                        assert value == baseline and i in (0, 1)
                        covered += 1
        print("T63 protected", k, covered)


if __name__ == "__main__":
    check()
    protection()
