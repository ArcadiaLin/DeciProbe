"""T144. Estimate capped hits for one fixed scan using the declared product law only."""

from bisect import bisect_right
from fractions import Fraction
from math import ceil, prod

if __package__:
    from .join import limit, probability
else:
    from join import limit, probability


class ModelSampler:
    """No access to target scores. Caller supplies independent uniform integer draws."""

    def __init__(self, left, right, edges, k):
        self.left, self.right = tuple(map(probability, left)), tuple(map(probability, right))
        self.edges = tuple(edges)
        if len(set(self.edges)) != len(self.edges):
            raise ValueError("repeated reference key")
        self.cap = limit(k, len(self.edges))
        den = prod(p.denominator for p in (*self.left, *self.right))
        total = 0
        self.cdf = []
        for i, j in self.edges:
            if type(i) is not int or not 0 <= i < len(self.left):
                raise ValueError("invalid left endpoint")
            if type(j) is not int or not 0 <= j < len(self.right):
                raise ValueError("invalid right endpoint")
            weight = self.left[i] * self.right[j]
            total += weight.numerator * (den // weight.denominator)
            self.cdf.append(total)
        self.mean = Fraction(total, den)

    def draw(self, randbelow):
        if not self.cap or not self.mean:
            return Fraction(0)
        if self.cap == len(self.edges):
            return self.mean
        slot = bisect_right(self.cdf, randbelow(self.cdf[-1]))
        u, v = self.edges[slot]

        def conditioned(probs, forced):
            return tuple(
                i == forced or randbelow(p.denominator) < p.numerator for i, p in enumerate(probs)
            )

        x = conditioned(self.left, u)
        y = conditioned(self.right, v)
        count = sum(x[i] and y[j] for i, j in self.edges)
        return self.mean * min(count, self.cap) / count

    def schedule(self, epsilon, delta):
        """Odd block count, block size. Exact branches use one deterministic return."""
        eps, risk = probability(epsilon), probability(delta)
        if not 0 < eps < 1 or not 0 < risk < 1:
            raise ValueError("expected two tolerances strictly between 0 and 1")
        if not self.mean or self.cap in (0, len(self.edges)):
            return 1, 1
        blocks = 1
        while risk.numerator * (1 << blocks) < risk.denominator:
            blocks += 2
        size = ceil(16 * (len(self.edges) - self.cap) / (self.cap * eps**2))
        return blocks, size

    def estimate(self, epsilon, delta, randbelow, *, max_samples):
        blocks, size = self.schedule(epsilon, delta)
        if type(max_samples) is not int or max_samples < blocks * size:
            raise OverflowError("insufficient allowance for requested guarantee")
        values = [sum(self.draw(randbelow) for _ in range(size)) / size for _ in range(blocks)]
        return sorted(values)[blocks // 2]
