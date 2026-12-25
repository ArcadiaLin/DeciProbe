"""T117. Keep named input priors aligned with a compiled moment polytope."""

from dataclasses import dataclass
from fractions import Fraction as F

from physical import dist, dot, exact, ordered


@dataclass(frozen=True)
class Coordinates:
    """One row per vertex, in the *compiled* model order. No backend access."""

    vertices: tuple
    summaries: tuple
    by_row: bool

    def __post_init__(self):
        vs = tuple(tuple(map(exact, ordered(v))) for v in ordered(self.vertices))
        if not vs or type(self.by_row) is not bool:
            raise ValueError("missing mixture coordinates")
        d = len(vs[0])
        rows = tuple(
            (tuple(map(exact, ordered(a))), exact(b), exact(c))
            for a, b, c in ordered(self.summaries)
        )
        if any(len(a) != d or b > c for a, b, c in rows):
            raise ValueError("inconsistent summary coordinates")
        object.__setattr__(self, "vertices", vs)
        object.__setattr__(self, "summaries", rows)
        for v in vs:
            if min(self._slacks(dist(v, d))) < 0:
                raise ValueError("inconsistent mixture vertex")

    def _slacks(self, point):
        slack = list(point)
        for row, lo, hi in self.summaries:
            z = dot(row, point)
            slack.extend((z - lo, hi - z))
        return tuple(slack)

    def weights(self, prior):
        """Move within the current face until another inequality binds.

        Non-unique vertex representations all give the same input prior.
        At most d (input dimension) nonzero weights are needed.
        """
        d = len(self.vertices[0])
        start = x = dist(prior, d)
        if min(self._slacks(x)) < 0:
            raise ValueError("input prior inconsistent with declared mixture bounds")
        if not self.summaries:
            # The simplex may have been reordered, even for empty summaries.
            result = tuple(x[v.index(1)] for v in self.vertices)
        else:
            residual = F(1)
            coefficients = [F(0)] * len(self.vertices)
            for _ in range(d):
                sx = self._slacks(x)
                for i, v in enumerate(self.vertices):
                    sv = self._slacks(v)
                    if all(a or not b for a, b in zip(sx, sv, strict=True)):
                        break
                else:
                    raise ArithmeticError("no vertex in active face")
                if v == x:
                    coefficients[i] += residual
                    break
                t = min(a / b for a, b in zip(sx, sv, strict=True) if b)
                if not 0 < t < 1:
                    raise ArithmeticError("invalid face step")
                coefficients[i] += t * residual
                residual *= 1 - t
                x = tuple((a - t * b) / (1 - t) for a, b in zip(x, v, strict=True))
            else:
                raise ArithmeticError("active face did not shrink")
            result = tuple(coefficients)
        if tuple(dot(result, col) for col in zip(*self.vertices, strict=True)) != start:
            raise ArithmeticError("model probabilities changed during compilation")
        return dist(result, len(self.vertices))
