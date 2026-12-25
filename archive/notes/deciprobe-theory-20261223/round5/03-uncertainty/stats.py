"""T96. Conditional evidence on externally supplied, finite public hypotheses.

Rows are hypotheses, never undispatched observations of the actual backend.
Only 06 owns the paid prefix. Alternatives here must already be hard-feasible.
"""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType


class Unsupported(ValueError):
    """A paid receipt is outside the supplied hard rows."""


def _seq(items):
    if isinstance(items, (AbstractSet, Mapping, str, bytes)):
        raise TypeError("ordered sequence required")
    return tuple(items)


def _exact(x):
    if type(x) not in (int, F):
        raise TypeError("integer or Fraction required")
    return F(x)


def _vec(values, width):
    values = tuple(map(_exact, _seq(values)))
    if len(values) != width:
        raise ValueError("wrong vector length")
    return values


def _menu(menu, width):
    if not isinstance(menu, Mapping) or not menu:
        raise ValueError("nonempty mapping of hard-valid plans required")
    return {key: _vec(v, width) for key, v in menu.items()}


@dataclass(frozen=True)
class Source:
    name: str
    version: str
    scope: str
    unit: str
    basis: str
    kind: str

    def __post_init__(self):
        if not all(
            type(x) is str and x.strip()
            for x in (self.name, self.version, self.scope, self.unit, self.basis, self.kind)
        ) or self.kind not in {"declared", "envelope", "ranking"}:
            raise ValueError("missing source declaration or unsupported evidence kind")


@dataclass(frozen=True)
class Catalog:
    source: Source
    mass: tuple

    def __post_init__(self):
        if type(self.source) is not Source:
            raise TypeError("source provenance required")
        matrix = tuple(tuple(map(_exact, _seq(row))) for row in _seq(self.mass))
        if (
            not matrix
            or not matrix[0]
            or any(min(col) < 0 or sum(col) != 1 for col in zip(*matrix, strict=True))
        ):
            raise ValueError("supply nonnegative probability columns summing to one")
        object.__setattr__(self, "mass", matrix)

    def condition(self, paid=(), predict=None):
        """Match only the already purchased waves, in their public order."""
        ev = Evidence(self, tuple(range(len(self.mass))), ())
        for wave, z in _seq(paid):
            hash(z)
            children = ev.branches(wave, predict)
            if z not in children:
                raise Unsupported("unknown paid feedback")
            ev = children[z]
        return ev


@dataclass(frozen=True)
class Comparison:
    status: str
    values: Mapping
    intervals: Mapping
    winners: tuple
    common: tuple
    quality: Mapping


@dataclass(frozen=True)
class Evidence:
    catalog: Catalog
    rows: tuple
    paid: tuple

    @property
    def mass(self):
        return tuple(map(sum, zip(*(self.catalog.mass[i] for i in self.rows), strict=True)))

    @property
    def active(self):
        return tuple(j for j, p in enumerate(self.mass) if p)

    def posterior(self, prior):
        """A supplied prior is always a root mixture, not a local mixture."""
        p = _vec(prior, len(self.mass))
        if min(p) < 0 or sum(p) != 1:
            raise ValueError("expected a root distribution")
        w = tuple(x * y for x, y in zip(p, self.mass, strict=True))
        total = sum(w)
        return tuple(x / total for x in w) if total else None

    def branches(self, wave, predict):
        """predict(row_index, wave) represents the hypothetical *public* receipt."""
        hash(wave)
        groups = {}
        for i in self.rows:
            groups.setdefault(predict(i, wave), []).append(i)
        return {
            z: Evidence(self.catalog, tuple(rows), self.paid + ((wave, z),))
            for z, rows in groups.items()
        }

    def mean(self, values):
        v = _vec(values, len(self.catalog.mass))
        return tuple(
            sum(self.catalog.mass[i][j] * v[i] for i in self.rows) / likelihood
            if likelihood
            else None
            for j, likelihood in enumerate(self.mass)
        )

    def impact(self, before, after):
        """Root increments replacing one suffix, assuming its prefix is followed.

        Multiply separately by the probability of selecting the prefix policy.
        No division by zero and no implicit renewal of any ex ante slack.
        """
        n = len(self.catalog.mass)
        old, new = _vec(before, n), _vec(after, n)
        return tuple(
            sum(self.catalog.mass[i][j] * (new[i] - old[i]) for i in self.rows)
            for j in range(len(self.catalog.mass[0]))
        )

    def _laws(self, prior):
        if prior is None:
            return tuple(((j, F(1)),) for j in self.active)
        posterior = self.posterior(prior)
        return () if posterior is None else (tuple((j, w) for j, w in enumerate(posterior) if w),)

    def compare(self, menu, *, floor=None, prior=None):
        """Compare one scalar. A floor on that scalar is reported separately."""
        vectors = _menu(menu, len(self.catalog.mass))
        floor = None if floor is None else _exact(floor)
        means = {key: self.mean(v) for key, v in vectors.items()}
        laws = self._laws(prior)
        scores = {
            k: tuple(sum(w * vs[j] for j, w in law) for law in laws) for k, vs in means.items()
        }
        limits = {k: (min(v), max(v)) if v else None for k, v in scores.items()}
        maxima = tuple(map(max, zip(*scores.values(), strict=True)))
        winners = tuple(
            tuple(k for k, v in scores.items() if v[j] == x) for j, x in enumerate(maxima)
        )
        ranking = self.catalog.source.kind == "ranking"
        common = tuple(k for k, v in scores.items() if v == maxima) if laws and not ranking else ()
        if not laws:
            status = "ZERO_MASS"
        elif ranking:
            status = "RANKING_ONLY"
        elif prior is not None:
            status = "PRIOR_OPTIMUM"
        elif common:
            status = "COMMON_OPTIMUM"
        else:
            status = "NEED_PREFERENCE_OR_SIGNAL"
        quality = {}
        if floor is not None:
            for k, interval in limits.items():
                if ranking or interval is None:
                    quality[k] = "UNKNOWN"
                else:
                    low, high = interval
                    quality[k] = "PASS" if low >= floor else "FAIL" if high < floor else "UNKNOWN"
        return Comparison(
            status,
            MappingProxyType(means),
            MappingProxyType(limits),
            winners,
            common,
            MappingProxyType(quality),
        )

    def probe(self, wave, predict, menu, after, *, debit=None, prior=None):
        """Gain over the strongest no-probe plan in each law, with all debits applied.

        menu: plan -> payoff vector on original rows.
        after: feedback -> plan -> post-probe payoff vector on original rows.
        debit: optional vector of additional nonnegative charges in objective units.
        No conversion of money to quality is inferred.
        """
        if self.catalog.source.kind == "ranking":
            raise ValueError("rankings cannot certify gains")
        n = len(self.catalog.mass)
        before = _menu(menu, n)
        children = self.branches(wave, predict)
        if not isinstance(after, Mapping) or children.keys() != after.keys():
            raise ValueError("need continuations for precisely the hard feedback set")
        plans = {z: _menu(after[z], n) for z in children}
        debit = (F(0),) * n if debit is None else _vec(debit, n)
        if min(debit) < 0:
            raise ValueError("negative debit")
        laws = self._laws(prior)
        if not laws:
            return None
        mass = self.mass
        weights = tuple(
            {i: sum(w * self.catalog.mass[i][j] / mass[j] for j, w in law) for i in self.rows}
            for law in laws
        )
        target = tuple(
            max(sum(v[i] * w for i, w in row.items()) for v in before.values()) for row in weights
        )
        contributions = {
            z: {
                k: tuple(sum(row[i] * (v[i] - debit[i]) for i in child.rows) for row in weights)
                for k, v in plans[z].items()
            }
            for z, child in children.items()
        }
        return _protect(contributions, target)


@dataclass(frozen=True)
class Probe:
    target: tuple
    individual: tuple
    lower: F
    upper: F
    pure: Mapping
    gains: tuple
    support: tuple
    mixture: tuple
    rounding: F


def _envelope(actions):
    """Rightmost slope at zero and ordered switches of the upper envelope."""
    by_slope = {}
    for k, (x, y) in actions.items():
        d = x - y
        if d not in by_slope or y > by_slope[d][0]:
            by_slope[d] = y, k
    hull = []
    for slope in sorted(by_slope):
        y, k = by_slope[slope]
        while hull:
            left, old, b, _ = hull[-1]
            cross = (b - y) / (slope - old)
            if left is None or cross > left:
                break
            hull.pop()
        hull.append((cross if hull else None, slope, y, k))
    start = 0
    while start + 1 < len(hull) and hull[start + 1][0] <= 0:
        start += 1
    return hull[start][3], tuple((t, k) for t, _, _, k in hull[start + 1 :] if t < 1)


def _protect(cells, target):
    h = len(target)

    def value(rule):
        return tuple(
            sum(actions[rule[z]][j] for z, actions in cells.items()) - t
            for j, t in enumerate(target)
        )

    individual = tuple(
        sum(max(v[j] for v in actions.values()) for actions in cells.values()) - t
        for j, t in enumerate(target)
    )
    if h != 2:
        # One law is exact. For >2 laws these are only a sufficient witness
        # and a separating bound, not an implicit choice of prior.
        rule = MappingProxyType(
            {z: max(actions, key=lambda k, a=actions: min(a[k])) for z, actions in cells.items()}
        )
        gains = value(rule)
        j = individual.index(min(individual))
        support = tuple(F(k == j) for k in range(h))
        return Probe(
            target,
            individual,
            min(gains),
            min(individual),
            rule,
            gains,
            support,
            ((F(1), rule),),
            min(individual) - min(gains),
        )

    rule, events = {}, []
    for z, actions in cells.items():
        rule[z], switches = _envelope(actions)
        events.extend((t, z, key) for t, key in switches)
    x, y = value(rule)
    if x < y:
        for t, z, key in sorted(events, key=lambda event: event[0]):
            a, b = cells[z][rule[z]]
            c, d = cells[z][key]
            u, v = x + c - a, y + d - b
            if u >= v:
                jump = (u - v) - (x - y)
                p = (u - v) / jump
                left = MappingProxyType(rule.copy())
                rule[z] = key
                right = MappingProxyType(rule)
                mix = tuple((w, plan) for w, plan in ((p, left), (1 - p, right)) if w)
                pure, gains = (left, (x, y)) if x >= v else (right, (u, v))
                high = t * x + (1 - t) * y
                error = t * (1 - t) * jump
                assert high - min(gains) == min((1 - t) * (y - x), t * (u - v)) <= error
                return Probe(
                    target, individual, min(gains), high, pure, gains, (t, 1 - t), mix, error
                )
            rule[z] = key
            x, y = u, v
        support = F(1), F(0)
    else:
        support = F(0), F(1)
    pure = MappingProxyType(rule)
    return Probe(
        target, individual, min(x, y), min(x, y), pure, (x, y), support, ((F(1), pure),), F(0)
    )
