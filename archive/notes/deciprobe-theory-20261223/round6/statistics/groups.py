"""T128. Ordered group gates, no hidden assumption of independent members."""

from dataclasses import dataclass
from math import isfinite

from system.v2.utility import g, logit, sigmoid

from .behavior import MissingEvidence
from .mixed_groups import decode_counts


@dataclass(frozen=True)
class Summary:
    # Each count tuple gives (close, one, full) for a reference count class.
    branches: tuple[tuple[int, int, int], ...]
    count: int
    k: int
    recovered: str

    def weight(self, j):
        return sum(row[j] for row in self.branches) / self.count


def recover(stats) -> Summary:
    """Decode V2 two-pseudo-group smoothing only if all integer checks succeed."""
    if any(
        sum(stats.n_members.get((c, y), 0) for y in (0, 1)) != n * stats.k
        for c, n in enumerate(stats.n_groups)
    ):
        raise MissingEvidence("mixed tail groups: need actual-length strata")
    k, versions = decode_counts(stats)
    summaries = {}
    for encoding, rows in versions:
        if not all(
            r.full_members == k * r.full and r.short_members == k * (r.closed + r.one) for r in rows
        ):
            continue
        counts = tuple((r.closed, r.one, r.full) for r in rows)
        summary = Summary(counts, sum(stats.n_groups), k, encoding)
        try:
            quota_envelope(stats, summary, (0.0,) * (k + 1))
        except MissingEvidence:
            continue
        summaries.setdefault(counts, summary)
    if len(summaries) != 1:
        raise MissingEvidence("unidentified gate histogram")
    return next(iter(summaries.values()))


def quota_envelope(stats, summary, values):
    """Sharp integer bounds on sum of a concave count payoff divided by group count."""
    k = summary.k
    if len(values) != k + 1 or values[0] != 0 or any(not isfinite(v) for v in values):
        raise ValueError("one finite payoff per count, zero for empty")
    if any(values[j - 1] + values[j + 1] > 2 * values[j] + 1e-10 for j in range(1, k)):
        raise ValueError("need discrete concavity")
    v = values
    low = high = 0.0
    for c, (z, a, b) in enumerate(summary.branches):
        lost = stats.n_skip.get((c, 1), 0)
        hits = stats.n_members.get((c, 1), 0) - lost
        if c == 0:
            continue
        if c == 1:
            if not 0 <= hits - b <= a:
                raise MissingEvidence("single-positive totals inconsistent")
            low += hits * v[1]
            high += hits * v[1]
            continue
        # x = # correct single verifications in the >=2-positive class.
        lo = max(0, hits - b * k, 2 * (z + a) - lost)
        hi = min(a, hits - 2 * b)
        if lo > hi or lost > k * z + (k - 1) * a:
            raise MissingEvidence("multi-positive totals inconsistent")
        low += lo * v[1]
        high += hi * v[1]
        if b:
            if k == 2:
                low += b * v[2]
                high += b * v[2]
            else:
                ends, extra = divmod(hits - lo - 2 * b, k - 2)
                low += ends * v[k] + (b - ends) * v[2] + v[2 + extra] - v[2]
                mid, extra = divmod(hits - hi, b)
                high += (b - extra) * v[mid] + (extra * v[mid + 1] if extra else 0)
    return low / summary.count, high / summary.count


def noisy_linear(board, stats, summary, theta):
    """Uncapped plug-in only. Uses historical prevalence and compressed skip scores."""
    q = board.job.q
    counts = [sum(stats.n_members.get((c, y), 0) for c in range(3)) for y in (0, 1)]
    pi = counts[1] / sum(counts)
    first = board.model.scan(stats.tier, pi, q.A, q.F, theta=theta)
    recovered = []
    for y, rate in enumerate((first.accept_y0, first.accept_y1)):
        skipped = 0.0
        for c in range(3):
            ns = stats.n_skip.get((c, y), 0)
            if not ns:
                continue
            xs = stats.skip_p.get((c, y), ())
            if not len(xs):
                raise MissingEvidence("missing skipped scores")

            def accepted(x):
                if theta is not None:
                    x = sigmoid((1 + theta[0]) * logit(x) + theta[1])
                return g(x, q.A, q.F) >= 0

            skipped += ns * sum(accepted(x) for x in xs) / len(xs)
        # Subsampled histograms can be incompatible. Never invent a negative count.
        kept = counts[y] * rate - skipped
        if (
            kept < -1e-9
            or kept > counts[y] - sum(stats.n_skip.get((c, y), 0) for c in range(3)) + 1e-9
        ):
            raise MissingEvidence("compressed marginals incompatible")
        recovered.append(max(0.0, kept))
    return (q.A * recovered[1] - q.F * recovered[0]) / summary.count
