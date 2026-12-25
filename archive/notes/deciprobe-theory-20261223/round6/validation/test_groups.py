"""Independent integer enumeration over all group wirings, no independence required."""

from collections import defaultdict
from itertools import combinations_with_replacement

import pytest

from round6.adapters.synthetic import TIERS, make_domain
from round6.statistics.behavior import MissingEvidence
from round6.statistics.groups import Summary, quota_envelope, recover
from system.v2.catalog import StructureStats


def test_multi_class():
    cases = 0
    for k in range(2, 7):
        # (branch, true positives present, true positives retrieved)
        worlds = [
            (b, y, h)
            for y in range(2, k + 1)
            for b in range(3)
            for h in ((0,) if b == 0 else ((1,) if y == k else (0, 1)) if b == 1 else (y,))
        ]
        for n in range(1, 5):
            seen = defaultdict(list)
            for rows in combinations_with_replacement(worlds, n):
                shape = tuple(sum(row[0] == b for row in rows) for b in range(3))
                present = sum(row[1] for row in rows)
                missed = sum(row[1] - row[2] for row in rows)
                seen[shape, present, missed].append(tuple(row[2] for row in rows))
            for (shape, present, missed), possibilities in seen.items():
                summary = Summary(((0,) * 3, (0,) * 3, shape), n, k, "counts")
                stats = StructureStats(
                    "S2", "ref", k, (0, 0, n), {}, {(2, 1): present}, {}, {(2, 1): missed}
                )
                for pay in [
                    list(range(k + 1)),
                    [min(2, j) for j in range(k + 1)],
                    [j * (2 * k - j) for j in range(k + 1)],
                ]:
                    scores = [sum(pay[x] for x in xs) / n for xs in possibilities]
                    assert quota_envelope(stats, summary, pay) == (min(scores), max(scores))
                    cases += 1
    assert cases > 5000


def test_recovery():
    _, cat, _ = make_domain()
    stats = cat.structures["S2", TIERS[-1], 4]
    target = recover(stats)
    branch = stats.branch
    pooled = {
        k: sum(branch[i][k] * n for i, n in enumerate(stats.n_groups)) for k in stats.branches
    }
    stats.branch = {
        i: {
            k: (n * branch[i][k] + 2 * (pooled[k] + 1) / (target.count + 3)) / (n + 2)
            for k in stats.branches
        }
        for i, n in enumerate(stats.n_groups)
    }
    assert recover(stats).branches == target.branches
    stats.n_members[0, 0] -= 1
    with pytest.raises(MissingEvidence, match="tail"):
        recover(stats)
