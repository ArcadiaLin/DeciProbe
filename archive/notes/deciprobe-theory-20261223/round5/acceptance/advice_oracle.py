"""T120 synthetic oracle. One unit pays for one exact reference bit.

Model i can attain utility one exactly by asking for an identity in masks[i]
and returning that hit. Every positive-weight ticket of an optimal lottery
must do so too. A common optimum for a label therefore exists exactly when
all masks carrying that label intersect. Choosing one identity per label
gives a hitting set, and any hitting set gives a valid labeling.
"""

from functools import reduce
from itertools import combinations, combinations_with_replacement, product
from operator import and_, or_


def _masks(masks):
    if type(masks) not in (tuple, list) or any(type(m) is not int or m <= 0 for m in masks):
        raise ValueError("ordered nonempty positive-bit masks required")
    return tuple(masks)


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def minimum(masks: tuple[int, ...]) -> int:
    """Brute-force minimum number of identities hitting every positive mask."""
    masks = _masks(masks)
    bits = tuple(_bits(reduce(or_, masks, 0)))
    for size in range(min(len(masks), len(bits)) + 1):
        for subset in combinations(bits, size):
            chosen = sum(subset)
            if all(m & chosen for m in masks):
                return size
    raise AssertionError("one hit from each nonempty mask must suffice")


def build(masks: tuple[int, ...], n: int, randomize: bool = False):
    """Build a finite Task with original model order, including repeated masks.

    Bit j is candidate j. No prior or realized model index is supplied.
    """
    from engine.compile_query import Capabilities, Hypotheses
    from engine.contract import Contract
    from engine.stats import Source
    from engine.workflow import Task
    from generate import Domain, direct
    from optimizer import Demand
    from physical import Bill, Budget, Query, World

    masks = _masks(masks)
    if type(n) is not int or n <= 0 or not masks or any(m.bit_length() > n for m in masks):
        raise ValueError("nonempty models and a domain covering their bits required")
    if type(randomize) is not bool:
        raise ValueError("declare private lottery permission")

    domain = Domain(f"advice/{n}", "filter", tuple((str(i),) for i in range(n)))
    q = Query(Budget(Bill(exec=1)), k=1, min_score=1, tp=1, fp=1, fn=0)
    c = Contract(domain, q, 0, "synthetic-reference-bit")
    keys = tuple(direct(j, 0) for j in range(n))
    device = Capabilities(
        "unit/v1",
        (0,),
        1,
        lambda r: "AVAILABLE",
        lambda s, batch: (1,) * len(batch),
        True,
        guaranteed=frozenset(keys),
    )
    rows = []
    for i, m in enumerate(masks):
        truth = tuple((m >> j) & 1 for j in range(n))
        mass = tuple(int(i == j) for j in range(len(masks)))
        reads = {k: (v,) for k, v in zip(keys, truth, strict=True)}
        rows.append(World(mass, truth, reads))
    source = Source("positive masks", "v1", domain.identity, "query", "synthetic", "declared")
    model = Hypotheses(source, tuple(rows), c.protocol, device.version, True, True)
    return Task(device.bind(c), Demand(("utility",), "common", randomize), model)


def _assignments(masks):
    """Separate oracle. Enumerate a winning action per model and merge equal actions."""
    winners = [tuple(_bits(m)) for m in masks]
    return min(len(set(chosen)) for chosen in product(*winners))


def main():
    from engine.explain import describe
    from engine.workflow import Work, optimize
    from generate import direct

    triangle = (0b011, 0b110, 0b101)
    assert all(minimum(pair) == 1 for pair in combinations(triangle, 2))
    assert minimum(triangle) == 2 and not reduce(and_, triangle)
    print("three pairwise common optima, empty triple intersection, labels", minimum(triangle))

    families = 0
    for n in range(1, 5):
        for h in range(1, 5):
            for masks in combinations_with_replacement(range(1, 1 << n), h):
                assert minimum(masks) == _assignments(masks)
                families += 1
    print("hitting sets vs winning assignments", families, "families including repeats")

    examples = (
        (1, (1,)),
        (2, (1, 2, 1)),
        (3, triangle),
        (4, (1, 2, 4, 8)),
        (5, (3, 6, 10, 18, 3)),
        (6, (3, 12, 48)),
        (7, (65, 66, 68, 72, 80, 96)),
    )
    assert tuple(minimum(masks) for _, masks in examples) == (1, 2, 2, 4, 1, 3, 1)
    common = conflict = 0
    for n, family in examples:
        # Check each nonempty model subfamily under both lottery conventions.
        for h in range(1, len(family) + 1):
            for masks in combinations(family, h):
                shared = reduce(and_, masks)
                for coin in (False, True):
                    decision = optimize(build(masks, n, coin), work=Work(None))
                    if shared:
                        assert decision.ready and decision.status == "COMMON_OPTIMUM"
                        results = describe(decision)["predicted"]
                        assert results["utility"] == (1,) * h
                        eligible = {(direct(j, 0),) for j in range(n) if shared >> j & 1}
                        assert all(t["first"]["keys"] in eligible for t in results["tickets"])
                        common += 1
                    else:
                        assert not decision.ready and decision.status == "NEED_PREFERENCE_OR_SIGNAL"
                        assert decision.basis == "B1"
                        conflict += 1
    print("one to seven identities, pure and lottery, common", common, "conflict", conflict)


if __name__ == "__main__":
    main()
