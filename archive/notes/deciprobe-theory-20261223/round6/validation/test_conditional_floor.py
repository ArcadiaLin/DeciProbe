"""Synthetic exact tests for paid, signal-measurable, expected-floor policies."""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

import pytest

from round6.adapters.synthetic import Endpoint
from round6.contracts.query import Controls
from round6.examples import switch_case
from round6.optimizer.conditional_floor import solve
from round6.optimizer.portfolio import compare, program
from round6.optimizer.robust import Outcome, select
from round6.runtime.session import run


def _pilot(names, observations, probe=2):
    choices = {n: Controls(probe=probe, probe_tier="low", route_tiers=(n,)) for n in names}
    return choices, dict.fromkeys(names, observations)


def _enumerate(book, names, observed, mass, goal, threshold):
    """Enumerate every whole reaction table. No use of slacks, cells or DP from the solver."""
    alphabet = sorted(set(observed))
    rules = sorted(n for n in names if all(r.valid for r in book[n]))
    winner = None
    max_margin = None
    for path in product(rules, repeat=len(alphabet)):
        law = dict(zip(alphabet, path, strict=True))
        realized = tuple(book[law[s]][i] for i, s in enumerate(observed))
        eu, ep, ec = (
            sum(p * getattr(r, attr) for p, r in zip(mass, realized, strict=True))
            for attr in ("utility", "paired", "cost")
        )
        margin = (
            eu - threshold["utility_floor"]
            if "utility_floor" in threshold
            else ep + threshold["epsilon_ref"]
        )
        max_margin = margin if max_margin is None else max(margin, max_margin)
        if margin >= 0:
            key = (-eu if goal == "utility" else ec, -margin, path)
            if winner is None or key < winner[0]:
                winner = (key, tuple(law.items()), realized)
    return max_margin, winner


@pytest.mark.parametrize("goal,relative", tuple(product(("utility", "cost"), (False, True))))
def test_exact_against_full_reaction_tables(goal, relative):
    rng = Random(136)
    for _ in range(80):
        n, m = rng.randint(1, 6), rng.randint(1, 4)
        names = tuple("dcba"[:m])
        observations = tuple(rng.choices(((-1,), (0, 0), (1, 0), (1, 1)), k=n))
        mass = [rng.randint(0, 4) for _ in range(n)]
        if not any(mass):
            mass[0] = 1
        mass = tuple(F(p, sum(mass)) for p in mass)
        threshold = (
            {"epsilon_ref": F(rng.randint(0, 8), 2)}
            if relative
            else {"utility_floor": F(rng.randint(-4, 4), 2)}
        )
        book = {}
        for name in (*names, "outside"):
            utilities = [F(rng.randint(-6, 6), 2) for _ in range(n)]
            book[name] = tuple(
                Outcome(u, u - 3, F(rng.randint(1, 7), 3), rng.randrange(8) != 0) for u in utilities
            )
        raw = select(book, mode="expected", probabilities=mass, goal=goal, **threshold)
        cfg, sig = _pilot(names, observations)
        maximum, winner = _enumerate(book, names, observations, mass, goal, threshold)
        new, realized, out = solve(raw, cfg, sig, max_states=10000)
        json.dumps(out, allow_nan=False)
        assert out["conditional_feasible"] == (winner is not None)
        if maximum is None:
            assert (new, realized, out["status"]) == (None, None, "NO_PHYSICAL_CONTINUATION")
            continue
        assert F(out["max_quality_margin"]) == maximum
        if winner is None:
            assert (new, realized, out["status"]) == (None, None, "NO_FEASIBLE_CONDITIONAL")
            assert maximum < 0
            continue
        (neg_score, neg_margin, _), mapping, rows = winner
        assert out["status"] == "OPTIMAL"
        assert out["cells"] == mapping and realized == rows
        assert F(out["quality_margin"]) == -neg_margin
        assert F(out["signed_adaptive"]) == -neg_score
        assert sum(F(c["mass"]) for c in out["weighted_cells"]) == 1
        assert sum(F(c["weighted_score"]) for c in out["weighted_cells"]) == -neg_score
        assert sum(F(c["weighted_quality_slack"]) for c in out["weighted_cells"]) == -neg_margin
        assert out["signed_adaptive"] == out["signed_lower"] == out["signed_upper"]
        assert new.reactions == tuple((s, cfg[n].route_tiers) for s, n in mapping)
        assert new.route_tiers == cfg[out["off_support"]].route_tiers
        assert out["restored_feasibility"] == (raw.name is None)
        assert out["restored_pilot_feasibility"] == (out["fixed"] is None)
        if out["fixed"] is not None:
            assert F(out["information"]) >= 0
        else:
            assert out["information"] is None
        # Re-run at an insufficient state cap. No partial table may escape.
        a, b, cut = solve(raw, cfg, sig, max_states=out["states"] - 1)
        assert (a, b, cut["status"]) == (None, None, "STATE_LIMIT")
        assert F(cut["signed_lower"]) <= -neg_score <= F(cut["signed_upper"])
        assert cut["cells"] == () and cut["original_winner"] == raw.name
        assert cut["conditional_feasible"] and not cut["restored_feasibility"]


@pytest.mark.parametrize("floor", ({"utility_floor": 1}, {"epsilon_ref": 1}))
def test_coupled_ex_ante_margin_permits_cheap_continuation(floor):
    book = {
        "cheap": (Outcome(0, -2, 1),) * 2,
        "dense": (Outcome(2, 0, 2), Outcome(2, 0, 8)),
        "outside": (Outcome(1, -1, 2),) * 2,
    }
    selection = select(book, mode="expected", probabilities=(F(1, 2),) * 2, goal="cost", **floor)
    assert selection.name == "outside"
    controls, sig = _pilot(("cheap", "dense"), ((0,), (1,)))
    _, rows, out = solve(selection, controls, sig, max_states=8)
    assert rows == (book["dense"][0], book["cheap"][1])
    assert out["fixed"] == "dense" and out["signed_fixed"] == "-5"
    assert out["quality_margin"] == "0" and out["signed_adaptive"] == "-3/2"
    assert (out["information"], out["prefix_gap"], out["net"]) == ("7/2", "3", "1/2")
    # Merge cells. Different hidden references or costs cannot encode a reaction.
    _, merged, same = solve(selection, controls, dict.fromkeys(controls, ((0,),) * 2), max_states=2)
    assert merged == book["dense"] and same["information"] == "0"
    assert same["net"] == "-3" and same["signal_cells"] == 1


def test_no_qualified_fixed_plan_and_paid_synthetic_execution():
    job, b, cat, c, plans, worlds = switch_case()
    job = replace(
        job, contract=replace(job.contract, query=replace(job.q, utility_floor=1.0), goal="cost")
    )
    choice = compare(
        job,
        b,
        cat,
        c,
        plans,
        worlds,
        mode="expected",
        probabilities=(F(1, 2),) * 2,
        quality_scope="model",
    )
    assert choice.result.status == "NO_QUALIFIED_PLAN_IN_MENU"

    def execute(controls, world):
        end = Endpoint(c, lambda a, tab=dict(world.answers): tab[a.key])
        return run(replace(program(job, "model"), controls=controls), b, cat, c, end)

    cfg = {p.name: p.controls for p in plans if p.controls.probe}
    observed = {
        n: tuple(execute(x, w).stats["pilot_signal"] for w in worlds) for n, x in cfg.items()
    }
    conditioned, rows, out = solve(choice.result, cfg, observed, max_states=100)
    assert out["restored_feasibility"] and out["restored_pilot_feasibility"]
    assert out["signed_fixed"] is out["information"] is out["net"] is None
    assert out["cells"] == (((0,), "p1t1"), ((1,), "p1t2"))
    assert sum(x.utility for x in rows) / 2 == F(3, 2)
    assert F(out["signed_adaptive"]) == -F(10240000001, 2000000000)
    for i, w in enumerate(worlds):
        paid = execute(conditioned, w)
        assert paid.valid and paid.stats["calls"] == 2
        assert paid.stats["access"]["tiers"] == cfg[out["cells"][i][1]].route_tiers
        assert len(paid.returned) == 1 + i
        assert F(sum(paid.spent_ns.values()), 10**9) == rows[i].cost


def test_invalid_zero_mass_world_excludes_policy_and_no_tie_information_leak():
    book = {
        "bad": (Outcome(2, 0, 1), Outcome(2, 0, 1, False)),
        "a": (Outcome(1, -1, 2),) * 2,
        "z": (Outcome(2, 0, 2),) * 2,
    }
    selection = select(book, mode="expected", probabilities=(1, 0), utility_floor=1, goal="cost")
    cfg, sig = _pilot(book, ((1,), ()))
    _, rows, out = solve(selection, cfg, sig, max_states=4)
    assert out["excluded"] == {"bad": (1,)}
    # The zero-mass cell ties exactly and keeps the first name. At equal
    # expected cost the positive-mass cell keeps the greater quality margin.
    assert out["cells"] == (((), "a"), ((1,), "z"))
    assert rows == (book["z"][0], book["a"][1])
    assert out["fixed"] == "a" and out["information"] == "0"
    a, b, cut = solve(selection, {"bad": cfg["bad"]}, sig, max_states=0)
    assert (a, b, cut["status"]) == (None, None, "NO_PHYSICAL_CONTINUATION")


def test_exponential_pareto_frontier_and_whole_layer_cut():
    r = 8
    observations = tuple(product((0, 1), repeat=3))
    cheap = tuple(Outcome(0, -(2**i), 1) for i in range(r))
    high = tuple(Outcome(2**i, 0, 1 + 2**i) for i in range(r))
    book = {"cheap": cheap, "high": high}
    selection = select(
        book,
        mode="expected",
        probabilities=(F(1, r),) * r,
        utility_floor=F(2 ** (r - 1), r),
        goal="cost",
    )
    cfg, sig = _pilot(book, observations, probe=3)
    count = 2 ** (r + 1) - 2
    _, rows, out = solve(selection, cfg, sig, max_states=count)
    assert out["states"] == count and out["peak_frontier"] == 2 ** (r - 1)
    assert rows == cheap[:-1] + high[-1:] and out["quality_margin"] == "0"
    assert out["signed_adaptive"] == "-17"
    for limit in (0, count - 1):
        cfg2, rows2, cut = solve(selection, cfg, sig, max_states=limit)
        assert (cfg2, rows2, cut["status"]) == (None, None, "STATE_LIMIT")
        assert cut["states"] <= limit < cut["states"] + cut["next_layer_states"]
        assert cut["processed_cells"] == (r - 1 if limit else 0)
        assert cut["original_winner"] == "high"
        assert F(cut["signed_lower"]) <= -17 <= F(cut["signed_upper"])


def test_input_rejections_and_exact_ties():
    book = {"a": (Outcome(2, 0, 2),), "b": (Outcome(1, -1, 2),)}
    cfg, sig = _pilot(book, ((1,),), probe=1)
    raw = select(book, mode="expected", probabilities=(1,), utility_floor=1)
    for bad in (None, -1, True, 2.0):
        with pytest.raises(ValueError):
            solve(raw, cfg, sig, max_states=bad)
    for x in (
        select(book, mode="common", utility_floor=1),
        select(book, mode="expected", probabilities=(1,)),
        select(book, mode="expected", utility_floor=1),
        replace(raw, name="b"),
    ):
        with pytest.raises(ValueError):
            solve(x, cfg, sig, max_states=10)
    for vector in ((), (0,), ((0, 1),), ((True,),), ((2,),), ((0,),), (("1",),)):
        with pytest.raises(ValueError):
            solve(raw, cfg, sig | {"b": vector}, max_states=10)
    for kw in (
        {"seed": 0},
        {"access": "paid"},
        {"probe": 0},
        {"cpu_ms": 2},
        {"reactions": (((0,), ("a",)),)},
        {"route_tiers": ("a",)},
        {"route_tiers": ("",)},
        {"tiers": ("a", "low")},
    ):
        with pytest.raises(ValueError):
            solve(raw, cfg | {"b": replace(cfg["b"], **kw)}, sig, max_states=10)
    for x, y in (({}, sig), (cfg, {}), ({"unknown": cfg["a"]}, sig)):
        with pytest.raises(ValueError):
            solve(raw, x, y, max_states=10)
    # Identical menus with identical outcomes are legal aliases.
    alias = select(
        dict.fromkeys(book, book["a"]), mode="expected", probabilities=(1,), utility_floor=1
    )
    _, _, out = solve(alias, dict.fromkeys(book, cfg["a"]), sig, max_states=2)
    assert out["cells"] == (((1,), "a"),)


def test_equal_marginals_opposite_reactions_and_coarsening_loses_feasibility():
    good, bad = Outcome(2, 0, 1), Outcome(0, -2, 1)
    cfg, signals = _pilot(("a", "b"), ((0,), (1,)))
    for a, b in (("a", "b"), ("b", "a")):
        raw = select(
            {a: (good, bad), b: (bad, good)},
            mode="expected",
            probabilities=(F(1, 2),) * 2,
            utility_floor=F(3, 2),
            goal="cost",
        )
        assert raw.name is None
        _, rows, optimal = solve(raw, cfg, signals, max_states=4)
        assert rows == (good, good) and optimal["cells"] == (((0,), a), ((1,), b))
        assert optimal["restored_feasibility"]
        _, _, stopped = solve(raw, cfg, signals, max_states=0)
        assert stopped["conditional_feasible"] and stopped["status"] == "STATE_LIMIT"
        assert not stopped["restored_feasibility"] and stopped["original_winner"] is None
        # The same two hidden worlds now share one signal. The exact feasibility
        # test still works with zero DP transitions and overrides the cutoff.
        controls, composite, coarsened = solve(
            raw, cfg, dict.fromkeys(cfg, ((0,), (0,))), max_states=0
        )
        assert controls is composite is None
        assert coarsened["status"] == "NO_FEASIBLE_CONDITIONAL"
        assert coarsened["max_quality_margin"] == "-1/2" and coarsened["states"] == 0
