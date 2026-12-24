"""Contract-to-host checks without Main4 data, any GPU or target labels."""

from copy import deepcopy
from dataclasses import replace

import pytest

from experiments import v3_slice1 as s1
from experiments.v3_slice3 import choose, programs
from experiments.v3_slice3_audit import reconstruct, replay_prefix
from experiments.v3_slice3_fit import CASES, MOVIE, features, fold_map, prepare, public_data
from experiments.v3_slice3_host import BATCHES, FILL, MODES, execute
from system.v2.audit import audit_result
from system.v3.contract import Cardinality, Contract, compile_contract
from tests.v2.v2_synth import LO, REF

from .test_slice1_replay import setup


def bundle(monkeypatch, rule="any_direct"):
    data, cat, surface, q = setup()
    public = public_data(data)
    prices = s1.Prices(surface.call_cost)
    q = replace(q, budgets=replace(q.budgets, exec=12))
    p = compile_contract(Contract(q, evidence=rule, cardinality=Cardinality("at_most", 2)))
    model, diag = prepare(p, data, public, cat, prices)
    assert diag["cal_units"] == len(diag["tables"]) == 5
    cfg = s1.pilot.config
    monkeypatch.setattr(s1.pilot, "config", lambda _, *args: cfg("amazon_google", *args))
    monkeypatch.setattr(s1.HardwareCostSurface, "load", lambda _: surface)
    return data, public, p, cat, prices, model


def recount(data, p, cat, prices, doc, name):
    spec = {a.key: a for a in data.bundle.actions}
    raw = {o.key: o for o in data.bundle.observations}
    return reconstruct(doc, p, name, spec, raw, cat, prices)[0]


@pytest.mark.parametrize(
    "name",
    [
        "B/lexical_0p8b",
        "B64/fixed_9b",
        "OrigB64/band_cascade_0p8b_9b_t95",
        "B_opt_batch/lexical_9b",
        "B_opt_batch/interleaved_0p8b_9b_lex_t95",
        "Fill/tdec_0p8b_x2",
        *MODES,
    ],
)
def test_host_and_prefix_only_backend_match_after_lossless_trace_roundtrip(
    monkeypatch, tmp_path, name
):
    data, public, p, cat, prices, model = bundle(monkeypatch)
    args = public, p, cat, prices, model, name, s1.SEEDS[0]
    doc = execute(data, *args)
    assert audit_result(doc, data.bundle).ok and doc["v3"]["returned"] == doc["returned"]
    assert len(doc["returned"]) <= 2
    result = recount(data, p, cat, prices, doc, name)
    assert 0 < result["exec_cost"] <= 12 and result["direct"] <= result["exec_cost"]
    path = tmp_path / "first.trace"
    s1.trace_write(path, doc)
    replay_prefix(s1.trace_read(path), *args)


def test_no_observation_in_public_menu_no_unpaid_reordering_when_suffix_changes(monkeypatch):
    data, public, p, cat, prices, model = bundle(monkeypatch)
    name = "Route/online"
    args = public, p, cat, prices, model, name, s1.SEEDS[1]
    assert public.vault is None and not public.bundle.observations
    assert all(a.kind == "S0" for a in public.bundle.actions)
    with pytest.raises(ValueError, match="public"):
        prepare(p, data, data, cat, prices)
    with pytest.raises(ValueError, match="split"):
        prepare(p, replace(data, split="test"), public, cat, prices)
    doc = execute(data, *args)
    keys = {r["key"] for w in doc["waves"] for r in w.get("requests", ())}
    changed = tuple(
        o if o.key in keys else replace(o, probabilities=(1.0, 0.0))
        for o in data.bundle.observations
    )
    new = replace(data, bundle=replace(data.bundle, observations=changed))
    second = execute(new, *args)
    assert second["waves"] == doc["waves"] and second["returned"] == doc["returned"]
    assert second["decisions"] == doc["decisions"]
    for field in ("return", "price", "mu", "reserve", "receipt", "prefix"):
        bad = deepcopy(doc)
        wave = bad["waves"][0]
        if field == "return":
            bad["v3"]["returned"] = ["unpaid"]
        elif field == "price":
            wave["results"][0]["charge"] += 1
        elif field == "mu":
            wave["policy"]["mu"] += 1
        elif field == "reserve":
            wave["ledger_reserved"]["exec"]["new"] -= 1
        elif field == "receipt":
            wave["results"][0]["q"] += 0.1
        else:
            wave["results"][0]["key"] = "not-paid"
        with pytest.raises(ValueError):
            recount(data, p, cat, prices, bad, name)
        if field in ("prefix", "mu"):
            with pytest.raises(ValueError):
                replay_prefix(bad, *args)


def test_reference_only_and_offline_fold_exclusion_apply_to_actual_host(monkeypatch):
    data, public, p, cat, prices, model = bundle(monkeypatch, "reference_only")
    for t in model.inventory.targets.values():
        assert t.cell.response[LO].gain0 == t.cell.response[LO].gain1 == 0
    doc = execute(data, public, p, cat, prices, model, "Route/online", s1.SEEDS[0])
    assert all(doc["decisions"][c]["best"] == REF for c in doc["v3"]["returned"])
    assert set(recount(data, p, cat, prices, doc, "Route/online")["tiers"]) == {REF}
    with pytest.raises(ValueError, match="incompatible"):
        execute(data, public, p, cat, prices, model, "Fill/tdec_0p8b_x1", s1.SEEDS[0])
    fold = model.index["c000"]
    keys = {a.key for a in public.bundle.actions if model.index[a.members[0]] == fold}
    changed = tuple(
        replace(o, probabilities=(0.0, 1.0)) if o.key in keys else o
        for o in data.bundle.observations
    )
    alt = replace(data, bundle=replace(data.bundle, observations=changed))
    new, _ = prepare(p, alt, public, cat, prices)
    assert new.coefficients[fold] == model.coefficients[fold]
    assert all(
        new.inventory.targets[c] == model.inventory.targets[c]
        for c, j in model.index.items()
        if j == fold
    )


def test_undirected_movie_effects_and_whole_film_folds():
    pub = public_data(setup()[0])
    edges = {cid: (f"f{a}:x", f"f{a}:{b}") for cid, (a, b) in pub.endpoints.items()}
    movie = replace(pub, task=MOVIE, endpoints=edges)
    rows, units = features(movie)
    assert len(set(units.values())) == 5 and len(set(fold_map(units).values())) == 5
    assert rows["c000"].entities == ("f0:0", "f0:x")
    assert features(replace(movie, endpoints={c: p[::-1] for c, p in edges.items()})) == (
        rows,
        units,
    )
    with pytest.raises(ValueError, match="one film"):
        features(replace(movie, endpoints=edges | {"c000": ("f0:0", "f1:x")}))


def test_locked_cal_selection_keeps_baselines_and_refuses_any_gold_or_seed_substitution():
    assert replace(CASES["A"], k=None) == CASES["B"]
    assert replace(CASES["A"], fp=5) == CASES["C"]
    assert replace(CASES["D"], fp=5) == CASES["E"]
    assert replace(CASES["E"], k=50) == CASES["F"]
    assert replace(CASES["G"], k=100) == CASES["H"]
    p = compile_contract(Contract(replace(setup()[-1], limit=10)))
    names = programs(10)
    assert len(set(names)) == len(names) == 58 and len(set(programs(None))) == 42
    assert all(f"{b}/{s}" in names for b in BATCHES for s in s1.STRATEGIES)
    assert set(FILL).issubset(names) and set(MODES).issubset(names)
    rows = [
        {
            "program": n,
            "seed": s,
            "reference": {"utility": 10},
            "exec_cost": 1,
            "cap": p.cap,
            "audit_ok": True,
            "split": "cal",
            "gold": None,
        }
        for n, s in s1.product_paths(names)
    ]
    assert choose(p, rows)["selected"] == names[0]
    rows[-1]["exec_cost"] = 0.5
    best = choose(p, rows)
    assert best["selected"] == names[-1] and best["baseline"] == names[0]
    assert best["families"]["without_feedback"] == names[0]
    rows[-1]["reference"]["utility"] = 9
    assert choose(p, rows)["selected"] == names[0]
    for change in (
        {"split": "test"},
        {"gold": {}},
        {"seed": -1},
        {"audit_ok": False},
        {"cap": 9999},
    ):
        with pytest.raises(ValueError):
            choose(p, [rows[0] | change, *rows[1:]])
