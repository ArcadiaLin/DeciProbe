"""Online MAP reuse, dedicated purchases and same-unit reservations."""

import pytest

from system.v2.api import contract_from, run_config
from system.v2.audit import audit_result
from system.v2.certify import CertSpec, certify
from system.v2.config import Mechanisms, Params
from system.v2.contract import Budgets
from system.v2.costs import CostModel
from system.v2.data import FeatureVault, TaskData
from system.v2.policies import FixedTierPolicy

from .test_v2_engine import Scripted, run, s0
from .v2_synth import LO, REF, contract, make_bundle, make_catalog


def paired_run(scores, *, mech=None, budgets=None):
    ids = [f"c{i:03d}" for i in range(len(scores))]
    qs = {(LO, c): q for c, q in zip(ids, scores)}
    qs.update({(REF, c): 0.9 for c in ids})
    bundle, _ = make_bundle(len(ids), q_override=qs)
    scans = [(s0(LO, c), "scan", False, None) for c in ids]
    upgrades = [(s0(REF, c), "upgrade", False, None) for c in ids[:-1]]
    # Last candidate remains unverified and can benefit only through propagation.
    engine, result = run(
        bundle,
        make_catalog(),
        contract(budgets=budgets or Budgets(exec=100)),
        policy=Scripted([scans, upgrades[:3], upgrades[3:]]),
        mech=mech,
    )
    assert audit_result(result.to_json(), bundle).ok
    return engine, result


def test_zero_tune_reuses_only_covered_execution_pairs():
    engine, result = paired_run([0.1, 0.2, 0.8, 0.9, 0.3])
    assert not result.waves[1].get("calibration")
    fit = result.stats["map_fits"][f"all|{LO}"]
    assert fit["n_exec"] == 4 and fit["n_tune"] == 0
    assert result.ledger["tune"]["settled"] == 0
    assert result.by_purpose == {"scan": 5, "upgrade": 32}
    assert result.decisions["c004"]["p"] > 0.3
    assert "c004" in result.returned
    assert all(result.decisions[f"c{i:03d}"]["p"] == 1 for i in range(4))
    bucket = engine.buckets["all"]
    assert bucket.scanned_n == 5
    assert bucket.scanned_sum == pytest.approx(4 + result.decisions["c004"]["p"])
    assert sum(bucket.scanned_p[c] for c in bucket.recent) == pytest.approx(bucket.scanned_sum)


@pytest.mark.parametrize(
    "mech,scores",
    [
        (Mechanisms(calibration=False), [0.1, 0.2, 0.8, 0.9, 0.3]),
        (Mechanisms(reuse_exec_pairs=False), [0.1, 0.2, 0.8, 0.9, 0.3]),
        (Mechanisms(), [0.1, 0.2, 0.05, 0.25, 0.3]),
    ],
)
def test_ablation_and_one_sided_execution_pairs_keep_platt(mech, scores):
    _, result = paired_run(scores, mech=mech)
    assert not result.stats["map_fits"]
    assert result.decisions["c004"]["p"] == pytest.approx(0.3)
    assert "c004" not in result.returned


def test_money_cap_disables_local_purchases_but_preserves_exec_reuse():
    from eval.v2_eval import evaluate_result

    b = Budgets(
        exec=100, tune=50, units=tuple((a, "usd" if a == "tune" else u) for a, u in Budgets().units)
    )
    engine, r = paired_run([0.1, 0.2, 0.8, 0.9, 0.3], budgets=b)
    assert r.stats["map_fits"][f"all|{LO}"]["n_exec"] == 4
    assert r.ledger["tune"]["settled"] == 0 and r.ledger["exec"]["cap"] == 100
    with pytest.raises(ValueError, match="unit"):
        engine.ledger.total_settled()
    assert engine.ledger.total_settled("gpu_s") == 37
    assert r.cost_by_unit == {"gpu_s": 37, "usd": 0}
    doc = r.to_json()
    doc["ledger"]["tune"]["settled"] = 0.1
    metrics = evaluate_result(doc, "synth", ref_labels={"c000": 1}, gold={})
    assert metrics["cost_by_unit"] == {"gpu_s": 37, "usd": 0.1}
    assert metrics["total_cost"] is r.total_cost is None


def test_auto_reservation_buys_one_anchor_releases_remainder_and_preserves_audit():
    bundle, _ = make_bundle(60, pos_rate=1.0)
    budgets = Budgets.from_total(40, tune_share=0.25, audit_share=0.2)
    eng, r = run(
        bundle,
        make_catalog(),
        contract(budgets=budgets, limit=40),
        policy=FixedTierPolicy(LO, w=10),
    )
    assert r.by_purpose["anchor"] == 8 and r.stats["tune_released"] == 2
    assert r.ledger["exec"]["settled"] == r.ledger["exec"]["cap"] == 24
    assert r.ledger["audit"]["cap"] == 8 and r.ledger["audit"]["settled"] == 0
    assert audit_result(r.to_json(), bundle).ok
    doc = r.to_json()
    doc["ledger"]["exec"]["cap"] += 1
    assert not audit_result(doc, bundle).ok
    frozen = eng.store.returned()
    cert = certify(eng, r, CertSpec(epsilon=32, batch=1))
    assert cert.population == len(frozen) - 1  # previously purchased anchor is known
    assert cert.sampled == 1 and eng.ledger.settled("audit") == 8
    assert frozen == eng.store.returned()
    assert eng.ledger.total_settled() == 40


def test_release_when_no_eligible_pairs_and_no_borrowing_from_independent_budgets():
    bundle, _ = make_bundle(8)
    for b, expected in [
        (Budgets.from_total(40, tune_share=0.2), 40),
        (Budgets(exec=32, tune=8), 32),
    ]:
        _, r = run(
            bundle,
            make_catalog(),
            contract(budgets=b),
            policy=FixedTierPolicy(REF),
            params=Params(tail_guard=False),
        )
        assert r.ledger["exec"]["settled"] == expected
        assert r.ledger["tune"]["settled"] == 0
        assert audit_result(r.to_json(), bundle).ok


def test_total_config_defaults_and_disabled_baseline():
    bundle, _ = make_bundle(100)
    data = TaskData("synth", "test", "filter", bundle, FeatureVault({}, {}), {}, {}, ())

    def parse(**caps):
        return contract_from({"budgets": caps}, data, CostModel(mode="static")).budgets

    assert parse(total=100) == Budgets.from_total(100, tune_share=0.05)
    assert parse(total=100, tune_share=0).exec == 100
    assert parse(total=100, tune=0).exec == 100
    assert parse(total=100, part=5, audit=10).exec == pytest.approx(80)
    assert parse(exec=90).tune == 0
    assert parse(exec={"mult": 1, "tier": LO}, total={"mult": 1, "tier": REF}).pools[0].cap == 800
    for args in [
        {"total": 10, "tune_share": -0.1},
        {"total": 10, "audit": 10, "tune_share": 0.1},
        {"exec": 1, "tune_share": 0.1},
        {"total": 1, "tune": 0, "tune_share": 0.1},
        {"total": 1, "units": {"tune": "usd"}},
    ]:
        with pytest.raises(ValueError):
            parse(**args)
    cfg = {
        "task": "synth",
        "backend": {"kind": "replay"},
        "query": {"budgets": {"total": 100}, "reference": {"protocol": "synth"}},
        "strategy": {"name": "fixed_tier", "args": {"tier": LO}},
    }
    result = run_config(cfg, data=data, catalog=make_catalog())
    assert result.by_purpose == {"scan": 100}
    assert result.stats["tune_released"] == 5
    assert audit_result(result.to_json(), bundle).ok


def test_mixed_sources_count_each_reference_once():
    scores = [0.1, 0.6, 0.2, 0.9, 0.7, 0.3]
    ids = [f"c{i:03d}" for i in range(len(scores))]
    bundle, _ = make_bundle(len(ids), q_override={(LO, c): q for c, q in zip(ids, scores)})
    scans = [(s0(LO, c), "scan", False, None) for c in ids]
    upgrades = [(s0(REF, c), "upgrade", False, None) for c in ids[:4]]
    for reuse in (True, False):
        _, result = run(
            bundle,
            make_catalog(),
            contract(exec=50, tune=8),
            policy=Scripted([scans, upgrades]),
            mech=Mechanisms(reuse_exec_pairs=reuse),
        )
        fit = result.stats["map_fits"][f"all|{LO}"]
        assert fit["n_tune"] == 1 and fit["n_exec"] == (4 if reuse else 0)
        assert fit["n"] == fit["n_tune"] + fit["n_exec"]
        assert result.by_purpose == {"scan": 6, "upgrade": 32, "anchor": 8}
        assert audit_result(result.to_json(), bundle).ok


def test_exec_pairs_do_not_pool_across_buckets():
    from system.v2.layer1 import Scheme

    scores = [0.1, 0.2, 0.1, 0.2, 0.6, 0.7, 0.8, 0.9]
    ids = [f"c{i:03d}" for i in range(len(scores))]
    bundle, _ = make_bundle(len(ids), q_override={(LO, c): q for c, q in zip(ids, scores)})

    class SplitScript(Scripted):
        def propose(self, engine, rec):
            if self.i == 0:
                engine.set_partition(Scheme("split"), {"a": ids[:4], "b": ids[4:]})
            return super().propose(engine, rec)

    scans = [(s0(LO, c), "scan", False, None) for c in ids]
    upgrades = [(s0(REF, c), "upgrade", False, None) for c in ids]
    _, r = run(bundle, make_catalog(), contract(exec=100), policy=SplitScript([scans, upgrades]))
    assert not r.stats["map_fits"]
    assert {v["bucket"] for v in r.waves[1]["map_coverage"]} == {"a", "b"}
    assert audit_result(r.to_json(), bundle).ok
