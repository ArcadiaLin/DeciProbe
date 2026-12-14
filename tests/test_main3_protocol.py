"""Automated pre-freeze validation for Main 3 protocol (`docs/experiments/main3/protocol.md`)
and configuration (`experiments/main3/development.yaml`).

Verifies:
1. Complete 12-section YAML schema, arm cross-references, and explicit `registry.build` partitioners.
2. Exact cell-by-cell consistency of all 19 task rows in `protocol.md` against `development-v1`,
   `noul_dev_tasks.csv`, and `partitions-v1/manifest.json` (including full vs labeled admissible supply).
3. Compatibility of the `3.4b` legal certification matrix with `system.layer3.certification.AuditSpec`
   and `system.runner.audit_frozen`.
4. Real-snapshot assembly & execution preflight (`semceb_Q068`, `semceb_Q064`, `enron_entity`) with
   `audit_trace` verification.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from eval import load_e16_e17_bundle
from experiments.main3.run_cpu import _audit_total_cap
from system.catalog import Catalog
from system.contracts import QueryContract
from system.layer1.partitions import (
    QuantilePartition,
    ResidualFrozenGroups,
    SinglePartition,
    ZeroBucketPartition,
)
from system.layer2.structures import S0_Pointwise, UtilityBoundaryConvolution
from system.layer3.calibration import FrozenPlatt
from system.layer3.certification import AuditSpec
from system.layer3.online import (
    CrossPartitionPolicy,
    OnlineCalibrationPolicy,
    OnlinePartitionSelector,
)
from system.layer3.policies import GlobalWaveJoint, Option
from system.layer3.valuation import EscalationBin, FirstTouchVOI, PairedEscalationVOI
from system.layer3.voi import DensityAwareGroupCost
from system.runner import audit_frozen, audit_trace, registry, run

PROTOCOL_MD = Path("docs/experiments/main3/protocol.md")
DEV_YAML = Path("experiments/main3/development.yaml")


def _load_cfg() -> dict:
    return yaml.safe_load(DEV_YAML.read_text(encoding="utf-8"))


def test_main3_yaml_sections_registry_partitioners_and_arm_references():
    cfg = _load_cfg()
    required_12 = (
        "subexperiments",
        "arms",
        "prior_sources",
        "feature_access",
        "first_touch",
        "group_routing",
        "escalation",
        "stopping",
        "seeds",
        "certificate",
        "live_gpu_verification",
        "statistics",
    )
    for sec in required_12:
        assert sec in cfg, f"missing required section {sec!r}"

    # Verify explicit partitioner dicts do NOT collapse to default feature='bm25'
    built = {}
    for name, spec, req_feats in cfg["feature_access"]["candidate_partitioners"]:
        assert "tfidf_cos" not in req_feats
        obj = registry.build(spec)
        built[name] = (obj, tuple(req_feats))

    assert set(built) == {"single", "bm25_z4", "keyword_z4", "bge_q4"}
    assert isinstance(built["single"][0], SinglePartition)
    assert (
        isinstance(built["bm25_z4"][0], ZeroBucketPartition)
        and built["bm25_z4"][0].feature == "bm25"
    )
    assert (
        isinstance(built["keyword_z4"][0], ZeroBucketPartition)
        and built["keyword_z4"][0].feature == "keyword_overlap"
    )
    assert (
        isinstance(built["bge_q4"][0], QuantilePartition)
        and built["bge_q4"][0].feature == "bge_m3_cos"
    )

    # Check 3.2a common-history freeze completeness
    p32a = cfg["subexperiments"]["part3_2a_same_history_voi"]
    assert p32a["reference_budget_mult"] == 1.00
    assert p32a["history_seed"] == 20261213
    assert set(p32a["history_generators"]) == {"s0_cross_tier_upgrades", "multi_structure_actions"}
    assert p32a["replay_evaluation_units"] == [
        "strict_immediate_step",
        "followup_inclusive_decision_unit",
    ]

    # Check 3.4a five calibration statuses and 3.5 fixed seed/objective
    assert set(cfg["online_calibration"]["statuses"]) == {
        "not_started",
        "insufficient_samples",
        "single_class",
        "probe_only",
        "fitted",
    }
    assert cfg["live_gpu_verification"]["execution_seed"] == 20261213
    assert cfg["live_gpu_verification"]["objective"] == "U_bal"

    # Check S4 cold-start score_seed_tier freeze rules across joint arms
    assert cfg["arms"]["joint_s0_only"]["score_seed_tier"] is None
    assert cfg["arms"]["joint_structure_fixed_0p8b"]["score_seed_tier"] == "tdec_0p8b"
    assert cfg["arms"]["joint_structure_fixed_4b"]["score_seed_tier"] == "tdec_4b"
    assert cfg["arms"]["joint_tier_first"]["score_seed_tier"] == "selected_tier"
    assert cfg["arms"]["joint_full"]["score_seed_tier"] == "tdec_4b"
    assert cfg["arms"]["live_joint_batched_w32"]["score_seed_tier"] == "tdec_4b"

    # Check all arm references resolve
    arms_defined = set(cfg["arms"])
    assert "oracle_feature_peek_ub" not in arms_defined
    assert "full_feature_info_control" in arms_defined
    for sub_name, sub in cfg["subexperiments"].items():
        for field in ("arms", "external_arms", "joint_ablation_arms"):
            for arm in sub.get(field, ()):
                assert arm in arms_defined, f"{sub_name} references undefined arm {arm!r}"
    for strat in cfg["live_gpu_verification"]["strategies"]:
        assert strat in arms_defined, f"live strategy {strat!r} missing from arms"


def test_protocol_md_19_task_supply_and_cost_table_matches_frozen_artifacts():
    snap = Path("runs/acquisition/development-v1")
    noul_csv = Path("runs/main1/audited/noul_dev_tasks.csv")
    part_manifest_path = Path("runs/main2/partitions-v1/manifest.json")
    if not PROTOCOL_MD.is_file():
        pytest.skip("protocol document omitted from standalone code export")
    if not (snap.exists() and noul_csv.exists() and part_manifest_path.exists()):
        pytest.skip("local frozen artifacts not available")

    cfg = _load_cfg()
    bge_yaml = cfg["feature_access"]["explicit_feature_costs_injection"][
        "paid_bge_m3_cos_test_slice_card_sec"
    ]
    ratios = cfg["quota_grid"]["supply_ratios"]
    min_k = int(cfg["quota_grid"]["min_k"])

    noul_df = pd.read_csv(noul_csv)
    cal_df = noul_df[noul_df["mode"] == "calibrated"].set_index(["task", "tier"])
    part_manifest = json.loads(part_manifest_path.read_text(encoding="utf-8"))
    e16_bge_by_task = {
        row["task_id"]: row
        for row in part_manifest["bge_m3_verification"]["e16_single_gpu_reference"]["by_task"]
    }

    # Parse the 19-row supply table directly from docs/experiments/main3/protocol.md
    expected_19_tasks = set(bge_yaml)
    assert len(expected_19_tasks) == 19
    md_text = PROTOCOL_MD.read_text(encoding="utf-8")
    table_rows: dict[str, list[str]] = {}
    for line in md_text.splitlines():
        if line.startswith("| `") and " | " in line:
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            task_id = cols[0].strip("`")
            if task_id in expected_19_tasks:
                table_rows[task_id] = cols
    assert set(table_rows) == expected_19_tasks

    q_bal = QueryContract(weights=(1.0, 1.0, 1.0))
    platt = FrozenPlatt()
    s0_codec = S0_Pointwise()

    for task_id, cols in table_rows.items():
        r08 = cal_df.loc[(task_id, "tdec_0p8b")]
        r2 = cal_df.loc[(task_id, "tdec_2b")]
        r4 = cal_df.loc[(task_id, "tdec_4b")]
        r9 = cal_df.loc[(task_id, "tdec_9b")]

        n_tot = int(r08["n_total"])
        n_kn = int(r08["n_known"])
        m_star = int(r08["tp_bal"] + r08["fn_bal"])
        lab08 = int(r08["tp_bal"] + r08["fp_bal"])
        lab9 = int(r9["tp_bal"] + r9["fp_bal"])

        # Recompute full-domain and labeled-domain calibrated admissible counts directly from snapshot
        bundle, truth = load_e16_e17_bundle(task_id, tiers=["tdec_0p8b", "tdec_9b"], snapshot=snap)
        cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
        obs_map = {o.key: o for o in bundle.observations}
        full_counts = {}
        lab_counts = {}
        for tr in ("tdec_0p8b", "tdec_9b"):
            fc = lc = 0
            for c in bundle.candidates:
                act = cat.point[tr, c.candidate_id]
                o = obs_map[act.key]
                if o.invalid:
                    continue
                p = platt.estimate(s0_codec.decode((o,)), act, cat)
                if q_bal.gain(p) >= -1e-15:
                    fc += 1
                    if truth.labels.get(c.candidate_id) is not None:
                        lc += 1
            full_counts[tr] = fc
            lab_counts[tr] = lc

        assert lab_counts["tdec_0p8b"] == lab08
        assert lab_counts["tdec_9b"] == lab9

        # Column 2: N (N_known)
        n_nums = [int(x.replace(",", "")) for x in re.findall(r"[\d,]+", cols[2])]
        assert n_nums == [n_tot, n_kn], f"{task_id} N mismatch: {n_nums} vs {[n_tot, n_kn]}"

        # Column 3: M*
        m_num = int(re.search(r"[\d,]+", cols[3]).group(0).replace(",", ""))
        assert m_num == m_star, f"{task_id} M* mismatch: {m_num} vs {m_star}"

        # Column 4: Model-admissible supply (0.8B / 9B)
        adm_nums = [int(x.replace(",", "")) for x in re.findall(r"[\d,]+", cols[4])]
        if n_tot == n_kn:
            assert adm_nums == [full_counts["tdec_0p8b"], full_counts["tdec_9b"]], (
                f"{task_id} admissible count mismatch: {adm_nums}"
            )
        else:
            assert adm_nums == [
                full_counts["tdec_0p8b"],
                full_counts["tdec_9b"],
                lab08,
                lab9,
            ], f"{task_id} partial-label admissible counts mismatch: {adm_nums}"

        # Column 5: 4-tier S0 card-seconds
        s0_nums = [float(x) for x in re.findall(r"\d+\.\d+", cols[5])]
        expected_s0 = [
            round(float(r08["total_card_sec"]), 2),
            round(float(r2["total_card_sec"]), 2),
            round(float(r4["total_card_sec"]), 2),
            round(float(r9["total_card_sec"]), 2),
        ]
        assert s0_nums == expected_s0, f"{task_id} S0 card-sec mismatch: {s0_nums} vs {expected_s0}"

        # Column 6 & YAML: amortized test-slice BGE-M3 fee
        e16_ref = e16_bge_by_task[task_id]
        expected_bge = float(e16_ref["bge_m3_gpu_card_sec"]) * (n_tot / float(e16_ref["n_items"]))
        assert bge_yaml[task_id] == pytest.approx(expected_bge, abs=1e-6), task_id
        doc_bge = float(re.search(r"\d+\.\d+", cols[6]).group(0))
        assert doc_bge == pytest.approx(round(expected_bge, 2), abs=0.011), task_id

        # Column 8: integer K grid
        k_nums = [int(x) for x in re.findall(r"\d+", cols[8])]
        expected_ks = sorted({max(min_k, round(r * m_star)) for r in ratios})
        assert k_nums == expected_ks, f"{task_id} K grid mismatch: {k_nums} vs {expected_ks}"


def test_real_snapshot_preflight_assembly_and_legal_certification_matrix():
    """Preflight assemble and run representative 3.1, 3.3 (group + S4), 3.4a (not_started), and 3.4b arms."""
    snap = Path("runs/acquisition/development-v1")
    if not snap.exists():
        pytest.skip("local development-v1 snapshot not present")

    cfg = _load_cfg()
    bge_fees = cfg["feature_access"]["explicit_feature_costs_injection"][
        "paid_bge_m3_cos_test_slice_card_sec"
    ]
    part_specs = tuple(
        (nm, registry.build(sp), tuple(rf))
        for nm, sp, rf in cfg["feature_access"]["candidate_partitioners"]
    )

    # 1. Q068: joint_full (OnlinePartitionSelector + ResidualFrozenGroups + GlobalWaveJoint + FirstTouchVOI)
    b_q068, _ = load_e16_e17_bundle(
        "semceb_Q068",
        snapshot=snap,
        feature_costs={"bge_m3_cos": bge_fees["semceb_Q068"], "bm25": 0.0, "keyword_overlap": 0.0},
    )
    c08_q068 = sum(a.cost for a in b_q068.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    m0_q068 = min(64, max(16, int(0.02 * len(b_q068.candidates))))
    ft_valuer = FirstTouchVOI()
    esc_valuer = PairedEscalationVOI(
        profiles={
            f"{lo}->{hi}": (EscalationBin(0.0, 1.0, p_fn_to_tp=0.08, p_fp_to_tn=0.08),)
            for lo, hi in cfg["escalation"]["allowed_pairs"]
        },
        fallback_valuer=ft_valuer,
    )
    gwj_q068 = GlobalWaveJoint(
        options=(
            Option("tdec_0p8b", "S0"),
            Option("tdec_4b", "S0"),
            Option("tdec_0p8b", "S1", 4),
            Option("tdec_4b", "S2", 8),
        ),
        valuer=esc_valuer,
        predictor=DensityAwareGroupCost(),
        upgrade_order=tuple(cfg["escalation"]["ordered_tiers"]),
        max_actions_per_wave=32,
    )
    joint_q068 = OnlinePartitionSelector(
        inner=gwj_q068,
        probe_tier="tdec_0p8b",
        sample_size=m0_q068,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        allow_group_pruning=True,
        seed=20261213,
    )
    out_q068 = run(
        QueryContract(budget=0.30 * c08_q068, limit=48, wave_size=32),
        joint_q068,
        b_q068,
        assembler=ResidualFrozenGroups(min_fresh=2),
        verification_order="posterior_gain_per_cost",
    )
    audit_trace(out_q068, b_q068)
    assert out_q068.stop_reason != "unknown utility"

    # 2. Q064: joint_full with S4 admission + score_seed_tier cold-start break + legal 3.4b matrix
    b_q064_cal, truth_q064_cal = load_e16_e17_bundle("semceb_Q064", split="cal", snapshot=snap)
    cat_q064_cal = Catalog(
        b_q064_cal.actions, rates=b_q064_cal.rates, calibration=b_q064_cal.calibration
    )
    obs_q064_cal = {o.key: o for o in b_q064_cal.observations}
    platt_cal = FrozenPlatt()
    s0_cal_codec = S0_Pointwise()
    q_bal_cal = QueryContract()
    sig_q064 = {}
    for tr in cfg["dm_tiers"]:
        pos = neg = tp = fp = 0
        for c in b_q064_cal.candidates:
            y = truth_q064_cal.labels[c.candidate_id]
            act_c = cat_q064_cal.point[tr, c.candidate_id]
            p_c = platt_cal.estimate(
                s0_cal_codec.decode((obs_q064_cal[act_c.key],)), act_c, cat_q064_cal
            )
            pred_c = q_bal_cal.gain(p_c) >= -1e-15
            if y == 1:
                pos += 1
                tp += int(pred_c)
            elif y == 0:
                neg += 1
                fp += int(pred_c)
        sig_q064[tr] = (tp / pos, fp / neg)

    b_q064, _ = load_e16_e17_bundle(
        "semceb_Q064",
        snapshot=snap,
        feature_costs={"bge_m3_cos": bge_fees["semceb_Q064"], "bm25": 0.0, "keyword_overlap": 0.0},
    )
    c08_q064 = sum(a.cost for a in b_q064.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    adm_q064 = cfg["arms"]["joint_full"]["task_admissions"]["semceb_Q064"]
    ft_q064 = FirstTouchVOI(signal_rates=sig_q064)
    esc_q064 = PairedEscalationVOI(
        profiles={
            f"{lo}->{hi}": (EscalationBin(0.0, 1.0, p_fn_to_tp=0.05, p_fp_to_tn=0.05),)
            for lo, hi in cfg["escalation"]["allowed_pairs"]
        },
        fallback_valuer=ft_q064,
    )

    # Verify fixed-4B cold-start diagnostic: without score_seed_tier S4 stays at 0; with score_seed_tier S4 runs!
    out_q064_no_seed = run(
        QueryContract(budget=0.50, limit=104, wave_size=32),
        GlobalWaveJoint(
            options=(Option("tdec_4b", "S0"), Option("tdec_4b", "S4")),
            valuer=ft_q064,
            max_actions_per_wave=32,
        ),
        b_q064,
        combiner=UtilityBoundaryConvolution(width=0.10),
        admissions=adm_q064,
    )
    audit_trace(out_q064_no_seed, b_q064)
    assert sum(a.kind == "S4" for w in out_q064_no_seed.traces for a in w.dispatched) == 0

    out_q064_fixed4b_seed = run(
        QueryContract(budget=0.50, limit=104, wave_size=32),
        GlobalWaveJoint(
            options=(Option("tdec_4b", "S0"), Option("tdec_4b", "S4")),
            valuer=ft_q064,
            score_seed_tier=cfg["arms"]["joint_structure_fixed_4b"]["score_seed_tier"],
            max_actions_per_wave=32,
        ),
        b_q064,
        combiner=UtilityBoundaryConvolution(width=0.10),
        admissions=adm_q064,
    )
    audit_trace(out_q064_fixed4b_seed, b_q064)
    assert sum(a.kind == "S4" for w in out_q064_fixed4b_seed.traces for a in w.dispatched) > 10

    gwj_q064 = GlobalWaveJoint(
        options=(Option("tdec_0p8b", "S0"), Option("tdec_4b", "S4"), Option("tdec_4b", "S0")),
        valuer=esc_q064,
        upgrade_order=tuple(cfg["escalation"]["ordered_tiers"]),
        score_seed_tier=cfg["arms"]["joint_full"]["score_seed_tier"],
        max_actions_per_wave=32,
    )
    out_q064_k = run(
        QueryContract(budget=0.80 * c08_q064, limit=25, wave_size=32),
        gwj_q064,
        b_q064,
        combiner=UtilityBoundaryConvolution(width=0.10),
        admissions=adm_q064,
    )
    audit_trace(out_q064_k, b_q064)
    assert out_q064_k.traces[0].reason == "S4 seed pilot"
    assert sum(a.kind == "S4" for w in out_q064_k.traces for a in w.dispatched) > 1

    # Exercise every non-offline cell in cfg["certificate"]["legal_matrix"]
    cert_cfg = cfg["certificate"]
    for cell in cert_cfg["legal_matrix"]["finite_quota"]["cells"]:
        if cell.get("offline_reference"):
            continue
        spec = AuditSpec(
            tier=cert_cfg["reference_tier"],
            epsilon=cert_cfg["epsilon_rules"]["finite_quota_k_fraction"] * 25,
            delta=cert_cfg["delta"],
            seed=3101,
            target=cell["target_mode"],
            full_domain=cell["full_domain"],
        )
        cap_k = _audit_total_cap(out_q064_k.cost, c08_q064, cert_cfg["audit_budget_share"])
        cert = audit_frozen(out_q064_k, b_q064, spec, budget=cap_k)
        assert cert.cost <= cert_cfg["audit_budget_share"] * c08_q064 + 1e-9
        assert cert.status in {"certified", "uncertified", "violated"}

    out_q064_all = run(
        QueryContract(budget=0.80 * c08_q064, limit=None, wave_size=32),
        gwj_q064,
        b_q064,
        combiner=UtilityBoundaryConvolution(width=0.10),
        admissions=adm_q064,
    )
    audit_trace(out_q064_all, b_q064)
    for cell in cert_cfg["legal_matrix"]["exhaustive"]["cells"]:
        if cell.get("offline_reference"):
            continue
        spec = AuditSpec(
            tier=cert_cfg["reference_tier"],
            epsilon=cert_cfg["epsilon_rules"]["exhaustive_per_candidate"] * len(b_q064.candidates),
            delta=cert_cfg["delta"],
            seed=3101,
            target=cell["target_mode"],
            full_domain=cell["full_domain"],
        )
        cap_all = _audit_total_cap(out_q064_all.cost, c08_q064, cert_cfg["audit_budget_share"])
        cert = audit_frozen(out_q064_all, b_q064, spec, budget=cap_all)
        assert cert.cost <= cert_cfg["audit_budget_share"] * c08_q064 + 1e-9
        assert cert.status in {"certified", "uncertified", "violated"}

    # 3. Enron entity: tight-budget OnlineCalibrationPolicy not_started record + strict fixed-4B probe
    b_enron, _ = load_e16_e17_bundle(
        "enron_entity",
        snapshot=snap,
        feature_costs={"bge_m3_cos": bge_fees["enron_entity"], "bm25": 0.0, "keyword_overlap": 0.0},
    )
    c08_enron = sum(a.cost for a in b_enron.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    cal_pol = OnlineCalibrationPolicy(
        inner=CrossPartitionPolicy("tdec_0p8b", mode="global_shift", seed=20261213),
        target_tier="tdec_0p8b",
        reference_tier="tdec_9b",
        sample_size=16,
        max_budget_fraction=0.20,
        target_mode="soft",
        scheme="stratified",
        seed=20261213,
    )
    out_enron_cal = run(
        QueryContract(budget=0.60 * c08_enron, limit=22, wave_size=32),
        cal_pol,
        b_enron,
        partitioner=registry.build(cfg["online_calibration"]["stratification_partitioner"]),
    )
    audit_trace(out_enron_cal, b_enron)
    (cal_rec,) = json.loads(dict(out_enron_cal.components)["calibration_records"])
    assert cal_rec["status"] == "not_started"
    assert cal_rec["requested_size"] == 16 and cal_rec["planned_ids"] == []

    # Fixed-4B arm must execute 4B exclusively (zero 0.8B calls even during partition probing!)
    fixed_4b = OnlinePartitionSelector(
        inner=GlobalWaveJoint(
            options=(
                Option("tdec_4b", "S0"),
                Option("tdec_4b", "S1", 4),
                Option("tdec_4b", "S2", 4),
            ),
            valuer=ft_valuer,
            predictor=DensityAwareGroupCost(),
            max_actions_per_wave=32,
        ),
        probe_tier=cfg["arms"]["joint_structure_fixed_4b"]["partition_probe_tier"],
        sample_size=16,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        allow_group_pruning=True,
        seed=20261213,
    )
    out_fixed4b = run(
        QueryContract(budget=2.00 * c08_enron, limit=22, wave_size=32),
        fixed_4b,
        b_enron,
        assembler=ResidualFrozenGroups(min_fresh=2),
    )
    audit_trace(out_fixed4b, b_enron)
    tiers_used = {a.tier for w in out_fixed4b.traces for a in w.dispatched}
    assert tiers_used == {"tdec_4b"}
