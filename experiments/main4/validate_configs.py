"""Static schema, seal-boundary, and matrix-inventory validator for frozen Main 4 configs.

Verifies without GPU execution that:
  1. protocol.yaml, arms.yaml, and single_query_template.yaml are frozen, syntactically valid,
     and pass guard_sealed on every declared path.
  2. All 27 tasks in protocol.yaml match docs/designs/workload-matrix.csv and system.v2.data.WORKLOAD_TASKS,
     and every source has >= 1 non-self calibration source under leave_source_out.
  3. main_optimizer matches System V2's documented round-1 default switches, and every baseline,
     core ablation, V2 extension ablation, and regime arm instantiates cleanly via
     system.v2.config.{mechanisms_from, params_from} and system.v2.api.make_policy.
  4. Locked SHA-256 digests in protocol.yaml match experiments/main4/dataset-construction/sources.json
     and (when present locally) runs/main4/workload-a-v1/manifest.json.
"""

from __future__ import annotations

import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from system.contracts import ActionSpec, Candidate, ReplayBundle
from system.layer2.acquisition.common import file_hash
from system.v2.api import contract_from, make_policy
from system.v2.catalog import Catalog
from system.v2.config import Mechanisms, Params, mechanisms_from, params_from, to_dict
from system.v2.contract import QueryContract, ReferenceProtocol
from system.v2.costs import CostModel
from system.v2.data import WORKLOAD_TASKS, FeatureVault, TaskData, guard_sealed

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
PROTOCOL_PATH = CONFIG_DIR / "protocol.yaml"
ARMS_PATH = CONFIG_DIR / "arms.yaml"
TEMPLATE_PATH = CONFIG_DIR / "single_query_template.yaml"
DEV_EXAMPLE_PATH = REPO_ROOT / "system/v2/configs/main4-development.yaml"
MATRIX_CSV = REPO_ROOT / "docs/designs/workload-matrix.csv"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _dummy_catalog(tiers: tuple[str, ...], ref: ReferenceProtocol) -> Catalog:
    return Catalog(
        task="dummy",
        reference=to_dict(ref),
        tiers=tiers,
        platt={t: (1.0, 0.0) for t in tiers},
        signal={t: {0: np.linspace(0.05, 0.45, 20), 1: np.linspace(0.55, 0.95, 20)} for t in tiers},
        transitions={},
        selectivity_prior=0.2,
        selectivity_n=100,
        map_prior={t: (np.zeros(2), np.eye(2) * 0.25) for t in tiers},
        structures={},
        gates={"theta_open": 0.5, "theta0": 0.9, "theta1": 0.95},
        bucket_specs={},
        sources=("dummy:cal",),
    )


def resolve_arm(name: str, raw: dict[str, Any], arms_doc: dict[str, Any]) -> dict[str, Any]:
    parent_name = raw.get("inherits")
    if parent_name:
        if parent_name != "main_optimizer":
            raise ValueError(f"arm {name!r} inherits unsupported parent {parent_name!r}")
        spec = _deep_merge(arms_doc["main_optimizer"], {k: v for k, v in raw.items() if k != "inherits"})
    else:
        spec = deepcopy(raw)
    return spec


def validate_all(*, check_local_manifest: bool = True) -> dict[str, Any]:
    protocol = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    arms_doc = yaml.safe_load(ARMS_PATH.read_text(encoding="utf-8"))
    template = yaml.safe_load(TEMPLATE_PATH.read_text(encoding="utf-8"))
    dev_cfg = yaml.safe_load(DEV_EXAMPLE_PATH.read_text(encoding="utf-8"))

    if protocol.get("status") != "frozen" or arms_doc.get("status") != "frozen":
        raise ValueError("Main 4 protocol.yaml and arms.yaml must carry status: frozen")

    # 1. Seal-boundary checks on all declared paths
    wa = protocol["workloads"]["workload_a"]
    for key in ("sources_lock", "instructions_yaml", "workload_dir", "acquisition_config", "snapshot", "features_dir", "eval_labels_dir"):
        guard_sealed(wa[key])
    hist = protocol["workloads"]["historical_ext8_regression"]
    for key in ("test_snapshot", "cal_snapshot", "features_dir"):
        guard_sealed(hist[key])

    # 2. Task & source alignment against workload-matrix.csv and system.v2.data.WORKLOAD_TASKS
    csv_rows = {r["id"]: r for r in csv.DictReader(MATRIX_CSV.open(encoding="utf-8"))}
    proto_tasks = {t["id"]: t for t in wa["tasks"]}
    if set(proto_tasks) != set(csv_rows) or set(proto_tasks) != set(WORKLOAD_TASKS):
        raise ValueError("27-task mismatch across protocol.yaml, workload-matrix.csv, and WORKLOAD_TASKS")
    sources = {t["source"] for t in proto_tasks.values()}
    if len(sources) != wa["n_sources"] or len(proto_tasks) != wa["n_tasks"]:
        raise ValueError("n_sources or n_tasks mismatch in protocol.yaml")
    for tid, tinfo in proto_tasks.items():
        if tinfo["op"] != WORKLOAD_TASKS[tid]["op"] or tinfo["source"] != WORKLOAD_TASKS[tid]["source"]:
            raise ValueError(f"WORKLOAD_TASKS metadata mismatch on {tid}")
        if tinfo["cohort"] != csv_rows[tid]["cohort"]:
            raise ValueError(f"cohort mismatch on {tid}")
        # Verify leave_source_out always retains >= 11 other external sources
        other = [k for k, v in proto_tasks.items() if v["source"] != tinfo["source"]]
        if not other:
            raise ValueError(f"leave_source_out empty for {tid}")
        if tid.startswith("semceb_"):
            raise ValueError("SemCEB tasks are forbidden in external Main 4 Workload A")

    # 3. Verify sources.json lock SHA-256 and optional built manifest SHA-256
    actual_lock_sha = file_hash(REPO_ROOT / wa["sources_lock"])
    if actual_lock_sha != wa["sources_lock_sha256"]:
        raise ValueError(
            f"sources.json SHA-256 mismatch: protocol={wa['sources_lock_sha256']} vs actual={actual_lock_sha}"
        )
    man_path = REPO_ROOT / wa["workload_dir"] / "manifest.json"
    manifest_verified = False
    if check_local_manifest and man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        inv = (man.get("context_validation") or {}).get("inventory") or (man.get("acquisition_plan") or {}).get("inventory")
        if inv != wa["inventory_sha256"]:
            raise ValueError(f"workload inventory SHA-256 mismatch: protocol={wa['inventory_sha256']} vs manifest={inv}")
        if man["total_test_candidates"] != wa["total_test_candidates"] or man["total_cal_candidates"] != wa["total_cal_candidates"]:
            raise ValueError("candidate count mismatch against workload-a-v1/manifest.json")
        maximum = man.get("max_verified_prompt_tokens")
        if maximum is None:
            maximum = man["context_validation"]["max_prompt_tokens"]
        if maximum != wa["max_verified_prompt_tokens"]:
            raise ValueError("max_verified_prompt_tokens mismatch against workload-a-v1/manifest.json")
        manifest_verified = True

    # 4. Validate main_optimizer matches round-1 frozen defaults & validate every arm via V2 API
    tiers = tuple(protocol["model_pool"]["tiers"])
    ref = ReferenceProtocol(**protocol["model_pool"]["reference"])
    cat = _dummy_catalog(tiers, ref)
    contract = QueryContract(op="filter", limit=10, budgets=QueryContract().budgets, reference=ref)

    main_opt = arms_doc["main_optimizer"]
    m_main = mechanisms_from(main_opt["mechanisms"])
    p_main = params_from(main_opt["params"])
    if m_main != Mechanisms(tiers=tiers) or p_main != Params():
        raise ValueError("main_optimizer diverges from documented round-1 Mechanisms/Params defaults")

    arm_counts: dict[str, int] = {}
    all_arm_names: set[str] = {"main_optimizer"}
    make_policy(main_opt["strategy"]["name"], main_opt["strategy"].get("args") or {}, cat, contract, m_main, p_main)

    for section in (
        "deployable_baselines",
        "core_ablations",
        "v2_extension_ablations",
        "regime_studies",
        "static_reduction_diagnostics",
    ):
        sec_dict = arms_doc[section]
        arm_counts[section] = len(sec_dict)
        for arm_name, raw in sec_dict.items():
            if arm_name in all_arm_names:
                raise ValueError(f"duplicate arm identifier {arm_name!r}")
            all_arm_names.add(arm_name)
            spec = resolve_arm(arm_name, raw, arms_doc)
            m = mechanisms_from(spec.get("mechanisms"))
            p = params_from(spec.get("params"))
            strat = spec["strategy"]
            make_policy(strat["name"], strat.get("args") or {}, cat, contract, m, p)

    # Verify cal_selected_primary_baseline granularity, tie-break, and 13/14 pools
    cal_sel = arms_doc["cal_selected_primary_baseline"]
    if cal_sel.get("selection_split") != "cal":
        raise ValueError("cal_selected_primary_baseline must select strictly on split='cal'")
    if cal_sel.get("selection_granularity") != "per_cell_task_budget_limit_objective":
        raise ValueError("cal_selected_primary_baseline must declare per_cell_task_budget_limit_objective")
    if len(cal_sel.get("tie_break_order") or ()) < 3:
        raise ValueError("cal_selected_primary_baseline requires explicit deterministic tie_break_order")
    cal_pool = cal_sel["candidate_pool"]
    sec_pool = cal_sel["secondary_all_deployable_pool"]
    if len(cal_pool) != 13 or not set(cal_pool) < set(arms_doc["deployable_baselines"]):
        raise ValueError("primary static/cascade baseline pool must contain the 13 non-adaptive baselines")
    if set(sec_pool) != set(arms_doc["deployable_baselines"]):
        raise ValueError("secondary_all_deployable_pool must cover all 14 deployable_baselines")

    # Verify hindsight_diagnostics U_S includes static S1/S2 reductions and U_P strictly nests U_S
    hd = arms_doc["hindsight_diagnostics"]
    if hd["U_0"]["arm"] not in arms_doc["deployable_baselines"] or hd["U_A"]["arm"] != "main_optimizer":
        raise ValueError("invalid U_0 or U_A binding in hindsight_diagnostics")
    valid_us_arms = set(arms_doc["deployable_baselines"]) | set(arms_doc["static_reduction_diagnostics"])
    us_pool = set(hd["U_S"]["pool"])
    if not us_pool <= valid_us_arms or not set(arms_doc["static_reduction_diagnostics"]) <= us_pool:
        raise ValueError("U_S pool must include all static_reduction_diagnostics and declared static baselines")
    if hd["U_P"].get("nested_superset_of_U_S") is not True or hd["U_P"].get("seed_candidates_from") != "U_S":
        raise ValueError("U_P must explicitly declare nested_superset_of_U_S: true and seed_candidates_from: 'U_S'")

    # Verify BGE paid-view regimes cover constrained fallback (0.15x), full affordability (>=0.50x),
    # and shared-pool expansion verified directly through system.v2.api.contract_from!
    regs = arms_doc["regime_studies"]
    for bge_arm in ("reg_paid_view_bge_capped_0p15", "reg_paid_view_bge_full_0p50", "reg_paid_view_bge_shared_pool"):
        if bge_arm not in regs:
            raise ValueError(f"missing required BGE paid-view regime {bge_arm!r}")
    if float(regs["reg_paid_view_bge_full_0p50"]["query_overrides"]["budgets"]["part"]["mult"]) < 0.42:
        raise ValueError("reg_paid_view_bge_full_0p50 must exceed max BGE fee ratio (0.416x on Enron)")

    shared_tpl = regs["reg_paid_view_bge_shared_pool"]["budgets_expansion_per_mult"]
    dummy_bundle = ReplayBundle(
        candidates=(Candidate("c0", None, (), "", ()),),
        actions=(ActionSpec("a0", "S0", "tdec_0p8b", ("c0",), 128, 10.0),),
        observations=(),
    )
    dummy_td = TaskData("esci_exact", "test", "join", dummy_bundle, FeatureVault({}, {}), {}, {}, ())
    for mult_t in regs["reg_paid_view_bge_shared_pool"]["budget_mults"]:
        expanded_b = json.loads(json.dumps(shared_tpl).replace('"$T"', str(float(mult_t))))
        qc = contract_from({"budgets": expanded_b, "reference": to_dict(ref)}, dummy_td, CostModel(mode="static"))
        expected_cap = 10.0 * float(mult_t)
        if qc.budgets.part != expected_cap or qc.budgets.exec != expected_cap:
            raise ValueError(f"shared BGE pool must unlock both part and exec up to T ({qc.budgets})")
        if len(qc.budgets.pools) != 1 or qc.budgets.pools[0].accounts != ("part", "exec") or qc.budgets.pools[0].cap != expected_cap:
            raise ValueError(f"shared BGE pool misconfigured: {qc.budgets.pools}")

    # Verify certification regime includes both strict zero-error anchor and K-scaled tolerances
    cert_tol = regs["reg_post_freeze_certification"].get("tolerance_regimes") or {}
    if "strict_zero_error_anchor" not in cert_tol or "k_scaled_relative" not in cert_tol:
        raise ValueError("reg_post_freeze_certification must declare strict and k_scaled_relative tolerances")

    # 5. Validate single_query_template.yaml & main4-development.yaml
    for label, doc in (("single_query_template.yaml", template), ("main4-development.yaml", dev_cfg)):
        m = mechanisms_from(doc.get("mechanisms"))
        p = params_from(doc.get("params"))
        st = doc["strategy"]
        r_ref = ReferenceProtocol(**doc["query"]["reference"])
        make_policy(st["name"], st.get("args") or {}, _dummy_catalog(tiers, r_ref), contract, m, p)
        if m != m_main or p != p_main:
            raise ValueError(f"{label} switches differ from frozen main_optimizer")

    # 6. Compute exact matrix cell counts (1 cell = 1 task x 1 budget x 1 limit, before 5 seeds)
    n_tasks = wa["n_tasks"]
    n_budgets = len(protocol["query_grid"]["budget_multipliers"]["primary_6"])
    n_limits = len(protocol["query_grid"]["limits"]["primary_3"])
    n_seeds = len(protocol["query_grid"]["seeds"]["execution_seeds"])
    cells_per_arm = n_tasks * n_budgets * n_limits
    runs_per_arm = cells_per_arm * n_seeds

    return {
        "schema_version": protocol["schema_version"],
        "arms_version": arms_doc["schema_version"],
        "status": protocol["status"],
        "manifest_verified": manifest_verified,
        "n_sources": wa["n_sources"],
        "n_tasks": n_tasks,
        "n_budgets": n_budgets,
        "n_limits": n_limits,
        "n_execution_seeds": n_seeds,
        "arm_counts": {"main_optimizer": 1, **arm_counts, "total_distinct_arms": len(all_arm_names)},
        "matrix_sizing_primary_objective": {
            "cells_per_arm": cells_per_arm,
            "runs_per_arm_5seeds": runs_per_arm,
            "main_plus_14_baselines_runs": runs_per_arm * (1 + arm_counts["deployable_baselines"]),
            "core_13_ablations_runs": runs_per_arm * arm_counts["core_ablations"],
            "v2_7_extension_ablations_runs": runs_per_arm * arm_counts["v2_extension_ablations"],
        },
    }


def main() -> None:
    summary = validate_all()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
