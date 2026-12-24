"""Expand the frozen Workload A grid without opening observation or label files."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product

import yaml

from .validate_configs import ARMS_PATH, PROTOCOL_PATH, TEMPLATE_PATH, _deep_merge, resolve_arm

PROTOCOL = yaml.safe_load(PROTOCOL_PATH.read_text())
ARMS = yaml.safe_load(ARMS_PATH.read_text())
TEMPLATE = yaml.safe_load(TEMPLATE_PATH.read_text())
GRID = PROTOCOL["query_grid"]
WA = PROTOCOL["workloads"]["workload_a"]
TASKS = {t["id"]: t for t in WA["tasks"]}
OBJECTIVES = GRID["objectives"]["definitions"]
SEEDS = GRID["seeds"]["execution_seeds"]
PRIMARY = GRID["objectives"]["primary"]
MAIN = "main_optimizer"
BASELINES = tuple(ARMS["deployable_baselines"])
WAVES = "primary_wave_surface"
CERT = "reg_post_freeze_certification"
SECTIONS = (
    "deployable_baselines",
    "core_ablations",
    "static_reduction_diagnostics",
    "v2_extension_ablations",
    "regime_studies",
)
SPECS = {MAIN: ARMS[MAIN]} | {
    name: resolve_arm(name, raw, ARMS) for sec in SECTIONS for name, raw in ARMS[sec].items()
}


@dataclass(frozen=True)
class Cell:
    task: str
    mult: float | None
    limit: int | None
    objective: str = PRIMARY
    backend: str = WAVES
    epsilon: float | None = None

    def key(self):
        tail = "" if self.epsilon is None else f"_eps{self.epsilon}"
        return f"{self.objective}/{self.backend}/{self.task}/b{self.mult}_k{self.limit}{tail}"


def cells(task, objective=PRIMARY, backend=WAVES, arm=MAIN):
    if (
        task not in TASKS
        or objective not in OBJECTIVES
        or backend
        not in (WAVES, "drift_stress_1p15", "drift_stress_1p25", "static_replay_diagnostic")
    ):
        raise ValueError("outside replay grid")
    spec = SPECS[arm]
    if task not in spec.get("eligible_tasks", TASKS):
        return
    for mult, limit, epsilon in product(
        spec.get("budget_mults", GRID["budget_multipliers"]["primary_6"]),
        spec.get("limits", GRID["limits"]["primary_3"]),
        spec.get("epsilon_ref_grid", [None]),
    ):
        yield Cell(task, mult, limit, objective, backend, epsilon)


def config(cell, split, arm, seed):
    spec = SPECS[arm]
    if (
        split not in ("cal", "test")
        or (split == "cal" and arm not in BASELINES)
        or seed not in SEEDS
        or cell not in cells(cell.task, cell.objective, cell.backend, arm)
    ):
        raise ValueError("query outside frozen grid")
    cfg = deepcopy(TEMPLATE)
    cfg.update(task=cell.task, split=split, backend=deepcopy(PROTOCOL["backends"][cell.backend]))
    for k in ("mechanisms", "strategy", "params"):
        if k in spec:
            cfg[k] = deepcopy(spec[k])
    cfg["params"]["seed"] = seed
    cfg["catalog"].update(spec.get("catalog", {}))
    q = _deep_merge(cfg["query"], spec.get("query_overrides", {}))
    q.update(weights=OBJECTIVES[cell.objective].copy(), limit=cell.limit, epsilon_ref=cell.epsilon)
    cap = {"tier": GRID["budget_tier_basis"], "mult": cell.mult} if cell.mult is not None else None
    q["budgets"]["exec"] = cap
    if "budgets_expansion_per_mult" in spec:
        b = deepcopy(spec["budgets_expansion_per_mult"])
        for v in b.values():
            if isinstance(v, dict) and v.get("mult") == "$T":
                v["mult"] = cell.mult
        q["budgets"] = b
    elif "budget_template" in spec:
        b = spec["budget_template"].copy()
        if b.pop("mode") != "shared_total":
            raise ValueError("unsupported budget template")
        q["budgets"] = {**b, "total": cap, "units": q["budgets"]["units"]}
    cfg["query"] = q
    if arm == CERT:
        raise ValueError("apply certification to the frozen main result")
    return cfg


def certificate_specs(cell):
    spec = SPECS[CERT]
    if cell.limit not in spec["limits"]:
        return
    weights = OBJECTIVES[cell.objective]
    A = weights["r_tp"] + weights["l_fn"]
    for label, rule in spec["tolerance_regimes"].items():
        eps = (
            [rule["epsilon"]]
            if rule["mode"] == "absolute"
            else [alpha * A * cell.limit for alpha in rule["alpha_grid"]]
        )
        for mult, tol, seed in product(
            spec["audit_budget_mult_grid"], eps, GRID["seeds"]["audit_seeds"]
        ):
            yield label, mult, {**spec["certification"], "epsilon": tol, "seed": seed}
