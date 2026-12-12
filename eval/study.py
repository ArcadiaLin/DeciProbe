"""Frozen-input CPU study entry point: python -m eval.study plan.yaml output-dir.

Run only declared cases. Each named case is a complete arm of a comparison or
ablation. Grid axes are explicit. Freeze the outcomes before loading a reference.
"""

import argparse
import json
import subprocess
from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

import yaml

from system.contracts import QueryContract
from system.layer2.backends.measured import captured_bundle
from system.layer3.certification import AuditSpec
from system.layer3.policies import StaticS0
from system.runner import audit_frozen, audit_trace, export_trace, registry, run

from .forecast import fit_forecast
from .loaders import load_custom_bundle, load_e16_e17_bundle, load_pair_map
from .metrics import OBJECTIVES, evaluate, frozen_proxy
from .report import certificate_check, diagnostics, mechanism_comparison, premise
from .stats import bh_with_ci, paired_cluster_bootstrap


def _save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _digest(records):
    h = sha256()
    for x in records:
        h.update(repr(x).encode())
        h.update(b"\n")
    return h.hexdigest()


def dm_premise(bundle, truth, q, tier):
    """Compare two readouts of the same S0 executions, including invalids."""
    result = run(QueryContract(wave_size=q.wave_size), StaticS0(tier), bundle)
    audit_trace(result, bundle)
    raw = {
        a.members[0]: None if o.invalid or o.overflow else o.probabilities[1]
        for wave in result.traces
        for a, o in zip(wave.dispatched, wave.observations, strict=True)
    }
    series = {"raw": raw}
    if any(k == "S0" and t == tier for k, t, *_ in bundle.calibration):
        series["calibrated"] = {d.candidate_id: d.probability for d in result.decisions}
    return [
        premise(scores, truth, q, model=tier, protocol="noul/" + key, card_seconds=result.cost)
        | {"budget_mode": result.budget_mode, "cost_per_item": result.cost / len(raw)}
        for key, scores in series.items()
    ]


def static_oracle(rows, arms):
    """Offline optimum within the declared, actually feasible static class."""
    valid = [
        r
        for r in rows
        if r["arm"] in arms
        and r["feasible"]
        and r["unknown"] == 0
        and r["stop_reason"] in ("complete", "budget exhausted", "zero limit")
    ]
    return max(valid, key=lambda r: (r["utility"], -r["cost"])) if valid else None


def paired_family(rows, baseline, arms, *, seed, n_boot=1000):
    """One predeclared cell (same budget/weights/K), paired on task and seed."""
    pairs = {}
    for r in rows:
        k = (r["task"], r["repeat"], r["arm"])
        if k in pairs or r["unknown"]:
            raise ValueError("ambiguous pairs or partial truth")
        pairs[k] = r["utility"]
    keys = sorted({(task, rep) for task, rep, arm in pairs})

    def series(arm):
        return [pairs[task, rep, arm] for task, rep in keys]

    intervals = [
        paired_cluster_bootstrap(
            [k[0] for k in keys], series(arm), series(baseline), seed=seed, n_boot=n_boot
        )
        for arm in arms
    ]
    return {
        arm: (i, passed)
        for arm, i, passed in zip(arms, intervals, bh_with_ci(intervals), strict=True)
    }


def run_cell(
    bundle,
    truth,
    q,
    arms,
    *,
    reference_tier="tdec_9b",
    directory=None,
    task="custom",
    repeat=0,
    penalty=None,
    static=(),
    reference=None,
    comparisons=(),
):
    """Each arm gets its own ledger. Audit reserve and setup are inside q.budget.

    Arms are {name: {policy: ..., ...run kwargs, audit: {...}, audit_reserve: ...,
    setup_cost: ...}}. Explicit setup_cost counts required GPU preprocessing.
    """
    if not arms or penalty is not None and (penalty < 0 or not isfinite(penalty)):
        raise ValueError("empty comparison or invalid overspend penalty")
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
    # No complete proxy, labels, or competing outcomes are provided to policies.
    frozen = []
    for idx, (name, spec) in enumerate(arms.items()):
        kwargs = dict(spec)
        setup = float(kwargs.pop("setup_cost", 0))
        req = kwargs.pop("audit", None)
        reserve = float(kwargs.pop("audit_reserve", 0))
        if not isfinite(reserve + setup) or min(reserve, setup) < 0 or reserve and req is None:
            raise ValueError("invalid audit reserve or setup cost")
        # Do not incur setup costs when the setup cannot start.
        blocked = setup + reserve > q.budget
        exec_q = replace(q, budget=0 if blocked else q.budget - setup - reserve)
        if blocked:
            from system.contracts import Proposal

            class Blocked:
                def propose_wave(self, *args):
                    return Proposal(reason="infeasible")

            out = run(exec_q, Blocked(), bundle)
            out = replace(out, predicted_feasible=False)
            setup = 0.0
        else:
            out = run(exec_q, bundle=bundle, **kwargs)
        measured = out.budget_mode.startswith("measured")
        evidence = captured_bundle(bundle, out) if measured else bundle
        audit_trace(out, evidence, curves=kwargs.get("curves"))
        cert = None
        if req is not None and not blocked:
            request = req if isinstance(req, AuditSpec) else AuditSpec(**req)
            if request.tier != reference_tier:
                raise ValueError("wrong audit reference")
            cert = audit_frozen(
                out,
                bundle,
                request,
                budget=q.budget - setup,
                curves=kwargs.get("curves"),
                backend=kwargs.get("backend") if measured else None,
            )
        if directory is not None:
            export_trace(out, directory / f"{idx}.json")
            if cert:
                _save(directory / f"{idx}.audit.json", asdict(cert))
        frozen.append((name, out, cert, setup))

    ref = (
        reference
        if reference is not None
        else run(
            replace(
                q,
                budget=float("inf"),
                epsilon=None,
                utility_floor=None,
                limit=None if q.limit == 0 else q.limit,
            ),
            StaticS0(reference_tier),
            bundle,
        )
    )
    if directory is not None:
        export_trace(ref, directory / "reference.json")
    if q.limit == 0 and ref.contract.limit is None:
        # Keep the actual full scan trace and project the reference to the zero quota.
        ref = replace(ref, contract=replace(ref.contract, limit=0), returned=())
    proxy = frozen_proxy(ref, reference_tier)
    rows = []
    outcomes = {}
    for idx, (name, out, cert, setup) in enumerate(frozen):
        total = setup + (out.cost if cert is None else cert.total_cost)
        scored = replace(out, contract=q, cost=total)
        if cert and cert.reason == "bound violated":
            scored = replace(scored, stop_reason=cert.reason, predicted_feasible=False)
        outcomes[name] = scored
        m = evaluate(scored, truth, reference=ref, proxy=proxy)
        detail = diagnostics(out, truth)
        detail["costs"].update(setup=setup, certification=0.0 if cert is None else cert.cost)
        row = dict(
            task=task,
            repeat=repeat,
            arm=name,
            trace=idx,
            contract=asdict(q) | {"budget": q.budget if isfinite(q.budget) else None},
            budget_mode=out.budget_mode,
            decision_cost=out.cost,
            reference_cost=ref.cost,
            reference_mode=ref.budget_mode,
            cost_ratio=total / ref.cost if ref.cost else None,
            entered_vs_reference=sorted(set(out.returned) - set(ref.returned)),
            removed_vs_reference=sorted(set(ref.returned) - set(out.returned)),
            setup_cost=setup,
            audit=None if cert is None else certificate_check(cert, out, ref, m),
            **asdict(m),
            **detail,
        )
        rows.append(row)
    for spec in comparisons:
        args = dict(spec)
        arm, base = args.pop("trial"), args.pop("baseline")
        target_row = next(row for row in rows if row["arm"] == arm)
        target_row.setdefault("comparisons", {})[base] = mechanism_comparison(
            outcomes[arm], outcomes[base], truth, **args
        )
    best = static_oracle(rows, static)
    for row in rows:
        row["oracle"] = None if best is None else best["arm"]
        row["penalized_regret"] = (
            None
            if best is None or penalty is None or row["unknown"]
            else (best["utility"] - row["utility"] + penalty * row["overspend"])
        )
    if directory is not None:
        _save(directory / "results.json", rows)
    return rows


def _version():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], text=True, cwd=Path(__file__).resolve().parent
        ).strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def execute(plan, directory):
    """Run one predeclared development matrix. An existing output is never overwritten."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    _save(directory / "plan.json", plan)
    _save(directory / "code.json", _version())
    cfg = dict(plan["data"])
    if "task_id" in cfg:
        task = cfg["task_id"]
        bundle, truth = load_e16_e17_bundle(**cfg)
    else:
        task = cfg.pop("name", "custom")
        bundle, truth = load_custom_bundle(**cfg)
    _save(
        directory / "inputs.json",
        {
            "task": task,
            "provenance": bundle.provenance,
            "candidates": _digest(bundle.candidates),
            "actions": _digest(bundle.actions),
            "observations": _digest(bundle.observations),
            "calibration": _digest(bundle.calibration),
            "evaluation": _digest(sorted(truth.labels.items())),
        },
    )

    forecast = None
    if "forecast" in plan:
        options = dict(plan["forecast"])
        training = []
        for data in options.pop("training"):
            if "task_id" in data:
                if data.get("split", "cal") != "cal":
                    raise ValueError("expected cal training split")
                cal, _ = load_e16_e17_bundle(**(data | {"split": "cal"}))
            else:
                cal, _ = load_custom_bundle(**data)
            if {c.candidate_id for c in cal.candidates}.intersection(
                c.candidate_id for c in bundle.candidates
            ):
                raise ValueError("calibration and evaluation IDs overlap")
            training.append(cal)
        if "partitioner" in options:
            options["partitioner"] = registry.build(options["partitioner"])
        forecast = fit_forecast(training, **options)
        _save(directory / "forecast.json", asdict(forecast))

    def resolve(value):
        if value == "$forecast":
            if forecast is None:
                raise ValueError("missing calibration forecast")
            return forecast
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, dict):
            for key in ("pair_map", "endpoints"):
                if value.get(key) == "manifest":
                    pairs = load_pair_map(bundle, **{k: v for k, v in cfg.items() if k == "root"})
                    value = value | {key: pairs}
                    _save(directory / "pairs.json", pairs)
            return {k: resolve(v) for k, v in value.items()}
        return value

    arms = resolve(plan.get("arms", {}))
    meta = []
    settings = plan.get("query", {})
    for i, overrides in enumerate(plan.get("grid", [{}])):
        q_config = settings | overrides
        if isinstance(q_config.get("weights"), str):
            q_config["weights"] = OBJECTIVES[q_config["weights"]]
        q = QueryContract(**q_config)
        if arms:
            kwargs = {k: registry.build(v) for k, v in arms.items()}
            rows = run_cell(
                bundle,
                truth,
                q,
                kwargs,
                reference_tier=plan.get("reference_tier", "tdec_9b"),
                task=task,
                repeat=plan.get("repeat", 0),
                penalty=plan.get("penalty"),
                static=plan.get("static", ()),
                comparisons=resolve(plan.get("comparisons", [])),
                directory=directory / f"cell-{i}",
            )
            meta.extend(
                {
                    "cell": i,
                    "arm": r["arm"],
                    "cost": r["cost"],
                    "utility": r["utility"],
                    "stop_reason": r["stop_reason"],
                }
                for r in rows
            )
        if "premise" in plan:
            # External readouts go only through this post-freeze path.
            output = []
            for spec in plan["premise"]:
                args = dict(spec)
                if "tier" in args:
                    output.extend(dm_premise(bundle, truth, q, **args))
                else:
                    data = Path(args.pop("scores")).read_bytes()
                    output.append(
                        premise(json.loads(data), truth, q, **args)
                        | {"scores_sha256": sha256(data).hexdigest()}
                    )
            _save(directory / f"premise-{i}.json", output)
    _save(directory / "index.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    execute(yaml.safe_load(args.plan.read_text()), args.output)
