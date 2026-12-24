"""Two development workloads, six predeclared contracts. CPU replay only.

Run cal -> test -> verify with a fresh --out. Only cal may consult --cache.
The optional cache holds complete, checksummed baseline calibration trajectories.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import fsum
from pathlib import Path

from experiments import v3_pilot as pilot
from experiments.main4 import adaptive_pointwise as adaptive
from experiments.main4 import grid
from experiments.main4.traces import trace_read, trace_write
from experiments.v3_slice1_audit import Review
from experiments.v3_slice1_host import ContractPolicy, OrderedPolicy
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import digest, file_hash
from system.layer2.acquisition.snapshot import Snapshot
from system.v2.api import contract_from, git_state, make_backend, make_policy
from system.v2.config import mechanisms_from, params_from
from system.v2.contract import ReferenceProtocol
from system.v2.controller import Engine
from system.v2.costs import CostModel
from system.v2.utility import platt
from system.v3.contract import Contract, compile_contract
from system.v3.estimates import Bins, Estimates, fit_loss_band, paired_samples, visible_inputs
from system.v3.physical import freeze
from system.v3.quality import minimize_cost
from system.v3.selection import Baseline, baseline_pool, select
from system.v3.waves import Prices

LOW, REF = pilot.LOW, pilot.REF
SEEDS = tuple(grid.SEEDS)
STRATEGIES = {name: grid.SPECS[name]["strategy"] for name in adaptive.POOL}
DIRECT, GROUPS = "direct", "direct+groups"


@dataclass(frozen=True)
class Case:
    task: str
    coverage: str = "best_effort"
    weights: tuple = (1, 1, 1)
    evidence: str = "any_direct"
    objective: str = "max_utility_under_budget"
    epsilon_per_candidate: float | None = None
    budget_tier: str = LOW
    multiplier: float = 0.30
    risk: str = "expected"

    def compile(self, public, surface):
        if public.task != self.task or public.bundle.observations or public.vault is not None:
            raise ValueError("contract compilation needs the matching public menu")
        cfg = pilot.config(self.task, public.split, adaptive.POOL[0], SEEDS[0])
        q = cfg["query"]
        q["weights"] = dict(zip(("r_tp", "l_fp", "l_fn"), self.weights, strict=True))
        q["budgets"]["exec"] = {"tier": self.budget_tier, "mult": self.multiplier}
        if self.epsilon_per_candidate is not None:
            q["epsilon_ref"] = self.epsilon_per_candidate * len(public.bundle.candidates)
        return compile_contract(
            Contract(
                contract_from(q, public, CostModel(surface=surface)),
                self.coverage,
                self.evidence,
                self.objective,
                self.risk,
            )
        )


A = Case(
    "biodex_reaction",
    "logical_full",
    objective="min_cost_under_quality",
    epsilon_per_candidate=0.02,
    budget_tier=REF,
    multiplier=1.5,
)
D = Case("dblp_scholar")
E = replace(D, weights=(1, 5, 1))
CASES = {
    "A": A,
    "B": replace(A, coverage="direct_full"),
    "C": Case(A.task),
    "D": D,
    "E": E,
    "F": replace(E, evidence="reference_only"),
}


def identity():
    adaptive.check_plan()
    snap = Snapshot(grid.WA["snapshot"])
    hw = pilot.load(pilot.SURFACE / "manifest.json")
    if (
        snap.version != pilot.SNAPSHOT
        or hw["version"] != pilot.PRICING
        or snap.meta["checkpoints"] != hw["checkpoints"]
        or snap.meta["protocol"] != "D2_famB_g5"
        or snap.meta["witness_version"] != "scoped"
        or snap.meta["executor"] != "local_dm"
        or grid.PROTOCOL["model_pool"]["reference"] != vars(ReferenceProtocol())
        or SEEDS != tuple(range(20261211, 20261216))
    ):
        raise ValueError("unexpected data or reference protocol")
    base = Path(grid.WA["features_dir"])
    paths = [
        Path(__file__),
        Path(__file__).with_name("v3_slice1_audit.py"),
        Path(__file__).with_name("v3_slice1_host.py"),
        Path(pilot.__file__),
        Path("uv.lock"),
        grid.PROTOCOL_PATH,
        grid.ARMS_PATH,
        grid.TEMPLATE_PATH,
        adaptive.SPEC,
        base / "bucket_definitions.json",
        base / "tasks_meta.json",
        base / "paid_feature_fees.json",
        pilot.SURFACE / "surface.json",
        pilot.SURFACE / "manifest.json",
        *Path("system").rglob("*.py"),
        *Path("eval").glob("*.py"),
        *Path("experiments/main4").glob("*.py"),
    ]
    tasks = sorted({case.task for case in CASES.values()})
    for task in tasks:
        paths += [pilot.CATALOGS / f"{task}.json", base / "features" / f"{task}.parquet"]
    return {
        "schema": "v3-slice1-1",
        "seeds": list(SEEDS),
        "cases": {key: asdict(case) for key, case in CASES.items()},
        "snapshot": snap.version,
        "surface": hw["version"],
        "strategies": STRATEGIES,
        "pool_order": list(STRATEGIES),
        "folds": pilot.FOLDS,
        "mass": pilot.MASS,
        "receipts": {task: snap.meta["files"][task] for task in tasks},
        "sha256": {str(p.resolve().relative_to(Path.cwd())): file_hash(p) for p in paths},
    }


def public_data(data):
    # Include only the observable portion of the group inventory, even in memory.
    actions = tuple(
        a
        for a in data.bundle.actions
        if a.kind == "S0"
        or (
            a.kind in ("S1", "S2")
            and a.bucket == f"{data.task}::single::all"
            and a.k == 8
            and len(a.members) > 1
        )
    )
    return replace(data, bundle=replace(data.bundle, observations=(), actions=actions), vault=None)


def inputs(public, cat):
    if public.bundle.observations or public.vault is not None or public.task != cat.task:
        raise ValueError("require a matching public menu")
    return visible_inputs(
        public.task, public.bundle.candidates, public.bundle.actions, cat.tiers, LOW
    )


def folds_for(cal):
    if cal.split != "cal" or cal.op != "join":
        raise ValueError("this comparison uses calibration Join entities")
    units = {c.candidate_id: cal.endpoints[c.candidate_id][0] for c in cal.bundle.candidates}
    ranked = sorted(set(units.values()), key=lambda x: sha256(x.encode()).digest())
    if len(ranked) < pilot.FOLDS:
        raise ValueError("insufficient calibration units")
    by_unit = {c: i % pilot.FOLDS for i, c in enumerate(ranked)}
    return {c: by_unit[u] for c, u in units.items()}


def prepare(problem, cal, public, cat, prices, guards=None):
    """Cross-fit cal observations by left entity. Never project test responses into a menu."""
    if cal.task != public.task or cal.split != "cal" or public.split not in ("cal", "test"):
        raise ValueError("split mismatch")
    start = time.process_time()
    rows = inputs(public_data(cal), cat)
    folds = folds_for(cal)
    samples, _ = paired_samples(problem, cal, rows, folds, cat, calibrate=platt)
    bins = Bins.fit(r for r in rows if r.action.kind == "S0" and r.action.tier == LOW)
    if public.split == "cal":
        fits = [
            Estimates(bins, (s for s in samples if s.fold != i), pilot.MASS)
            for i in range(pilot.FOLDS)
        ]
    else:
        fits = [Estimates(bins, samples, pilot.MASS)]
    fit_time = time.process_time() - start
    online_start = time.process_time()
    offers, excluded = [], Counter()
    for r in inputs(public, cat):
        fold = folds[r.action.members[0]] if public.split == "cal" else 0
        fit = fits[fold]
        offer = fit.offer(r, prices, problem)
        if offer is not None:
            offers.append(offer)
        else:
            excluded["unsupported" if fit.predict(r) is None else "contract"] += 1
    menus = {DIRECT: tuple(o for o in offers if not o.verify)}
    if problem.may_close and len(menus[DIRECT]) < len(offers):
        menus[GROUPS] = tuple(offers)
    diagnostics = {
        "cal_fit_cpu": fit_time,
        "menu_cpu": time.process_time() - online_start,
        "removed": dict(excluded),
        "plans": {},
    }
    compiled = {}
    ids = [c.candidate_id for c in public.bundle.candidates]
    loss_by_key = {s.inputs.action.key: s.loss for s in samples}
    diagnostics["guards"] = {}

    def fit(name, menu, guard):
        start = time.process_time()
        result = minimize_cost(problem, ids, menu, prices.hold, loss_guard=guard)
        plan = result.plan
        diagnostics["plans"][name] = {
            "status": result.status,
            "dual": result.lower_bound,
            "lambda": result.loss_price,
            "nu": result.reserve_price,
            "min_loss": result.min_loss,
            "cpu": time.process_time() - start,
            "guard": guard,
        }
        if plan:
            compiled[name] = {"plan": plan}
            diagnostics["plans"][name].update(
                cost=plan.cost,
                loss=plan.loss,
                forecast=plan.loss + guard,
                reserve=plan.reserve,
                roster=digest([a.action.key for a in plan.offers]),
            )
        return plan

    for name, menu in menus.items():
        if not problem.minimize:
            compiled[name] = {"offers": menu}
            continue
        plan = fit(name, menu, 0.0)
        if plan is None:
            continue
        # One-sided cal residual for the selected roster, applied exactly once.
        # Keep the nominal policy in the ledger. This is no confidence bound.
        if public.split == "cal":
            observed = fsum(loss_by_key[a.action.key] for a in plan.offers)
            rate = max(0, observed - plan.loss) / len(ids)
        else:
            rate = guards[name]
        diagnostics["guards"][name] = rate
        if rate > 0:
            fit(name + "/corrected", menu, rate * len(ids))
    return compiled, diagnostics


def worst_scan(problem, public, prices, strategy):
    """Conservative all-path hold for a full legacy program, including every upgrade."""
    if not problem.full:
        return None
    args = strategy["args"]
    tiers = {args["tier"]} if "tier" in args else {args["low"], args["high"]}
    return fsum(
        prices.upper(a) for a in public.bundle.actions if a.kind == "S0" and a.tier in tiers
    )


def fixed_bands(problem, cal, cat):
    """Additional cal-frozen competitors. The original t95 arms are unchanged."""
    extra = {}
    if problem.minimize and problem.contract.coverage != "reference_full":
        for t in cat.tiers:
            if t == problem.query.reference.tier:
                continue
            band = list(fit_loss_band(problem, cal, cat, t, calibrate=platt))
            for order in ("random", "lexical"):
                extra[f"loss_band_{t}_{order}"] = {
                    "name": "band_cascade",
                    "args": {
                        "low": t,
                        "high": problem.query.reference.tier,
                        "order": order,
                        "band": band,
                    },
                }
    return extra


def policy_for(problem, cfg, name, cat, prices, compiled):
    mech, params = mechanisms_from(cfg["mechanisms"]), params_from(cfg["params"])
    if name in compiled:
        mech = replace(
            mech,
            partition=False,
            schemes=("single",),
            tiers=cat.tiers,
            groups=(("S1", 8), ("S2", 8)) if name.split("/")[0] == GROUPS else (),
            calibration=False,
            exploration=False,
            direction=False,
            upgrades=False,
            probe_alpha=0,
            adaptive_init_tier=False,
            cascade_plans=False,
            mu=False,
            struct_exit=False,
        )
        params = replace(params, reservation="cover_all", tail_guard=False)
        return ContractPolicy(name, problem, prices, **compiled[name]), mech, params
    batch, source = name.split("/")
    strategy = cfg["strategy"]
    if source in STRATEGIES and strategy != STRATEGIES[source]:
        raise ValueError("baseline changed")
    args = dict(strategy["args"], w=64 if batch == "B64" else 32)
    base, mech, params = make_policy(strategy["name"], args, cat, problem.query, mech, params)
    if batch == "B":
        base = adaptive.AdaptivePointwise(base)
        params = replace(params, batch=replace(params.batch, adaptive=True))
    elif batch == "B_opt_batch":
        base = OrderedPolicy(base, prices)
    elif batch != "B64":
        raise ValueError("unknown batching rule")
    return base, mech, params


def execute(
    data, public, problem, cat, prices, compiled, name, seed, forecast, full_hold, bands=None
):
    """One cold query. No labels, future receipts or protected features go to a policy."""
    start = time.monotonic()
    source = name.split("/")[-1]
    cfg = pilot.config(
        data.task, data.split, source if source in STRATEGIES else adaptive.POOL[0], seed
    )
    if name not in compiled and source not in STRATEGIES:
        cfg["strategy"] = bands[source]
    if full_hold is not None and full_hold > problem.cap:
        raise ValueError("unfunded legacy completion")
    if (
        data.split == "test"
        and problem.minimize
        and (forecast is None or problem.margin(forecast) < 0)
    ):
        raise ValueError("no approved test forecast")
    policy, mech, params = policy_for(problem, cfg, name, cat, prices, compiled)
    backend, costs = make_backend(cfg["backend"], data)
    host = Engine(
        problem.query,
        cat,
        public.bundle,
        backend,
        policy=policy,
        mechanisms=mech,
        params=params,
        cost_model=costs,
        bucket_specs=public.bucket_specs,
        provenance=dict(public.provenance)
        | {
            "strategy": name,
            "backend": "wave_surface",
            "backend_provenance": dict(backend.provenance()),
        },
    )
    result = host.run()
    if data.split == "cal" and problem.minimize and forecast is None:
        # The full baseline is being *measured for qualification* on cal.
        # It carries no prior quality clearance and is never offered as a test result here.
        evidence = {
            c: (d["best"], d["p"]) for c, d in result.decisions.items() if d["status"] == "judged"
        }
        returned = problem.admit(evidence)
    else:
        returned = freeze(
            problem,
            result.decisions,
            pending=bool(result.unfulfilled or result.unverified),
            failed=bool(result.overruns),
            expected_loss=forecast,
        )
    meta = {
        "name": name,
        "contract": asdict(problem.contract),
        "returned": list(returned),
        "forecast": forecast,
        "full_hold": full_hold,
        "challenger": name in compiled,
        "diagnostics": getattr(policy, "diagnostics", {}),
        "wall": time.monotonic() - start,
    }
    if isinstance(policy, OrderedPolicy):
        meta["diagnostics"] = {"stages": policy.stages}
    return result.to_json() | {"v3": meta}


def cache_key(inputs, problem, task):
    """Bind versions and the complete calibration contract. Ignore unrelated tasks."""
    files = {
        k: v
        for k, v in inputs["sha256"].items()
        if not ("/features/" in k or "/metadata/catalog/" in k) or Path(k).stem == task
    }
    return digest(
        {
            "schema": inputs["schema"],
            "split": "cal",
            "task": task,
            "contract": asdict(problem.contract),
            "seeds": inputs["seeds"],
            "snapshot": inputs["snapshot"],
            "receipts": inputs["receipts"][task],
            "surface": inputs["surface"],
            "files": files,
            "strategies": inputs["strategies"],
            "order": inputs["pool_order"],
            "folds": inputs["folds"],
        }
    )


def trace_path(folder, name, seed):
    return folder / f"{name.replace('/', '--')}-{seed}.trace"


def read_cache(cache, names, folder):
    """Copy validated original cal traces, without launching another model replay."""
    import shutil

    if cache is None or not (cache / "complete.json").is_file():
        return []
    rows = pilot.load(cache / "records.json")
    if digest(rows) != pilot.load(cache / "complete.json")["records"]:
        raise ValueError("changed cached calibration scores")
    if {(r["program"], r["seed"]) for r in rows} != set(product_paths(names)):
        raise ValueError("incomplete cached baseline suite")
    for r in rows:
        trace = trace_path(cache, r["program"], r["seed"])
        if r["split"] != "cal" or file_hash(trace) != r["trace"]:
            raise ValueError("changed cached calibration trace")
        shutil.copyfile(trace, folder / trace.name)
    return rows


def product_paths(names):
    return [(name, seed) for name in names for seed in SEEDS]


def write_cache(cache, rows, folder, choice):
    import shutil

    cache.mkdir(parents=True, exist_ok=False)
    for r in rows:
        trace = trace_path(folder, r["program"], r["seed"])
        shutil.copyfile(trace, cache / trace.name)
    pilot.write(cache / "records.json", rows)
    pilot.write(cache / "complete.json", {"records": digest(rows), "winner": choice["baseline"]})


@dataclass
class Work:
    data: object
    public: object
    problem: object
    cat: object
    prices: Prices
    compiled: dict
    review: Review
    folder: Path
    forecasts: dict
    holds: dict
    verify: bool
    bands: dict

    def run(self, item):
        name, seed = item
        trace = trace_path(self.folder, name, seed)
        forecast, hold = self.forecasts.get(name), self.holds.get(name)
        if self.verify:
            if self.data.split == "test":
                return file_hash(trace)
            doc = trace_read(trace)
            if doc["v3"]["forecast"] != forecast or doc["v3"]["full_hold"] != hold:
                raise ValueError("changed forecast or reservation")
            sha = file_hash(trace)
        else:
            if trace.exists():
                raise FileExistsError(trace)
            doc = execute(
                self.data,
                self.public,
                self.problem,
                self.cat,
                self.prices,
                self.compiled,
                name,
                seed,
                forecast,
                hold,
                self.bands,
            )
            sha = trace_write(trace, doc)
            if self.data.split == "test":
                return sha
        return self.review.score(self.problem, doc, name, seed) | {"trace": sha}


def _worker(item):
    return _work.run(item)


def run_jobs(work, pairs, jobs):
    """Share immutable snapshot pages by fork on the Linux CPU replay host."""
    if not pairs:
        return []
    if jobs == 1:
        return [work.run(item) for item in pairs]
    global _work
    _work = work
    try:
        with mp.get_context("fork").Pool(min(jobs, len(pairs))) as workers:
            return workers.map(_worker, pairs, chunksize=1)
    finally:
        _work = None


def run_case(key, cal, data, cat, surface, review, out, inputs, locked, args):
    split = data.split
    verify = args.phase == "verify"
    folder = out / split / key
    if not verify:
        folder.mkdir(parents=True, exist_ok=False)
    public = public_data(data)
    problem = CASES[key].compile(public, surface)
    prices = Prices(surface.call_cost)
    compiled, diagnostic = prepare(
        problem, cal, public, cat, prices, None if locked is None else locked["guards"]
    )
    baselines, excluded = baseline_pool(problem, STRATEGIES)
    bands = fixed_bands(problem, cal, cat) if locked is None else locked["bands"]
    baselines += tuple(Baseline(name, "B_opt_batch") for name in sorted(bands))
    strategies = STRATEGIES | bands
    holds = {}
    for b in baselines:
        hold = worst_scan(problem, public, prices, strategies[b.source])
        if hold is not None and hold > problem.cap:
            excluded[b.name] = "conservative completion reserve exceeds cap"
        else:
            holds[b.name] = hold
    baselines = tuple(b for b in baselines if b.name in holds)
    diagnostic.update(excluded=excluded, cap=problem.cap, n=len(public.bundle.candidates))
    forecasts = {name: r["forecast"] for name, r in diagnostic["plans"].items() if "forecast" in r}
    work = Work(
        data,
        public,
        problem,
        cat,
        prices,
        compiled,
        review,
        folder,
        forecasts,
        holds,
        verify,
        bands,
    )
    cache = None
    cached = []
    if split == "cal":
        if args.cache and not verify:
            cache = args.cache / cache_key(inputs, problem, data.task)
            cached = read_cache(cache, holds, folder)
        names = ([] if cached else list(holds)) + list(compiled)
    else:
        # Only preselected family winners and predeclared challenger diagnostics.
        # Never compare test seeds to change the assigned policy.
        winners = list(dict.fromkeys(filter(None, locked["families"].values())))
        if set(winners) - holds.keys():
            raise ValueError("a frozen baseline lacks a test completion reserve")
        if problem.minimize:
            for name in winners:
                forecasts[name] = (
                    locked["scores"][name]["mean_loss"] * diagnostic["n"] / locked["n"]
                )
        names = winners + [
            name for name in compiled if name in locked["scores"] and name not in locked["blocked"]
        ]
        if locked["selected"] not in names:
            raise ValueError("selected program lacks deployable test support")
    start = time.monotonic()
    print(split, key, len(names), "programs,", len(cached), "cached traces", flush=True)
    pairs = product_paths(names)
    results = run_jobs(work, pairs, args.jobs)
    if split == "test":
        # Keep external-label reads out of the execution workers. The whole cell's
        # trajectories must exist before we score even the first strategy.
        rows = []
        for (name, seed), sha in zip(pairs, results, strict=True):
            doc = trace_read(trace_path(folder, name, seed))
            if doc["v3"]["forecast"] != forecasts.get(name) or doc["v3"]["full_hold"] != holds.get(
                name
            ):
                raise ValueError("changed test forecast or reservation")
            rows.append(review.score(problem, doc, name, seed) | {"trace": sha})
    else:
        rows = cached + results
    result = None
    if split == "cal":
        result = select(problem, rows, SEEDS, baselines, tuple(compiled))
        result.update(
            n=diagnostic["n"], guards=diagnostic["guards"], excluded=excluded, bands=bands
        )
        if cache is not None and not cached:
            write_cache(cache, [r for r in rows if r["program"] in holds], folder, result)
    if verify:
        if pilot.load(folder / "records.json") != rows:
            raise ValueError(f"changed {split}/{key} score or trajectory")

        def stable(d):
            fields = {k: d[k] for k in ("removed", "guards", "excluded", "cap", "n")}
            fields["plans"] = {
                k: {a: b for a, b in r.items() if a != "cpu"} for k, r in d["plans"].items()
            }
            return fields

        if stable(diagnostic) != stable(pilot.load(folder / "planning.json")):
            raise ValueError("changed plan or certificate")
    else:
        pilot.write(folder / "records.json", rows)
        pilot.write(folder / "planning.json", diagnostic | {"cache_hit": bool(cached)})
    print(
        split,
        key,
        "audited",
        len(rows),
        "wall",
        round(time.monotonic() - start, 2),
        "selected",
        (result or locked)["selected"],
        flush=True,
    )
    return result, digest(rows)


def run_phase(split, args, inputs, frozen=None):
    choices, checks = {}, {}
    surface = HardwareCostSurface.load(pilot.SURFACE)
    for task in dict.fromkeys(c.task for c in CASES.values()):
        print(split, task, "loading", flush=True)
        cal = pilot.task_data(task, "cal", surface)
        data = cal if split == "cal" else pilot.task_data(task, split, surface)
        cat = pilot.catalog_for(task)
        review = Review(data, cat, surface, folds_for(cal) if split == "cal" else None)
        for key, c in CASES.items():
            if c.task != task:
                continue
            choice, checks[key] = run_case(
                key,
                cal,
                data,
                cat,
                surface,
                review,
                args.out,
                inputs,
                frozen["choices"][key] if frozen else None,
                args,
            )
            if choice is not None:
                choices[key] = choice
    return {"inputs": digest(inputs), "records": checks, "choices": choices}


def check_lock(out, inputs):
    lock = pilot.load(out / "selection.json")
    if (
        digest(inputs) != lock["inputs"]
        or digest(pilot.load(out / "manifest.json")["inputs"]) != lock["inputs"]
        or file_hash(out / "selection.json") != (out / "selection.sha256").read_text().strip()
        or set(lock["choices"]) != CASES.keys()
        or any(
            digest(pilot.load(out / "cal" / k / "records.json")) != lock["records"][k]
            for k in CASES
        )
    ):
        raise ValueError("changed code, data, calibration or selection")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cal", "test", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.jobs < 1 or (args.cache and args.phase != "cal"):
        parser.error("positive jobs, cache is calibration-only")
    inputs = identity()
    out = args.out
    if args.phase == "cal":
        out.mkdir(parents=True, exist_ok=False)
        pilot.write(out / "manifest.json", {"inputs": inputs, "git": git_state()})
        lock = run_phase("cal", args, inputs)
        if digest(identity()) != digest(inputs):
            raise ValueError("inputs changed during calibration")
        pilot.write(out / "selection.json", lock)
        (out / "selection.sha256").write_text(file_hash(out / "selection.json") + "\n")
    elif args.phase == "test":
        lock = check_lock(out, inputs)
        result = run_phase("test", args, inputs, lock)
        check_lock(out, identity())
        pilot.write(out / "results.json", result)
    else:
        lock = check_lock(out, inputs)
        if run_phase("cal", args, inputs) != lock:
            raise ValueError("different calibration winners")
        if run_phase("test", args, inputs, lock) != pilot.load(out / "results.json"):
            raise ValueError("different test results")
        print("PASS: all six contracts, frozen selection, full traces and both scores")


if __name__ == "__main__":
    main()
