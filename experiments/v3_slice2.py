"""Slice 2. Frozen calibration, new cold development queries, independent trace review.

Use a fresh --out for cal -> test -> verify. --r3 may import unchanged cal
comparators from the original Slice 1 run. No test trajectory is reused.
"""

from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import asdict, dataclass, replace
from math import fsum
from pathlib import Path

from experiments import v3_slice1 as s1
from experiments import v3_slice2_host as host
from experiments import v3_slice2_r3 as r3
from experiments.v3_pilot import load, write
from experiments.v3_slice2_audit import ConditionalReview
from experiments.v3_slice2_plans import bind, build_menus, change_cap, tight_caps
from system.layer2.acquisition.common import digest, file_hash
from system.v3.selection import Baseline, baseline_pool, select
from system.v3.waves import Prices

G = s1.Case("amazon_google")
CASES = {**s1.CASES, "G": G, "H": replace(G, weights=(1, 5, 1))}
CUTS = ("A_low", "A_mid")
SEEDS = s1.SEEDS


def identity():
    inputs = s1.identity()
    base = Path(s1.grid.WA["features_dir"])
    paths = [
        *Path("experiments").glob("v3_slice2*.py"),
        *map(Path, r3.RENDERERS),
        s1.pilot.CATALOGS / f"{G.task}.json",
        base / "features" / f"{G.task}.parquet",
    ]
    inputs["sha256"].update({str(p): file_hash(p) for p in paths})
    inputs["receipts"][G.task] = s1.Snapshot(s1.grid.WA["snapshot"]).meta["files"][G.task]
    return inputs | {
        "schema": "v3-slice2-1",
        "cases": {k: asdict(v) for k, v in CASES.items()},
        "cuts": list(CUTS),
        "cal_cache_allowed": r3.SELECTION,
    }


def comparators(problem, cal, public, cat, prices, locked):
    baselines, excluded = baseline_pool(problem, s1.STRATEGIES)
    bands = s1.fixed_bands(problem, cal, cat) if locked is None else locked["bands"]
    baselines += tuple(Baseline(n, "B_opt_batch") for n in sorted(bands))
    strategies = s1.STRATEGIES | bands
    holds = {}
    for b in baselines:
        hold = s1.worst_scan(problem, public, prices, strategies[b.source])
        if hold is not None and hold > problem.cap:
            excluded[b.name] = "conservative completion reserve exceeds cap"
        else:
            holds[b.name] = hold
    return tuple(b for b in baselines if b.name in holds), holds, bands, excluded


def select_programs(problem, rows, baselines, challengers):
    """Use Slice 1's exact rule, including its tie order, wherever an incumbent exists."""
    try:
        return select(problem, rows, SEEDS, baselines, challengers)
    except ValueError as exc:
        if (
            not problem.minimize
            or str(exc) != "no qualified calibration incumbent, feasibility unresolved"
        ):
            raise
    # All seeds, costs, splits and audit flags were checked before the empty
    # incumbent exception. Keep a possible independent challenger. Never
    # manufacture a zero-cost 'solution' to a mandatory coverage query.
    scores, blocked = {}, {}
    for name in [b.name for b in baselines] + list(challengers):
        group = [r for r in rows if r["program"] == name]
        loss = fsum(r["loss"] for r in group) / len(SEEDS)
        scores[name] = {
            "utility_sum": fsum(r["utility"] for r in group),
            "cost_sum": fsum(r["exec_cost"] for r in group),
            "mean_loss": loss,
        }
        if problem.margin(loss) < 0:
            blocked[name] = "calibration mean reference loss exceeds tolerance"
    best = min(
        (n for n in challengers if n not in blocked),
        key=lambda n: (scores[n]["cost_sum"], -scores[n]["utility_sum"]),
        default=None,
    )
    return {
        "baseline": None,
        "families": {},
        "protected": None,
        "expected": best,
        "selected": best if problem.contract.risk == "expected" else None,
        "guard": {},
        "scores": scores,
        "blocked": blocked,
    }


def qualify(problem, rows, baselines, challengers, n, bands, menu_lock):
    decision = select_programs(problem, rows, baselines, challengers)
    scores = decision["scores"]
    eligible = scores.keys() - decision["blocked"].keys()
    diagnostics = (
        ["Capped/tdec_4b_fitted_lexical", "B_opt_batch/loss_band_tdec_2b_lexical"]
        if problem.full
        else ["B_opt_batch/lexical_4b", "B_opt_batch/lexical_9b"]
    )
    # Preserve the primary control and frozen family winners even if the
    # expected and protected choices disagree. Test scores do not select.
    candidates = [
        decision["selected"],
        decision["baseline"],
        *decision["families"].values(),
        *challengers,
        *diagnostics,
    ]
    requested = list(dict.fromkeys(x for x in candidates if x in eligible))
    backups = [b.name for b in baselines if b.name in eligible]
    if problem.minimize:
        backups.sort(key=lambda k: (scores[k]["cost_sum"], -scores[k]["utility_sum"]))
    profiles = {}
    if problem.full:
        for r in rows:
            if r.get("repair_curve") is None:
                continue
            profile = {
                "loss_without_cap": r["loss"] - r["truncation_loss"],
                "curve": r["repair_curve"],
            }
            if profiles.setdefault(r["program"], profile) != profile:
                raise ValueError("review ranking was not invariant under full coverage")
    return decision | {
        "requested": requested,
        "backups": backups,
        "n": n,
        "bands": bands,
        "profiles": profiles,
        "menus": menu_lock,
    }


def deploy(problem, n, frozen, holds, programs, plans):
    """Check visible target funding and cal transfer without any target responses."""
    approved, rejected, forecasts, estimates = [], {}, {}, {}
    n0 = frozen["n"]
    for name in (*frozen["requested"], *frozen["backups"]):
        if name in rejected or name in approved:
            continue
        if name not in holds and name not in programs:
            rejected[name] = "no funded public roster"
            continue
        if problem.minimize:
            profile = frozen["profiles"].get(name)
            if profile is None:
                forecast = frozen["scores"][name]["mean_loss"] * n / n0
            else:
                funding = programs[name].funding
                # A full-queue envelope cannot clip even if trigger prevalence
                # differs between splits. Otherwise transfer the frozen ordered
                # residual curve at the funded quota per candidate.
                curve = profile["curve"]
                m = len(curve) if funding.limit == funding.candidates else funding.limit * n0 // n
                loss = profile["loss_without_cap"] * n / n0
                tail = fsum(curve[m:]) * n / n0
                additive = 0.0
                if name in plans:
                    plan = plans[name]
                    additive = plan["loss"] + plan["guard"]
                forecast = max(loss, additive) + tail
                estimates[name] = {
                    "cal_uncapped": loss,
                    "adjusted_menu": additive,
                    "extra_loss_if_clipped": tail,
                    "forecast": forecast,
                    "funding": asdict(funding),
                }
            if problem.margin(forecast) < 0:
                rejected[name] = "estimated loss exceeds tolerance"
                continue
            forecasts[name] = forecast
        approved.append(name)
    selected = frozen["selected"]
    # The pool is in registration order for budget queries. Preserve the
    # calibration winner even if another baseline was registered earlier.
    fallback = frozen["baseline"]
    if fallback not in approved:
        fallback = next((n for n in frozen["backups"] if n in approved), None)
    if selected not in approved:
        selected = fallback
    names = [k for k in approved if k in frozen["requested"] or k == fallback]
    return {
        "selected": selected,
        "baseline": fallback,
        "names": names,
        "rejected": rejected,
        "estimates": estimates,
        "forecasts": {k: forecasts[k] for k in names if k in forecasts},
    }


@dataclass
class Worker:
    data: object
    public: object
    problem: object
    cat: object
    prices: Prices
    programs: dict
    review: ConditionalReview
    folder: Path
    forecasts: dict
    holds: dict
    bands: dict
    read_only: bool = False

    def run(self, item):
        name, seed = item
        path = s1.trace_path(self.folder, name, seed)
        forecast, hold = self.forecasts.get(name), self.holds.get(name)
        program = self.programs.get(name)
        if self.read_only:
            doc = s1.trace_read(path)
            checksum = file_hash(path)
        else:
            if path.exists():
                raise FileExistsError(path)
            args = self.data, self.public, self.problem, self.cat, self.prices
            if program is None:
                doc = s1.execute(*args, {}, name, seed, forecast, hold, self.bands)
            else:
                doc = host.execute(*args, name, program, seed, forecast)
            checksum = s1.trace_write(path, doc)
            if self.data.split == "test":
                return checksum
        if program is None:
            if doc["v3"]["forecast"] != forecast or doc["v3"]["full_hold"] != hold:
                raise ValueError("changed forecast or hold")
            result = self.review.score(self.problem, doc, name, seed)
        else:
            result = self.review.conditional(self.problem, doc, name, seed, program, forecast)
        return result | {"trace": checksum}


def import_cal(src, key, names, folder, bands):
    """Accept only original unchanged calibration programs and their charges."""
    lock = s1.check_lock(src, r3.frozen_inputs(src))
    if lock["choices"][key]["bands"] != bands:
        raise ValueError("changed R3 calibration bands")
    records = load(src / "cal" / key / "records.json")
    old = {(r["program"], r["seed"]): r for r in records if r["program"] in names}
    pairs = s1.product_paths(names)
    if len(pairs) != len(old):
        raise ValueError("incomplete R3 comparators")
    for name, seed in pairs:
        trace = s1.trace_path(src / "cal" / key, name, seed)
        row = old[name, seed]
        if row["split"] != "cal" or row["trace"] != file_hash(trace):
            raise ValueError("changed R3 calibration trajectory")
        shutil.copyfile(trace, folder / trace.name)
    return [old[pair] for pair in pairs]


def run_queries(work, names, key, args):
    pairs = s1.product_paths(names)
    if args.phase == "verify":
        return s1.run_jobs(replace(work, read_only=True), pairs, args.jobs), 0
    if work.data.split == "cal":
        cached = []
        if args.r3 and key in s1.CASES:
            cached = import_cal(args.r3, key, work.holds, work.folder, work.bands)
            pairs = [p for p in pairs if p[0] not in work.holds]
        return cached + s1.run_jobs(work, pairs, args.jobs), len(cached)
    # All test paths for this cell must be frozen before any label access.
    hashes = s1.run_jobs(work, pairs, args.jobs)
    rows = s1.run_jobs(replace(work, read_only=True), pairs, args.jobs)
    if hashes != [r["trace"] for r in rows]:
        raise ValueError("test paths changed before scoring")
    return rows, 0


def store_or_verify(folder, filename, obj, verify):
    path = folder / filename
    if verify:
        if digest(load(path)) != digest(obj):
            raise ValueError(f"changed {path}")
    else:
        write(path, obj)
    return digest(obj)


def run_case(args, key, cal, data, public, cat, problem, prices, review, menus, source, locked):
    verify = args.phase == "verify"
    folder = args.out / data.split / key
    if not verify:
        folder.mkdir(parents=True, exist_ok=False)
    start = time.process_time()
    base, holds, bands, excluded = comparators(problem, cal, public, cat, prices, locked)
    programs, plans, removed = bind(menus, problem, prices)
    excluded.update(removed)
    capped = [n for n in programs if n.startswith("Capped/")]
    base += tuple(Baseline(k.split("/")[1], "Capped") for k in capped)
    mixed = tuple(n for n in programs if n not in capped)
    if locked is None:
        route = {"names": [b.name for b in base] + list(mixed), "forecasts": {}}
    else:
        route = deploy(problem, menus.n, locked, holds, programs, plans)
    diagnostic = {
        "problem": asdict(problem.contract),
        "cap": problem.cap,
        "n": menus.n,
        "source": source,
        "support_before_coverage_filter": menus.support,
        "plans": plans,
        "excluded": excluded,
        "legacy_holds": holds,
        "route": route,
    }
    if key == source:
        diagnostic.update(tables=menus.tables, fit_trials=menus.trial_log)
    else:
        if not problem.may_close and any(x.startswith("mix_group") for x in programs):
            raise ValueError("grouped menu leaked into individual coverage")
    timing = {"bind_cpu": time.process_time() - start}
    if source == key:
        timing.update(menus.timings)
    work = Worker(
        data,
        public,
        problem,
        cat,
        prices,
        programs,
        review,
        folder,
        route["forecasts"],
        holds,
        bands,
    )
    print(data.split, key, "programs", len(route["names"]), flush=True)
    start = time.monotonic()
    rows, count = run_queries(work, route["names"], key, args)
    timing.update(wall_execution_and_review=time.monotonic() - start, cached_cal=count)
    decision = (
        qualify(problem, rows, base, mixed, menus.n, bands, menus.locks())
        if locked is None
        else route
    )
    checks = {
        "records": store_or_verify(folder, "records.json", rows, verify),
        "plans": store_or_verify(folder, "planning.json", diagnostic, verify),
    }
    if not verify:
        write(folder / "timing.json", timing)
    print(
        data.split,
        key,
        "audited",
        len(rows),
        "cached",
        count,
        "wall",
        round(timing["wall_execution_and_review"], 2),
        "selected",
        decision["selected"],
        flush=True,
    )
    return decision, checks


def run_phase(split, args, inputs, lock=None):
    choices, checks, caps, labels = {}, {}, {}, {}
    surface = s1.HardwareCostSurface.load(s1.pilot.SURFACE)
    for task in dict.fromkeys(c.task for c in CASES.values()):
        print(split, task, "loading", flush=True)
        cal = s1.pilot.task_data(task, "cal", surface)
        data = cal if split == "cal" else s1.pilot.task_data(task, split, surface)
        cat = s1.pilot.catalog_for(task)
        public = s1.public_data(data)
        prices = Prices(surface.call_cost)
        for key, case in CASES.items():
            if case.task != task or key == "B":
                continue
            problem = case.compile(public, surface)
            frozen = lock["choices"][key]["menus"] if lock else None
            menus = build_menus(problem, cal, public, cat, prices, frozen)
            cells = {key: problem}
            if key == "A":
                caps = (
                    lock["caps"]
                    if lock
                    else tight_caps(menus.points, menus.uniforms, menus.rows, prices)
                )
                # Same inputs, loss and direct alternatives. Compile the
                # coverage constraint separately. No evidence or spend is shared.
                cells["B"] = CASES["B"].compile(public, surface)
                cells.update({c: change_cap(problem, caps[c]) for c in CUTS})
            for code, p in cells.items():
                previous = lock["choices"][code] if lock else None
                if previous and previous["menus"] != frozen:
                    raise ValueError("changed frozen training specification")
                review = ConditionalReview(
                    data, cat, surface, s1.folds_for(cal) if split == "cal" else None
                )
                choices[code], checks[code] = run_case(
                    args, code, cal, data, public, cat, p, prices, review, menus, key, previous
                )
        if split == "test":
            path = Path(s1.grid.WA["features_dir"]) / "eval_labels" / f"{task}.parquet"
            labels[task] = file_hash(path)
    return {
        "inputs": digest(inputs),
        "checks": checks,
        "caps": caps,
        "choices": choices,
        "external_labels_sha256": labels,
    }


def check_lock(out, inputs):
    lock = load(out / "selection.json")
    keys = CASES.keys() | set(CUTS)
    if (
        file_hash(out / "selection.json") != (out / "selection.sha256").read_text().strip()
        or lock["inputs"] != digest(inputs)
        or lock["inputs"] != digest(load(out / "manifest.json")["inputs"])
        or lock["choices"].keys() != keys
        or lock["checks"].keys() != keys
        or lock["external_labels_sha256"]
        or lock["caps"].keys() != set(CUTS)
        or any(
            digest(load(out / "cal" / k / path)) != lock["checks"][k][tag]
            for k in keys
            for path, tag in (("records.json", "records"), ("planning.json", "plans"))
        )
    ):
        raise ValueError("changed inputs, calibration plans, scores or selection")
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("cal", "test", "verify"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--r3", type=Path, help="optional original Slice 1 calibration cache")
    args = p.parse_args()
    if args.jobs < 1 or (args.r3 and args.phase != "cal"):
        p.error("positive jobs, R3 only permitted for calibration")
    inputs, out = identity(), args.out
    if args.phase == "cal":
        out.mkdir(parents=True, exist_ok=False)
        write(
            out / "manifest.json",
            {"inputs": inputs, "git": s1.git_state(), "r3": str(args.r3) if args.r3 else None},
        )
        locked = run_phase("cal", args, inputs)
        if digest(identity()) != digest(inputs):
            raise ValueError("inputs changed during calibration")
        write(out / "selection.json", locked)
        (out / "selection.sha256").write_text(file_hash(out / "selection.json") + "\n")
    else:
        lock = check_lock(out, inputs)
        verify = args.phase == "verify"
        if verify and digest(run_phase("cal", args, inputs)) != digest(lock):
            raise ValueError("different calibration selection")
        result = run_phase("test", args, inputs, lock)
        check_lock(out, identity())
        store_or_verify(out, "results.json", result, verify)
        if verify:
            print(
                "PASS: ten cells, frozen calibration, public rosters, trace integrity, both scores"
            )


if __name__ == "__main__":
    main()
