"""CPU-only Slice 3 development replay. Run cal, test, verify in order on a new --out."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass, replace
from math import fsum, isfinite
from pathlib import Path

from experiments import v3_slice1 as s1
from experiments.v3_pilot import load, write
from experiments.v3_slice2 import store_or_verify
from experiments.v3_slice2_r3 import RENDERERS
from experiments.v3_slice3_audit import Review, replay_prefix
from experiments.v3_slice3_fit import BINS, CASES, prepare, public_data
from experiments.v3_slice3_host import BATCHES, FILL, MODES, execute, programs
from system.layer2.acquisition.common import digest, file_hash


def identity():
    inputs = s1.identity()
    base = Path(s1.grid.WA["features_dir"])
    snap = s1.Snapshot(s1.grid.WA["snapshot"])
    paths = [
        *Path("experiments").glob("v3_slice[23]*.py"),
        *map(Path, RENDERERS),
    ]
    for task in sorted({case.task for case in CASES.values()}):
        paths.extend([s1.pilot.CATALOGS / f"{task}.json", base / "features" / f"{task}.parquet"])
        inputs["receipts"][task] = snap.meta["files"][task]
    inputs["sha256"].update({str(p): file_hash(p) for p in paths})
    return inputs | {
        "schema": "v3-slice3-1",
        "cases": {k: asdict(v) for k, v in CASES.items()},
        "arms": {k: programs(v.k) for k, v in CASES.items()},
        "bins": BINS,
        "modes": {n: asdict(m) for n, m in MODES.items()},
        "selector": "max cal sum U_ref, min sum actual gpu_s, then listed order",
        "test": "locked family winners plus predeclared matched diagnostics",
    }


def choose(p, rows):
    """One whole-query decision per calibration cell. No per-seed or per-entity winners."""
    names = programs(p.query.limit)
    if (
        len(rows) != len(names) * len(s1.SEEDS)
        or {(r["program"], r["seed"]) for r in rows} != set(s1.product_paths(names))
        or any(
            r["split"] != "cal"
            or r["gold"] is not None
            or not r["audit_ok"]
            or r["cap"] != p.cap
            or not 0 <= r["exec_cost"] <= p.cap + 1e-8
            or not isfinite(r["reference"]["utility"])
            for r in rows
        )
    ):
        raise ValueError("need complete, audited cal programs")
    scores = {}
    for n in names:
        group = [r for r in rows if r["program"] == n]
        scores[n] = {
            "utility_sum": fsum(r["reference"]["utility"] for r in group),
            "cost_sum": fsum(r["exec_cost"] for r in group),
        }

    def pick(pool):
        return min(pool, key=lambda n: (-scores[n]["utility_sum"], scores[n]["cost_sum"]))

    bases = [n for n in names if not n.startswith("Route/")]
    baseline = pick(bases)
    families = {
        family: pick(n for n in bases if n.startswith(family + "/"))
        for family in dict.fromkeys(n.split("/")[0] for n in bases)
    }
    families["dp_lexical"] = pick(n for n in bases if n.startswith("B_opt_batch/lexical_"))
    families["reference_lexical"] = pick(
        n for n in bases if n.endswith("/lexical_9b") or n == "Ref/lexical"
    )
    families["without_feedback"] = pick(n for n in names if not n.startswith("Route/online"))
    # Evaluate every route and the strong quota controls, including paired early stops.
    diagnostics = [
        *families.values(),
        *FILL,
        *MODES,
        *(f"{b}/lexical_9b" for b in BATCHES),
    ]
    selected = pick(names)
    return {
        "baseline": baseline,
        "selected": selected,
        "families": families,
        "requested": list(dict.fromkeys(n for n in diagnostics if n in names)),
        "scores": scores,
    }


def check_pairs(rows, k):
    """Changing the stopping rule must reproduce exactly the common paid prefix."""
    by_id = {(r["program"], r["seed"]): r for r in rows}
    for seed in s1.SEEDS:
        closed = by_id["Route/frozen", seed]
        online = by_id["Route/online", seed]
        if online["first_dispatch"] != closed["first_dispatch"]:
            raise ValueError("feedback changed the first production order")
        if k is None:
            continue
        for path in (closed, online):
            alt = by_id[path["program"] + "_fill", seed]
            if path["first_wave"] is None:
                if path["requests"] != alt["requests"] or path["returned"] != alt["returned"]:
                    raise ValueError("changed unfilled prefix")
            elif (
                alt["waves"] != path["first_wave"]
                or alt["exec_cost"] != path["first_bill"]
                or alt["requests"] != path["first_requests"]
                or alt["final_set"] != path["first_set"]
                or alt["reference"]["utility"] != path["first_reference"]
                or (alt["gold"] and alt["gold"]["utility"] != path["first_gold"])
            ):
                raise ValueError("changed paired first-fill path")


@dataclass
class Work:
    data: object
    public: object
    problem: object
    cat: object
    prices: object
    model: object
    folder: Path
    verify: bool
    review: Review | None = None

    def run(self, item):
        name, seed = item
        path = s1.trace_path(self.folder, name, seed)
        args = (self.public, self.problem, self.cat, self.prices, self.model, name, seed)
        if self.review is None:
            if path.exists():
                raise FileExistsError(path)
            return s1.trace_write(path, execute(self.data, *args))
        doc = s1.trace_read(path)
        if self.verify:
            replay_prefix(doc, *args)
        return self.review.score(self.problem, doc, name, seed) | {"trace": file_hash(path)}


def run_phase(split, args, inputs, lock=None):
    choices, checks, labels = {}, {}, {}
    verify = args.phase == "verify"
    surface = s1.HardwareCostSurface.load(s1.pilot.SURFACE)
    for task in dict.fromkeys(case.task for case in CASES.values()):
        print(split, task, "loading", flush=True)
        cal = s1.pilot.task_data(task, "cal", surface)
        data = cal if split == "cal" else s1.pilot.task_data(task, split, surface)
        cat = s1.pilot.catalog_for(task)
        public, prices = public_data(data), s1.Prices(surface.call_cost)
        review = Review(data, cat, surface, None)
        for key, case in CASES.items():
            if case.task != task:
                continue
            folder = args.out / split / key
            if not verify:
                folder.mkdir(parents=True, exist_ok=False)
            p = case.compile(public, surface)
            model, plan = prepare(p, cal, public, cat, prices)
            timing = {k: plan.pop(k) for k in ("fit_cpu", "menu_cpu")}
            choice = lock["choices"][key] if lock else None
            names = choice["requested"] if choice else programs(case.k)
            pairs = s1.product_paths(names)
            print(split, key, "programs", len(names), flush=True)
            work = Work(data, public, p, cat, prices, model, folder, verify)
            start = time.monotonic()
            if not verify:
                hashes = s1.run_jobs(work, pairs, args.jobs)
            # No hidden reference suffix or external answers for scoring until all
            # dispatched paths of this comparison have been frozen.
            rows = s1.run_jobs(replace(work, review=review), pairs, args.jobs)
            if not verify and hashes != [r["trace"] for r in rows]:
                raise ValueError("changed trace before evaluation")
            if {f.name for f in folder.glob("*.trace")} != {
                s1.trace_path(folder, n, s).name for n, s in pairs
            }:
                raise ValueError("missing or undeclared trace")
            check_pairs(rows, case.k)
            timing["wall_execution_and_review"] = time.monotonic() - start
            choices[key] = (
                choose(p, rows)
                if not choice
                else {k: choice[k] for k in ("baseline", "selected", "requested", "families")}
            )
            checks[key] = {
                "records": store_or_verify(folder, "records.json", rows, verify),
                "plans": store_or_verify(folder, "planning.json", plan | {"names": names}, verify),
            }
            if not verify:
                write(folder / "timing.json", timing)
            print(
                split,
                key,
                "audited",
                len(rows),
                "wall",
                round(time.monotonic() - start, 2),
                "selected",
                choices[key]["selected"],
                "baseline",
                choices[key]["baseline"],
                flush=True,
            )
        if split == "test":
            labels[task] = file_hash(
                Path(s1.grid.WA["features_dir"]) / "eval_labels" / f"{task}.parquet"
            )
    return {
        "inputs": digest(inputs),
        "choices": choices,
        "checks": checks,
        "external_labels_sha256": labels,
    }


def check_lock(out, inputs):
    frozen = load(out / "selection.json")
    if (
        file_hash(out / "selection.json") != (out / "selection.sha256").read_text().strip()
        or frozen["inputs"] != digest(inputs)
        or frozen["inputs"] != digest(load(out / "manifest.json")["inputs"])
        or frozen["choices"].keys() != CASES.keys()
        or frozen["checks"].keys() != CASES.keys()
        or frozen["external_labels_sha256"]
        or any(
            digest(load(out / "cal" / k / path)) != frozen["checks"][k][tag]
            for k in CASES
            for path, tag in (("records.json", "records"), ("planning.json", "plans"))
        )
    ):
        raise ValueError("changed inputs, selection or calibration artifacts")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cal", "test", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("positive jobs required")
    inputs, out = identity(), args.out
    if args.phase == "cal":
        out.mkdir(parents=True, exist_ok=False)
        write(out / "manifest.json", {"inputs": inputs, "git": s1.git_state()})
        frozen = run_phase("cal", args, inputs)
        if digest(identity()) != digest(inputs):
            raise ValueError("input change during calibration")
        write(out / "selection.json", frozen)
        with (out / "selection.sha256").open("x") as f:
            print(file_hash(out / "selection.json"), file=f)
    else:
        frozen = check_lock(out, inputs)
        verify = args.phase == "verify"
        if verify and digest(run_phase("cal", args, inputs)) != digest(frozen):
            raise ValueError("nonreproducible calibration choice")
        results = run_phase("test", args, inputs, frozen)
        check_lock(out, identity())
        store_or_verify(out, "results.json", results, verify)
        if verify:
            print("PASS: eight cells, locked choices, paid prefixes, v2 prices, both scores")


if __name__ == "__main__":
    main()
