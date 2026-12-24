"""Small exploratory V3 replay on two existing Main4 development workloads.

Run cal, then test, then verify against the same new output directory. No
collection, catalog changes, ablation grid, or edits to the frozen Main4 runner.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from eval.v2_eval import InventoryCheck, evaluate_result, gold_labels
from experiments.main4 import adaptive_pointwise as adaptive
from experiments.main4 import grid, replay
from experiments.main4.traces import trace_read, trace_write
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import digest, file_hash
from system.layer2.acquisition.snapshot import Snapshot
from system.v2.api import contract_from, git_state, make_backend
from system.v2.audit import audit_result
from system.v2.catalog import Catalog
from system.v2.config import mechanisms_from, params_from
from system.v2.contract import ReferenceProtocol
from system.v2.controller import Engine, Proposal
from system.v2.data import load_task
from system.v2.gates import existence, witness_gate
from system.v2.layer2 import Request
from system.v2.utility import platt
from system.v3.estimates import Bins, Estimates, Inputs, Sample
from system.v3.planner import select_programs
from system.v3.waves import WIDTHS, Prices, WaveProgram

TASKS = ("ag_business", "biodex_reaction")
PROGRAMS = ("wave_direct", "wave_groups")
SURFACE = Path("runs/calibration/hardware-cost-surface-v2")
CATALOGS = Path("runs/main4/portable-a-v1/bundle/metadata/catalog")
SNAPSHOT = "89161660caed0c911d601bfb528ab0c7581c42d3c3561c421708d1da6315ad79"
PRICING = "d95f0667682313874db27be654c056f407116986b18e5ca3cdd25b79ea756e64"
FOLDS = 5
MULT = 0.30
MASS = 8.0
LOW = "tdec_0p8b"
REF = "tdec_9b"
TOL = 1e-8


def write(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs_id():
    adaptive.check_plan()
    snap = Snapshot(grid.WA["snapshot"])
    hw = load(SURFACE / "manifest.json")
    if (
        snap.version != SNAPSHOT
        or hw["version"] != PRICING
        or snap.meta["checkpoints"] != hw["checkpoints"]
        or snap.meta["witness_version"] != "scoped"
        or snap.meta["protocol"] != "D2_famB_g5"
        or snap.meta["executor"] != "local_dm"
        or grid.OBJECTIVES[grid.PRIMARY] != {"l_fp": 1, "l_fn": 1, "r_tp": 1}
        or grid.PROTOCOL["model_pool"]["reference"] != vars(ReferenceProtocol())
        or grid.GRID["budget_tier_basis"] != LOW
        or grid.SEEDS != list(range(20261211, 20261216))
    ):
        raise ValueError("pilot requires the declared snapshot, reference and pricing")
    base = Path(grid.WA["features_dir"])
    paths = [
        Path(__file__),
        Path("uv.lock"),
        grid.PROTOCOL_PATH,
        grid.ARMS_PATH,
        grid.TEMPLATE_PATH,
        adaptive.SPEC,
        base / "bucket_definitions.json",
        base / "tasks_meta.json",
        base / "paid_feature_fees.json",
        SURFACE / "surface.json",
        SURFACE / "manifest.json",
        *Path("system").rglob("*.py"),
        *Path("eval").glob("*.py"),
        *Path("experiments/main4").glob("*.py"),
    ]
    for task in TASKS:
        paths.extend([CATALOGS / f"{task}.json", base / "features" / f"{task}.parquet"])
    return {
        "schema": "v3-wave-pilot-1",
        "tasks": list(TASKS),
        "seeds": grid.SEEDS,
        "surface": PRICING,
        "snapshot": SNAPSHOT,
        "receipts": {task: snap.meta["files"][task] for task in TASKS},
        "baseline_pool": list(adaptive.POOL),
        "challengers": list(PROGRAMS),
        "objective": grid.PRIMARY,
        "limit": None,
        "budget_multiple": MULT,
        "folds": FOLDS,
        "mass": MASS,
        "sha256": {str(p.resolve().relative_to(Path.cwd())): file_hash(p) for p in sorted(paths)},
    }


def task_data(task, split, surface):
    return load_task(
        task,
        split,
        snapshot_dir=grid.WA["snapshot"],
        features_dir=grid.WA["features_dir"],
        surface=surface,
        pricing_w=32,
    )


def catalog_for(task):
    cat = Catalog.load(CATALOGS / f"{task}.json")
    snap = Snapshot(grid.WA["snapshot"])
    cat.validate_sources(
        task=task, snapshot_version=SNAPSHOT, models=snap.meta["models"], require_sources=True
    )
    if (
        cat.sources != (f"{SNAPSHOT[:12]}:{task}:cal",)
        or cat.reference != grid.PROTOCOL["model_pool"]["reference"]
    ):
        raise ValueError("incompatible reference or catalog")
    return cat


def request_inputs(task, candidates, actions, tiers):
    """No observation handle. Only free BM25, prompt length and original single-bucket groups."""
    bm = {c.candidate_id: dict(c.features)["bm25"] for c in candidates}
    points = [a for a in actions if a.kind == "S0"]
    direct = {(a.tier, a.members[0]): a for a in points}
    groups = [
        a
        for a in actions
        if a.kind in ("S1", "S2") and a.k == 8 and a.bucket == f"{task}::single::all"
    ]
    shapes = {a.members for a in groups}
    members = [c for block in shapes for c in block]
    if (
        set(members) != bm.keys()
        or len(members) != len(bm)
        or len(direct) != len(points)
        or set(direct) != {(t, c) for t in tiers for c in bm}
        or any(len(a.members) != 1 for a in points)
        or any(not math.isfinite(x) for x in bm.values())
        or {(g.members, g.tier, g.kind) for g in groups}
        != {(ids, tier, kind) for ids in shapes for tier in tiers for kind in ("S1", "S2")}
        or len(groups) != len(shapes) * len(tiers) * 2
    ):
        raise ValueError("missing, overlapping, or inconsistent frozen request menus")
    rows = []
    for a in [*direct.values(), *groups]:
        if not a.fingerprint or not 0 < a.tokens < 32768:
            raise ValueError("ineligible request")
        checks = tuple(direct[a.tier, c] for c in a.members) if a.kind != "S0" else ()
        rows.append(
            Inputs(
                a,
                max(bm[c] for c in a.members),
                max(direct[LOW, c].tokens for c in a.members),
                checks,
            )
        )
    return rows


def fold_map(data, rows):
    """Keep a complete BioDEX article or an original AG News block on one side."""
    if data.split != "cal":
        raise ValueError("selection folds are calibration-only")
    units = {}
    for row in rows:
        a = row.action
        if a.kind != "S1" or a.tier != LOW:
            continue
        if data.op == "join":
            ids = {data.endpoints[c][0] for c in a.members}
            if len(ids) != 1:
                raise ValueError("group crosses primary sampling units")
            unit = ids.pop()
        else:
            unit = digest(a.members)
        for c in a.members:
            units[c] = unit
    ranked = sorted(set(units.values()), key=lambda u: sha256(u.encode()).digest())
    if len(ranked) < FOLDS:
        raise ValueError("too few calibration units")
    assignment = {u: i % FOLDS for i, u in enumerate(ranked)}
    return {c: assignment[u] for c, u in units.items()}


def make_samples(data, rows, folds, cat):
    """Supervision comes only from the allowed calibration DM responses."""
    if data.split != "cal" or cat.task != data.task:
        raise ValueError("training requires a matching calibration split")
    raw = {o.key: o for o in data.bundle.observations}

    def probs(a):
        o = raw[a.key]
        if o.invalid or o.overflow or not o.probabilities:
            raise ValueError("missing calibration readout")
        return o.probabilities

    truth = {
        r.action.members[0]: int(probs(r.action)[1] >= 0.5)
        for r in rows
        if r.action.kind == "S0" and r.action.tier == REF
    }
    payoffs = {}
    for r in rows:
        a = r.action
        if a.kind == "S0":
            (c,) = a.members
            p = truth[c] if a.tier == REF else platt(probs(a)[1], *cat.platt_ab(a.tier))
            payoffs[a.key] = (3 * truth[c] - 1) if 2 * p - (1 - p) >= 0 else 0

    samples = []
    for r in rows:
        a = r.action
        if a.kind == "S0":
            sample = Sample(r, payoffs[a.key], (), folds[a.members[0]])
        else:
            fresh = tuple(range(len(a.members)))
            gates = cat.gates
            if a.kind == "S1":
                gate = existence(probs(a)[1], fresh, gates["theta_open"])
            else:
                gate = witness_gate(probs(a), fresh, gates["theta0"], gates["theta1"])
            gain = sum(payoffs[r.direct[i].key] for i in gate.verify)
            flags = tuple(int(i in gate.verify) for i in fresh)
            sample = Sample(r, gain, flags, folds[a.members[0]])
        samples.append(sample)
    return samples, truth


class Adapter:
    """Thin V2 host adapter. Only the paid balance and pending obligations cross back."""

    name = "v3_wave"

    def __init__(self, program, prices, offers):
        self.name = program
        self.prices = prices
        self.offers = offers
        self.router = None

    def propose(self, engine, rec):
        if engine.obligations:
            rec["phase"] = "verification"
            return Proposal()
        rec["phase"] = self.name
        room = engine.ledger.available("exec")
        if self.router is None:
            self.router = WaveProgram(self.offers, self.prices, engine.perm_pos, room)
        wave = self.router.next(room)
        if wave is None:
            return Proposal(stop="no_affordable_positive_wave")
        requests = []
        for offer in wave.offers:
            a = offer.action
            if a.key not in engine.actions or not all(engine.scan_available(c) for c in a.members):
                raise ValueError("stale or unavailable action")
            positions = tuple(range(len(a.members))) if offer.verify else ()
            requests.append(
                Request(
                    a,
                    "group" if positions else "scan",
                    fresh=positions,
                    gain=offer.gain,
                    predicted=self.prices(a, len(wave.offers)),
                    reason=self.name,
                )
            )
        return Proposal(
            requests,
            len(requests),
            diag={
                "reserve": wave.reserve,
                "predicted": wave.predicted,
                "gain": wave.gain,
                "repacked": self.router.tail is not None,
            },
        )


def config(task, split, arm, seed):
    if arm not in adaptive.POOL + PROGRAMS:
        raise ValueError("unknown program")
    cell = grid.Cell(task, MULT, None)
    cfg = grid.config(cell, split, arm if arm in adaptive.POOL else adaptive.POOL[0], seed)
    cfg["backend"]["surface"] = str(SURFACE)
    return cfg


def run_challenger(cfg, data, cat, name, offers, prices):
    if name not in PROGRAMS or (name == PROGRAMS[0] and any(a.verify for a in offers)):
        raise ValueError("undeclared challenger")
    backend, costs = make_backend(cfg["backend"], data)
    query = contract_from(cfg["query"], data, costs)
    mechanisms = replace(
        mechanisms_from(cfg["mechanisms"]),
        partition=False,
        schemes=("single",),
        tiers=cat.tiers,
        groups=(("S1", 8), ("S2", 8)) if name == PROGRAMS[1] else (),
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
    params = replace(params_from(cfg["params"]), reservation="cover_all", tail_guard=False)
    policy = Adapter(name, prices, offers)
    # Hide all responses and the paid feature vault from the scheduler.
    public = replace(data.bundle, observations=())
    result = Engine(
        query,
        cat,
        public,
        backend,
        policy=policy,
        mechanisms=mechanisms,
        params=params,
        cost_model=costs,
        bucket_specs=data.bucket_specs,
        provenance=dict(data.provenance)
        | {
            "strategy": name,
            "backend": "wave_surface",
            "backend_provenance": dict(backend.provenance()),
        },
    ).run()
    for label, allocation in (("initial", policy.router.initial), ("tail", policy.router.tail)):
        if allocation is not None:
            result.stats[label] = {
                "price": allocation.price,
                "gain": allocation.plan.gain,
                "cost": allocation.plan.cost,
                "relaxation": allocation.relaxed_gain,
                "requests": len(allocation.plan.offers),
            }
    return result


def prepare(cal, data, cat, surface):
    """Cross-fit new value tables for cal comparisons. Test receives one full-cal fit."""
    if data.task != cal.task or data.split not in ("cal", "test"):
        raise ValueError("mismatched task or unknown split")
    if data.split == "test" and data.bundle.observations:
        raise ValueError("remove test observations before menu generation")

    def public_rows(source):
        return request_inputs(
            source.task, source.bundle.candidates, source.bundle.actions, cat.tiers
        )

    start = time.process_time()
    rows = public_rows(cal)
    folds = fold_map(cal, rows)
    samples, reference = make_samples(cal, rows, folds, cat)
    bins = Bins.fit(r for r in rows if r.action.kind == "S0" and r.action.tier == LOW)
    pricing = Prices(surface.call_cost)
    if data.split == "cal":
        fits = [Estimates(bins, (s for s in samples if s.fold != i), MASS) for i in range(FOLDS)]
    else:
        fits = [Estimates(bins, samples, MASS)]
    fitted = time.process_time()
    online = rows if data.split == "cal" else public_rows(data)
    offers = []
    for r in online:
        i = folds[r.action.members[0]] if data.split == "cal" else 0
        a = fits[i].offer(r, pricing)
        if a is None:
            raise ValueError("no calibration support for request shape")
        offers.append(a)
    menus = {PROGRAMS[0]: tuple(a for a in offers if not a.verify), PROGRAMS[1]: tuple(offers)}
    timing = {"offline_fit_s": fitted - start, "price_menu_cpu_s": time.process_time() - fitted}
    return menus, pricing, folds, reference, timing


def program_selection(records):
    """Select B on cal, then compare the complete B, direct and grouped programs."""
    by_name = {}
    for r in records:
        if r["split"] != "cal":
            raise ValueError("test results cannot select a program")
        by_name.setdefault(r["program"], {})[r["seed"]] = r
    if set(by_name) != set(adaptive.POOL + PROGRAMS) or len(records) != len(by_name) * len(
        grid.SEEDS
    ):
        raise ValueError("missing or repeated calibration records")
    baseline = replay.pick(by_name, adaptive.POOL)
    names = (baseline, *PROGRAMS)
    totals, fold_gains = [], []
    for name in names:
        if set(by_name[name]) != set(grid.SEEDS):
            raise ValueError("incomplete seed set")
        values = by_name[name].values()
        totals.append(sum(r["realized_utility"] for r in values))
        fold_gains.append([sum(r["fold_gain"][i] for r in values) for i in range(FOLDS)])
    margins = [[v - b for v, b in zip(g, fold_gains[0], strict=True)] for g in fold_gains]
    if any(sum(m) != t - totals[0] for m, t in zip(margins, totals, strict=True)):
        raise ValueError("paired utility mismatch")
    p, c = select_programs([(u, min(m) >= 0) for u, m in zip(totals, margins, strict=True)])
    return {
        "baseline": baseline,
        "expected": names[p],
        "protected": names[c],
        "cal_utility_sum": dict(zip(names, totals, strict=True)),
        "cal_fold_delta_sum": dict(zip(names, margins, strict=True)),
    }


class Review:
    """Offline, per-task audit of the frozen result. Never passed to a policy."""

    def __init__(self, data, surface, folds=None, truth=None):
        self.data = data
        self.folds, self.truth = folds, truth
        self.prices = Prices(surface.call_cost)
        self.spec = {a.key: a for a in data.bundle.actions}
        self.direct = {(a.tier, a.members[0]): a for a in self.spec.values() if a.kind == "S0"}
        self.cap = MULT * math.fsum(
            self.prices(a, 32) for a in self.direct.values() if a.tier == LOW
        )
        self.inventory = InventoryCheck()
        self.gold = None

    def physical(self, doc, program):
        """Independently reconstruct tier widths, charges and worst-case group holds."""
        tier, kind, purpose, branch, widths = (Counter() for _ in range(5))
        spent, groups, direct, touched, closed = 0.0, 0, set(), set(), set()
        pending = set()
        for wave in doc["waves"]:
            requests = wave.get("requests", [])
            v3 = program in PROGRAMS
            if v3 and wave.get("rejected"):
                raise ValueError("unexpected host trimming")
            if not requests:
                continue
            counts = Counter(r["tier"] for r in requests)
            widths.update(str(w) for w in counts.values())
            batch, reserve = 0.0, 0.0
            verification = bool(pending)
            if v3 and (len(counts) != 1 or len({r["kind"] for r in requests}) != 1):
                raise ValueError("mixed V3 wave")
            if verification and {r["key"] for r in requests} != pending:
                raise ValueError("incorrect verification wave")
            pending.clear()
            for r, response in zip(requests, wave["results"], strict=True):
                a = self.spec[r["key"]]
                fee = self.prices(a, counts[a.tier])
                if (
                    r["account"] != "exec"
                    or not response["valid"]
                    or response["key"] != a.key
                    or abs(response["charge"] - fee) > TOL
                ):
                    raise ValueError("invalid readout or surface charge")
                batch += fee
                tier[a.tier] += 1
                kind[a.kind] += 1
                purpose[r["purpose"]] += 1
                if v3 and not verification and touched.intersection(a.members):
                    raise ValueError("revisited a paid candidate")
                touched.update(a.members)
                if a.kind == "S0":
                    direct.update(a.members)
                    continue
                if (
                    program != PROGRAMS[1]
                    or a.k != 8
                    or a.bucket != f"{self.data.task}::single::all"
                ):
                    raise ValueError("undeclared group")
                groups += len(a.members)
                gate = response["gate"]
                branch[f"{a.kind}/{gate['branch']}"] += 1
                for i, cid in enumerate(a.members):
                    follow = self.direct[a.tier, cid]
                    # Check all feasible widths, independently of the knot shortcut.
                    reserve += max(self.prices(follow, w) for w in range(1, 65))
                    if i in gate["verify"]:
                        pending.add(follow.key)
                    else:
                        closed.add(cid)
            if v3 and not verification:
                hold = wave["policy"]["reserve"]
                if abs(hold - batch - reserve) > TOL or spent + hold > self.cap + TOL:
                    raise ValueError("incorrect V3 reserve")
            spent += batch
            if spent > self.cap + TOL or abs(batch - wave["actual_cost"]) > TOL:
                raise ValueError("cap or price mismatch")
        if pending or abs(spent - doc["ledger"]["exec"]["settled"]) > TOL:
            raise ValueError("unpaid obligations or ledger mismatch")
        return {
            "by_tier": dict(tier),
            "by_kind": dict(kind),
            "by_purpose": dict(purpose),
            "widths": dict(widths),
            "branches": dict(branch),
            "group_members": groups,
            "touched": len(touched),
            "direct": len(direct),
            "closed": len(closed),
        }

    def score(self, doc, program, seed):
        data = self.data
        p, q = doc["provenance"], doc["config"]["contract"]
        cfg = config(data.task, data.split, program, seed)
        if (
            (p["task"], p["split"], p["seed"]) != (data.task, data.split, seed)
            or p["snapshot"] != SNAPSHOT
            or p["cost_model"] != PRICING
            or p["backend_provenance"]["surface_version"] != PRICING
            or q["reference"] != cfg["query"]["reference"]
            or q["op"] != data.op
            or q["utility_floor"] is not None
            or q["epsilon_ref"] is not None
            or q["allow_prior_admission"]
            or q["budgets"]["pools"]
            or dict(q["budgets"]["units"]) != cfg["query"]["budgets"]["units"]
            or q["limit"] is not None
            or any(q[k] != 1 for k in ("l_fp", "l_fn", "r_tp"))
            or abs(q["budgets"]["exec"] - self.cap) > TOL
            or any(q["budgets"][k] for k in ("part", "tune", "audit"))
        ):
            raise ValueError("wrong workload, seed, contract or surface")
        if program in PROGRAMS:
            if doc["config"]["policy"] != program:
                raise ValueError("V3 policy mismatch")
        elif doc["config"]["strategy_args"]["base"] != cfg["strategy"]:
            raise ValueError("baseline mismatch")
        audit = audit_result(doc, data.bundle)
        if not audit.ok or doc["overruns"] or doc["unfulfilled"] or doc["unverified"]:
            raise ValueError(f"audit or completion failed: {audit.failures[:3]}")
        physical = self.physical(doc, program)
        if self.gold is None:
            self.gold = (
                {}
                if data.split == "cal"
                else gold_labels(
                    data.task, data.split, labels_dir=Path(grid.WA["features_dir"]) / "eval_labels"
                )
            )
        metrics = evaluate_result(
            doc,
            data.task,
            data.split,
            ref_labels=self.truth,
            gold=self.gold,
            bundle=data.bundle,
            require_clean_context=True,
            inventory_check=self.inventory,
        )
        if data.split == "test" and metrics["gold"]["n_labeled"] != len(doc["decisions"]):
            raise ValueError("incomplete test labels")
        fold_gain = None
        if data.split == "cal":
            fold_gain = [0] * FOLDS
            for c in doc["returned"]:
                fold_gain[self.folds[c]] += 3 * self.truth[c] - 1
        return {
            "task": data.task,
            "split": data.split,
            "program": program,
            "seed": seed,
            "fold_gain": fold_gain,
            "exec_cap": self.cap,
            "audit_ok": audit.ok,
            "warnings": audit.warnings,
            "overruns": doc["overruns"],
            "unverified": doc["unverified"],
            "unfulfilled": doc["unfulfilled"],
            "cpu_seconds": doc["cpu_seconds"],
            "cost_by_purpose": doc["by_purpose"],
            "rosters": {k: doc["stats"][k] for k in ("initial", "tail") if k in doc["stats"]},
            "returned_sha256": digest(sorted(doc["returned"])),
            "catalog": p["catalog_version"],
            **{
                k: metrics[k]
                for k in (
                    "realized_utility",
                    "exec_cost",
                    "stop_reason",
                    "reference",
                    "gold",
                    "n_returned",
                    "reference_missing",
                    "context_overflow_clean",
                )
            },
            **physical,
        }


def plans(split, task, selection):
    if split == "cal":
        return adaptive.POOL + PROGRAMS
    return (selection[task]["baseline"], *PROGRAMS)


def choose(records):
    return {task: program_selection([r for r in records if r["task"] == task]) for task in TASKS}


def trace_name(out, split, task, program, seed):
    return out / split / f"{task}-{program}-{seed}.trace"


def run_task(out, split, task, selection, surface):
    cal = task_data(task, "cal", surface)
    data = cal if split == "cal" else task_data(task, split, surface)
    cat = catalog_for(task)
    public = replace(data, bundle=replace(data.bundle, observations=()), vault=None)
    menus, prices, folds, ref, timing = prepare(cal, public, cat, surface)
    review = Review(data, surface, folds, ref) if split == "cal" else Review(data, surface)
    records = []
    for program in plans(split, task, selection):
        for seed in grid.SEEDS:
            cfg = config(task, split, program, seed)
            start = time.monotonic()
            if program in PROGRAMS:
                result = run_challenger(cfg, data, cat, program, menus[program], prices)
            else:
                result = adaptive.run_query(cfg, data, cat)
            elapsed = time.monotonic() - start
            doc = result.to_json()
            path = trace_name(out, split, task, program, seed)
            sha = trace_write(path, doc)
            row = review.score(doc, program, seed) | {"trace_sha256": sha, "wall_s": elapsed}
            write(path.with_suffix(".json"), row)
            records.append(row)
        print(split, task, program, len(records), "audited", flush=True)
    write(out / split / f"{task}-timing.json", timing)
    return records


def lock(out, inputs):
    records = load(out / "cal.json")
    return {"inputs": digest(inputs), "cal": digest(records), "selected": choose(records)}


def check_lock(out, inputs):
    frozen = load(out / "selection.json")
    if frozen != lock(out, inputs):
        raise ValueError("cal selection or inputs changed")
    return frozen["selected"]


def verify_task(out, split, task, selection, surface):
    data = task_data(task, split, surface)
    cat = catalog_for(task)
    if split == "cal":
        inputs = request_inputs(task, data.bundle.candidates, data.bundle.actions, cat.tiers)
        folds = fold_map(data, inputs)
        _, truth = make_samples(data, inputs, folds, cat)
        review = Review(data, surface, folds, truth)
    else:
        review = Review(data, surface)
    records = []
    for program in plans(split, task, selection):
        for seed in grid.SEEDS:
            path = trace_name(out, split, task, program, seed)
            record = load(path.with_suffix(".json"))
            doc = trace_read(path)
            expected = review.score(doc, program, seed)
            if (
                record != expected | {"trace_sha256": file_hash(path), "wall_s": record["wall_s"]}
                or record["catalog"] != cat.version
            ):
                raise ValueError(f"trace mismatch: {path}")
            records.append(record)
    print("verified", split, task, len(records), flush=True)
    return records


def diagnostics(records, choice):
    """Report a hindsight library ceiling using one *whole* program across all seeds."""
    by_name = {}
    for r in records:
        if r["split"] != "test":
            raise ValueError("diagnostics need frozen test runs")
        by_name.setdefault(r["program"], {})[r["seed"]] = r
    names = (choice["baseline"], *PROGRAMS)
    if (
        set(by_name) != set(names)
        or len(records) != len(names) * len(grid.SEEDS)
        or any(set(v) != set(grid.SEEDS) for v in by_name.values())
    ):
        raise ValueError("incomplete paired test trials")
    best = max(names, key=lambda n: sum(r["realized_utility"] for r in by_name[n].values()))
    route = {
        "B": choice["baseline"],
        "P": choice["expected"],
        "P_guard": choice["protected"],
        "O": best,
    }
    pairs = {}
    for a, b in (("O", "B"), ("P", "B"), ("P_guard", "B"), ("P", "P_guard"), ("O", "P")):
        pairs[f"{a}-{b}"] = {
            source: [
                by_name[route[a]][s][source]["utility"] - by_name[route[b]][s][source]["utility"]
                for s in grid.SEEDS
            ]
            for source in ("reference", "gold")
        }
    return {"programs": route, "paired_deltas": pairs}


def summary(out, selection, records):
    return {
        "selection_sha256": file_hash(out / "selection.json"),
        "test_sha256": file_hash(out / "test.json"),
        "labels_sha256": {
            task: file_hash(Path(grid.WA["features_dir"]) / "eval_labels" / f"{task}.parquet")
            for task in TASKS
        },
        "diagnostic": {
            task: diagnostics([r for r in records if r["task"] == task], selection[task])
            for task in TASKS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["cal", "test", "verify"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    phase, out = args.phase, args.out
    inputs = inputs_id()
    surface = HardwareCostSurface.load(SURFACE)
    if any(table.waves != WIDTHS for table in surface.tables.values()):
        raise ValueError("incompatible batch envelope")
    if phase == "cal":
        out.mkdir(parents=True, exist_ok=False)
        write(out / "manifest.json", {"inputs": inputs, "git": git_state()})
        selection = {}
    else:
        if load(out / "manifest.json")["inputs"] != inputs:
            raise ValueError("changed code or data")
        selection = check_lock(out, inputs)
    if phase == "verify":
        for split in ("cal", "test"):
            records = []
            for task in TASKS:
                records.extend(verify_task(out, split, task, selection, surface))
            if records != load(out / f"{split}.json"):
                raise ValueError("summary records changed")
        if summary(out, selection, records) != load(out / "diagnostics.json"):
            raise ValueError("diagnostics changed")
        print("verified selection, traces, summaries and paired diagnostics")
        return
    (out / phase).mkdir()
    records = []
    for task in TASKS:
        records.extend(run_task(out, phase, task, selection, surface))
    if inputs != inputs_id():
        raise ValueError("inputs changed during replay")
    write(out / f"{phase}.json", records)
    if phase == "cal":
        write(out / "selection.json", lock(out, inputs))
        print(json.dumps(check_lock(out, inputs), indent=2))
    else:
        if selection != check_lock(out, inputs):
            raise ValueError("selection changed during test replay")
        report = summary(out, selection, records)
        write(out / "diagnostics.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
