"""Four fixed source-to-target development transfers. CPU replay only.

Run cal, test and verify on the same fresh --out. No target calibration,
same-task catalog, paid feature, or external label enters a routing call.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import fsum, inf
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq

from eval.v2_eval import gold_labels, score
from experiments import v3_slice1 as s1
from experiments.main4.traces import trace_read, trace_write
from experiments.v3_pilot import LOW, PRICING, REF, SNAPSHOT, SURFACE, load, write
from experiments.v3_slice2_plans import fit_platt
from system.contracts import ActionSpec, Observation
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import digest, file_hash
from system.layer2.acquisition.snapshot import Snapshot
from system.v2.api import git_state
from system.v2.calibration import map_fit
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol
from system.v2.utility import platt
from system.v3.contract import Contract
from system.v3.drift_routing import PROGRAMS, DirectPair, Routing, Transfer, route, strata
from system.v3.tuning import compile_local
from system.v3.waves import Prices

WA = Path("runs/main4/workload-a-v1")
CASES = {
    "A": ("fever_supports", "fever_refutes"),
    "B": ("esci_exact", "esci_complement"),
    "C": ("esci_exact", "esci_irrelevant"),
    "D": ("eurlex_100147", "eurlex_100159"),
}
CONFIG = Routing()
TUNE_SHARE = 0.05
MULT = 0.30
SEEDS = tuple(range(20261211, 20261216))


def fit_paid_pairs(z, y):
    """Expose only the two fitted coefficients to the V3 program."""
    fit = map_fit(np.array(z), np.array(y), np.zeros(2), np.eye(2))
    a, b = fit.theta
    return (1 + float(a), float(b)) if fit.interior else None


def identity():
    snap = Snapshot(WA / "snapshot")
    hw = load(SURFACE / "manifest.json")
    if (
        snap.version != SNAPSHOT
        or hw["version"] != PRICING
        or snap.meta["checkpoints"] != hw["checkpoints"]
        or snap.meta["protocol"] != ReferenceProtocol().protocol
        or snap.meta["executor"] != "local_dm"
        or snap.meta["witness_version"] != "scoped"
        or s1.SEEDS != SEEDS
    ):
        raise ValueError("unrecognized reference, pricing, snapshot or seeds")
    tasks = sorted({t for case in CASES.values() for t in case})
    paths = [
        Path("uv.lock"),
        WA / "snapshot/manifest.json",
        WA / "acquisition.yaml",
        SURFACE / "surface.json",
        SURFACE / "manifest.json",
        *(WA / "features" / f"{t}.parquet" for t in tasks),
        *(p for p in Path("system").rglob("*.py") if "v3" not in p.parts),
        *(
            Path("system/v3") / f"{name}.py"
            for name in (
                "__init__",
                "calibration",
                "contract",
                "model",
                "batching",
                "waves",
                "allocation",
                "estimates",
                "planner",
                "cascade",
                "conditional_estimates",
                "stages",
                "physical",
                "quality",
                "programs",
                "selection",
                "tuning",
                "drift",
                "drift_routing",
            )
        ),
        *Path("eval").glob("*.py"),
        *Path("experiments/main4").glob("*.py"),
        *map(
            Path,
            (
                "experiments/v3_pilot.py",
                "experiments/v3_slice1.py",
                "experiments/v3_slice2_plans.py",
                "experiments/v3_slice4.py",
                "experiments/e17-operator-structure/src/structures.py",
                "experiments/e16-bucket-criteria/src/prompts.py",
            ),
        ),
    ]
    return {
        "schema": "slice4-transfer-1",
        "cases": CASES,
        "seeds": SEEDS,
        "programs": PROGRAMS,
        "config": {k: str(v) for k, v in asdict(CONFIG).items()},
        "reference": asdict(ReferenceProtocol()),
        "weights": [1, 1, 1],
        "limit": None,
        "budget": [MULT, LOW, 32],
        "share": TUNE_SHARE,
        "surface": PRICING,
        "snapshot": SNAPSHOT,
        "sha256": {str(p): file_hash(p) for p in paths},
        "receipts": {t: snap.meta["files"][t] for t in tasks},
    }


def features(task, split):
    rows = pq.read_table(
        WA / "features" / f"{task}.parquet",
        columns=["candidate_id", "source_candidate_key", "bm25"],
        filters=[("split", "=", split)],
    ).to_pylist()
    lexical = {r["candidate_id"]: r["bm25"] for r in rows}
    if len(rows) != len(lexical):
        raise ValueError("duplicate feature")
    units = {r["source_candidate_key"].split("::")[0] for r in rows}
    return lexical, units


def points(task, split):
    snap = Snapshot(WA / "snapshot")
    actions, raw = {}, {}
    for row in snap.rows(task, (LOW, REF)):
        if row["split"] != split or row["structure"] != "S0":
            continue
        c, t, key = row["candidate_id"], row["tier"], row["fingerprint"]
        if (
            row.get("invalid")
            or row.get("error")
            or row.get("overflow")
            or (t, c) in actions
            or key in raw
            or not key
            or not row["rendered_input_hash"]
            or not 0 < row["prompt_tokens"] < 32768
            or not 0 <= row["prob_true"] <= 1
        ):
            raise ValueError("need a complete valid frozen direct menu")
        actions[t, c] = ActionSpec(key, "S0", t, (c,), row["prompt_tokens"], 0, fingerprint=key)
        raw[key] = row["prob_true"]
    lexical, units = features(task, split)
    if len(actions) != len(lexical) * 2:
        raise ValueError("incomplete split")
    return (
        {c: DirectPair(actions[LOW, c], actions[REF, c], v) for c, v in lexical.items()},
        raw,
        units,
    )


def calibrate(inputs):
    estimates, splits = {}, {}
    for src in sorted({v[0] for v in CASES.values()}):
        menu, raw, units = points(src, "cal")
        for case, (source, target) in CASES.items():
            if source == src:
                _, dst = features(target, "test")
                if units & dst:
                    raise ValueError("source-target split unit overlap")
                splits[case] = [len(units), len(dst)]
        bins = strata({c: r.lexical for c, r in menu.items()})
        q = QueryContract()
        x = {c: raw[r.low.key] for c, r in menu.items()}
        y = {c: q.reference.decide(raw[r.high.key]) for c, r in menu.items()}
        ab = tuple(map(float, fit_platt(list(x.values()), list(y.values()))))
        signal, gains = [], []
        threshold = q.F / (q.A + q.F)
        for j in (0, 1):
            ids = [c for c in menu if bins[c] == j]
            signal.append(mean(int(x[c] >= threshold) for c in ids))
            gains.append(
                mean((q.A * y[c] - q.F * (1 - y[c])) * (platt(x[c], *ab) >= threshold) for c in ids)
            )
        estimates[src] = asdict(
            Transfer(src, LOW, q.reference.key, (q.A, q.F), ab, tuple(signal), tuple(gains))
        )
    return {"inputs": digest(inputs), "source_cal": estimates, "units": splits, "target_labels": []}


def check_lock(out, inputs):
    lock = load(out / "selection.json")
    if (
        file_hash(out / "selection.json") != (out / "selection.sha256").read_text().strip()
        or lock["inputs"] != digest(inputs)
        or lock["inputs"] != digest(load(out / "manifest.json")["inputs"])
        or lock["target_labels"]
        or set(lock["source_cal"]) != {a for a, _ in CASES.values()}
    ):
        raise ValueError("source lock or input changed")
    return lock


def transfer(d):
    return Transfer(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def contract(target, cap, name):
    budgets = Budgets.from_total(cap, tune_share=TUNE_SHARE if name == "anchors" else 0.0)
    q = QueryContract(op="join" if target.startswith("esci_") else "filter", budgets=budgets)
    return compile_local(Contract(q, risk="protected" if name == "protected" else "expected"))


def receipts(waves):
    """Blind verification releases one wave only after matching the outgoing order."""
    remaining = iter(waves)

    def read(batch):
        record = next(remaining, None)
        if not record or record["keys"] != [a.key for a in batch]:
            raise ValueError("changed dispatch before next receipt")
        return tuple(
            Observation(a.key, (1 - v, v)) for a, v in zip(batch, record["values"], strict=True)
        )

    return remaining, read


def audit(doc, menu, raw, prices, cap, name):
    actions = {a.key: a for row in menu.values() for a in (row.low, row.high)}
    used, paid, costs = set(), set(), dict.fromkeys(("exec", "tune"), Fraction())
    for w in doc["waves"]:
        width = len(w["keys"])
        if not 0 < width <= 64 or w["account"] != ("tune" if w["purpose"] == "anchors" else "exec"):
            raise ValueError("invalid wave or payer")
        charge = Fraction()
        for key, v in zip(w["keys"], w["values"], strict=True):
            a = actions[key]
            c = a.members[0]
            if (
                key in used
                or raw[key] != v
                or a.tier != w["tier"]
                or (a.tier == REF and c not in paid)
            ):
                raise ValueError("unpaid, duplicate, unpaired or altered receipt")
            used.add(key)
            paid.add(c)
            charge += Fraction(prices(a, width))
        costs[w["account"]] += charge
        if Fraction(w["charge"]) != charge or sum(costs.values()) > cap:
            raise ValueError("price or cap mismatch")
    tune = Fraction(cap * TUNE_SHARE) if name == "anchors" else Fraction()
    result = doc["returned"]
    if (
        doc["failed"]
        or len(set(result)) != len(result)
        or not set(result) <= paid
        or {a: str(v) for a, v in costs.items()} != doc["cost"]
        or costs["tune"] > tune
        or Fraction(doc["refund"]) != tune - costs["tune"]
    ):
        raise ValueError("terminal or account mismatch")


@dataclass
class Work:
    folder: Path
    target: str
    menu: dict
    raw: dict
    source: Transfer
    prices: Prices
    cap: float
    verify: bool

    def run(self, item):
        name, seed = item
        path = self.folder / f"{name}-{seed}.zst"
        p = contract(self.target, self.cap, name)
        kwargs = {
            "program": name,
            "seed": seed,
            "config": CONFIG,
            "fit_map": fit_paid_pairs,
            "source": None if name in ("random", "short") else self.source,
            "allowance": CONFIG.delta * 2 * len(self.menu) if name == "protected" else None,
        }
        if self.verify:
            doc = trace_read(path)
            remaining, read = receipts(doc["waves"])
        else:

            def read(batch):
                return tuple(
                    Observation(a.key, (1 - self.raw[a.key], self.raw[a.key])) for a in batch
                )

        start = time.process_time()
        result = route(p, self.menu, self.prices, read, **kwargs)
        seconds = time.process_time() - start
        result.update(program=name, seed=seed, target=self.target, cap=self.cap)
        if self.verify:
            if next(remaining, None) is not None or digest(result) != digest(doc):
                raise ValueError("cannot replay from paid prefix")
        else:
            trace_write(path, result)
        audit(result, self.menu, self.raw, self.prices, self.cap, name)
        return seconds


def evaluate(folder, task, menu, raw):
    # Invoke only after every trajectory of every target is frozen.
    ref = {c: int(raw[row.high.key] >= 0.5) for c, row in menu.items()}
    gold = gold_labels(task, "test", labels_dir=WA / "eval_labels")
    if ref.keys() != gold.keys():
        raise ValueError("incomplete external answers")
    bins = strata({c: x.lexical for c, x in menu.items()})
    rates = {
        k: [mean(v[c] for c in menu if bins[c] == j) for j in (0, 1)]
        for k, v in (("ref", ref), ("gold", gold))
    }
    records = []
    for seed in SEEDS:
        prefix, frozen = None, None
        for name in PROGRAMS:
            path = folder / f"{name}-{seed}.zst"
            doc = trace_read(path)
            if name not in ("random", "short"):
                paid = [w for w in doc["waves"] if w["purpose"] in ("production", "verification")]
                if name == "frozen":
                    prefix, frozen = paid, doc["waves"]
                if paid != prefix or (name == "protected" and doc["waves"] != frozen):
                    raise ValueError("unmatched production or protected path")

            records.append(
                {
                    "seed": seed,
                    "name": name,
                    "trace": file_hash(path),
                    "waves": len(doc["waves"]),
                    "stop": doc["stop"],
                    "failed": doc["failed"],
                    "calls": sum(len(w["keys"]) for w in doc["waves"]),
                    "cost": doc["cost"],
                    "refund": doc["refund"],
                    "stats": doc["stats"],
                    "ref": score(doc["returned"], ref, inf, 1, 1, 1),
                    "gold": score(doc["returned"], gold, inf, 1, 1, 1),
                }
            )
    return {
        "rates": rates,
        "records": records,
        "cap": doc["cap"],
        "n": len(menu),
        "gold_sha256": file_hash(WA / "eval_labels" / f"{task}.parquet"),
    }


def run(out, locked, jobs, verify):
    surface = HardwareCostSurface.load(SURFACE)
    frozen, times = {}, {}
    for k, (src, target) in CASES.items():
        menu, raw, _ = points(target, "test")
        prices = Prices(surface.call_cost)
        cap = MULT * fsum(prices(r.low, 32) for r in menu.values())
        folder = out / k
        if not verify:
            folder.mkdir()
        work = Work(
            folder, target, menu, raw, transfer(locked["source_cal"][src]), prices, cap, verify
        )
        times[k] = s1.run_jobs(work, [(n, s) for s in SEEDS for n in PROGRAMS], jobs)
        frozen[k] = (folder, target, menu, raw)
    if not verify:
        write(out / "cpu_seconds.json", times)
    return {k: evaluate(*v) for k, v in frozen.items()}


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
        write(out / "manifest.json", {"inputs": inputs, "git": git_state()})
        frozen = calibrate(inputs)
        write(out / "selection.json", frozen)
        with (out / "selection.sha256").open("x") as f:
            print(file_hash(out / "selection.json"), file=f)
        check_lock(out, identity())
    else:
        locked = check_lock(out, inputs)
        verify = args.phase == "verify"
        if verify and digest(calibrate(inputs)) != digest(locked):
            raise ValueError("calibration changed")
        results = run(out, locked, args.jobs, verify)
        check_lock(out, identity())
        if verify:
            if digest(results) != digest(load(out / "results.json")):
                raise ValueError("outcome changed")
            print(
                "PASS four transfers, paid prefixes, exact per-wave tariffs, both label protocols"
            )
        else:
            write(out / "results.json", results)


if __name__ == "__main__":
    main()
