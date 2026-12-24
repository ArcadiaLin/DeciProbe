"""Eight contract cells and entity-held-out tables. No online access to the snapshot."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from time import process_time

from experiments import v3_slice1 as s1
from experiments.v3_slice2_plans import fit_platt
from system.v3.conditional_estimates import Calibration
from system.v3.contract import Cardinality, compile_contract
from system.v3.entities import Example, Features, fit, target
from system.v3.slot_routing import Inventory

BINS = 16
MOVIE = "movie_opposite"


@dataclass(frozen=True)
class Cell:
    task: str
    k: int | None
    fp: int = 1
    multiplier: float = 0.30

    def compile(self, public, surface):
        case = s1.Case(self.task, weights=(1, self.fp, 1), multiplier=self.multiplier)
        p = case.compile(public, surface)
        card = Cardinality() if self.k is None else Cardinality("at_most", self.k)
        return compile_contract(replace(p.contract, cardinality=card))


CASES = {
    "A": Cell(MOVIE, 10),
    "B": Cell(MOVIE, None),
    "C": Cell(MOVIE, 10, 5),
    "D": Cell("amazon_google", 10),
    "E": Cell("amazon_google", 10, 5),
    "F": Cell("amazon_google", 50, 5),
    "G": Cell("esci_exact", None, multiplier=0.15),
    "H": Cell("esci_exact", 100, multiplier=0.15),
}


def public_data(data):
    points = tuple(a for a in data.bundle.actions if a.kind == "S0")
    return replace(data, bundle=replace(data.bundle, observations=(), actions=points), vault=None)


def features(public):
    """A whole film is one fold. The two endpoints are separate, unordered effects."""
    if public.op != "join" or public.bundle.observations or public.vault is not None:
        raise ValueError("require public Join data")
    fs, units = {}, {}
    for row in public.bundle.candidates:
        c = row.candidate_id
        left, right = public.endpoints[c]
        if public.task == MOVIE:
            film, sep, _ = left.rpartition(":")
            if not sep or not film or film != right.rpartition(":")[0]:
                raise ValueError("movie edges must stay inside one film")
            ids, units[c] = tuple(sorted((left, right))), film
        else:
            ids, units[c] = (left,), left
        fs[c] = Features(c, ids, dict(row.features)["bm25"])
    return fs, units


def fold_map(units):
    order = sorted(set(units.values()), key=lambda u: (sha256(u.encode()).digest(), u))
    if len(order) < s1.pilot.FOLDS:
        raise ValueError("too few independent calibration units")
    by_unit = {u: j % s1.pilot.FOLDS for j, u in enumerate(order)}
    return {c: by_unit[u] for c, u in units.items()}


@dataclass(frozen=True)
class Model:
    inventory: Inventory
    index: dict[str, int]
    coefficients: tuple[dict, ...]
    ref: str

    def signal(self, cid, tier, raw, reference):
        if tier == self.ref:
            return float(reference.decide(raw))
        return s1.platt(raw, *self.coefficients[self.index[cid]][tier])


def prepare(p, cal, public, cat, prices):
    if cal.task != public.task or cal.split != "cal" or public.split not in ("cal", "test"):
        raise ValueError("split mismatch")
    start = process_time()
    train = public_data(cal)
    rows, units = features(train)
    folds = fold_map(units)
    paired = Calibration(cal, s1.inputs(train, cat), folds, cat, p)
    cross = public.split == "cal"
    estimates, coefs, tables = [], [], []
    for excluded in range(s1.pilot.FOLDS) if cross else (None,):
        scores, ab = paired.scores(excluded, fit_platt, s1.platt)
        examples = [
            Example(
                f, folds[c], {} if folds[c] == excluded else {t: scores[t][c] for t in cat.tiers}
            )
            for c, f in rows.items()
        ]
        model = fit(p, examples, split=cal.split, excluded=excluded, bins=BINS, mass=s1.pilot.MASS)
        estimates.append(model)
        coefs.append(ab)
        record = asdict(model)
        record["strata"] = {str(k): v for k, v in record["strata"].items()}
        tables.append({"excluded": excluded, "platt": ab, "estimate": record})
    fit_cpu = process_time() - start
    start = process_time()
    new, target_units = features(public)
    if cross and (new != rows or units != target_units):
        raise ValueError("calibration menu differs from its training domain")
    # Official pair splits can repeat a left endpoint. Never carry an entity
    # effect into deployment. Only global coefficients and BM25 strata transfer.
    if not cross and (rows.keys() & new.keys()):
        raise ValueError("target candidate also in calibration")
    index = folds if cross else dict.fromkeys(new, 0)
    targets = {c: target(f, estimates[index[c]]) for c, f in new.items()}
    s1.inputs(public, cat)  # require complete, fingerprinted, in-context public requests
    menu = Inventory.build(targets, public.bundle.actions, prices)
    model = Model(menu, index, tuple(coefs), p.query.reference.tier)
    diag = {
        "fit_cpu": fit_cpu,
        "menu_cpu": process_time() - start,
        "cal_units": len(set(units.values())),
        "target_units": len(set(target_units.values())),
        "shared_units": len(set(units.values()).intersection(target_units.values())),
        "entities": len(menu.adjacent),
        "folds": s1.digest(folds),
        "fold_sizes": dict(Counter(map(str, folds.values()))),
        "tables": tables,
        "n": len(targets),
        "cap": p.cap,
        "contract": asdict(p.contract),
        "targets": s1.digest([(c, f.entities, f.lexical, index[c]) for c, f in new.items()]),
        "keys": s1.digest([a.key for a in public.bundle.actions]),
    }
    return model, diag
