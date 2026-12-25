"""Optional hypothetical S0 panels from a frozen calibration summary.

No policy, backend, real response or target label enters this module. Selecting a
coupling is an explicit modeling decision. See theory/panels.md for what the
conditional tables cannot identify, even under exact marginal calibration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from math import isfinite, lcm, log, log1p, nextafter
from numbers import Real
from random import Random

from system.contracts import ReplayBundle
from system.v2.catalog import Catalog, TransitionTable
from system.v2.contract import ReferenceProtocol
from system.v2.data import FREE_FEATURES
from system.v2.utility import XI, platt, sigmoid

from ..adapters.portable import REFERENCE, SNAPSHOT, TIERS
from ..optimizer.portfolio import World
from .behavior import MissingEvidence

_LOW, _MID, _HIGH, _REF = TIERS
_PARENTS = {
    "paired_star": {_MID: _LOW, _HIGH: _LOW},
    "paired_chain": {_MID: _LOW, _HIGH: _MID},
    "independent": {},
    "comonotone": {},
}
_VERSION = "hypothetical-valid-s0-v1"


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _check_scope(bundle, cat):
    if bundle.observations or bundle.calibration or bundle.rates or bundle.bucket_specs:
        raise PermissionError("only a public S0 menu and frozen Catalog are allowed")
    pv = dict(bundle.provenance)
    if len(pv) != len(bundle.provenance) or pv.get("split") not in ("synthetic", "cal"):
        raise PermissionError("unrecognized public scope")
    if cat.notes.get("split") != "cal" or cat.notes.get("cold_start"):
        raise MissingEvidence("a frozen calibration summary is required")
    if cat.tiers != TIERS or cat.ref_tier != _REF:
        raise MissingEvidence("this law requires the four T-Decision tiers and a 9B reference")
    ref = ReferenceProtocol(**cat.reference)
    if (
        pv.get("task") != cat.task
        or pv.get("protocol") != ref.protocol
        or pv.get("catalog", cat.version) != cat.version
        or not ref.protocol
        or ref.tie_rule not in {"ge", "gt"}
        or not 0 <= ref.threshold <= 1
    ):
        raise ValueError("task, Catalog or reference protocol mismatch")
    if cat.notes.get("synthetic") is True:
        if pv["split"] != "synthetic" or cat.sources:
            raise PermissionError("synthetic summaries require a synthetic domain")
    else:
        # A synthetic public menu may also exercise an authenticated cal summary.
        # The trusted host supplies the Catalog returned by portable.load_catalog.
        models = json.loads(pv.get("models", "{}"))
        if (
            pv.get("snapshot") != SNAPSHOT
            or pv.get("catalog") != cat.version
            or cat.reference != REFERENCE
            or cat.sources != (f"{SNAPSHOT[:12]}:{cat.task}:cal",)
            or cat.notes.get("labels_used") != "none (reference model judgments only)"
            or not isinstance(models, dict)
            or set(models) != set(TIERS)
        ):
            raise PermissionError("unbound calibration summary")
        cat.validate_sources(
            task=cat.task, snapshot_version=SNAPSHOT, models=models, require_sources=True
        )
    return ref


def _menu(bundle, task):
    ids = set()
    paid = {k for k, v in bundle.feature_costs if v > 0}
    for c in bundle.candidates:
        if type(c.candidate_id) is not str or not c.candidate_id or c.candidate_id in ids:
            raise ValueError("ambiguous candidate")
        if (
            c.prior is not None
            or c.text
            or c.entities
            or len(dict(c.features)) != len(c.features)
            or any(k not in FREE_FEATURES or k in paid or not isfinite(v) for k, v in c.features)
        ):
            raise PermissionError("nonpublic candidate inputs")
        ids.add(c.candidate_id)
    actions, keys = {}, set()
    for a in bundle.actions:
        if a.kind != "S0" or len(a.members) != 1 or a.k or a.group_key or a.entity_key:
            raise MissingEvidence("S0 only, no hypothetical grouped or auxiliary readout")
        if a.bucket not in ("", f"{task}::single::all"):
            raise PermissionError("this law has no conditional bucket model")
        cid = a.members[0]
        if (
            cid not in ids
            or a.tier not in TIERS
            or (cid, a.tier) in actions
            or type(a.key) is not str
            or not a.key
            or a.key in keys
        ):
            raise ValueError("invalid or duplicate direct action")
        actions[cid, a.tier] = a
        keys.add(a.key)
    if not ids or len(actions) != len(TIERS) * len(ids):
        raise MissingEvidence("incomplete four-tier S0 menu")
    return sorted(ids), actions


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def _point(p, a, b):
    """Choose one raw q, verify the actual forward map and the Catalog write rule."""
    if not _finite(p) or not 0 <= p <= 1:
        raise ValueError("invalid calibrated score")
    target = round(float(p), 6)
    if a == 0:
        q = 0.5
    elif target in (0, 1):
        q = 1 - XI if (target == 1) == (a > 0) else XI
    else:
        z = (log(target) - log1p(-target) - b) / a
        q = min(1 - XI, max(XI, sigmoid(z)))
    # Limit the representative to the unclipped raw interval. At a boundary
    # the closest feasible value can differ from the stored decimal.
    candidates = (q, nextafter(q, 0.0), nextafter(q, 1.0), XI, 1 - XI)
    options = [(platt(v, a, b), v) for v in candidates if XI <= v <= 1 - XI]
    compatible = [
        (s, v) for s, v in options if round(s, 6) == target and abs(s - target) <= 5e-7 + 1e-15
    ]
    if not compatible:
        raise MissingEvidence(
            f"no verified raw representative for score {target} with Platt {(a, b)}"
        )
    return min(compatible, key=lambda item: abs(item[0] - target))


@dataclass(frozen=True)
class _Factor:
    parent: str | None
    table: TransitionTable | None
    rows: dict  # (Y, parent bin) -> tuple of (forward calibrated score, raw q)

    def sample_row(self, y, prefix):
        j = 0 if self.table is None else self.table.bin(prefix[self.parent][0])
        return self.rows[y, j]


def _factors(cat, coupling, classes):
    """Validate every positive-mass cell before drawing any seed."""
    factors = {}
    for tier in TIERS[:-1]:
        if tier not in cat.platt:
            raise MissingEvidence(f"no frozen Platt map for {tier}")
        a, b = cat.platt[tier]
        if not _finite(a) or not _finite(b):
            raise ValueError("nonfinite Platt coefficient")
        parent = _PARENTS[coupling].get(tier)
        table = None
        if parent:
            table = cat.transitions.get((parent, tier))
            if table is None:
                raise MissingEvidence(f"missing paired table {parent}->{tier}")
            edges = table.edges
            if (
                not table.hi
                or len(edges) != len(table.hi) + 1
                or not all(map(_finite, edges))
                or edges[0] > 0
                or edges[-1] < 1
                or any(x >= z for x, z in pairwise(edges))
            ):
                raise ValueError("invalid transition bins")
        rows = {}
        for y in classes:
            bins = {0}
            if table is not None:
                bins = {
                    table.bin(s)
                    for (label, _), row in factors[parent].rows.items()
                    if label == y
                    for s, _ in row
                }
            for j in sorted(bins):
                vals = (table.hi[j] if table is not None else cat.signal.get(tier, {})).get(y, ())
                if not len(vals):
                    raise MissingEvidence(f"empty {parent or 'signal'}->{tier} bin={j} Y={y}")
                rows[y, j] = tuple(sorted(_point(p, float(a), float(b)) for p in vals))
        factors[tier] = _Factor(parent, table, rows)
    return factors


def _draw(seed, cid, channel, n):
    # Per-candidate channels keep the same potential responses under a change
    # of strategy, planning order, or projection to a subset of the domain.
    return Random(_json([_VERSION, seed, cid, channel])).randrange(n)


def catalog_world(bundle: ReplayBundle, cat: Catalog, *, seed: int, coupling: str) -> World:
    """Draw one explicitly assumed, all-success S0 world. Never query an endpoint.

    paired_star and paired_chain impose different conditional independences.
    independent and comonotone are marginal-only stress laws.
    """
    if type(seed) is not int or type(coupling) is not str or coupling not in _PARENTS:
        raise ValueError("explicit integer seed and supported coupling required")
    ref = _check_scope(bundle, cat)
    ids, actions = _menu(bundle, cat.task)
    pi = cat.selectivity_prior
    if (
        not _finite(pi)
        or not 0 <= pi <= 1
        or type(cat.selectivity_n) is not int
        or cat.selectivity_n <= 0
    ):
        raise MissingEvidence("invalid calibration prevalence")
    count, total = float(pi).as_integer_ratio()
    classes = tuple(y for y, mass in enumerate((total - count, count)) if mass)
    if any(ref.decide(float(y)) != y for y in classes):
        raise MissingEvidence("reference threshold excludes a positive-mass class")
    if cat.digest() != cat.version:
        raise MissingEvidence("Catalog changed after freeze")
    factors = _factors(cat, coupling, classes)
    scope = [
        (cid, t, actions[cid, t].key, actions[cid, t].fingerprint) for cid in ids for t in TIERS
    ]
    model_id = _json(
        {
            "model": _VERSION,
            "coupling": coupling,
            "stress": not _PARENTS[coupling],
            "seed": seed,
            "iid_pi": float(pi),
            "reference": cat.reference,
            "task": cat.task,
            "catalog": cat.version,
            "menu": sha256(_json(scope).encode()).hexdigest(),
        }
    )
    name = f"{coupling}/{seed}/{sha256(model_id.encode()).hexdigest()[:16]}"
    reference, answers = [], []
    for cid in ids:
        y = int(_draw(seed, cid, "Y", total) < count)
        reference.append((cid, y))
        points = {}
        if coupling == "comonotone":
            # Exact discrete common quantile. Keep the low-tier rank paired
            # across all four laws, even for unequal empirical row lengths.
            n = len(factors[_LOW].rows[y, 0])
            width = lcm(*(len(f.rows[y, 0]) for f in factors.values()))
            stride = width // n
            rank = _draw(seed, cid, _LOW, n) * stride + _draw(seed, cid, "offset", stride)
        for t, factor in factors.items():
            row = factor.sample_row(y, points)
            i = (
                rank * len(row) // width
                if coupling == "comonotone"
                else _draw(seed, cid, t, len(row))
            )
            points[t] = row[i]
            answers.append((actions[cid, t].key, row[i][1]))
        answers.append((actions[cid, _REF].key, float(y)))
    return World(name, tuple(reference), tuple(answers), model_id)
