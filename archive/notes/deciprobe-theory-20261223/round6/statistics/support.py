"""Main4 cal Catalog support, without requests, utility probes, or policy execution."""

from collections import Counter
from itertools import combinations, pairwise
from math import isfinite

from system.v2.catalog_build import TRANSITION_EDGES
from system.v2.data import WORKLOAD_TASKS
from system.v2.layer1 import schemes_from_specs
from system.v2.utility import platt

from ..adapters import portable
from .behavior import Behavior, MissingEvidence
from .groups import recover
from .mixed_groups import _support, decode_counts

# system/v2/catalog_build.py, build_catalog and _structures. At capacity the
# sample size is right censored, even if the data happened to fit exactly.
_CAP = {"signal": 1000, "bin": 300, "pool": 600, "skip": 300}
_FREE = ("bm25", "keyword_overlap")
_PAID = "bge_m3_cos"


def _sizes(row, key):
    counts = [len(row.get(y, ())) for y in (0, 1)]
    if max(counts) > _CAP[key]:
        raise ValueError("unexpected Catalog compression")
    return counts


def _direct(cat, model):
    scores = {t: _sizes(cat.signal.get(t, {}), "signal") for t in model.tiers}
    supported = [
        t
        for t in model.tiers
        if t == cat.ref_tier or (t in cat.platt and min(scores[t]) >= model.min_n)
    ]
    return {
        "signal_points": scores,
        "supported": supported,
        "map_prior_present": [t for t in model.tiers if t in cat.map_prior and t != cat.ref_tier],
    }


def _paired(cat, model):
    pairs = {}
    missing = {m: Counter() for m in (1, 5)}
    # Among non-reference tiers only. An upgrade to the reference uses
    # its decision rule and the current posterior, never a transition bin.
    noisy = [t for t in model.tiers if t != cat.ref_tier]
    for lo, hi in combinations(noisy, 2):
        table = cat.transitions.get((lo, hi))
        if table is None or table.edges != TRANSITION_EDGES:
            raise ValueError(f"unexpected Main4 transition schema {lo}->{hi}")
        bins = [_sizes(row, "bin") for row in table.hi]
        pool = _sizes(table.pooled, "pool")
        if hi not in cat.platt or lo not in cat.platt:
            raise ValueError(f"missing Main4 mapping {lo}->{hi}")
        # The score used for binning is monotone in the raw probability,
        # even with a negative slope. The endpoints already include clipping.
        start, end = sorted(table.bin(platt(x, *cat.platt[lo])) for x in (0.0, 1.0))
        for j in range(start, end + 1):
            for y, n in enumerate(bins[j]):
                for m, gaps in missing.items():
                    gaps[lo, j, y] = max(gaps[lo, j, y], m - n)
        local = [j for j, row in enumerate(bins) if min(row) >= model.min_n]
        extra = [
            j
            for j, row in enumerate(bins)
            if j not in local and all(max(row[y], pool[y]) >= model.min_n for y in (0, 1))
        ]
        pairs[f"{lo}->{hi}"] = {
            "platt_bin_span": [start, end],
            "bin_points": bins,
            "pool_points": pool,
            "local": local,
            "local_5": sum(min(row) >= 5 for row in bins),
            "extra_if_pooled": extra,
        }
    # Any extra fully paired row fills at most one bin per low tier and
    # belongs to only one class. Different high tiers can share that row.
    floor = {}
    for m, gaps in missing.items():
        needs = Counter()
        for (lo, _, y), n in gaps.items():
            needs[lo, y] += n
        floor[str(m)] = [max(needs[lo, y] for lo in noisy) for y in (0, 1)]
    return pairs, floor


def _reference_counts(stats, whole):
    """Integer denominator only. T129 conditional payoff/cost solves are unnecessary."""
    if whole:
        return {str(j): [0, 0] for j in range(2, stats.k)} | {
            str(stats.k): [sum(stats.n_groups)] * 2
        }
    k, versions = decode_counts(stats)
    counts = {}
    for length in range(2, k + 1):
        feasible = [
            parts[-2:] for _, rows in versions if (parts := _support(k, length, rows)) is not None
        ]
        if not feasible:
            raise MissingEvidence("incompatible mixed-length gate margins")
        counts[str(length)] = [min(x for x, _ in feasible), max(y for _, y in feasible)]
    return counts


def _gates(cat):
    out = {}
    for kind in ("S1", "S2"):
        for width in (4, 8):
            whole, mixed, absent_skip = [], [], []
            for t in cat.tiers:
                stats = cat.structure(kind, t, width)
                if stats is None or (stats.kind, stats.tier, stats.k) != (kind, t, width):
                    raise ValueError("unexpected Main4 gate schema")
                try:
                    recover(stats)
                except MissingEvidence:
                    if sum(stats.n_members.values()) >= width * sum(stats.n_groups):
                        raise
                    decode_counts(stats)  # mixing is distinct from invalid count encoding
                    mixed.append(t)
                else:
                    whole.append(t)
                if any(n and not len(stats.skip_p.get(key, ())) for key, n in stats.n_skip.items()):
                    absent_skip.append(t)
            ref = cat.structure(kind, cat.ref_tier, width)
            out[f"{kind}/{width}"] = {
                "whole": whole,
                "mixed": mixed,
                "missing_skip_scores": absent_skip,
                "reference_n": sum(ref.n_groups),
                "reference_by_length": _reference_counts(ref, cat.ref_tier in whole),
            }
    return out


def _routing(cat):
    # Collapse equal cut rules, keeping displayed counts of the original names.
    specs = cat.bucket_specs
    rules = {feature: set() for feature in (*_FREE, _PAID)}
    for s in schemes_from_specs(specs, sorted(specs)):
        if s.feature not in rules:
            continue
        if (
            type(specs[s.name]["zero"]) is not bool
            or not all(isfinite(x) for x in s.edges)
            or any(x >= y for x, y in pairwise(s.edges))
        ):
            raise ValueError("invalid bucket specification")
        # With an explicit zero bucket, cuts <=0 cannot split positive values.
        rules[s.feature].add((s.zero, tuple(x for x in s.edges if not s.zero or x > 0)))
    names = Counter(s["feature"] for s in specs.values())
    return {
        "specs": dict(sorted(names.items())),
        "free_arity_upper": {
            feature: sorted(1 + int(zero) + len(edges) for zero, edges in rules[feature])
            for feature in _FREE
        },
        "bge_specs_only": len(rules[_PAID]),
    }


def _task(cat):
    model = Behavior(cat)
    if model.allow_pool or model.min_n != 1:
        raise ValueError("changed Behavior defaults, review support definition")
    pairs, floor = _paired(cat, model)
    return {
        "op": WORKLOAD_TASKS[cat.task]["op"],
        "catalog": cat.version,
        "reference_n": cat.selectivity_n,
        "reference_rate": cat.selectivity_prior,
        "s0": _direct(cat, model),
        "pairs": pairs,
        "extra_rows_floor_in_span": floor,
        "gate_thresholds": dict(cat.gates),
        "gates": _gates(cat),
        "routing": _routing(cat),
    }


def _summary(tasks):
    rows = list(tasks.values())
    pairs = [p for t in rows for p in t["pairs"].values()]
    bins = [row for p in pairs for row in p["bin_points"]]
    span = [
        row
        for p in pairs
        for j, row in enumerate(p["bin_points"])
        if p["platt_bin_span"][0] <= j <= p["platt_bin_span"][1]
    ]
    gates = [g for t in rows for g in t["gates"].values()]
    lengths = [
        (int(ell), lo, hi, int(key.split("/")[1]))
        for t in rows
        for key, g in t["gates"].items()
        for ell, (lo, hi) in g["reference_by_length"].items()
    ]
    routes = [t["routing"] for t in rows]
    return {
        "tasks": len(rows),
        "operators": dict(Counter(t["op"] for t in rows)),
        "reference_n": sum(t["reference_n"] for t in rows),
        "s0": {
            "all_tiers_tasks": sum(t["s0"]["supported"] == list(portable.TIERS) for t in rows),
            "signal_classes_at_cap": sum(
                ns.count(_CAP["signal"]) for t in rows for ns in t["s0"]["signal_points"].values()
            ),
        },
        "pairs": {
            "tables": len(pairs),
            "bins": len(bins),
            "local": sum(len(p["local"]) for p in pairs),
            "one_class": sum(row.count(0) == 1 for row in bins),
            "empty": sum(row.count(0) == 2 for row in bins),
            "local_5": sum(p["local_5"] for p in pairs),
            "extra_if_pooled": sum(len(p["extra_if_pooled"]) for p in pairs),
            "bin_classes_at_cap": sum(row.count(_CAP["bin"]) for row in bins),
            "pool_classes_at_cap": sum(p["pool_points"].count(_CAP["pool"]) for p in pairs),
            "in_platt_span": len(span),
            "local_in_span": sum(min(row) >= 1 for row in span),
            "one_class_in_span": sum(row.count(0) == 1 for row in span),
            "empty_in_span": sum(row.count(0) == 2 for row in span),
            "extra_rows_floor_in_span": {
                m: sum(sum(t["extra_rows_floor_in_span"][m]) for t in rows) for m in ("1", "5")
            },
        },
        "gates": {
            "whole": sum(len(g["whole"]) for g in gates),
            "mixed": sum(len(g["mixed"]) for g in gates),
            "missing_skip_scores": sum(len(g["missing_skip_scores"]) for g in gates),
            "reference_tables": len(gates),
            "reference_width_guaranteed": sum(j == k and lo > 0 for j, lo, _, k in lengths),
            "reference_tail_guaranteed": sum(j < k and lo > 0 for j, lo, _, k in lengths),
            "reference_tail_possible_only": sum(j < k and lo == 0 < hi for j, lo, hi, k in lengths),
            "reference_tail_absent": sum(j < k and hi == 0 for j, _, hi, k in lengths),
        },
        "routing": {
            "free_specs": sum(r["specs"].get(f, 0) for r in routes for f in _FREE),
            "free_rules": sum(len(r["free_arity_upper"][f]) for r in routes for f in _FREE),
            "bm25_tasks": sum(bool(r["free_arity_upper"]["bm25"]) for r in routes),
            "keyword_tasks": sum(bool(r["free_arity_upper"]["keyword_overlap"]) for r in routes),
            "no_free_rule_tasks": sum(not any(r["free_arity_upper"].values()) for r in routes),
            "bge_specs_only_tasks": sum(bool(r["bge_specs_only"]) for r in routes),
        },
    }


def inventory(*, root=portable.ROOT):
    """Strictly validate the 27 Main4 cal catalogs and return a JSON-safe support map."""
    versions = portable._metadata(root, portable._manifest(root), "versions")
    names = versions["tasks"]
    if len(names) != len(WORKLOAD_TASKS) or set(names) != set(WORKLOAD_TASKS):
        raise ValueError("unexpected Main4 task set")
    tasks = {name: _task(portable.load_catalog(name, root=root)) for name in names}
    return {
        "schema": "round6.main4.support.v1",
        "scope": "cal metadata only, no request, transfer, performance or quality guarantee",
        "snapshot": portable.SNAPSHOT,
        "manifest_sha256": portable.SUMS,
        "reference": dict(portable.REFERENCE),
        "tiers": list(portable.TIERS),
        "point_order": ["Y=0", "Y=1"],
        "point_caps": dict(_CAP),
        "bin_edges": list(TRANSITION_EDGES),
        "behavior": {"min_n": 1, "allow_pool": False, "posterior": "0 < p < 1"},
        "summary": _summary(tasks),
        "tasks": tasks,
    }
