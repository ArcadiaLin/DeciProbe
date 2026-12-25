"""Offline T118 handoff. One registration line, then exactly its paired cal records.

This process alone sees source identities and scores. It reads no data path, invokes
no model or optimizer, and only exports a checked public template with count cells.
"""

import argparse
import json
import sys
from collections import Counter
from copy import deepcopy

from physical import Missing, count

from .certified import Certified
from .cohorts import Pooled, summarize
from .contract import Denied
from .wire import fields, loads, parse, vector


def _token(x):
    if type(x) is not str or not x.strip() or x != x.strip():
        raise ValueError("require a nonempty opaque key")
    return x


def _members(items):
    if type(items) is not list:
        raise ValueError("supply ordered members")
    names = tuple(map(_token, items))
    if len(set(names)) != len(names):
        raise ValueError("duplicate identity in one group")
    return names


def _registered(doc):
    if (
        doc.get("schema") != "finite-v1"
        or "hypotheses" in doc
        or "library" in doc
        or "protect" in doc
    ):
        raise ValueError("register a public finite-v1 calibration template")
    t, _ = parse(doc)
    if type(t.target) is not Certified or type(t.target.calibration) is not Pooled:
        raise ValueError("a registered paired-cohort certificate is required")
    data = t.target.calibration
    data.bind(t.board, t.board.frame())
    return data, t.board.choice_error


def _line(reader):
    try:
        doc = loads(next(reader))
    except StopIteration as error:
        raise ValueError("incomplete registration or calibration stream") from error
    return doc


def _plan(header):
    fields(header, "schema query units")
    if header["schema"] != "paired-cal-v1" or type(header["units"]) is not list:
        raise ValueError("a paired-cal-v1 declaration is required")
    doc = deepcopy(header["query"])
    cal, error = _registered(doc)
    groups = {c.name: c for c in cal.cohorts}
    if any(c.cells for c in cal.cohorts):
        raise ValueError("refuse prefilled or partially merged counts")
    present = set()
    keys = set()
    seen = set()
    bound = {}
    for u in header["units"]:
        fields(u, "cohort request members")
        label, key, names = _token(u["cohort"]), _token(u["request"]), _members(u["members"])
        c = groups[label]
        unit = (label, frozenset(names))
        if len(names) != c.width or (label, key) in keys or unit in seen:
            raise ValueError("wrong arity or a repeated source group in one cohort")
        if bound.setdefault(key, (c.kind, names)) != (c.kind, names):
            raise ValueError("source request identity mismatch")
        keys.add((label, key))
        seen.add(unit)
        present.add(label)
    if present != groups.keys():
        raise ValueError("each registered cohort needs its own complete paired sample")
    return doc, cal, groups, error


def _events(rows, spec, cal, cohort, cache, gates, error):
    row = fields(
        _line(rows), "snapshot split scope protocol tier kind cohort request members gate s0"
    )
    if (
        row["split"] != "cal"
        or row["scope"] != cal.source.scope
        or row["snapshot"] != cal.source.version
        or row["protocol"] != cal.protocol
        or count(row["tier"]) != cal.ref
        or row["kind"] != cohort.kind
        or any(row[k] != spec[k] for k in ("cohort", "request", "members"))
    ):
        raise ValueError("registration and paired observation disagree")
    raw = vector(row["gate"])
    if gates.setdefault(row["request"], raw) != raw:
        raise ValueError("the first observed group response changed")
    scores = []
    if type(row["s0"]) is not list:
        raise ValueError("missing direct references")
    for member, pair in zip(spec["members"], row["s0"], strict=True):
        if type(pair) is not list or len(pair) != 2 or pair[0] != member:
            raise ValueError("direct identity mismatch")
        (score,) = vector([pair[1]])
        if cache.setdefault(member, score) != score:
            raise ValueError("the first direct reference changed")
        scores.append(score)
    (event,) = summarize(
        cohort.kind,
        cohort.width,
        cohort.gate,
        ((raw, tuple(scores)),),
        threshold=cal.threshold,
        tie_positive=cal.tie_positive,
        choice_error=error,
    )
    return event.branch, event.positives, event.confirmed


def _order(event):
    branch, total, hit = event
    j = -2 if branch == "closed" else -1 if branch == "full" else branch
    return j, total, hit


def export(lines):
    reader = iter(lines)
    header = _line(reader)
    doc, cal, groups, error = _plan(header)
    cache, gates = {}, {}
    cells = {name: Counter() for name in groups}
    for u in header["units"]:
        c = groups[u["cohort"]]
        cells[c.name][_events(reader, u, cal, c, cache, gates, error)] += 1
    if any(True for _ in reader):
        raise ValueError("unexpected calibration rows")
    for group in doc["target"]["calibration"]["cohorts"]:
        hist = cells[group["name"]]
        group["cells"] = [
            {"branch": j, "positives": t, "confirmed": h, "frequency": hist[j, t, h]}
            for j, t, h in sorted(hist, key=_order)
        ]
    _registered(doc)
    return doc


def sample():
    """A synthetic counterpart to engine sample --pooled. No input reads."""
    from .calibrated_example import pooled_sample

    doc = pooled_sample()
    label = doc["target"]["calibration"]["cohorts"][0]
    label["cells"] = []
    units = [
        {"cohort": label["name"], "request": f"source-g{i}", "members": [f"{i}-a", f"{i}-b"]}
        for i in range(256)
    ]
    yield {"schema": "paired-cal-v1", "query": doc, "units": units}
    for i, u in enumerate(units):
        if i < 184:
            raw, truth = [1, 0, 0, 0], (0, 0)
        elif i < 192:
            raw, truth = ([] if i == 184 else [0, 0, 0, 1]), (1, 1)
        elif i < 252:
            raw, truth = [0, 1, 0, 0], (1, int(i >= 236))
        else:
            raw, truth = [0, 0, 1, 0], (0, 1)
        yield dict(
            **u,
            snapshot="fixture-v1",
            split="cal",
            scope="calibrated-gates",
            protocol="toy-v1",
            tier=0,
            kind="S2",
            gate=raw,
            s0=list(map(list, zip(u["members"], truth, strict=True))),
        )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--sample", action="store_true", help="emit only the synthetic cal fixture")
    if args.parse_args().sample:
        for row in sample():
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        return 0
    try:
        doc = export(sys.stdin)
    except (
        ArithmeticError,
        AttributeError,
        Denied,
        KeyError,
        Missing,
        TypeError,
        ValueError,
        RecursionError,
    ):
        # Never echo an invalid line, score, candidate identifier or exception payload.
        print('{"error":"INVALID_PAIRED_CALIBRATION"}', file=sys.stderr)
        return 2
    print(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
