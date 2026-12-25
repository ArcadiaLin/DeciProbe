"""Static positive prerequisites. Never query admission, price, readouts or derive."""

from collections import defaultdict
from fractions import Fraction

from physical import Request, count

from .contract import check_request
from .running import _observation


def _prerequisites(r):
    """needs requires success. when may also depend on an observed failure."""
    need = set()
    for key in r.needs:
        if type(key) is not str or not key.strip():
            raise ValueError("expected a named prerequisite")
        need.add(key)
    required = {}
    for key, raw in r.when:
        if type(key) is not str or not key.strip():
            raise ValueError("expected a named condition")
        if type(raw) is not tuple or any(type(x) not in (int, Fraction) for x in raw):
            raise ValueError("expected a condition on an exact readout")
        if required.setdefault(key, raw) != raw or (key in need and not raw):
            raise ValueError("contradictory readout conditions")
    return need.union(required)


def _generated(c, tiers, key):
    """Recognize a direct slot or a possible ordered group, ignoring availability."""
    parts = key.split(".")
    kind = parts[0]
    if kind == "S0" and len(parts) == 3:
        ids = parts[2:]
    elif kind in ("S1", "S2") and len(parts) >= 5:
        ids = parts[3:]
        if parts[2] not in (("F",) if c.domain.op == "filter" else ("L", "R")):
            raise ValueError("invalid group prerequisite side")
    else:
        raise ValueError("unknown prerequisite")
    if any(not v.isascii() or not v.isdecimal() or v != str(int(v)) for v in [parts[1], *ids]):
        raise ValueError("noncanonical prerequisite")
    t = int(parts[1])
    if kind == "S0" and t not in tiers:
        raise ValueError("absent direct prerequisite tier")
    req = Request(key, kind, tuple(map(int, ids)), t)
    check_request(c, req)
    if kind != "S0" and parts[2] != "F":
        side = int(parts[2] == "R")
        if len({c.domain.items[i][side] for i in req.ids}) != 1:
            raise ValueError("group prerequisite lacks the declared shared side")
    return req


def _matches(c, layout, groups):
    """Test named keys by ranks within each shared-side bucket, never enumerate groups."""
    positions = {}
    buckets = (range(c.n),) if layout.partitions is None else layout.partitions
    for index, bucket in enumerate(buckets):
        ranks = defaultdict(int)
        for i in bucket:
            if count(i) >= c.n or i in positions:
                raise ValueError("invalid prerequisite partition")
            side = None if layout.side == "F" else c.domain.items[i][int(layout.side == "R")]
            positions[i] = index, ranks[side]
            ranks[side] += 1
    if len(positions) != c.n:
        raise ValueError("incomplete prerequisite partition")
    for r in groups:
        # _generated already checked the common entity and member identities.
        bucket_ids, ranks = zip(*(positions[i] for i in r.ids), strict=True)
        if len(set(bucket_ids)) != 1:
            continue
        if layout.mode == "all":
            if tuple(sorted(ranks)) == ranks:
                yield r.key
        elif layout.mode in ("packed", "sliding"):
            if layout.mode == "packed" and ranks[0] % len(ranks):
                continue
            if all(v == ranks[0] + j for j, v in enumerate(ranks)):
                yield r.key
        else:
            raise ValueError("invalid prerequisite group mode")


def validate(c, device):
    """Structural reachability, not a promise of success or even joint satisfiability."""
    declarations = device.extra + device.layouts
    if not any(r.needs or r.when for r in declarations):
        return
    waiting = defaultdict(list)
    blocked = []
    produced = defaultdict(list)
    names = {}
    for i, r in enumerate(declarations):
        deps = _prerequisites(r)
        if i < len(device.extra):
            check_request(c, r)
            if r.kind not in ("view", "S4") or not r.key.strip():
                raise ValueError("invalid named observation")
            if r.key in deps:
                raise ValueError("observation depends on itself")
            names[r.key] = r
            produced[i].append(r.key)
        blocked.append(deps)
        for key in deps:
            waiting[key].append(i)

    tiers = set(device.tiers)
    groups = defaultdict(list)
    queue = []
    for key in waiting:
        if key in names:
            continue
        r = names[key] = _generated(c, tiers, key)
        if r.kind == "S0" or device.derive is not None:
            # Anchors are public S0 slots. generate and ready enforce the
            # lower slot, physical availability and paid-success condition.
            # Python derive may later supply a structurally valid group.
            queue.append(key)
        if r.grouped:
            groups[r.kind, r.tier, key.split(".")[2], len(r.ids)].append(r)
    for i, layout in enumerate(device.layouts, len(device.extra)):
        family = groups.get((layout.kind, layout.tier, layout.side, layout.width))
        if family:
            produced[i].extend(_matches(c, layout, family))
            if blocked[i].intersection(produced[i]):
                raise ValueError("layout depends on one of its own requests")
    for i, r in enumerate(declarations):
        for key, raw in r.when:
            if not _observation(names[key], raw, False, 0):
                raise ValueError("invalid prerequisite readout shape")
        if not blocked[i]:
            queue.extend(produced[i])

    # Multiple templates can produce the same key. One possible producer suffices.
    # Negative exclusions are not edges in this positive dependency graph.
    while queue:
        key = queue.pop()
        for i in waiting.pop(key, ()):
            blocked[i].remove(key)
            if not blocked[i]:
                queue.extend(produced[i])
    if waiting:
        raise ValueError("missing or cyclic prerequisite")
