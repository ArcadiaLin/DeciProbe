"""T81. Compile a public fixed domain and physical templates into candidate requests."""

from dataclasses import dataclass, replace
from itertools import combinations

from physical import Gate, Missing, Raw, Request, Space, conditions, count, ordered


@dataclass(frozen=True)
class Domain:
    identity: str  # externally frozen predicate/input/protocol scope
    op: str
    items: tuple[tuple[str, ...], ...]

    def __post_init__(self):
        if (
            type(self.identity) is not str
            or type(self.op) is not str
            or type(self.items) is not tuple
            or any(type(key) is not tuple for key in self.items)
        ):
            raise TypeError("use frozen scope, operator name and tuple of tuple keys")
        n = {"filter": 1, "join": 2, "self": 2}.get(self.op)
        if (
            not self.identity
            or not n
            or len(set(self.items)) != len(self.items)
            or any(
                len(key) != n or not all(type(x) is str and x for x in key) for key in self.items
            )
        ):
            raise ValueError("unique, ordered row or pair keys in a frozen domain required")


def direct(i, t):
    return f"S0.{t}.{i}"


@dataclass(frozen=True)
class Layout:
    kind: str
    tier: int
    width: int
    gates: tuple[Gate, ...]  # gated against the same ordered readout
    side: str = "F"  # F for filter, L/R for the shared side in joins
    partitions: tuple[tuple[int, ...], ...] | None = None
    mode: str = "packed"  # packed, sliding, all subsequences
    needs: tuple[str, ...] = ()
    when: tuple[tuple[str, Raw], ...] = ()
    fresh: bool = False  # prohibit after same-tier member attempt

    def __post_init__(self):
        object.__setattr__(self, "gates", ordered(self.gates))
        object.__setattr__(self, "needs", ordered(self.needs))
        object.__setattr__(self, "when", conditions(self.when))
        if self.partitions is not None:
            parts = tuple(ordered(bucket) for bucket in ordered(self.partitions))
            object.__setattr__(self, "partitions", parts)
        if type(self.fresh) is not bool:
            raise TypeError("fresh must be a Boolean")

    def groups(self, domain):
        if self.kind not in ("S1", "S2") or count(self.width) < 2 or not self.gates:
            raise ValueError("a group requires a registered gate, tier and width >= 2")
        count(self.tier)
        if self.side not in (("F",) if domain.op == "filter" else ("L", "R")):
            raise ValueError("invalid role for predicate")
        if self.mode not in ("packed", "sliding", "all"):
            raise ValueError("unknown group enumeration")
        ids = tuple(range(len(domain.items)))
        buckets = (ids,) if self.partitions is None else self.partitions
        flat = tuple(i for b in buckets for i in b)
        if any(type(i) is not int for i in flat) or tuple(sorted(flat)) != ids:
            raise ValueError("layout requires an ordered full partition")
        for bucket in buckets:
            shared = {}
            for i in bucket:
                entity = None if self.side == "F" else domain.items[i][int(self.side == "R")]
                shared.setdefault(entity, []).append(i)
            for members in shared.values():
                if self.mode == "all":
                    yield from combinations(members, self.width)
                else:
                    step = self.width if self.mode == "packed" else 1
                    for offset in range(0, len(members) - self.width + 1, step):
                        yield tuple(members[offset : offset + self.width])


@dataclass(frozen=True)
class Registry:
    domain: Domain
    requests: tuple[Request, ...]
    excluded: tuple[tuple[str, str], ...]

    @property
    def missing(self):
        return tuple(k for k, cause in self.excluded if cause == "UNOBSERVED")

    def bind(self, q, device, worlds):
        worlds = tuple(worlds)
        if not worlds or any(len(w.truth) != len(self.domain.items) for w in worlds):
            raise Missing("need a declared law and hard rows for the exact domain")
        keys = {r.key for r in self.requests}
        if any(keys - w.reads.keys() for w in worlds):
            raise Missing("missing modeled outcomes for admitted keys")
        return Space(q, device, self.requests, worlds)


def generate(domain, tiers, layouts, *, admit, extra=(), anchors=()):
    """admit(request) is a public physical predicate. No receipts or truth are passed.

    anchors are (item, reference_tier, paired_low_tier) triples. The compiled
    direct request then has exactly one, tuning-only, permitted initiator.
    """
    tiers = tuple(tiers)
    specs = {}
    for a in extra:
        if a.kind not in ("S4", "view") or a.key in specs:
            raise ValueError("unique observation requests required")
        specs[a.key] = a
    anchor = {}
    for i, t, l in anchors:
        if (i, t) in anchor or count(i) >= len(domain.items) or not count(l) < count(t):
            raise ValueError("bad anchor")
        anchor[i, t] = direct(i, l)
    for t in tiers:
        count(t)
        for i in range(len(domain.items)):
            k = direct(i, t)
            if k in specs:
                raise ValueError("duplicate direct registration")
            specs[k] = Request(k, "S0", (i,), t, anchor_for=anchor.get((i, t)))
    direct_keys = {key for key, req in specs.items() if req.kind == "S0"}
    if any(direct(i, t) not in direct_keys or l not in direct_keys for (i, t), l in anchor.items()):
        raise ValueError("missing anchor tier")
    for layout in layouts:
        for ids in layout.groups(domain):
            t = layout.tier
            k = f"{layout.kind}.{t}.{layout.side}." + ".".join(map(str, ids))
            bans = (
                tuple(direct(i, t) for i in ids if direct(i, t) in direct_keys)
                if layout.fresh
                else ()
            )
            a = Request(
                k,
                layout.kind,
                ids,
                t,
                needs=layout.needs,
                when=layout.when,
                gates=layout.gates,
                exclude=bans,
            )
            if k in specs:
                b = specs[k]
                if a != replace(b, gates=a.gates):
                    raise ValueError("one key has inconsistent eligibility or provenance")
                a = replace(a, gates=tuple(dict.fromkeys(b.gates + a.gates)))
            specs[k] = a

    accepted = {}
    rejected = {}
    for k, a in specs.items():
        prereq = (
            a.needs + tuple(key for key, raw in a.when) + ((a.anchor_for,) if a.anchor_for else ())
        )
        if not set(prereq) <= specs.keys():
            raise ValueError("unregistered view or anchor prerequisite")
        status = admit(a)
        if status == "AVAILABLE":
            accepted[k] = a
        elif status in ("INELIGIBLE", "TOO_LONG", "UNOBSERVED"):
            rejected[k] = status
        else:
            raise ValueError("unknown physical availability")
    changed = True
    while changed:
        changed = False
        for k, a in tuple(accepted.items()):
            need = set(a.needs) | {key for key, raw in a.when}
            if a.anchor_for:
                need.add(a.anchor_for)
            if not need <= accepted.keys():
                rejected[k] = "DEPENDENCY"
                del accepted[k]
                changed = True
    requests = tuple(
        replace(a, exclude=tuple(key for key in a.exclude if key in accepted))
        for a in accepted.values()
    )
    return Registry(domain, requests, tuple(sorted(rejected.items())))
