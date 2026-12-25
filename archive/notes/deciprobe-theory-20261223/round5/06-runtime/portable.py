"""T99. Cal-only local projection of Main4 portable-a-v1. No eager Parquet imports."""

import math
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
from types import MappingProxyType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.contract import Contract, Denied, check_request, rate
from engine.guards import Board, Stock, WidthFees, isolated_views
from engine.running import Receipt, Ticket, _same_ticket, run
from generate import Domain, Registry, direct
from physical import Feedback, Gate, Request, count, ordered

TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
UNITS = ("A800_ns",) * 4
FULL = "bge.full"
MAX_CIDS, MAX_GIDS = 32, 4
TOKENS = {"S0": "prompt_tokens", "S1": "s1_tokens", "S2": "s2_tokens"}
READ = {"S0": "prob_true", "S1": "p_group_positive", "S2": "choice_probs"}
MEMBERS = ("bucket_id", "requested_k", "size", "members", "has_observation", "requires_bge")
# Independent projections. In particular, neither reduction reads the other column.
FIELDS = {
    "candidates": (("candidate_id", "shared_group"),),
    "groups": (MEMBERS,),
    "s0": (("prompt_tokens",), ("prob_true",)),
    "reductions": (("s1_tokens",), ("s2_tokens",), ("p_group_positive",), ("choice_probs",)),
    "paid_features": (("full_fee_gpu_s",), ("bge_m3_cos",), ("bge_bucket",)),
}


class ProjectionError(ValueError):
    """A frozen-table availability problem, separate from a paid empty response."""

    def __init__(self, detail):
        self.code = {
            "missing frozen key": "UNOBSERVED",
            "missing table": "UNOBSERVED",
            "ineligible frozen group": "INELIGIBLE_GROUP",
            "size": "INELIGIBLE_GROUP",
            "truncated group": "INELIGIBLE_GROUP",
            "context overflow": "CONTEXT_OVERFLOW",
            "zero tokens": "BAD_LENGTH",
            "no local row-group pruning": "NONLOCAL_READ",
        }.get(detail, "PROJECTION_MISMATCH")
        super().__init__(detail)


def _require(ok, code):
    if not ok:
        raise ProjectionError(code)


def _ids(values, limit):
    ids = ordered(values)
    _require(0 < len(ids) <= limit and len(set(ids)) == len(ids), "bad projection")
    for i in ids:
        count(i)
    return ids


def _projection(table, ids, fields, tier):
    _require(table in FIELDS and fields in FIELDS[table], "forbidden projection")
    _require(tier in (TIERS if table in ("s0", "reductions") else (None,)), "wrong tier")
    key = "gid" if table in ("groups", "reductions") else "cid"
    _ids(ids, MAX_GIDS if key == "gid" else MAX_CIDS)
    columns = ("task", "split", key) + (("tier",) if tier else ()) + fields
    return key, columns


@dataclass(frozen=True)
class Arrow:
    """Trusted backend only. Refuse files that cannot prune any row group."""

    bundle: Path

    def __call__(self, table, task, ids, fields, tier, *, paid_group=False):
        key, columns = _projection(table, ids, fields, tier)
        import pyarrow.dataset as ds

        path = Path(self.bundle) / "tables" / f"{table}.parquet"
        _require(path.is_file(), "missing table")
        data = ds.dataset(path, format="parquet")
        filt = (ds.field("task") == task) & (ds.field("split") == "cal") & ds.field(key).isin(ids)
        if tier:
            filt &= ds.field("tier") == tier
        if table == "groups":
            filt &= ds.field("requires_bge") == paid_group
        (fragment,) = data.get_fragments()
        pieces = fragment.split_by_row_group(filter=filt)
        _require(len(pieces) < fragment.num_row_groups, "no local row-group pruning")
        return [
            row
            for piece in pieces
            for row in piece.to_table(
                columns=list(columns), filter=filt, use_threads=False
            ).to_pylist()
        ]


def _binary(x):
    _require(type(x) is float and math.isfinite(x), "invalid binary64")
    return F.from_float(x)


def _threshold(x):
    """First admissible exact sum for float64(s0+sj) >= x, including ties-to-even."""
    q = _binary(x)
    _require(0 <= q <= 1, "bad witness threshold")
    if not q:
        return q
    midpoint = (q + _binary(math.nextafter(x, -math.inf))) / 2
    # Exact sums are on a 2^-1074 lattice. Half a step excludes just the tie.
    return midpoint if float(midpoint) == x else midpoint + F(1, 2**1075)


def _ns(seconds):
    _require(seconds > 0, "nonpositive simulated cost")
    return math.ceil(seconds * 10**9)


@dataclass(frozen=True)
class Group:
    gid: int
    members: tuple[int, ...]  # original cids, in frozen prompt order
    requested_k: int
    bucket_id: str
    tier: str
    kind: str

    @property
    def key(self):
        return f"{self.kind}.{TIERS.index(self.tier)}.gid{self.gid}"


@dataclass(frozen=True)
class BGE:
    population: int  # independently certified original task/cal count
    full: bool = False
    private: tuple[Group, ...] = ()  # operator only, never passed to a program
    cosine_error: F = F(0)  # absolute tolerance beyond [-1, 1], frozen before purchase

    def __post_init__(self):
        e = self.cosine_error
        _require(type(e) in (int, F) and 0 <= e < 1, "invalid cosine tolerance")
        object.__setattr__(self, "cosine_error", F(e))


def sample(i):
    return f"bge.sample.{count(i)}"


def bucket_name(code):
    n = int(code)
    _require(n > 0 and n == code, "invalid bucket code")
    raw = n.to_bytes((n.bit_length() + 7) // 8)
    _require(raw[0] == 1, "invalid bucket code")
    return raw[1:].decode("utf-8")


class Session:
    """One query. Give a program only its Frame and immutable public metadata."""

    def __init__(
        self,
        reader,
        surface,
        *,
        snapshot,
        task,
        split,
        op,
        cids,
        tiers,
        query,
        width,
        groups=(),
        bge=None,
        mode="wave",
        static_width=32,
        thresholds=(0.5, 0.9, 0.95),
        choice_error=F(1, 10**10),
        certified_s0=False,
        calibrate=rate,
        mapping_id="raw-identity",
    ):
        _require(type(split) is str and split == "cal", "cal only")
        _require(all(type(s) is str and s for s in (snapshot, task, surface.version)), "scope")
        _require(op in ("filter", "join") and query.budget.units == UNITS, "op or units")
        _require(mode in ("wave", "static") and 1 <= count(width) <= 32, "pricing mode/width")
        _require(count(static_width) and type(certified_s0) is bool, "profile")
        cids, tiers, groups = _ids(cids, MAX_CIDS), ordered(tiers), ordered(groups)
        _require(tiers and len(set(tiers)) == len(tiers) and set(tiers) <= set(TIERS), "tiers")
        self.cids = cids
        self._used = False
        self.incident = None
        self._read = reader
        self._task = task
        self._surface = surface
        self._tiers = tiers
        self._widths = tuple(range(1, width + 1)) if mode == "wave" else (static_width,) * width
        self._spec, self._physical, self._prices, self._tokens = {}, {}, {}, {}
        self._fingerprints = set()
        self._bge = bge
        self._groups = {}
        self._layouts = {}
        self._unlocked = False
        a, b, d = thresholds
        self._gates = {"S1": Gate(_binary(a)), "S2": Gate(_binary(b), _threshold(d))}
        rows = self._rows("candidates", cids, ("candidate_id", "shared_group"))
        ids = tuple(rows[i]["candidate_id"] for i in cids)
        shared = tuple(rows[i]["shared_group"] for i in cids)
        if op == "filter":
            _require(all(x is None for x in shared), "not a filter")
            items = tuple((x,) for x in ids)
        else:
            items = tuple((str(count(s)), x) for s, x in zip(shared, ids, strict=True))
        domain = Domain(repr((snapshot, task, split, cids, items)), op, items)
        self._contract = Contract(
            domain, query, 3, "D2_famB_g5", tie_ids=ids, calibrate=calibrate, mapping_id=mapping_id
        )
        for tier in tiers:
            rows = self._rows("s0", cids, ("prompt_tokens",), tier)
            t = TIERS.index(tier)
            for i, cid in enumerate(cids):
                r = Request(direct(i, t), "S0", (i,), t)
                self._register(r, cid, rows[cid]["prompt_tokens"])
        self._good = frozenset(self._spec) if certified_s0 else frozenset()
        if bge is not None:
            _require(type(bge) is BGE and type(bge.full) is bool, "BGE scope")
            _require(type(bge.private) is tuple and (bge.full or not bge.private), "private scope")
            _require(count(bge.population) >= len(cids), "bad population")
            _require(
                not bge.full or len(cids) == bge.population, "partial projection cannot buy full"
            )
            rows = self._rows("paid_features", cids, ("full_fee_gpu_s",))
            fees = {_binary(r["full_fee_gpu_s"]) for r in rows.values()}
            _require(len(fees) == 1, "inconsistent full fee")
            self._total = fees.pop()
            _ns(self._total)
            for i in range(len(cids)):
                self._spec[sample(i)] = Request(sample(i), "view", (i,), exclude=(FULL,))
            if bge.full:
                self._spec[FULL] = Request(FULL, "view", tuple(range(len(cids))))
        self._load_groups(groups, paid=False)
        public_view = (
            None if bge is None else (bge.population, bge.full, self._total, bge.cosine_error)
        )
        _require(set(query.monitor) <= self._spec.keys(), "monitor must name public requests")
        profile = repr(
            (
                surface.version,
                mode,
                self._widths,
                tiers,
                groups,
                tuple(self._gates.values()),
                mapping_id,
                public_view,
                certified_s0,
                choice_error,
            )
        )
        self.board = Board(
            self._contract,
            profile,
            width,
            self._offers,
            self._price if bge is not None else WidthFees(self._static_fee, by_tier=True),
            hard=True,
            shape=isolated_views,
            choice_error=choice_error,
            closed_menu=bge is None,
        )
        self._bound_board = self.board
        self.board.frame()

    def _rows(self, table, ids, fields, tier=None, *, paid_group=False):
        key, columns = _projection(table, ids, fields, tier)
        rows = {}
        extra = {"paid_group": True} if paid_group else {}
        for row in self._read(table, self._task, ids, fields, tier, **extra):
            _require(set(row) == set(columns), "column mismatch")
            i = count(row[key])
            _require(
                row["task"] == self._task
                and row["split"] == "cal"
                and row.get("tier") == tier
                and i in ids
                and i not in rows,
                "foreign or duplicate key",
            )
            rows[i] = row
        _require(rows.keys() == set(ids), "missing frozen key")
        return rows

    def _register(self, req, idx, tokens):
        check_request(self._contract, req)
        _require(req.key not in self._spec, "duplicate request")
        tier, s = TIERS[req.tier], self._surface
        _require(count(tokens) > 0, "zero tokens")
        _require(tokens < min(32768, s.tables[tier].context_limit), "context overflow")
        prices = tuple(
            _ns(_binary(s.call_cost(tier, req.kind, tokens, wave_size=w))) for w in self._widths
        )
        self._spec[req.key] = req
        self._prices[req.key] = prices
        self._physical[req.key] = idx
        self._tokens[req.key] = tokens

    def _load_groups(self, groups, paid):
        _require(len(groups) <= 8 * MAX_GIDS, "too many group requests")
        for g in groups:
            _require(type(g) is Group and g.kind in ("S1", "S2") and g.tier in self._tiers, "group")
            _require(
                type(g.members) is tuple and type(g.bucket_id) is str and g.bucket_id, "layout"
            )
            members = _ids(g.members, 8)
            _require(2 <= len(members) <= count(g.requested_k) and g.requested_k in (4, 8), "size")
            _require(set(members) <= set(self.cids), "truncated group")
            gid = count(g.gid)
            # The same physical gid must agree across tiers, primitives and unlock phases.
            # Private declarations only reach this point when processing the paid FULL ticket.
            layout = (g.bucket_id, g.requested_k, members, paid)
            _require(gid in self._layouts or len(self._layouts) < MAX_GIDS, "gid limit")
            _require(self._layouts.get(gid, layout) == layout, "conflicting gid layout")
            row = self._rows("groups", (gid,), MEMBERS, paid_group=paid)[gid]
            _require(
                row["has_observation"] is True
                and row["requires_bge"] is paid
                and row["bucket_id"] == g.bucket_id
                and count(row["requested_k"]) == g.requested_k
                and count(row["size"]) == len(members)
                and _ids(row["members"], 8) == members,
                "ineligible frozen group",
            )
            fp = (g.kind, g.tier, g.bucket_id, g.requested_k, members)
            _require(fp not in self._fingerprints, "aliased group")
            self._fingerprints.add(fp)
            r = Request(
                g.key,
                g.kind,
                tuple(self.cids.index(i) for i in members),
                TIERS.index(g.tier),
                needs=(FULL,) if paid else (),
                gates=(self._gates[g.kind],),
            )
            col = TOKENS[g.kind]
            self._register(r, gid, self._rows("reductions", (gid,), (col,), g.tier)[gid][col])
            self._groups[g.key] = g
            self._layouts[gid] = layout

    def _offers(self, state):
        public = tuple(
            r
            for r in self._spec.values()
            if not r.needs or (self._unlocked and r.ready(state.paid))
        )
        return Stock(Registry(self._contract.domain, public, ()), self._good)

    def metadata(self, frame):
        """Tokens and authorized group identity only; copy to avoid future visibility changes."""
        _require(frame.contract == self._contract, "wrong frame")
        public = self._offers(frame.state).registry.requests
        return MappingProxyType(
            {
                r.key: (self._tokens[r.key], self._groups.get(r.key))
                for r in public
                if r.key in self._tokens and frame.spec.get(r.key) == r
            }
        )

    def _static_fee(self, r, width):
        if self._spec.get(r.key) != r or r.needs or r.kind == "view":
            raise Denied("NOT_EXPOSED")
        return self._prices[r.key][width - 1]

    def _price(self, state, batch):
        widths = Counter(r.tier for r in batch)
        fees = []
        for r in batch:
            if self._spec.get(r.key) != r or (
                r.needs and (not self._unlocked or not r.ready(state.paid))
            ):
                raise Denied("NOT_EXPOSED")
            if r.kind == "view":
                n = sum(sample(i) in state.paid for i in range(len(self.cids)))
                more = self._bge.population if r.key == FULL else n + 1

                def due(j):
                    return math.ceil(self._total * 10**9 * j / self._bge.population)

                fees.append(due(more) - due(n))
            else:
                fees.append(self._prices[r.key][widths[r.tier] - 1])
        return tuple(fees)

    def _view(self, req, paid):
        def cosine(i):
            p = paid.get(sample(i))
            if p:
                return p[0]
            cid = self.cids[i]
            col = "bge_m3_cos"
            x = _binary(self._rows("paid_features", (cid,), (col,))[cid][col])
            _require(abs(x) <= 1 + self._bge.cosine_error, "cosine outside declared support")
            return x

        scores = tuple(cosine(i) for i in req.ids)
        if req.key != FULL:
            return scores
        buckets = self._rows("paid_features", self.cids, ("bge_bucket",))
        values = []
        for i in self.cids:
            s = buckets[i]["bge_bucket"]
            _require(type(s) is str and s, "missing paid bucket")
            values.append(F(int.from_bytes(b"\x01" + s.encode("utf-8"))))
        self._load_groups(self._bge.private, paid=True)
        self._unlocked = True
        return scores + tuple(values)

    def _wave_read(self, batch, paid):
        if batch[0].kind == "view":
            _require(len(batch) == 1, "view must be isolated")
            return (self._view(batch[0], paid),)
        by_request = {}
        for r in batch:
            by_request.setdefault((r.kind, r.tier), []).append(self._physical[r.key])
        seen = {}
        for (kind, tier), ids in by_request.items():
            table = "s0" if kind == "S0" else "reductions"
            field = READ[kind]
            rows = self._rows(table, tuple(ids), (field,), TIERS[tier])
            for i in ids:
                seen[kind, tier, i] = rows[i][field]
        return tuple(self._value(r, seen[r.kind, r.tier, self._physical[r.key]]) for r in batch)

    @staticmethod
    def _value(req, x):
        if x is None:
            return ()  # charged invalid response, subject to any S0 guarantee
        if req.kind == "S2":
            _require(type(x) in (list, tuple) and len(x) == len(req.ids) + 2, "bad S2 positions")
            return tuple(map(_binary, x))
        return (_binary(x),)

    def run(self, plan, *, repair=False):
        _require(not self._used, "single-use session")
        _require(self.board is self._bound_board, "changed execution board")
        self._used = True
        current = None

        def decide(frame):
            nonlocal current
            current = frame
            return plan(frame)

        def settle(ticket):
            c, f = self._contract, current
            batch = tuple(f.spec[k] for k in ticket.wave.keys)
            expected = Ticket(
                c.domain.identity,
                c.protocol,
                self.board.version,
                len(f.state.history),
                ticket.wave,
                batch,
            )
            if self.board is not self._bound_board or not _same_ticket(expected, ticket):
                raise RuntimeError("wrong dispatch")
            bill = self.board.quote(f, ticket.wave)
            try:
                reads = self._wave_read(batch, f.state.paid)
            except (KeyError, OSError, ValueError, TypeError, EOFError, StopIteration) as error:
                self.incident = (ticket.turn, getattr(error, "code", "READER_FAILURE"))
                reads = ()  # wrong receipt arity, fail closed and retain the whole simulated bill
            return Receipt(ticket, Feedback(reads, bill))

        return run(self.board, decide, settle, repair=repair)
