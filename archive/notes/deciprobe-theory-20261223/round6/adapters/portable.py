"""Small, cal-only Main4 projections. No result column is opened during planning.

The trusted host owns CalSlice and only hands its public bundle, catalog and tariff
to policies. As with the native V2 replay backend, this is not a Python sandbox.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isclose, isfinite
from pathlib import Path

from system import hardware_cost
from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.hardware_cost import HardwareCostSurface
from system.v2.catalog import Catalog
from system.v2.data import FREE_FEATURES, WORKLOAD_TASKS, guard_sealed

# Match the project that supplies the pinned tariff, even when this theory
# bundle was cloned outside its original tmps/ checkout.
ROOT = Path(hardware_cost.__file__).resolve().parent.parent / "runs/main4/portable-a-v1/bundle"
SNAPSHOT = "89161660caed0c911d601bfb528ab0c7581c42d3c3561c421708d1da6315ad79"
SUMS = "5b4dca87992b752d306fd1cb111647b52c65fa5b0dff63b801368bb318738f4c"
TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
REFERENCE = {"tier": TIERS[-1], "protocol": "D2_famB_g5", "threshold": 0.5, "tie_rule": "ge"}
# Deliberately local smoke projections. Large-domain validation uses synthetic data.
MAX_CIDS, MAX_GIDS = 64, 32
_TOKENS = {"S0": "prompt_tokens", "S1": "s1_tokens", "S2": "s2_tokens"}
_SCORE = {"S0": "prob_true", "S1": "p_group_positive", "S2": "choice_probs"}
_ID = {"groups": "gid", "reductions": "gid", "restore_data": "idx"}
_GROUP = ("bucket_id", "members", "requested_k", "size", "has_observation", "requires_bge")
_CANDIDATE = ("candidate_id", "shared_group", *FREE_FEATURES)
_FIELDS = {
    "candidates": (_CANDIDATE,),
    "groups": (_GROUP,),
    "restore_data": (("rendered_hash",),),
    "s0": (("prompt_tokens",), ("prob_true",)),
    "reductions": (("s1_tokens",), ("s2_tokens",), ("p_group_positive",), ("choice_probs",)),
}


class ProjectionError(ValueError):
    """Public support or identity mismatch. Never infer a negative judgment."""


def _require(test, reason):
    if not test:
        raise ProjectionError(reason)


def _digest(obj):
    value = json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return sha256(value.encode()).hexdigest()


def _ids(seq, cap, *, empty=False):
    _require(isinstance(seq, (list, tuple, range)), "ordered ids required")
    ids = tuple(seq)
    _require((empty or ids) and len(ids) <= cap, "projection scope")
    _require(all(type(x) is int and 0 <= x < 2**31 for x in ids), "invalid local id")
    _require(len(set(ids)) == len(ids), "duplicate local id")
    return ids


def _path(root, name):
    path = Path(root).resolve() / name
    guard_sealed(root, path, path.resolve())
    _require(path.resolve() == path, "unexpected package symlink")
    return path


def _manifest(root):
    raw = _path(root, "SHA256SUMS").read_bytes()
    _require(sha256(raw).hexdigest() == SUMS, "unrecognized Main4 package")
    return {
        name: checksum for checksum, name in (s.split("  ", 1) for s in raw.decode().splitlines())
    }


def _metadata(root, hashes, name):
    file = f"metadata/{name}.json"
    raw = _path(root, file).read_bytes()
    _require(sha256(raw).hexdigest() == hashes[file], f"invalid metadata {name}")
    return json.loads(raw)


def _snapshot(task, root):
    _require(isinstance(task, str) and task in WORKLOAD_TASKS, "unknown task")
    hashes = _manifest(root)
    versions = _metadata(root, hashes, "versions")
    snap = _metadata(root, hashes, "snapshot-manifest")
    snapshot = snap.pop("version")
    _require(
        versions["snapshot"] == snapshot == _digest(snap) == SNAPSHOT
        and task in versions["tasks"]
        and task in snap["files"]
        and tuple(versions["tiers"]) == TIERS
        and tuple(snap["models"]) == TIERS
        and versions["reference"] == REFERENCE
        and snap["protocol"] == REFERENCE["protocol"],
        "incompatible snapshot",
    )
    return hashes, snap


def _catalog(task, root, hashes, snap):
    cat = Catalog.from_json(_metadata(root, hashes, f"catalog/{task}"))
    cat.validate_sources(
        task=task, snapshot_version=SNAPSHOT, models=snap["models"], require_sources=True
    )
    _require(
        cat.tiers == TIERS
        and cat.reference == REFERENCE
        and cat.sources == (f"{SNAPSHOT[:12]}:{task}:cal",)
        and cat.notes["labels_used"] == "none (reference model judgments only)",
        "incompatible calibration",
    )
    return cat


def load_catalog(task: str, *, root=ROOT) -> Catalog:
    """Frozen reference-only prior, restricted to the requested predicate's cal split."""
    return _catalog(task, root, *_snapshot(task, root))


def load_surface(*, root=ROOT) -> HardwareCostSurface:
    hashes = _manifest(root)
    _metadata(root, hashes, "surface/manifest")
    _metadata(root, hashes, "surface/surface")
    code = Path(hardware_cost.__file__).read_bytes()
    _require(
        sha256(code).hexdigest() == hashes["hardware_cost.py"], "changed tariff implementation"
    )
    return HardwareCostSurface.load(Path(root) / "metadata/surface")


class _Rows:
    """Project frozen keys, pin file identity for this run, never fall back to full scans."""

    def __init__(self, task, root):
        self.task, self.root, self._stamps = task, root, {}

    def _file(self, name):
        folder = "native" if name == "restore_data" else "tables"
        path = _path(self.root, f"{folder}/{name}.parquet")
        st = path.stat()
        stamp = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        _require(stamp == self._stamps.setdefault(name, stamp), "table changed during replay")
        return path

    def select(self, name, columns, *, ids=(), tier=None, kind=None, first=0, k=None):
        import pyarrow.dataset as ds

        # Only the two public identity lookups may omit exact ids.
        if first:
            _require(
                not ids
                and tier is None
                and kind is None
                and (
                    (name == "candidates" and not columns and k is None and 1 <= first <= MAX_CIDS)
                    or (name == "groups" and columns == ("members",) and k in (4, 8) and first == 1)
                ),
                "invalid public lookup",
            )
        else:
            _require(
                columns in _FIELDS.get(name, ())
                and k is None
                and tier in (TIERS if name in ("s0", "reductions") else (None,))
                and kind in (_TOKENS if name == "restore_data" else (None,)),
                "forbidden projection",
            )
            ids = _ids(ids, MAX_CIDS if name in ("candidates", "s0") or kind == "S0" else MAX_GIDS)
        ident = _ID.get(name, "cid")
        columns = ("task", "split", ident, *columns)
        where = (ds.field("task") == self.task) & (ds.field("split") == "cal")
        if ids:
            where &= ds.field(ident).isin(ids)
        if tier:
            where &= ds.field("tier") == tier
            columns += ("tier",)
        if kind:
            where &= ds.field("kind") == kind
            columns += ("kind",)
        if name == "groups":
            where &= ds.field("requires_bge") == False
            where &= ds.field("bucket_id") == f"{self.task}::single::all"
        if k:
            where &= (ds.field("requested_k") == k) & (ds.field("size") == k)
            where &= ds.field("has_observation") == True
        (piece,) = ds.dataset(self._file(name), format="parquet").get_fragments()
        parts = piece.split_by_row_group(filter=where)
        _require(len(parts) < piece.num_row_groups, "cannot isolate local row groups")
        rows = []
        for part in parts:
            options = {"columns": list(columns), "filter": where, "use_threads": False}
            batch = part.head(first - len(rows), **options) if first else part.to_table(**options)
            rows.extend(batch.to_pylist())
            if first and len(rows) == first:
                break
        self._file(name)
        out = {}
        for row in rows:
            i = row[ident]
            _require(
                row["task"] == self.task
                and row["split"] == "cal"
                and row.get("tier") == tier
                and row.get("kind") == kind
                and set(row) == set(columns)
                and type(i) is int
                and i not in out,
                "invalid projected key",
            )
            out[i] = row
        _require(len(out) == first if first else out.keys() == set(ids), "UNOBSERVED")
        return out


def first_cids(task: str, n: int, *, root=ROOT) -> tuple[int, ...]:
    """The first n cal identities in frozen order, with no scores or ranks."""
    _require(type(n) is int and 1 <= n <= MAX_CIDS, "projection scope")
    _snapshot(task, root)
    return _ids(tuple(_Rows(task, root).select("candidates", (), first=n)), MAX_CIDS)


def first_group(task: str, k: int, *, root=ROOT) -> tuple[int, tuple[int, ...]]:
    """The first complete, eligible, free cal group of the requested size."""
    _require(type(k) is int and k in (4, 8), "unsupported group size")
    _snapshot(task, root)
    ((gid, row),) = _Rows(task, root).select("groups", ("members",), first=1, k=k).items()
    _require(len(row["members"]) == k, "truncated group")
    return _ids((gid,), 1)[0], _ids(row["members"], k)


def _candidate(row, op):
    cid, shared = row["candidate_id"], row["shared_group"]
    _require(type(cid) is str and cid, "bad candidate identity")
    _require(
        shared is None if op == "filter" else type(shared) is int and shared >= 0,
        "wrong shared-side metadata",
    )
    pairs = tuple(
        sorted((k, row[k]) for k in FREE_FEATURES if row[k] is not None and row[k] == row[k])
    )
    _require(all(type(v) is float and isfinite(v) for _, v in pairs), "invalid feature")
    return Candidate(cid, features=pairs)


def _group(task, row, candidates, by_id):
    k = row["requested_k"]
    members = _ids(row["members"], 8)
    bucket = row["bucket_id"]
    _require(
        type(k) is int
        and k in (4, 8)
        and 2 <= row["size"] == len(members) <= k
        and row["has_observation"] is True
        and row["requires_bge"] is False
        and bucket == f"{task}::single::all"
        and set(members) <= by_id.keys()
        and len({candidates[i]["shared_group"] for i in members}) == 1,
        "INELIGIBLE_GROUP",
    )
    return tuple(by_id[i] for i in members), k, bucket


def _action(task, model, tier, kind, layout, rendered, tokens, surface):
    members, k, bucket = layout
    ident = members[0] if kind == "S0" else _digest([task, "cal", bucket, k, members])
    key = json.dumps([tier, kind, k, ident], ensure_ascii=False, separators=(",", ":"))
    options = ["false", "true"]
    if kind == "S2":
        options = ["none", *(f"only_{i + 1}" for i in range(len(members))), "multi"]
    _require(type(rendered) is bytes and len(rendered) == 32, "missing rendered hash")
    fingerprint = _digest(
        [model, task, "cal", kind, ident, members, k, bucket, rendered.hex(), options]
    )
    _require(type(tokens) is int and tokens > 0, "BAD_LENGTH")
    _require(tokens < surface.tables[tier].context_limit, "CONTEXT_OVERFLOW")
    cost = surface.call_cost(tier, kind, tokens, wave_size=32)
    _require(isfinite(cost) and cost > 0, "invalid cost")
    return ActionSpec(
        key,
        kind,
        tier,
        members,
        tokens,
        cost,
        ident if k else "",
        k,
        bucket,
        fingerprint=fingerprint,
        rate_source=f"surface_w32:{surface.version[:12]}",
    )


def _specs(task, cids, gids, rows, models, surface):
    op = WORKLOAD_TASKS[task]["op"]
    raw = rows.select("candidates", _CANDIDATE, ids=cids)
    candidates = tuple(_candidate(raw[i], op) for i in cids)
    ids = {i: c.candidate_id for i, c in zip(cids, candidates, strict=True)}
    _require(len(set(ids.values())) == len(ids), "duplicate candidate identity")
    groups = rows.select("groups", _GROUP, ids=gids) if gids else {}
    layout = {i: ((ids[i],), 0, "") for i in cids}
    layouts = {g: _group(task, row, raw, ids) for g, row in groups.items()}
    actions, lookup = [], {}
    for kind, length_name in _TOKENS.items():
        indices = cids if kind == "S0" else gids
        if not indices:
            continue
        table = "s0" if kind == "S0" else "reductions"
        rendered = rows.select("restore_data", ("rendered_hash",), ids=indices, kind=kind)
        lengths = {t: rows.select(table, (length_name,), ids=indices, tier=t) for t in TIERS}
        for i in indices:
            target = layout[i] if kind == "S0" else layouts[i]
            for t in TIERS:
                a = _action(
                    task,
                    models[t],
                    t,
                    kind,
                    target,
                    rendered[i]["rendered_hash"],
                    lengths[t][i][length_name],
                    surface,
                )
                _require(a.key not in lookup, "duplicate physical action")
                actions.append(a)
                lookup[a.key] = i
    return candidates, tuple(actions), lookup


def _receipt(action, raw, cost):
    if raw is None:
        return Observation(action.key, (), invalid=True, card_seconds=cost, error="PAID_EMPTY")
    if action.kind == "S2":
        _require(type(raw) is list and len(raw) == len(action.members) + 2, "wrong S2 arity")
        probs = tuple(raw)
    else:
        _require(type(raw) is float, "invalid binary readout")
        probs = (1.0 - raw, raw)
    _require(
        all(type(p) is float and 0 <= p <= 1 for p in probs)
        and isclose(sum(probs), 1.0, abs_tol=1e-6),
        "invalid distribution",
    )
    return Observation(action.key, probs, card_seconds=cost)


class CalBackend:
    """Single-query endpoint. Validate all keys, commit wave fees, then fetch each paid column."""

    budget_mode = "measured_predictive"

    def __init__(self, rows, surface, actions, lookup):
        self._rows = rows
        self._surface = surface
        self._frozen = dict(surface.tables)
        self._specs = {a.key: a for a in actions}
        self._lookup = dict(lookup)
        self._used = set()
        self._claimed = False
        self._spent = 0.0

    def claim(self) -> None:
        if self._claimed:
            raise PermissionError("backend already bound to a query")
        self._claimed = True

    @property
    def surface(self):
        return self._surface

    @property
    def used(self):
        return frozenset(self._used)

    @property
    def spent(self):
        return self._spent

    def provenance(self):
        return (
            ("backend", "CalBackend"),
            ("surface_version", self.surface.version),
            ("clock", "surface_per_tier_wave_size"),
            ("snapshot", SNAPSHOT),
        )

    def execute(self, actions: tuple[ActionSpec, ...]) -> tuple[Observation, ...]:
        actions = tuple(actions)
        if not actions:
            return ()
        if (
            self.surface.tables != self._frozen
            or any(
                type(a) is not ActionSpec
                or type(a.key) is not str
                or type(a.k) is not int
                or type(a.tokens) is not int
                or self._specs.get(a.key) != a
                for a in actions
            )
            or len({a.key for a in actions}) != len(actions)
            or any(a.key in self._used for a in actions)
        ):
            raise PermissionError("changed tariff, unknown, altered or repeated action")
        widths = Counter(a.tier for a in actions)
        prices = {
            a.key: self.surface.call_cost(a.tier, a.kind, a.tokens, wave_size=widths[a.tier])
            for a in actions
        }
        _require(all(isfinite(c) and c > 0 for c in prices.values()), "bad wave price")
        self._claimed = True
        self._used.update(prices)
        self._spent = fsum((self._spent, *prices.values()))
        parts = defaultdict(dict)
        for a in actions:
            parts[a.kind, a.tier][self._lookup[a.key]] = a
        out = {}
        for (kind, tier), batch in parts.items():
            table = "s0" if kind == "S0" else "reductions"
            column = _SCORE[kind]
            try:
                reads = self._rows.select(table, (column,), ids=tuple(batch), tier=tier)
                for i, a in batch.items():
                    out[a.key] = _receipt(a, reads[i][column], prices[a.key])
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
                # Reject this projection atomically. Do not hand malformed values to the policy.
                for a in batch.values():
                    out[a.key] = Observation(
                        a.key,
                        (),
                        invalid=True,
                        card_seconds=prices[a.key],
                        error=f"SUPPORT_FAILURE:{type(error).__name__}",
                    )
        return tuple(out[a.key] for a in actions)


@dataclass(frozen=True)
class CalSlice:
    """Trusted host handle. Do not hand the backend to the optimizer."""

    task: str
    op: str
    cids: tuple[int, ...]
    gids: tuple[int, ...]
    catalog: Catalog
    surface: HardwareCostSurface
    bucket_specs: dict
    bundle: ReplayBundle
    backend: CalBackend

    @property
    def fingerprints(self):
        return {a.key: a.fingerprint for a in self.bundle.actions}


def open_cal(
    task: str, cids: tuple[int, ...], *, gids: tuple[int, ...] = (), root=ROOT
) -> CalSlice:
    """Preflight the exact supplied ids. No automatic group generation or splitting."""
    cids, gids = _ids(cids, MAX_CIDS), _ids(gids, MAX_GIDS, empty=True)
    hashes, snap = _snapshot(task, root)
    catalog = _catalog(task, root, hashes, snap)
    surface = load_surface(root=root)
    reader = _Rows(task, root)
    candidates, actions, lookup = _specs(task, cids, gids, reader, snap["models"], surface)
    specs = {k: v for k, v in catalog.bucket_specs.items() if v["feature"] in FREE_FEATURES}
    provenance = (
        ("task", task),
        ("split", "cal"),
        ("snapshot", SNAPSHOT),
        ("protocol", snap["protocol"]),
        ("models", json.dumps(snap["models"], sort_keys=True)),
        (
            "bucket_features",
            json.dumps({k: v["feature"] for k, v in specs.items()}, sort_keys=True),
        ),
        ("pricing", "surface_w32"),
        ("surface", surface.version),
        ("catalog", catalog.version),
        (
            "projection",
            _digest([SNAPSHOT, task, "cal", cids, gids, [a.fingerprint for a in actions]]),
        ),
    )
    bundle = ReplayBundle(candidates, actions, observations=(), provenance=provenance)
    backend = CalBackend(reader, surface, actions, lookup)
    return CalSlice(
        task, WORKLOAD_TASKS[task]["op"], cids, gids, catalog, surface, specs, bundle, backend
    )
