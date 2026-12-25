"""Offline contract tests. All parquet files and model receipts are synthetic."""

from dataclasses import replace
from math import fsum

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from round6.adapters import portable as p
from system.hardware_cost import HardwareCostSurface, TierCostTable
from system.layer2.acquisition.common import Request as PhysicalRequest
from system.layer2.acquisition.common import digest
from system.v2.costs import CostModel
from system.v2.layer2 import Executor, Request

TASK = "biodex_reaction"
IDS = (8, 3, 7, 1)
MEMBERS = (3, 8, 1, 7)
GID = 5
LO, MID, _, REF = p.TIERS


@pytest.fixture
def root(tmp_path, monkeypatch):
    fake = p.Catalog.cold_start(p.TIERS, p.REFERENCE, task=TASK)
    fake.bucket_specs = {"word": {"feature": "bm25"}, "paid": {"feature": "bge_m3_cos"}}
    models = {t: f"model:{t}" for t in p.TIERS}
    snap = {"models": models, "protocol": p.REFERENCE["protocol"]}
    tb = TierCostTable((1, 100), (1, 2), ((3.0, 3.0), (1.0, 1.0)), 1.25)
    surface = HardwareCostSurface("synthetic", dict.fromkeys(p.TIERS, tb))
    monkeypatch.setattr(p, "_snapshot", lambda *args: ({}, snap))
    monkeypatch.setattr(p, "_catalog", lambda *args: fake)
    monkeypatch.setattr(p, "load_surface", lambda **kwargs: surface)

    def write(name, rows):
        folder = tmp_path / ("native" if name == "restore_data" else "tables")
        folder.mkdir(exist_ok=True)
        # Identical keys also occur in another split and another task.
        table = pa.Table.from_pylist(
            [
                row | {"task": task, "split": split}
                for task, split in ((TASK, "cal"), (TASK, "other"), ("other", "cal"))
                for row in rows
            ]
        )
        pq.write_table(table, folder / f"{name}.parquet", row_group_size=len(rows))

    write(
        "candidates",
        [
            {k: 1.0 for k in p.FREE_FEATURES}
            | {"cid": i, "candidate_id": f"c{i}", "shared_group": 2, "bge_m3_cos": 0.3}
            for i in IDS
        ],
    )
    write(
        "groups",
        [
            {
                "gid": GID,
                "members": MEMBERS,
                "bucket_id": f"{TASK}::single::all",
                "requested_k": 4,
                "size": 4,
                "requires_bge": False,
                "has_observation": True,
            }
        ],
    )
    write(
        "restore_data",
        [
            {"idx": i, "kind": kind, "rendered_hash": bytes([i]) * 32}
            for kind in ("S0", "S1", "S2")
            for i in (IDS if kind == "S0" else (GID,))
        ],
    )
    write(
        "s0",
        [
            {"cid": i, "tier": t, "prompt_tokens": 10, "prob_true": i / 10}
            for i in IDS
            for t in p.TIERS
        ],
    )
    write(
        "reductions",
        [
            {
                "tier": t,
                "gid": GID,
                "s1_tokens": 21,
                "s2_tokens": 23,
                "p_group_positive": 0.6,
                "choice_probs": [0.05, 0.95, 0.0, 0.0, 0.0, 0.0],
            }
            for t in p.TIERS
        ],
    )
    return tmp_path


def _pick(s, kind, tier=LO):
    return next(a for a in s.bundle.actions if (a.kind, a.tier) == (kind, tier))


def test_paid_projections_and_native_keys(root, monkeypatch):
    assert p.first_cids(TASK, 2, root=root) == IDS[:2]
    assert p.first_group(TASK, 4, root=root) == (GID, MEMBERS)
    calls = []
    read = p._Rows.select

    def spy(self, table, columns, **options):
        if set(columns) & set(p._SCORE.values()):
            assert s.backend.spent > 0
            calls.append((table, columns, options["ids"], options["tier"]))
        return read(self, table, columns, **options)

    monkeypatch.setattr(p._Rows, "select", spy)
    s = p.open_cal(TASK, IDS, gids=(GID,), root=root)
    assert not calls and s.bundle.observations == ()
    assert s.backend.spent == 0 and not s.backend.used
    assert len(s.bundle.actions) == 24 and len(set(s.fingerprints.values())) == 24
    assert list(s.bucket_specs) == ["word"]
    for c in s.bundle.candidates:
        assert set(dict(c.features)) == set(p.FREE_FEATURES)
    point = _pick(s, "S0")
    group = _pick(s, "S1", MID)
    witness = _pick(s, "S2")
    assert witness.members == tuple(f"c{i}" for i in MEMBERS)
    bucket = f"{TASK}::single::all"
    expected_gid = digest([TASK, "cal", bucket, 4, witness.members])
    assert witness.group_key == expected_gid
    options = ["none", "only_1", "only_2", "only_3", "only_4", "multi"]
    req = PhysicalRequest(
        TASK, "cal", "S2", expected_gid, witness.members, ("", "", options), 4, bucket
    )
    assert witness.fingerprint == req.fingerprint(f"model:{LO}", (bytes([GID]) * 32).hex())
    s.backend.claim()
    with pytest.raises(PermissionError):
        s.backend.claim()
    actions = (point, group, witness)
    receipts = s.backend.execute(actions)
    assert [o.key for o in receipts] == [a.key for a in actions]
    assert calls == [
        ("s0", ("prob_true",), (IDS[0],), LO),
        ("reductions", ("p_group_positive",), (GID,), MID),
        ("reductions", ("choice_probs",), (GID,), LO),
    ]
    assert [o.card_seconds for o in receipts] == [1.0, 3.0, 1.25]
    assert s.backend.spent == CostModel(s.surface).wave_total(actions)
    assert s.backend.used == frozenset(a.key for a in actions)
    assert receipts[0].probabilities[1] == 0.8
    assert receipts[2].probabilities == (0.05, 0.95, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(PermissionError):
        s.backend.execute((point,))
    assert len(calls) == 3


def test_preflight_and_atomic_dispatch(root):
    with pytest.raises(p.ProjectionError, match="INELIGIBLE_GROUP"):
        p.open_cal(TASK, IDS[:-1], gids=(GID,), root=root)
    with pytest.raises(p.ProjectionError, match="UNOBSERVED"):
        p.open_cal(TASK, (42,), root=root)
    s = p.open_cal(TASK, IDS, gids=(GID,), root=root)
    point, group = _pick(s, "S0"), _pick(s, "S2")
    for bad in (
        point,
        replace(group, members=group.members[::-1]),
        replace(group, tokens=1),
        replace(group, fingerprint="another model"),
        replace(group, tier=REF),
    ):
        with pytest.raises(PermissionError):
            s.backend.execute((point, bad))
    assert s.backend.spent == 0 and not s.backend.used
    result = Executor(s.backend, s.catalog.gates).execute([Request(point, "scan")])[0]
    assert result.valid and result.q == 0.8 and result.charge == s.backend.spent
    with pytest.raises(PermissionError):
        s.backend.claim()


def test_failures_are_charged(root, monkeypatch):
    s = p.open_cal(TASK, IDS, gids=(GID,), root=root)
    wave = (_pick(s, "S0"), _pick(s, "S1"), _pick(s, "S2"))

    def broken(self, table, columns, **kw):
        if table == "s0":
            raise p.ProjectionError("missing row")
        return {GID: {columns[0]: None if columns[0] == "p_group_positive" else [1.0]}}

    monkeypatch.setattr(p._Rows, "select", broken)
    out = s.backend.execute(wave)
    assert all(o.invalid and not o.probabilities for o in out)
    assert [o.error.split(":")[0] for o in out] == [
        "SUPPORT_FAILURE",
        "PAID_EMPTY",
        "SUPPORT_FAILURE",
    ]
    assert (
        fsum(o.card_seconds for o in out)
        == s.backend.spent
        == CostModel(s.surface).wave_total(wave)
    )
    with pytest.raises(PermissionError):
        s.backend.execute(wave)


def test_missing_metadata_and_sealed_paths(tmp_path):
    with pytest.raises(PermissionError):
        p.load_catalog(TASK, root=tmp_path / "sealed_fresh_holdout")
    (tmp_path / "SHA256SUMS").write_text("changed")
    with pytest.raises(p.ProjectionError, match="unrecognized"):
        p.load_surface(root=tmp_path)
    with pytest.raises(p.ProjectionError, match="unknown task"):
        p.load_catalog("../escape", root=tmp_path)


def test_stale_table_and_tariff(root):
    s = p.open_cal(TASK, IDS, root=root)
    assert len(s.bundle.actions) == 16 and all(a.kind == "S0" for a in s.bundle.actions)
    (root / "tables/s0.parquet").write_bytes(b"replaced")
    out = s.backend.execute((_pick(s, "S0"),))
    assert out[0].invalid and out[0].error.startswith("SUPPORT_FAILURE:")
    s.surface.tables.clear()
    with pytest.raises(PermissionError):
        s.backend.execute((_pick(s, "S0", MID),))


def test_field_scope_and_id_guards(root):
    rows = p._Rows(TASK, root)
    for name, fields in [
        ("eval_gold", ("label",)),
        ("paid_features", ("bge_m3_cos",)),
        ("s0", ("raw_ge_05",)),
        ("reductions", ("choice_probs", "p_group_positive")),
        ("restore_data", ("mass_tdec_9b",)),
    ]:
        with pytest.raises(p.ProjectionError, match="forbidden"):
            rows.select(name, fields, ids=(0,), tier=LO)
    for bad in ((), (1, 1), (-1,), (True,), (1.0,), set(IDS), range(p.MAX_CIDS + 1)):
        with pytest.raises(p.ProjectionError):
            p.open_cal(TASK, bad, root=root)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("prompt_tokens", 32768, "CONTEXT_OVERFLOW"),
        ("s1_tokens", 0, "BAD_LENGTH"),
        ("rendered_hash", b"", "missing rendered hash"),
        ("shared_group", 7, "INELIGIBLE_GROUP"),
        ("requested_k", 9, "INELIGIBLE_GROUP"),
        ("size", 2, "INELIGIBLE_GROUP"),
        ("members", [3, 8, 3, 7], "duplicate local id"),
    ],
)
def test_preflight_rejects_corrupt_layout(root, monkeypatch, field, value, error):
    select = p._Rows.select

    def change(self, name, columns, **kwargs):
        rows = select(self, name, columns, **kwargs)
        if field in columns:
            next(iter(rows.values()))[field] = value
        return rows

    monkeypatch.setattr(p._Rows, "select", change)
    with pytest.raises(p.ProjectionError, match=error):
        p.open_cal(TASK, IDS, gids=(GID,), root=root)


def test_paid_groups_are_never_registered(root):
    path = root / "tables/groups.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["requires_bge"] = True
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)
    with pytest.raises(p.ProjectionError, match="UNOBSERVED"):
        p.first_group(TASK, 4, root=root)
    with pytest.raises(p.ProjectionError, match="UNOBSERVED"):
        p.open_cal(TASK, IDS, gids=(GID,), root=root)
