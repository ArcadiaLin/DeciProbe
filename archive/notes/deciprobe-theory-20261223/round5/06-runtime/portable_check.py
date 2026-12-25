"""T99. Only synthetic rows. Optional Arrow check uses an in-memory file."""

from dataclasses import replace
from fractions import Fraction as F
from math import nextafter
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import portable as p
else:
    import portable as p
from engine.plans import obligations, reduction
from engine.running import Stop, canonical, run
from generate import direct
from physical import Bill, Budget, Query, Wave

LOW, HIGH = p.TIERS[0], p.TIERS[3]
CIDS = (17, 3, 22, 5)
S1 = p.Group(7, (22, 17), 4, "free", LOW, "S1")
S2 = replace(S1, kind="S2")
HIDDEN = replace(S1, gid=9, bucket_id="paid")
UNIT = 15_625_000


class Surface:
    version = "mock"
    tables = dict.fromkeys(p.TIERS, SimpleNamespace(context_limit=100))

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size):
        assert tokens == {"S0": 11, "S1": 13, "S2": 15}[kind]
        base = (3 if tier == HIGH else 1) * (2 if kind == "S2" else 1)
        return base / (64 * (4 if wave_size == 32 else wave_size))


class Mock:
    def __init__(self, **changes):
        self.log = []
        self.changes = changes

    def __call__(self, table, task, ids, fields, tier, *, paid_group=False):
        self.log.append((table, ids, fields, tier))
        key, names = p._projection(table, ids, fields, tier)
        for i in ids:
            if table == "groups":
                assert paid_group == (i == HIDDEN.gid)
            data = {
                key: i,
                "task": task,
                "split": "cal",
                "tier": tier,
                "candidate_id": f"id{i}",
                "shared_group": None,
                "bucket_id": "paid" if paid_group else "free",
                "size": 2,
                "members": [22, 17],
                "requested_k": 4,
                "has_observation": True,
                "requires_bge": paid_group,
                "prompt_tokens": 11,
                "s1_tokens": 13,
                "s2_tokens": 15,
                "prob_true": 0.5,
                "p_group_positive": 0.25,
                "choice_probs": [0.2, nextafter(0.75, 0.0), 0.0, 0.05],
                "full_fee_gpu_s": 0.125,
                "bge_m3_cos": i / 32,
                "bge_bucket": f"bucket{i}",
            }
            row = {k: self.changes.get(k, data[k]) for k in names}
            if self.changes.get("missing") not in fields:
                yield row
                if self.changes.get("dup") in fields:
                    yield row

    def hits(self, field):
        return [ids for _, ids, fields, _ in self.log if field in fields]


def fixture(reader, cap=10**9, part=10**9, **kw):
    params = {
        "snapshot": "toy-v1",
        "task": "unit",
        "split": "cal",
        "op": "filter",
        "cids": CIDS,
        "tiers": (LOW, HIGH),
        "query": Query(Budget(Bill(exec=cap, part=part), units=p.UNITS)),
        "width": 3,
        "groups": (S1, S2),
        "certified_s0": True,
    }
    return p.Session(reader, Surface(), **(params | kw))


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected rejection")


def sequence(*waves):
    def step(f):
        i = len(f.state.history)
        return Stop() if i == len(waves) else waves[i]

    return step


def group_plan(s, g):
    (gate,) = s.board.frame().spec[g.key].gates
    return reduction(range(4), 0, ((g.key, gate),))


def gate_only(s, g):
    def step(f):
        if not f.state.history:
            return group_plan(s, g)(f)
        return obligations(f) or Stop()

    return step


def check_cost():
    for mode, fee in (("wave", 4 * UNIT), ("static", 5 * UNIT // 4)):
        histories = []
        for hidden in ([0.0, 1.0, 0.0, 0.0], None):
            m = Mock(choice_probs=hidden)
            s = fixture(m, mode=mode)
            assert not any(m.hits(x) for x in p.READ.values())
            (gate,) = s.board.frame().spec[S1.key].gates
            wave = Wave((S1.key, direct(1, 0), direct(3, 3)), (gate,))
            out = s.run(sequence(wave))
            assert out.status == "FROZEN" and out.spent == Bill(exec=fee)
            assert out.frame.top[3] == (3, F(1)) and out.frame.log.closed == {0, 2}
            assert m.hits("prob_true") == [(3,), (5,)] and m.hits("p_group_positive") == [(7,)]
            assert not m.hits("choice_probs")
            histories.append(out.records)
        assert histories[0] == histories[1]
        print(mode, "mixed bill", fee, "unpaid S2 reads", 0)


def check_gate():
    m = Mock()
    s = fixture(m, cap=3 * UNIT)
    out = s.run(gate_only(s, S2))
    assert out.status == "FROZEN" and out.spent == Bill(exec=3 * UNIT)
    assert out.records[0].owed == ((0, 2),) and out.final.returned == (2,)
    assert m.hits("prob_true") == [(22,)] and not m.hits("p_group_positive")
    a, b, *_ = out.frame.state.paid[S2.key]
    assert a + b < F(0.95) and float(a) + float(b) == 0.95
    for cap, ok in ((3 * UNIT - 1, True), (10**9, False)):
        m = Mock()
        s = fixture(m, cap, certified_s0=ok)
        out = s.run(gate_only(s, S2))
        assert out.status == "REFUSED" and not m.hits("choice_probs")
    m = Mock(choice_probs=None)
    s = fixture(m)
    out = s.run(gate_only(s, S2))
    assert out.status == "FROZEN" and m.hits("prob_true") == [(22, 17)]
    for field in ("missing", "dup"):
        s = fixture(Mock(**{field: "choice_probs"}))
        out = s.run(gate_only(s, S2))
        assert out.status == "SUPPORT_FAILURE" and out.spent == Bill(exec=2 * UNIT)
        cause = "UNOBSERVED" if field == "missing" else "PROJECTION_MISMATCH"
        assert s.incident == (0, cause)
    print("S2 rounded tie: verify 22, invalid: verify 22 17, missing/duplicate: halt")


def check_bge():
    first = Wave((p.sample(2),))
    for n, fee in ((10, 12_500_000), (4, 31_250_000)):
        m = Mock()
        s = fixture(m, bge=p.BGE(n))
        out = s.run(sequence(first))
        assert out.spent == Bill(part=fee) and m.hits("bge_m3_cos") == [(22,)]
        assert not m.hits("bge_bucket") and p.FULL not in out.frame.spec
    bge = p.BGE(4, True, (HIDDEN,))
    m = Mock()
    s = fixture(m, bge=bge)
    before = s.board.frame()

    def plan(f):
        if p.FULL not in f.state.paid:
            assert HIDDEN.key not in f.spec and HIDDEN.key not in s.metadata(f)
            assert (9,) not in m.hits("s1_tokens") and not m.hits("bge_bucket")
            return Wave((p.FULL,)) if f.state.history else first
        assert tuple(map(p.bucket_name, f.state.paid[p.FULL][4:])) == tuple(
            f"bucket{i}" for i in CIDS
        )
        assert s.metadata(f)[HIDDEN.key] == (13, HIDDEN)
        return Stop()

    out = s.run(plan)
    assert HIDDEN.key not in s.metadata(before)
    assert out.status == "FROZEN" and out.spent == Bill(part=125_000_000)
    assert [r.first.part for r in out.records] == [31_250_000, 93_750_000]
    assert len(m.hits("bge_m3_cos")) == 4 and not m.hits("p_group_positive")
    reject(lambda: s.run(plan))
    m = Mock()
    s = fixture(m, bge=bge)
    out = s.run(sequence(*(Wave((p.sample(i),)) for i in range(4))))
    assert out.spent.part == 125_000_000 and HIDDEN.key not in out.frame.spec
    assert not m.hits("bge_bucket")
    for waves in ((first, first), (Wave((p.FULL,)),), (Wave((HIDDEN.key,)),)):
        m = Mock()
        s = fixture(m, bge=bge, part=40_000_000)
        out = s.run(sequence(*waves))
        assert out.status == "REFUSED" and not m.hits("bge_bucket")
        assert len(m.hits("bge_m3_cos")) <= 1 and (9,) not in m.hits("s1_tokens")
    print("BGE sample N=10: 12500000, full N=4: 31250000 + 93750000, no early unlock")


def check_integrity():
    valid = (0.1, 0.2, 0.3, 0.4)
    for raw in ([], (), valid[:3], (*valid, 0.0), dict.fromkeys(valid), set(valid)):
        m = Mock(choice_probs=raw)
        s = fixture(m)
        out = s.run(gate_only(s, S2))
        assert out.status == "SUPPORT_FAILURE" and out.spent == Bill(exec=2 * UNIT)
        assert not m.hits("prob_true") and not out.frame.state.paid
    s = fixture(Mock(choice_probs=valid))
    out = s.run(gate_only(s, S2))
    assert out.status == "FROZEN" and out.frame.state.paid[S2.key] == tuple(map(F, valid))
    for rec, (wave, z) in zip(out.records, out.frame.state.history, strict=True):
        assert rec.ticket == rec.receipt.ticket and rec.ticket.wave == wave
        assert rec.ticket.requests == tuple(out.frame.spec[k] for k in wave.keys)
        assert canonical(s.board, out.frame, wave, rec.receipt.feedback) == z
        assert all(type(x) is F for v in z.reads for x in v)

    # Even a well-formed wave cannot authorize reading a different request tuple.
    def tamper(board, plan, settle, **kw):
        return run(board, plan, lambda t: settle(replace(t, requests=())), **kw)

    m = Mock()
    s = fixture(m)
    with patch.object(p, "run", tamper):
        out = s.run(gate_only(s, S2))
    assert out.status == "SUPPORT_FAILURE" and not m.hits("choice_probs")
    print("S2 positions and ticket binding: strict, canonical receipts: exact")

    # The gid collision is invisible until full purchase. Do not partially publish HIDDEN.
    collision = replace(S1, tier=HIGH, kind="S2")
    m = Mock()
    s = fixture(m, bge=p.BGE(4, True, (HIDDEN, collision)))
    before = s.board.frame()
    assert (9,) not in m.hits("members") and collision.key not in before.spec
    out = s.run(sequence(Wave((p.FULL,))))
    assert out.status == "SUPPORT_FAILURE" and out.spent == Bill(part=125_000_000)
    assert out.frame == before and s.board.frame() == before
    assert m.hits("members") == [(7,), (7,), (9,)]
    assert not m.hits("choice_probs") and HIDDEN.key not in s.metadata(out.frame)
    print("conflicting gid: halted at full purchase, no partial unlock")

    reject(lambda: p.BGE(4, cosine_error=F(-1, 10)))
    reject(lambda: p.BGE(4, cosine_error=True))
    ulp = F(1, 2**52)
    for key, charge in ((p.sample(0), 31_250_000), (p.FULL, 125_000_000)):
        for sign in (-1, 1):
            near = sign * nextafter(1.0, 2.0)
            for x, tol, ok in (
                (sign * 1.0, 0, True),
                (near, 0, False),
                (near, ulp, True),
                (sign * 1.2, 0, False),
                (sign * 1.2, ulp, False),
            ):
                m = Mock(bge_m3_cos=x)
                s = fixture(m, bge=p.BGE(4, True, (HIDDEN,), cosine_error=tol))
                out = s.run(sequence(Wave((key,))))
                assert out.spent == Bill(part=charge)
                if ok:
                    assert out.status == "FROZEN" and out.frame.state.paid[key][0] == F(x)
                else:
                    assert out.status == "SUPPORT_FAILURE" and not m.hits("bge_bucket")
                    assert (9,) not in m.hits("members") and not out.frame.state.paid
    print("cosine bounds: ±1 accepted, one ulp requires tolerance, ±1.2 rejected")


def check_scope():
    reject(lambda: p.Arrow(None)("eval_gold", "unit", (1,), ("label",), None))
    reject(
        lambda: p.Arrow(None)("reductions", "unit", (7,), ("choice_probs", "p_group_positive"), LOW)
    )
    for kw in (
        {"split": "test"},
        {"tiers": ("wrong",)},
        {"cids": (3, 3)},
        {"groups": (replace(S1, members=(17, 22)),)},
        {"groups": (replace(S1, members=(22,)),)},
        {"groups": (replace(S1, members=(22, 99)),)},
        {"bge": p.BGE(10, True)},
    ):
        reject(lambda kw=kw: fixture(Mock(), **kw))
    for kw in (
        {"split": "test"},
        {"task": "other"},
        {"cid": 999},
        {"tier": HIGH},
        {"missing": "prompt_tokens"},
        {"dup": "prompt_tokens"},
        {"has_observation": False},
        {"requires_bge": True},
        {"s2_tokens": 100},
        {"prompt_tokens": 0},
    ):
        reject(lambda kw=kw: fixture(Mock(**kw)))
    print("scope, order, tier, columns, singleton, overflow and missing keys: refused")


def check_threshold():
    rng = Random(951)
    trials = 0
    for x in (0.0, 5e-324, 0.5, 0.95, nextafter(0.95, 0.0), 1.0):
        threshold = p._threshold(x)
        for a in (0.0, x, *(x * rng.random() for _ in range(512))):
            delta = x - a
            for b in (nextafter(delta, 0.0), delta, nextafter(delta, 1.0)):
                assert (F(a) + F(b) >= threshold) == (a + b >= x)
                trials += 1
    for change, code in (
        ({"missing": "prompt_tokens"}, "UNOBSERVED"),
        ({"prompt_tokens": 100}, "CONTEXT_OVERFLOW"),
        ({"prompt_tokens": 0}, "BAD_LENGTH"),
        ({"has_observation": False}, "INELIGIBLE_GROUP"),
    ):
        try:
            fixture(Mock(**change))
        except p.ProjectionError as error:
            assert error.code == code
        else:
            raise AssertionError("wrong reason")
    print("threshold comparisons", trials, "distinct projection refusals", 4)


def check_arrow():
    """Exercise the real filter and column projection without any filesystem reads."""
    try:
        import pyarrow as pa
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError:
        return

    table = pa.table(
        {
            "task": ["unit", "unit", "unit", "unit", "unit", "other"],
            "split": ["cal", "test", "cal", "cal", "test", "cal"],
            "tier": [LOW, LOW, HIGH, LOW, HIGH, LOW],
            "gid": [7, 7, 7, 8, 7, 7],
            "choice_probs": [[1.0, 0.0, 0.0, 0.0]] * 6,
            "p_group_positive": [0.25] * 6,
        }
    )
    for size in (1, 6):
        buf = pa.BufferOutputStream()
        pq.write_table(table, buf, row_group_size=size)
        frag = ds.ParquetFileFormat().make_fragment(buf.getvalue())
        fake = SimpleNamespace(get_fragments=lambda frag=frag: (frag,))
        with (
            patch.object(p.Path, "is_file", return_value=True),
            patch.object(ds, "dataset", return_value=fake),
        ):

            def read():
                return p.Arrow(p.Path("."))("reductions", "unit", (7,), ("p_group_positive",), LOW)

            if size == 1:
                (row,) = read()
                assert row == {
                    "task": "unit",
                    "split": "cal",
                    "tier": LOW,
                    "gid": 7,
                    "p_group_positive": 0.25,
                }
            else:
                reject(read)


if __name__ == "__main__":
    check_arrow()
    check_scope()
    check_cost()
    check_gate()
    check_bge()
    check_integrity()
    check_threshold()
