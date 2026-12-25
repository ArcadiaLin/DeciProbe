"""Synthetic T95 checks for static dependency shape and paid disclosure."""

from dataclasses import replace
from itertools import permutations
from unittest.mock import patch

from engine.compile_query import Capabilities
from engine.contract import Contract, State
from engine.serial_example import linked_sample, serial_sample
from engine.wire import parse, sample
from engine.workflow import optimize
from generate import Domain, Layout
from physical import Bill, Budget, Evidence, Gate, Query, Request


def contract(domain, ref=0):
    return Contract(domain, Query(Budget(Bill(exec=5, part=1, tune=1))), ref, "synthetic")


def stub(*args):
    raise AssertionError("unexpected backend call")


def state(*paid):
    return State(Evidence(tuple(paid)))


def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("invalid declaration accepted")


def wire():
    def bind(doc):
        task, work = parse(doc)
        return optimize(task, work=work)

    invalid = (
        {"needs": [True]},
        {"needs": [" "]},
        {"needs": ["view"]},
        {"needs": ["absent"]},
        {"when": [[0, [0]]]},
        {"when": [["S0.0.0", [1]], ["S0.0.0", [0]]]},
        {"when": [["S0.0.0", []]], "needs": ["S0.0.0"]},
        {"when": [["S0.0.0", [2]]]},
        {"needs": ["S0.00.0"]},
        {"needs": ["S0.0.2"]},
        {"needs": ["S0.1.0"]},
        {"needs": ["S1.0.F.0.1"]},
        {"needs": ["S1.0.L.0.1"]},
    )
    for change in invalid:
        doc = sample()
        doc["device"]["extra"][0].update(change)
        reject(lambda d=doc: bind(d))
    doc = sample()
    doc["device"]["extra"][0]["needs"] = ["another"]
    doc["device"]["extra"].append(
        {"key": "another", "kind": "S4", "ids": [0], "when": [["view", [1]]]}
    )
    reject(lambda: bind(doc))
    for maker in (serial_sample, linked_sample):
        doc = maker()
        doc["sections"][0]["device"].setdefault("extra", []).append(
            {"key": "another", "kind": "S4", "ids": [0], "needs": ["absent"]}
        )
        reject(lambda d=doc: bind(d))
    assert bind(sample()).upper == 1
    print("wire rejected", len(invalid) + 3, "invalid declarations, finite/serial/linked")


def visibility():
    c = contract(Domain("two", "filter", (("a",), ("b",))))
    group = "S1.0.F.0.1"
    source = Request("mine", "view", (0, 1))
    follow = Request("after", "S4", (1,), needs=(group,))
    failed = Request("repair", "S4", (0,), when=(("mine", ()),))
    layout = Layout("S1", 0, 2, (Gate(),), needs=("mine",))
    visible = set()

    def admit(r):
        visible.add(r.key)
        return "UNOBSERVED" if r.key == "after" else "AVAILABLE"

    device = Capabilities(
        "v", (), 1, admit, stub, True, layouts=(layout,), extra=(source, follow, failed)
    )
    b = device.bind(c)
    assert not visible
    f = b.frame()
    assert set(f.spec) == visible == {"mine"} and not f.declined
    f = b.frame(state(("mine", ())))
    assert set(f.ready) == {"repair"} and group not in visible
    f = b.frame(state(("mine", (0,))))
    assert f.ready == (group,) and "after" not in visible and not f.declined
    f = b.frame(state(("mine", (0,)), (group, (0,))))
    assert f.declined == (("after", "UNOBSERVED"),)
    seen = []

    def derive(s):
        seen.append(len(s.log.paid))
        return (layout,) if s.paid.get("mine") else ()

    b = replace(device, layouts=(), derive=derive).bind(c)
    assert not seen and group not in b.frame().spec
    assert group in b.frame(state(("mine", (1,)))).ready and seen == [0, 1]
    d = replace(device, admit=lambda r: "UNOBSERVED")
    assert d.bind(c).frame().declined == (("mine", "UNOBSERVED"),)
    circular = replace(source, needs=(group,))
    reject(lambda: replace(device, extra=(circular,), admit=stub).bind(c))
    cycle = replace(layout, needs=(group,))
    reject(lambda: replace(device, layouts=(cycle,), admit=stub).bind(c))
    reject(lambda: replace(device, layouts=(cycle, layout), admit=stub).bind(c))
    # Multiple gates can refer to the exact same physical readout.
    second = replace(layout, gates=(Gate(1),))
    replace(device, layouts=(second, layout), admit=stub).bind(c)
    print("paid visibility, failure condition, dynamic group and prerequisite cycles OK")


def anchors():
    c = contract(Domain("one", "filter", (("a",),)), 1)
    d = Capabilities("v", (0, 1), 1, lambda r: "AVAILABLE", stub, True, anchors=((0, 1, 0),))
    low, anchor = "S0.0.0", "S0.1.0"
    b = d.bind(c)
    assert b.closed_menu and b.frame().spec[anchor].account == "tune"
    extra = Request("info", "S4", (0,), needs=(anchor,))
    b = replace(d, extra=(extra,)).bind(c)
    assert not b.closed_menu and b.frame().ready == (low,)
    assert not b.frame(state((low, ()))).ready
    assert b.frame(state((low, (0,)))).ready == (anchor,)
    assert b.frame(state((low, (0,)), (anchor, (1,)))).ready == ("info",)
    print("public tuning slot, paid low-tier success and dependent S4 OK")


def membership():
    data = (
        (Domain("filter", "filter", tuple((str(i),) for i in range(5))), "F"),
        (Domain("join", "join", (("a", "1"), ("b", "1"), ("a", "2"), ("a", "3"), ("c", "1"))), "L"),
        (Domain("self", "self", (("a", "1"), ("b", "1"), ("a", "2"), ("a", "3"), ("c", "1"))), "R"),
    )
    checked = admitted = 0
    for domain, side in data:
        c = contract(domain)
        for mode in ("packed", "sliding", "all"):
            for parts in (None, ((4, 1, 0, 3), (2,))):
                for width in (2, 3):
                    layout = Layout("S2", 0, width, (Gate(),), side, parts, mode)
                    keys = set(layout.groups(domain))
                    for ids in permutations(range(c.n), width):
                        key = f"S2.0.{side}." + ".".join(map(str, ids))
                        r = Request("next", "view", (0,), needs=(key,))
                        d = Capabilities(
                            "v", (), 1, stub, stub, True, layouts=(layout,), extra=(r,)
                        )
                        if ids in keys:
                            d.bind(c)
                            admitted += 1
                        else:
                            reject(lambda device=d, q=c: device.bind(q))
                        checked += 1
    print("layout membership", checked, "ordered tuples,", admitted, "generated keys")


def large():
    c = contract(Domain("large", "filter", tuple((str(i),) for i in range(80))))
    layout = Layout("S1", 0, 40, (Gate(),), mode="all", needs=("paid",))
    key = "S1.0.F." + ".".join(map(str, range(0, 80, 2)))
    first = Request("paid", "view", (0,))
    second = Request("follow", "view", (0,), needs=(key,))
    d = Capabilities("v", (), 1, stub, stub, True, layouts=(layout,), extra=(first, second))
    with patch.object(Layout, "groups", stub):
        d.bind(c)
    chain = (first,) + tuple(
        Request(str(i), "S4", (0,), needs=(str(i - 1) if i else "paid",)) for i in range(2000)
    )
    replace(d, layouts=(), extra=chain).bind(c)
    print("80 choose 40 without expansion, depth 2000 without recursion")


if __name__ == "__main__":
    wire()
    visibility()
    anchors()
    membership()
    large()
