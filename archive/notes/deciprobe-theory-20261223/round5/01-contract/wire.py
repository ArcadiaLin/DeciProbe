"""Strict data interface for the finite, exact-tariff part of round 5."""

import json
import sys
from fractions import Fraction as F

from generate import Domain, Layout
from optimizer import Demand
from physical import Bill, Budget, Count, Gate, Query, Request, World, count, exact, ordered
from review import Goal, Terms

from .assembly import Section, Serial
from .certified import Certified
from .cohorts import Cell, Cohort, Pooled, Transfer
from .compile_query import Capabilities, Hypotheses
from .contract import Contract
from .gate_data import Calibration, Histogram
from .graph import Language
from .guards import WidthFees, regular, same_tier
from .issuance import Law
from .linked import Linked
from .menu_regret import MenuRegret
from .pinned import compile_pins
from .stats import Source
from .workflow import Blind, DirectRegret, Issuance, Library, Regret, Task, Universal, Work


def loads(text):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate field")
        return obj

    def floating(x):
        raise ValueError("use integers or quoted exact decimals and fractions")

    return json.loads(text, object_pairs_hook=unique, parse_float=floating, parse_constant=floating)


def fields(obj, required, optional=""):
    need = set(required.split())
    if type(obj) is not dict or not need <= obj.keys() <= need.union(optional.split()):
        raise ValueError(f"expected fields {required}, optional {optional}")
    return obj


def _ratio(x):
    if type(x) is not str:
        return exact(x)
    # A small literal must not request an unbounded power of ten.
    if (
        "e" in x.lower()
        and abs(int(x.lower().rsplit("e", 1)[1])) > sys.int_info.default_max_str_digits
    ):
        raise ValueError("decimal exponent exceeds the wire format range")
    return F(x)


def vector(seq):
    return tuple(map(_ratio, ordered(seq)))


def bill(spec):
    fields(spec, "part exec tune audit")
    return Bill(**{k: count(v) for k, v in spec.items()})


def _query(spec):
    q = fields(spec, "budget k coverage min_tier min_score tp fp fn", "monitor")
    b = fields(q["budget"], "caps units minimize", "pools hold earmark")
    budget = Budget(**{**b, "caps": bill(b["caps"])})
    coverage = tuple(Count(**fields(c, "kind need", "scope")) for c in ordered(q["coverage"]))
    numbers = {k: _ratio(q[k]) for k in ("min_score", "tp", "fp", "fn")}
    return Query(**{**q, "budget": budget, "coverage": coverage, **numbers})


def _conditions(x):
    return tuple((k, vector(v)) for k, v in ordered(x.get("when", ())))


def _device(spec):
    d = fields(
        spec,
        "version tiers width hard availability rates",
        "layouts extra anchors guaranteed probes probe_cap same_tier choice_error",
    )
    if type(d["hard"]) is not bool or type(d.get("same_tier", False)) is not bool:
        raise ValueError("explicit device flags must be booleans")
    a = fields(d["availability"], "default", "keys")
    codes = {"AVAILABLE", "INELIGIBLE", "TOO_LONG", "UNOBSERVED"}
    override = a.get("keys", {})
    for table in (override, d["rates"]):
        if type(table) is not dict or any(type(k) is not str or not k.strip() for k in table):
            raise ValueError("use an object mapping request keys to availability or rates")
    if not {a["default"], *override.values()} <= codes:
        raise ValueError("unknown availability")
    rates = {k: tuple(map(count, ordered(v))) for k, v in d["rates"].items()}
    override = override.copy()
    default = a["default"]

    def admit(r):
        return override.get(r.key, default)

    def fee(r, w):
        values = rates.get(r.key, rates.get(f"{r.kind}.{r.tier}", ()))
        return values[w - 1] if len(values) >= w else None

    def layout(l):
        fields(l, "kind tier width gates side", "partitions mode needs when fresh")
        gates = tuple(Gate(*vector(pair)) for pair in ordered(l["gates"]) if len(pair) == 2)
        if not gates or len(gates) != len(l["gates"]):
            raise ValueError("supply cut and witness threshold per gate")
        return Layout(**{**l, "gates": gates, "when": _conditions(l)})

    def other(r):
        fields(r, "key kind ids", "tier needs when exclude")
        if r["kind"] not in ("view", "S4"):
            raise ValueError("extra observations must be view or S4")
        return Request(**{**r, "when": _conditions(r)})

    same = d.get("same_tier", False)
    return Capabilities(
        d["version"],
        d["tiers"],
        d["width"],
        admit,
        WidthFees(fee),
        d["hard"],
        layouts=tuple(layout(l) for l in ordered(d.get("layouts", ()))),
        extra=tuple(other(r) for r in ordered(d.get("extra", ()))),
        anchors=tuple(ordered(t) for t in ordered(d.get("anchors", ()))),
        guaranteed=frozenset(ordered(d.get("guaranteed", ()))),
        shape=same_tier if same else regular,
        probes=frozenset(ordered(d.get("probes", ()))),
        probe_cap=d.get("probe_cap"),
        choice_error=_ratio(d.get("choice_error", 0)),
    )


def _hypotheses(spec):
    h = fields(spec, "source rows protocol version complete", "summaries")
    source = Source(**fields(h["source"], "name version scope unit basis kind"))
    rows = []
    for w in ordered(h["rows"]):
        fields(w, "mass truth reads")
        rows.append(
            World(vector(w["mass"]), w["truth"], {k: vector(v) for k, v in w["reads"].items()})
        )
    summaries = None
    if "summaries" in h:
        summaries = tuple((vector(v), _ratio(a), _ratio(b)) for v, a, b in ordered(h["summaries"]))
    return Hypotheses(
        source, tuple(rows), h["protocol"], h["version"], h["complete"], True, summaries=summaries
    )


def _pooled(c):
    fields(c, "source version protocol ref threshold tie_positive fixed delta bits cohorts")
    source = Source(**fields(c["source"], "name version scope unit basis kind"))
    rows = []
    for s in ordered(c["cohorts"]):
        fields(s, "name kind gate cells targets basis")
        gate = vector(s["gate"])
        if len(gate) != 2:
            raise ValueError("supply both gate thresholds")
        cells = tuple(
            Cell(**fields(x, "branch positives confirmed frequency")) for x in ordered(s["cells"])
        )
        targets = []
        for x in ordered(s["targets"]):
            fields(x, "key members tv")
            targets.append(Transfer(x["key"], x["members"], _ratio(x["tv"])))
        rows.append(Cohort(s["name"], s["kind"], Gate(*gate), cells, tuple(targets), s["basis"]))
    return Pooled(
        **{
            **c,
            "source": source,
            "cohorts": tuple(rows),
            "threshold": _ratio(c["threshold"]),
            "delta": _ratio(c["delta"]),
        }
    )


def _certified(spec):
    t = fields(spec, "risk epsilon randomize stationary", "calibration feedback")
    data = None
    if "calibration" in t and "cohorts" in t["calibration"]:
        data = _pooled(t["calibration"])
    elif "calibration" in t:
        c = fields(
            t["calibration"],
            "source version protocol ref threshold tie_positive k fixed delta bits histograms",
        )
        source = Source(**fields(c["source"], "name version scope unit basis kind"))
        evidence = []
        for h in ordered(c["histograms"]):
            fields(h, "key gate members closed full witnesses missed cost_drift loss_drift")
            if len(h["gate"]) != 2:
                raise ValueError("supply both gate thresholds")
            evidence.append(
                Histogram(
                    **{
                        **h,
                        "gate": Gate(*vector(h["gate"])),
                        "cost_drift": _ratio(h["cost_drift"]),
                        "loss_drift": _ratio(h["loss_drift"]),
                    }
                )
            )
        data = Calibration(
            **{
                **c,
                "threshold": _ratio(c["threshold"]),
                "source": source,
                "delta": _ratio(c["delta"]),
                "histograms": tuple(evidence),
            }
        )
    return Certified(
        _ratio(t["epsilon"]), t["randomize"], t["stationary"], data, t.get("feedback", False)
    )


def _target(spec):
    if spec is None:
        return None
    if "fixed_width_prices" in spec:
        return Universal(**fields(spec, "fixed_width_prices"))
    if spec.get("risk") == "certified-cost":
        return _certified(spec)
    if spec.get("risk") == "menu-regret":
        fields(spec, "risk randomize fixed_outcomes binary_family", "feedback")
        return MenuRegret(
            spec["randomize"],
            spec["fixed_outcomes"],
            spec["binary_family"],
            spec.get("feedback", True),
        )
    if spec.get("risk") == "direct-regret":
        fields(spec, "risk randomize complete width_prices", "feedback")
        return DirectRegret(
            spec["randomize"], spec["complete"], spec["width_prices"], spec.get("feedback", True)
        )
    if spec.get("risk") == "regret":
        return Regret(fields(spec, "risk randomize")["randomize"])
    d = fields(spec, "priorities risk randomize", "prior floor epsilon")
    extra = {k: _ratio(d[k]) for k in ("floor", "epsilon") if k in d}
    return Demand(d["priorities"], d["risk"], d["randomize"], vector(d.get("prior", ())), **extra)


def _issuance(spec):
    d = fields(spec, "terms goal law objective", "restricted")
    t = fields(d["terms"], "ids fees epsilon delta complete")
    terms = Terms(t["ids"], t["fees"], _ratio(t["epsilon"]), _ratio(t["delta"]), t["complete"])
    g = fields(d["goal"], "weights utility issued valid randomize mandatory")
    w = g["weights"]
    goal = Goal(
        w if w == "worst" else vector(w),
        vector(g["utility"]),
        vector(g["issued"]),
        vector(g["valid"]),
        g["randomize"],
        g["mandatory"],
    )
    a = fields(d["law"], "protocol version ids rows")
    # Audit support must be aligned separately with the model, including key order.
    return terms, goal, a, d["objective"], d.get("restricted", False)


def _programs(obj, board=None, device=None):
    allowed = "orders bands generate" + (" pinned" if board is not None else "")
    lib = fields(obj.get("library", {}), "", allowed)
    bands = tuple((a, b, vector(band)) for a, b, band in ordered(lib.get("bands", ())))
    orders = lib.get("orders", [])
    programs = compile_pins(board, device, orders, lib["pinned"], vector) if "pinned" in lib else ()
    library = Library(orders, bands, programs, generate=lib.get("generate", True))
    disable = fields(obj.get("restrict", {}), "", "disabled disabled_keys ordered_batch name")
    if any(type(disable[k]) is not list for k in ("disabled", "disabled_keys") if k in disable):
        raise ValueError("use an array for disabled primitives and request keys")
    language = Language(**disable)
    return library, language


def parse(obj):
    """No code, data source or realized row selector is accepted."""
    limits = "offers calls cpu_ms templates"
    if obj["schema"] in ("serial-v1", "linked-v1") or (
        obj["schema"] == "finite-v1"
        and isinstance(obj.get("target"), dict)
        and obj["target"].get("risk") in ("direct-regret", "menu-regret")
    ):
        limits += " profiles"
    work = Work(**fields(obj["work"], "states", limits))
    q = _query(obj["query"])
    if obj["schema"] == "blind-v1":
        fields(obj, "schema query work scope protocol size prices failures complete target")
        t = fields(obj["target"], "comparator randomize", "tolerance")
        t = {**t, "tolerance": _ratio(t["tolerance"]) if "tolerance" in t else None}
        task = Blind(
            obj["scope"],
            obj["protocol"],
            q,
            obj["size"],
            obj["prices"],
            obj["failures"],
            obj["complete"],
            **t,
        )
        return task, work
    if obj["schema"] == "linked-v1":
        fields(
            obj,
            "schema domain reference query sections independence labels order target work",
            "bins",
        )
    elif obj["schema"] == "serial-v1":
        fields(obj, "schema domain reference query sections independence target work")
    elif obj["schema"] == "finite-v1":
        fields(
            obj,
            "schema domain reference query device target work",
            "hypotheses library restrict protect",
        )
    else:
        raise ValueError("unknown schema")
    d = fields(obj["domain"], "identity op items")
    domain = Domain(d["identity"], d["op"], tuple(ordered(x) for x in ordered(d["items"])))
    ref = fields(obj["reference"], "tier protocol threshold tie_positive", "tie_ids")
    c = Contract(
        domain,
        q,
        ref["tier"],
        ref["protocol"],
        _ratio(ref["threshold"]),
        ref["tie_positive"],
        ref.get("tie_ids", ()),
    )
    if obj["schema"] in ("serial-v1", "linked-v1"):
        sections = []
        for p in ordered(obj["sections"]):
            fields(p, "end identity device hypotheses", "library restrict")
            sections.append(
                Section(
                    p["end"],
                    p["identity"],
                    _device(p["device"]),
                    _hypotheses(p["hypotheses"]),
                    *_programs(p),
                )
            )
        if obj["schema"] == "linked-v1":
            return Linked(
                c,
                tuple(sections),
                obj["independence"],
                obj["labels"],
                obj["order"],
                _target(obj["target"]),
                obj.get("bins"),
            ), work
        t = fields(obj["target"], "objective epsilon randomize")
        if t["objective"] != "expected-exec":
            raise ValueError("serial stages minimize expected execution cost")
        return Serial(
            c, tuple(sections), obj["independence"], _ratio(t["epsilon"]), t["randomize"]
        ), work
    device = _device(obj["device"])
    b = device.bind(c)
    hyp = _hypotheses(obj["hypotheses"]) if "hypotheses" in obj else None
    library, language = _programs(obj, b, device)
    t = obj["target"]
    if isinstance(t, dict) and "terms" in t:
        from .stats import Catalog

        terms, goal, a, objective, restrict = _issuance(t)
        if hyp is None or hyp.summaries is not None:
            raise ValueError("supply explicit model columns for issuance")
        catalog = Catalog(hyp.source, tuple(w.mass for w in hyp.rows))
        target = Issuance(terms, goal, Law(catalog, **a), objective, restrict)
    else:
        target = _target(t)
    if type(target) in (Certified, MenuRegret, DirectRegret) and b.closed_menu:
        from .static_run import _bind_table

        b = _bind_table(b)
    return Task(b, target, hyp, library, language, obj.get("protect")), work


def sample():
    """A small standalone example that requests no private or actual answers."""
    return {
        "schema": "finite-v1",
        "domain": {"identity": "demo-v1", "op": "filter", "items": [["A"], ["B"]]},
        "reference": {"tier": 0, "protocol": "toy-v1", "threshold": "1/2", "tie_positive": True},
        "query": {
            "k": 1,
            "coverage": [{"kind": "direct", "need": 1}],
            "min_tier": 0,
            "min_score": 1,
            "tp": 1,
            "fp": 1,
            "fn": 0,
            "monitor": ["view"],
            "budget": {
                "caps": {"part": 1, "exec": 3, "tune": 0, "audit": 0},
                "units": ["credit"] * 4,
                "pools": [[["part", "exec"], 3]],
                "minimize": ["part", "exec"],
            },
        },
        "device": {
            "version": "sim-v1",
            "tiers": [0],
            "width": 1,
            "hard": True,
            "availability": {"default": "AVAILABLE"},
            "rates": {"S0.0": [2], "view": [1]},
            "extra": [{"key": "view", "kind": "view", "ids": [0, 1]}],
        },
        "hypotheses": {
            "source": {
                "name": "opposed",
                "version": "v1",
                "scope": "demo-v1",
                "unit": "query",
                "basis": "synthetic",
                "kind": "declared",
            },
            "protocol": "toy-v1",
            "version": "sim-v1",
            "complete": True,
            "rows": [
                {
                    "mass": ["1/2"],
                    "truth": [1, 0],
                    "reads": {"view": [0], "S0.0.0": [1], "S0.0.1": [0]},
                },
                {
                    "mass": ["1/2"],
                    "truth": [0, 1],
                    "reads": {"view": [1], "S0.0.0": [0], "S0.0.1": [1]},
                },
            ],
        },
        "target": {
            "priorities": ["utility", "cost"],
            "risk": "weighted",
            "prior": [1],
            "randomize": False,
        },
        "library": {"orders": [["reverse", [1, 0]]]},
        "work": {"states": 128, "offers": 512, "templates": 32},
    }


def pinned_sample():
    """One explicitly registered paid probe and two fixed public scan orders."""
    doc = sample()
    doc["work"]["states"] = 0
    doc["library"]["pinned"] = [
        {
            "name": "view-then-pin",
            "key": "view",
            "cases": [[[0], "input", 0], [[1], "reverse", 0]],
            "failure": ["input", 0],
            "otherwise": ["reverse", 0],
        }
    ]
    return doc


def conflict_sample():
    """Three alternative laws have incompatible winning first requests at a pool of two."""
    doc = sample()
    doc["domain"].update(identity="three-v1", items=[["A"], ["B"], ["C"]])
    doc["hypotheses"]["source"].update(scope="three-v1", name="three-possible-directions")
    doc["device"]["extra"][0]["ids"] = [0, 1, 2]
    doc["query"]["budget"]["pools"][0][1] = 2
    doc["library"] = {"generate": False}
    doc["target"] = {"priorities": ["utility", "cost"], "risk": "common", "randomize": False}
    rows = []
    for i in range(3):
        hit = [int(i == j) for j in range(3)]
        reads = {f"S0.0.{j}": [bit] for j, bit in enumerate(hit)}
        rows.append({"mass": hit, "truth": hit.copy(), "reads": dict(reads, view=[i])})
    doc["hypotheses"]["rows"] = rows
    return doc


def mixed_sample():
    """A predicate-specific score with no informational guarantee can change a batch fee."""
    doc = sample()
    doc["domain"]["identity"] = "width-two/v1"
    doc.pop("library")
    doc.pop("hypotheses")
    doc["query"].update(coverage=[], min_score="1/2", monitor=[])
    doc["device"].update(
        width=2,
        rates={"S0.0": [4, 2], "panel": [1, 1]},
        extra=[{"key": "panel", "kind": "S4", "ids": [0, 1]}],
    )
    doc["target"] = {
        "risk": "menu-regret",
        "fixed_outcomes": True,
        "binary_family": True,
        "randomize": True,
    }
    return doc
