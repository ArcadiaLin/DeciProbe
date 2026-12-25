"""Opt-in, one anonymous ticket in an immutable Main4 calibration projection.

Metadata-only unless --settle is supplied. No other workload, split, group,
tier, row key set or score column can be selected from this entry point.
"""

import argparse
import importlib.util
import json
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

from engine.guards import protect
from engine.plans import fixed
from engine.portable import MEMBERS, READ, TIERS, UNITS, Arrow, Group, Session
from engine.reference import pack, prices, universal
from physical import Bill, Budget, Missing, Query

TASK = "biodex_reaction"
SNAPSHOT = "89161660caed0c911d601bfb528ab0c7581c42d3c3561c421708d1da6315ad79"
SURFACE_CODE = "7b583b46dfe09455172e361e15b1614649219854ca1f5d64410dde4d8874e019"
SURFACE_DATA = "f677ed8cf9dad350343871bf694648f2f1c8bd96ea7e73ab099eeb4b43928479"
ROOT = Path(__file__).resolve().parents[4] / "runs/main4/portable-a-v1/bundle"
TIER = "tdec_9b"
CAL_CAP_NS = 662_072_137  # fixed from public four-wide prices before any payment


def require(condition):
    if not condition:
        raise ValueError("unexpected snapshot, request scope, cost or paid result")


def surface_at(root):
    info = json.loads((root / "metadata/versions.json").read_text())
    require(info["snapshot"] == SNAPSHOT and tuple(info["tiers"]) == TIERS)
    require(
        info["reference"]
        == {"tier": TIER, "threshold": 0.5, "tie_rule": "ge", "protocol": "D2_famB_g5"}
    )
    path = root / "hardware_cost.py"
    require(sha256(path.read_bytes()).hexdigest() == SURFACE_CODE)
    require(
        sha256((root / "metadata/surface/surface.json").read_bytes()).hexdigest() == SURFACE_DATA
    )
    spec = importlib.util.spec_from_file_location("frozen_surface_for_t99", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.HardwareCostSurface.load(root / "metadata/surface")


def local(root, settle=False):
    surface = surface_at(root)
    arrow = Arrow(root)
    (row,) = arrow("groups", TASK, (0,), MEMBERS, None)
    cids = tuple(row["members"])
    require(len(cids) == 4 and row["requested_k"] == 4 and row["has_observation"])
    groups = tuple(Group(0, cids, 4, row["bucket_id"], TIER, k) for k in ("S1", "S2"))
    reads = []
    permitted = False

    def reader(table, task, ids, fields, tier, **options):
        require(task == TASK and tier in (None, TIER) and not options)
        require(ids == (cids if table in ("s0", "candidates") else (0,)))
        require(table in ("s0", "candidates", "groups", "reductions"))
        if set(READ.values()).intersection(fields):
            require(permitted and not reads and table == "s0" and fields == ("prob_true",))
            reads.append(len(ids))
        return arrow(table, task, ids, fields, tier)

    query = Query(Budget(Bill(exec=CAL_CAP_NS), units=UNITS), 1, min_tier=3, min_score=F(1, 2))
    for mode in ("static", "wave"):
        s = Session(
            reader,
            surface,
            snapshot=SNAPSHOT,
            task=TASK,
            split="cal",
            op="join",
            cids=cids,
            tiers=(TIER,),
            query=query,
            width=4,
            mode=mode,
            groups=groups,
            certified_s0=False,
        )
        f = s.board.frame()
        table = prices(s.board, certified=True)
        work = pack(table, checks=None)
        require(work.lower == work.upper)
        direct = sum(row[0] for row in table.prices)
        fees = [s.board.price(f.state, (f.spec[g.key],))[0] for g in groups]
        print(
            mode,
            "best direct",
            work.upper,
            "split lower",
            work.alternative,
            "singles",
            direct,
            "S1 S2",
            *fees,
        )
        if mode == "static":
            require(work.upper == 651_261_657)
            continue
        require(work.upper == CAL_CAP_NS < work.alternative)
        try:
            universal(s.board, table)
        except Missing as error:
            require("success guarantee" in str(error))
        else:
            raise AssertionError("pre-dispatch availability was not certified")
    require(not reads and work.schedule == (tuple(range(4)),))
    print("preflight score reads", len(reads), "S0 success B2")
    if not settle:
        return
    # No ex ante quality guarantee. Select the quoted one-wave plan and check the
    # realized reference projection only after all four paid observations arrive.
    plan = fixed(3, work.schedule[0])
    first = plan(f)
    require(protect(s.board, f, first.wave).first == Bill(exec=CAL_CAP_NS))
    permitted = True
    out = s.run(plan)
    require(reads == [4] and out.status == "FROZEN" and len(out.records) == 1)
    rec = out.records[0]
    require(out.spent == rec.first == Bill(exec=CAL_CAP_NS) and not out.overspent)
    require(rec.ticket.wave == first.wave and len(rec.ticket.requests) == 4)
    require(len(out.final.known) == 4 and not out.unresolved)
    valid = set()
    for i, r in enumerate(rec.ticket.requests):
        require(r.ids == (i,) and r.kind == "S0" and r.tier == 3)
        (raw,) = rec.receipt.feedback.reads[i]
        if raw >= F(1, 2):
            valid.add(i)
    answer = out.final.returned
    require(set(answer) <= valid and len(answer) == min(1, len(valid)))
    print(
        "cal waves",
        len(out.records),
        "paid S0",
        sum(reads),
        "paid S1/S2 0",
        "settled",
        out.spent.exec,
        "known",
        len(out.final.known),
        "reference rule OK",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--settle", action="store_true")
    args = parser.parse_args()
    local(args.bundle, args.settle)
