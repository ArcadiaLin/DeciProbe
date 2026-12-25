"""Lock-time projection. No Parquet prediction or evaluation columns here."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pyarrow.parquet as pq

from system.physical.menu import Groups, Menu
from system.physical.prefix_cost import prices_ns

from .data import inventory, ordered, surface
from .protocol import ROOT, SEEDS, TIERS


@dataclass(frozen=True)
class Public:
    info: dict
    menu: Menu
    basis: tuple[int, ...]


def public(task: str, *, reductions: bool):
    def project(table, columns, **where):
        filters = {"task": task, "split": "test", **where}
        return pq.read_table(
            ROOT / "tables" / (table + ".parquet"),
            columns=columns,
            filters=[(k, "=", v) for k, v in filters.items()],
            use_threads=False,
        )

    info = next(i for i in inventory() if (i["task"], i["split"]) == (task, "test"))
    cols = [
        "candidate_id",
        "cid",
        "bm25",
        "source_candidate_key",
        "shared_group",
        *(f"random_rank_{s}" for s in SEEDS),
    ]
    c = project("candidates", cols).sort_by([("candidate_id", "ascending")])
    keys = tuple(c["candidate_id"].to_pylist())
    ids = tuple(c["cid"].to_pylist())
    if len(set(ids)) != len(keys) or len(keys) != int(info["candidates"]):
        raise ValueError("public key mismatch")
    entities = ()
    if info["op"] == "join":
        if task in ("movie_same", "movie_opposite"):
            entities = tuple(
                tuple(sorted(key.split("::"))) for key in c["source_candidate_key"].to_pylist()
            )
        else:
            entities = tuple((str(u),) for u in c["shared_group"].to_pylist())
    ranks = {s: c[f"random_rank_{s}"].to_numpy() for s in SEEDS}
    tariff = surface()
    costs = {}
    for t, name in enumerate(TIERS):
        d = ordered(project("s0", ["cid", "prompt_tokens"], tier=name), "cid", ids)
        costs[t] = prices_ns(tariff, name, "S0", d["prompt_tokens"].to_numpy())
    groups = None
    layout = None
    if reductions:
        g = project(
            "groups",
            ["gid", "members", "requested_k"],
            scheme="single",
            has_observation=True,
            requires_bge=False,
        )
        layout = g["requested_k"].to_numpy()
        gi = tuple(g["gid"].to_pylist())
        index = {cid: i for i, cid in enumerate(ids)}
        members = tuple(tuple(index[cid] for cid in entry) for entry in g["members"].to_pylist())
        tariffs = {}
        for t, name in enumerate(TIERS):
            r = ordered(
                project("reductions", ["gid", "s1_tokens", "s2_tokens"], tier=name), "gid", gi
            )
            for k in ("S1", "S2"):
                tariffs[t, k] = prices_ns(tariff, name, k, r[k.lower() + "_tokens"].to_numpy())
        groups = Groups(members, gi, tariffs)
    m = Menu(keys, c["bm25"].to_numpy(), ranks, TIERS, costs, groups, entities)
    return Public(info, m, tuple(int(costs[t][:, 31].sum()) for t in range(4))), layout


def menu_digest(menu, layout):
    """Bind independent lock and execution projections, including group order."""
    h = sha256()

    def add(items):
        b = repr(items).encode()
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)

    def array(a):
        add((a.shape, a.dtype.str))
        h.update(np.ascontiguousarray(a))

    add((menu.keys, menu.entities, menu.tier_names))
    array(menu.lexical)
    for s, a in sorted(menu.ranks.items()):
        add(s)
        array(a)
    for t, a in sorted(menu.costs.items()):
        add(t)
        array(a)
    if g := menu.groups:
        add((g.ids, g.members))
        array(layout)
        for k, a in sorted(g.costs.items()):
            add(k)
            array(a)
    return h.hexdigest()
