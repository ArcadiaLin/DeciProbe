"""Host-side acquisition adapter. No engine module imports this package.

Local indexes are sorted by candidate ID and joined to tables by (task, split,
cid) or (task, split, gid, tier). Public views never carry raw readouts.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from system.physical.hardware_cost import HardwareCostSurface
from system.physical.menu import Groups, Mapping, Menu
from system.physical.prefix_cost import prices_ns

from .protocol import INVENTORY, PRICING, PROTOCOL, ROOT, SEEDS, SNAPSHOT, SURFACE, TIERS


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def inventory():
    return list(csv.DictReader((ROOT / "tables/tasks.csv").read_text().splitlines()))


def verify_inputs():
    if sha(ROOT / "SHA256SUMS") != INVENTORY:
        raise ValueError("unexpected bundle")
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, filename = row.split("  ", 1)
        if filename.startswith(("tables/", "metadata/")) and sha(ROOT / filename) != expected:
            raise ValueError(f"modified input {filename}")
    version = json.loads((ROOT / "metadata/versions.json").read_text())
    matrix = list(csv.DictReader(Path("docs/designs/workload-matrix.csv").read_text().splitlines()))
    tasks = {m["id"] for m in matrix}
    if (
        version["snapshot"] != SNAPSHOT
        or tuple(version["tiers"]) != TIERS
        or version["reference"] != asdict(PROTOCOL)
        or tuple(version["execution_seeds"]) != SEEDS
        or set(version["tasks"]) != tasks
        or len(tasks) != 27
        or len(inventory()) != 54
        or {(x["task"], x["split"]) for x in inventory()}
        != {(t, s) for t in tasks for s in ("cal", "test")}
    ):
        raise ValueError("different split, model, label or protocol")
    surface()
    return version


def surface():
    tariff = HardwareCostSurface.load(SURFACE)
    if tariff.version != PRICING:
        raise ValueError("wrong hardware surface")
    return tariff


def read(name, task, split, **conditions):
    if split not in ("cal", "test"):
        raise ValueError("outside development inputs")
    where = {"task": task, "split": split, **conditions}
    return pq.read_table(
        ROOT / "tables" / f"{name}.parquet",
        filters=[(k, "=", v) for k, v in where.items()],
        use_threads=False,
    )


def ordered(table, id_name, keys):
    ids = table[id_name].to_pylist()
    lookup = {cid: i for i, cid in enumerate(ids)}
    if len(lookup) != len(ids) or not set(keys) <= lookup.keys():
        raise ValueError(f"missing or duplicate {id_name}")
    return table.take([lookup[k] for k in keys])


def catalog(task):
    raw = json.loads((ROOT / "metadata/catalog" / f"{task}.json").read_text())
    if (
        raw["task"] != task
        or raw["sources"] != [f"{SNAPSHOT[:12]}:{task}:cal"]
        or raw["reference"] != asdict(PROTOCOL)
        or tuple(raw["tiers"]) != TIERS
        or raw["gates"] != {"theta0": 0.9, "theta1": 0.95, "theta_open": 0.5}
    ):
        raise ValueError("unexpected catalog")
    return Mapping(3, {i: tuple(raw["platt"][t]) for i, t in enumerate(TIERS) if i != 3})


@dataclass
class Receipts:
    s0: dict
    groups: dict

    def __call__(self, tier, kind, indices):
        if kind == "S0":
            return self.s0[tier][indices]
        data = self.groups[tier, kind]
        return tuple(data[i] for i in indices)


@dataclass
class Dataset:
    info: dict
    cids: tuple[int, ...]
    menu: Menu
    backend: Receipts
    basis: tuple[int, ...]


def load(task, split, *, reductions=False):
    info = next(r for r in inventory() if (r["task"], r["split"]) == (task, split))
    tariff = surface()
    c = read("candidates", task, split).sort_by([("candidate_id", "ascending")])
    cids = tuple(c["cid"].to_pylist())
    n = len(cids)
    if n != int(info["candidates"]) or len(set(cids)) != n:
        raise ValueError("inconsistent candidate counts")
    ranks = {s: c[f"random_rank_{s}"].to_numpy() for s in SEEDS}
    keys = tuple(c["candidate_id"].to_pylist())
    entities = ()
    if info["op"] == "join":
        if task in ("movie_same", "movie_opposite"):
            entities = tuple(
                tuple(sorted(key.split("::"))) for key in c["source_candidate_key"].to_pylist()
            )
            if any(len(ids) != 2 or ids[0] == ids[1] for ids in entities):
                raise ValueError("missing movie endpoints")
        else:
            if c["shared_group"].null_count:
                raise ValueError("missing shared entity")
            entities = tuple((str(u),) for u in c["shared_group"].to_pylist())
    costs, raw = {}, {}
    for i, t in enumerate(TIERS):
        pts = ordered(read("s0", task, split, tier=t), "cid", cids)
        costs[i] = prices_ns(tariff, t, "S0", pts["prompt_tokens"].to_numpy())
        raw[i] = pts["prob_true"].to_numpy()
    groups = None
    gated = {}
    if reductions:
        # Only single-partition native 4/8 groups. No BGE feature or suppressed
        # observations can enter a public menu. A singleton remains an S0 item.
        g = read("groups", task, split, scheme="single", has_observation=True, requires_bge=False)
        ids = tuple(g["gid"].to_pylist())
        index = {k: i for i, k in enumerate(cids)}
        members = tuple(tuple(index[cid] for cid in block) for block in g["members"].to_pylist())
        if not set(g["requested_k"].to_pylist()) <= {4, 8} or any(
            len(block) != size for block, size in zip(members, g["size"].to_pylist(), strict=True)
        ):
            raise ValueError("unsupported group layout")
        gc = {}
        for i, t in enumerate(TIERS):
            r = ordered(read("reductions", task, split, tier=t), "gid", ids)
            for kind in ("S1", "S2"):
                tokens = r[kind.lower() + "_tokens"].to_numpy()
                gc[i, kind] = prices_ns(tariff, t, kind, tokens)
            gated[i, "S1"] = r["p_group_positive"].to_numpy()
            gated[i, "S2"] = tuple(tuple(probs) for probs in r["choice_probs"].to_pylist())
            if any(len(p) != len(m) + 2 for p, m in zip(gated[i, "S2"], members, strict=True)):
                raise ValueError("missing original witness distribution")
        groups = Groups(members, ids, gc)
    menu = Menu(keys, c["bm25"].to_numpy(), ranks, TIERS, costs, groups, entities)
    for s in SEEDS:
        if not np.array_equal(
            c[f"bm25_rank_{s}"].to_numpy()[menu.order(s, "lexical")], np.arange(n)
        ):
            raise ValueError("changed lexical ties")
    return Dataset(
        info, cids, menu, Receipts(raw, gated), tuple(int(costs[i][:, 31].sum()) for i in range(4))
    )


def labels(data):
    """Evaluation only. Cal selection uses the frozen reference from its own split."""
    ref = (data.backend.s0[3] >= PROTOCOL.threshold).astype(np.int8)
    if data.info["split"] == "cal":
        return ref, None
    gold = ordered(read("eval_gold", data.info["task"], "test"), "cid", data.cids)
    if not np.array_equal(ref, gold["reference_9b"].to_numpy()) or gold["label"].null_count:
        raise ValueError("reference mismatch or incomplete evaluation coverage")
    return ref, gold["label"].to_numpy()
