"""Lossless storage of audited CPU trajectories against the immutable snapshot.

Only the offline writer/reader can resolve indexed actions. Nothing in the
optimizer calls this module. Hash the entire original JSON before packing, so
a changed request, probability, result order or dependency can't go unnoticed.
"""

from __future__ import annotations

import json
import os

import pyarrow as pa

from system.layer2.acquisition.common import canonical, digest, file_hash
from system.layer2.acquisition.snapshot import Snapshot

FORMAT = "main4-trace-v1"
COORDS = ("closed", "returned_added", "returned_removed")
ZSTD = pa.Codec("zstd", compression_level=5)


def columns(rows):
    """Transpose dense equal-schema records, keeping every field."""
    if not rows:
        return {}
    names = rows[0].keys()
    if any(row.keys() != names for row in rows):
        raise ValueError("inconsistent column layout")
    return {name: [row[name] for row in rows] for name in names}


def records(cols):
    return [dict(zip(cols, row, strict=True)) for row in zip(*cols.values(), strict=True)]


class TraceIndex:
    def __init__(self, bundle):
        self.version = dict(bundle.provenance)["snapshot"]
        self.ids = [c.candidate_id for c in bundle.candidates]
        self.positions = {c: i for i, c in enumerate(self.ids)}
        self.actions = bundle.actions
        self.indices = {a.key: i for i, a in enumerate(bundle.actions)}
        self.probs = {o.key: o.probabilities for o in bundle.observations if not o.invalid}

    def encode(self, doc):
        if (
            doc["provenance"]["snapshot"] != self.version
            or doc["decisions"].keys() != self.positions.keys()
        ):
            raise ValueError("snapshot does not match trajectory")
        requests, results, updates, waves, decisions = [], [], [], [], []
        deps = {}
        last_p = {}
        for src in doc["waves"]:
            wave = src.copy()
            waves.append(wave)
            for name in COORDS:
                if name in wave:
                    wave[name] = [self.positions[c] for c in src[name]]
            if "requests" not in wave:
                continue
            wave["requests"] = len(src["requests"])
            for key in ("results", "updates"):
                del wave[key]
            direct = iter(src["updates"])
            for rq, res in zip(src["requests"], src["results"], strict=True):
                ix = self.indices[rq["key"]]
                a = self.actions[ix]
                if (res["key"], rq["kind"], rq["tier"], tuple(rq["members"])) != (
                    a.key,
                    a.kind,
                    a.tier,
                    a.members,
                ):
                    raise ValueError("request mismatch")
                small = rq.copy()
                for key in ("kind", "tier", "members"):
                    del small[key]
                small["key"] = ix
                if (
                    small["reason"].startswith("obligation:")
                    and small["reason"][11:] in self.indices
                ):
                    small["reason"] = self.indices[small["reason"][11:]]
                requests.append(small)
                value = res.copy()
                del value["key"]
                if value["charge"] == rq["predicted"]:
                    value["charge"] = "="
                probs = self.probs.get(a.key)
                if probs and a.kind in ("S0", "S1") and res["q"] == probs[1]:
                    value["q"] = "="
                if probs and res["probs"] and tuple(res["probs"]) == probs:
                    value["probs"] = "="
                results.append(value)
                if a.kind == "S0":
                    cid = a.members[0]
                    update = next(direct).copy()
                    if (
                        update.pop("key"),
                        update.pop("cid"),
                        update.pop("tier"),
                        update.pop("purpose"),
                    ) != (a.key, cid, a.tier, rq["purpose"]):
                        raise ValueError("update mismatch")
                    if res["valid"]:
                        deps.setdefault(cid, []).append(a.key)
                    last_p[cid] = update["p_after"]
                    updates.append(update)
            if next(direct, None) is not None:
                raise ValueError("unexpected extra update")
        for c in self.ids:
            d = doc["decisions"][c].copy()
            if d.pop("cid") != c:
                raise ValueError("invalid decision ID")
            if d["deps"] == deps.get(c, []):
                d["deps"] = "="
            if d["p"] == last_p.get(c):
                d["p"] = "="
            if d["best"] is not None:
                for k in deps.get(c, []):
                    if (
                        self.actions[self.indices[k]].tier == d["best"]
                        and d["q"] == self.probs[k][1]
                    ):
                        d["q"] = "="
                        break
            d["closed_by"] = [self.indices.get(k, k) for k in d["closed_by"]]
            decisions.append(d)
        return {
            "format": FORMAT,
            "original": digest(doc),
            "doc": {
                **doc,
                "waves": waves,
                "decisions": columns(decisions),
                "returned": [self.positions[c] for c in doc["returned"]],
            },
            "requests": columns(requests),
            "results": columns(results),
            "updates": columns(updates),
        }

    def decode(self, packed):
        doc = packed["doc"]
        if doc["provenance"]["snapshot"] != self.version:
            raise ValueError("wrong trajectory snapshot")
        pairs = zip(records(packed["requests"]), records(packed["results"]), strict=True)
        updates = iter(records(packed["updates"]))
        deps = {}
        last_p = {}
        for w in doc["waves"]:
            for name in COORDS:
                if name in w:
                    w[name] = [self.ids[i] for i in w[name]]
            if "requests" not in w:
                continue
            n = w["requests"]
            w.update(requests=[], results=[], updates=[])
            for _ in range(n):
                rq, res = next(pairs)
                a = self.actions[rq["key"]]
                rq.update(key=a.key, kind=a.kind, tier=a.tier, members=list(a.members))
                if isinstance(rq["reason"], int):
                    rq["reason"] = "obligation:" + self.actions[rq["reason"]].key
                res["key"] = a.key
                if res["charge"] == "=":
                    res["charge"] = rq["predicted"]
                if res["q"] == "=":
                    res["q"] = self.probs[a.key][1]
                if res["probs"] == "=":
                    res["probs"] = list(self.probs[a.key])
                w["requests"].append(rq)
                w["results"].append(res)
                if a.kind == "S0":
                    c = a.members[0]
                    update = next(updates)
                    update.update(key=a.key, cid=c, tier=a.tier, purpose=rq["purpose"])
                    w["updates"].append(update)
                    if res["valid"]:
                        deps.setdefault(c, []).append(a.key)
                    last_p[c] = update["p_after"]
        if next(pairs, None) is not None or next(updates, None) is not None:
            raise ValueError("trailing request or update")
        doc["decisions"] = dict(zip(self.ids, records(doc["decisions"]), strict=True))
        for c, d in doc["decisions"].items():
            d["cid"] = c
            if d["deps"] == "=":
                d["deps"] = deps.get(c, [])
            if d["p"] == "=":
                d["p"] = last_p.get(c)
            if d["q"] == "=":
                k = next(k for k in deps[c] if self.actions[self.indices[k]].tier == d["best"])
                d["q"] = self.probs[k][1]
            d["closed_by"] = [
                self.actions[i].key if isinstance(i, int) else i for i in d["closed_by"]
            ]
        doc["returned"] = [self.ids[i] for i in doc["returned"]]
        if digest(doc) != packed["original"]:
            raise ValueError("lossless trajectory check failed")
        return doc


def trace_write(path, doc, index=None):
    if index is None:
        record = doc
    else:
        try:
            record = index.encode(doc)
        except (KeyError, IndexError, ValueError, StopIteration):
            # Unexpected trace shapes and failed audits stay inspectable.
            record = doc
    raw = canonical(record).encode()
    blob = ZSTD.compress(raw, asbytes=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(len(raw).to_bytes(8, "big") + blob)
    tmp.replace(path)
    return file_hash(path)


def trace_read(path, index=None):
    data = path.read_bytes()
    packed = json.loads(ZSTD.decompress(data[8:], int.from_bytes(data[:8], "big"), asbytes=True))
    if packed.get("format") != FORMAT:
        return packed
    if index is None:
        p = packed["doc"]["provenance"]
        snap = Snapshot(p["snapshot_dir"])
        if snap.version != p["snapshot"]:
            raise ValueError("trajectory snapshot changed")
        index = TraceIndex(snap.bundle(p["task"], p["split"]))
    return index.decode(packed)
