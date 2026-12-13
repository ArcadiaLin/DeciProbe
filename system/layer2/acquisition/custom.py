"""New, label-free D2 workloads. Inputs are ordered JSONL, one candidate per row."""

import json
import re
from collections import defaultdict
from pathlib import Path

from .common import PROTOCOL, ST, P, Request, digest, file_hash


class Custom:
    def __init__(self, config):
        if config["op"] not in ("filter", "join") or len(config["bindings"]) != (
            1 if config["op"] == "filter" else 2
        ):
            raise ValueError("expected filter or two-table join bindings")
        if "shared_alias" in config and (
            config["op"] != "join" or config["shared_alias"] not in config["bindings"]
        ):
            raise ValueError("invalid shared_alias for bindings")
        for binding in config["bindings"].values():
            if any(
                re.search(r"(^|_)(label|truth|verdict|target|y)($|_)", f, re.IGNORECASE)
                for f in binding["fields"]
            ):
                raise ValueError("forbidden input field")
        self.spec = config
        self.tasks = {config["task_id"]: config}
        self.path = Path(config["path"])
        self.identity = digest([config, file_hash(self.path)])

    def history(self, *args):
        return {}

    def requests(self, task, kinds, sizes):
        meta = self.spec
        if (
            meta["op"] == "join"
            and {"S1", "S2"} & set(kinds)
            and meta.get("shared_alias") not in meta["bindings"]
        ):
            raise ValueError("join grouping requires shared_alias in bindings")
        if file_hash(self.path) != meta["sha256"]:
            raise ValueError("custom data digest mismatch")
        groups = defaultdict(list)
        atoms = {}
        affected = defaultdict(list)
        with self.path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.keys() - {"id", "split", "inputs", "bucket", "scores"}:
                    raise ValueError("expected projected inputs only")
                cid, split, inputs = row["id"], row["split"], row["inputs"]
                if set(inputs) != set(meta["bindings"]) or any(
                    set(record) != set(meta["bindings"][alias]["fields"])
                    for alias, record in inputs.items()
                ):
                    raise ValueError("input does not match bindings")
                keys = []
                if "S4" in kinds:
                    for state in row["scores"]:
                        if not isinstance(state, str):
                            raise TypeError("score input must be a string")
                        prompt = (
                            state,
                            meta["rubric"],
                            {str(j): s for j, s in enumerate(meta["levels"])},
                        )
                        key = P.sha256_text(P.render_new256_user_content(*prompt))
                        if key in atoms and atoms[key][0] != split:
                            raise ValueError("entity crosses splits")
                        atoms[key] = (split, prompt)
                        keys.append(key)
                        if cid not in affected[key]:
                            affected[key].append(cid)
                    if not 1 <= len(keys) <= 2 or len(meta["levels"]) != 5:
                        raise ValueError("expected one or two five-level scores")
                yield Request(
                    task,
                    split,
                    "S0",
                    cid,
                    (cid,),
                    P.build_tdecision_item(PROTOCOL, meta, inputs),
                    entities=tuple(keys),
                )
                if {"S1", "S2"} & set(kinds):
                    shared = meta.get("shared_alias")
                    group = (
                        split,
                        str(row.get("bucket", "")),
                        digest(inputs[shared]) if shared else "",
                    )
                    groups[group].append((cid, inputs))
        for key, (split, prompt) in atoms.items():
            yield Request(task, split, "S4", key, tuple(affected[key]), prompt)
        for (split, bucket, _), rows in groups.items():
            tm = meta | {"_shared_alias": meta.get("shared_alias")}
            shared, member = ST.resolve_sides(tm)
            for k in sizes:
                for i in range(0, len(rows), k):
                    chunk = rows[i : i + k]
                    ids = tuple(cid for cid, _ in chunk)
                    gid = digest([task, split, bucket, k, ids])
                    args = (
                        tm,
                        chunk[0][1][shared] if shared else None,
                        [r[member] for _, r in chunk],
                    )
                    for kind, render in [
                        ("S1", ST.build_group_existence_item),
                        ("S2", ST.build_count_witness_item),
                    ]:
                        if kind in kinds:
                            yield Request(
                                task,
                                split,
                                kind,
                                gid,
                                ids,
                                render(*args) if len(ids) > 1 else (),
                                k,
                                bucket,
                            )
