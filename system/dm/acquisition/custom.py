"""New, label-free D2 workloads. Inputs are ordered JSONL, one candidate per row."""

import json
import re
from collections import defaultdict
from pathlib import Path

from .common import PROTOCOL, ST, P, Request, digest, file_hash

WITNESS_VERSIONS = ("original", "scoped")
SCOPED_S2_QUESTION = (
    "{scope} Evaluate each item separately, strictly from the given fields. "
    "Condition: {condition}\n"
    "Count only the listed items that satisfy the condition. There may be no matches "
    "in this group. Distinguish no matches, exactly one match (identify its item number), "
    "and two or more matches.\n"
    "[E] {evidence}\n"
    "[U] {missing}"
)


def scoped_s2_template_hash() -> str:
    """Versioned template hash for scoped S2 witness prompts (preserves original E17 hash)."""
    return digest(
        [
            ST.structure_template_hash("S2_count_witness"),
            "witness_version:scoped",
            SCOPED_S2_QUESTION,
        ]
    )


def build_scoped_count_witness_item(task_meta, shared_inputs, member_inputs):
    """S2 count-witness builder under witness_version='scoped' (workload-instructions.yaml)."""
    if len(member_inputs) < 2:
        raise ValueError("S2 requires at least 2 members")
    cond = P.format_condition(str(task_meta["op"]), str(task_meta["predicate"]))
    state = ST._group_state(task_meta, shared_inputs, member_inputs)
    n = len(member_inputs)
    shared_alias, _ = ST.resolve_sides(task_meta)
    scope = (
        f"Items 1..{n} are each paired with the shared record above."
        if shared_alias is not None
        else f"Items 1..{n} are independent records."
    )
    question = SCOPED_S2_QUESTION.format(
        scope=scope,
        condition=cond,
        evidence=ST._E_RULE,
        missing=ST._U_RULE,
    )
    return state, question, ST.build_count_witness_options(n)


def _validate_task_spec(spec: dict) -> dict:
    if spec["op"] not in ("filter", "join") or len(spec["bindings"]) != (
        1 if spec["op"] == "filter" else 2
    ):
        raise ValueError("expected filter or two-table join bindings")
    if "shared_alias" in spec and (
        spec["op"] != "join" or spec["shared_alias"] not in spec["bindings"]
    ):
        raise ValueError("invalid shared_alias for bindings")
    for binding in spec["bindings"].values():
        if any(
            re.search(r"(^|_)(label|truth|verdict|target|y)($|_)", f, re.IGNORECASE)
            for f in binding["fields"]
        ):
            raise ValueError("forbidden input field")
    wver = spec.get("witness_version", "original")
    if wver not in WITNESS_VERSIONS:
        raise ValueError(f"unsupported witness_version {wver!r}")
    return spec


class Custom:
    def __init__(self, config):
        if "tasks" in config:
            if "task_id" in config:
                raise ValueError("custom config cannot mix task_id and tasks")
            raw_tasks = config["tasks"]
            entries = (
                [
                    dict(v, task_id=k) if "task_id" not in v else dict(v)
                    for k, v in raw_tasks.items()
                ]
                if isinstance(raw_tasks, dict)
                else [dict(v) for v in raw_tasks]
            )
            if not entries:
                raise ValueError("custom multi-task config requires at least one task")
            default_wver = config.get("witness_version", "original")
            self.tasks = {}
            wvers = set()
            file_hashes = {}
            for entry in entries:
                tid = entry["task_id"]
                if tid in self.tasks:
                    raise ValueError(f"duplicate custom task_id {tid!r}")
                entry.setdefault("witness_version", default_wver)
                _validate_task_spec(entry)
                wvers.add(entry.get("witness_version", "original"))
                p = Path(entry["path"])
                fh = file_hash(p)
                if fh != entry["sha256"]:
                    raise ValueError(f"custom data digest mismatch for {tid}")
                file_hashes[tid] = fh
                self.tasks[tid] = entry
            if len(wvers) != 1:
                raise ValueError("all tasks in one custom snapshot must share witness_version")
            self.witness_version = next(iter(wvers))
            self.spec = config
            self.path = None
            self.identity = digest([config, file_hashes])
        else:
            _validate_task_spec(config)
            self.witness_version = config.get("witness_version", "original")
            self.spec = config
            self.tasks = {config["task_id"]: config}
            self.path = Path(config["path"])
            self.identity = digest([config, file_hash(self.path)])

    def history(self, *args):
        return {}

    def requests(self, task, kinds, sizes):
        meta = self.tasks[task]
        path = Path(meta["path"])
        if (
            meta["op"] == "join"
            and {"S1", "S2"} & set(kinds)
            and meta.get("shared_alias") not in meta["bindings"]
        ):
            raise ValueError("join grouping requires shared_alias in bindings")
        if file_hash(path) != meta["sha256"]:
            raise ValueError("custom data digest mismatch")
        wver = meta.get("witness_version", self.witness_version)
        s2_render = (
            build_scoped_count_witness_item if wver == "scoped" else ST.build_count_witness_item
        )
        groups = defaultdict(list)
        bucket_order = []
        seen_buckets = set()
        shared_by_id = {}
        atoms = {}
        affected = defaultdict(list)
        allowed_keys = {"id", "split", "inputs", "bucket", "buckets", "shared_id", "scores"}
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.keys() - allowed_keys:
                    raise ValueError("expected projected inputs only")
                if "bucket" in row and "buckets" in row:
                    raise ValueError("row cannot specify both bucket and buckets")
                cid, split, inputs = row["id"], row["split"], row["inputs"]
                if set(inputs) != set(meta["bindings"]) or any(
                    set(record) != set(meta["bindings"][alias]["fields"])
                    for alias, record in inputs.items()
                ):
                    raise ValueError("input does not match bindings")
                if "shared_id" in row:
                    if meta["op"] != "join":
                        raise ValueError("shared_id is only valid for join workloads")
                    sid_raw = row["shared_id"]
                    if not isinstance(sid_raw, str) or not sid_raw.strip():
                        raise ValueError("shared_id must be a non-empty string")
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
                    if shared:
                        inp_digest = digest(inputs[shared])
                        if "shared_id" in row:
                            sid_key = (split, row["shared_id"])
                            prev = shared_by_id.setdefault(sid_key, inp_digest)
                            if prev != inp_digest:
                                raise ValueError(
                                    f"conflicting shared inputs for shared_id={row['shared_id']!r}"
                                )
                            shared_key = f"id:{row['shared_id']}"
                        else:
                            shared_key = inp_digest
                    else:
                        shared_key = ""
                    if "buckets" in row:
                        raw_bks = row["buckets"]
                        if (
                            not isinstance(raw_bks, list)
                            or not raw_bks
                            or any(not isinstance(b, str) or not b for b in raw_bks)
                            or len(set(raw_bks)) != len(raw_bks)
                        ):
                            raise ValueError("buckets must be a non-empty list of unique strings")
                        bks = raw_bks
                    else:
                        bks = [str(row.get("bucket", ""))]
                    for b_id in bks:
                        gkey = (split, b_id, shared_key)
                        if gkey not in seen_buckets:
                            seen_buckets.add(gkey)
                            bucket_order.append(gkey)
                        groups[gkey].append((cid, inputs))
        for key, (split, prompt) in atoms.items():
            yield Request(task, split, "S4", key, tuple(affected[key]), prompt)
        tm = meta | {"_shared_alias": meta.get("shared_alias")}
        shared, member = ST.resolve_sides(tm)
        for gkey in bucket_order:
            split, bucket, _ = gkey
            rows = groups[gkey]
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
                        ("S2", s2_render),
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
