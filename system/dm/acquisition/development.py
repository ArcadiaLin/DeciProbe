"""Read-only E16/E17 adapter. Only projected inputs and native observations leave storage."""

import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq

from system.dm.backends.loaders.e16_e17 import read_rates
from system.dm.render.identity import renderer_digest

from .common import KINDS, MODELS, PROTOCOL, ROOT, ST, P, Request, digest, distribution, file_hash

E16 = Path("e16-bucket-criteria/active_e02_semceb")
E17 = Path("e17-operator-structure")


def source_digest(root):
    # Bind historical observations to the exact input manifests and renderers.
    files = {}
    for base in (E16, E17):
        folder = root / base
        paths = [
            folder / "protocol.json",
            folder / "cost_ledger.jsonl",
            *(folder / "sample_manifest").rglob("*"),
        ]
        if base == E16:
            paths.extend(
                [folder / "bucket_definitions.json", *(folder / "features").glob("*.parquet")]
            )
        for tier in MODELS:
            paths.extend(
                p
                for p in (folder / "predictions" / tier).rglob("*.jsonl")
                if "S3_field_truncation" not in p.parts
            )
        for p in paths:
            if p.is_file():
                files[str(p.relative_to(root))] = file_hash(p)
    for p in [
        Path(ST.__file__),
        Path(P.__file__),
        ROOT / "system/dm/render/default.yaml",
    ]:
        files[p.name] = renderer_digest(p)
    return digest(files)


def _project(path, kind):
    # The historical JSON also contains offline evaluation fields. Discard them in Arrow.
    schema = {
        "prompt_tokens": pa.int64(),
        "cached_tokens": pa.int64(),
        "invalid": pa.bool_(),
        "label_mass": pa.float64(),
    }
    if kind != "S4":
        schema.update(dict.fromkeys(("tier", "model", "split", "task_id"), pa.string()))
    if kind == "S0":
        schema.update(
            dict.fromkeys(
                ("candidate_id", "protocol", "protocol_hash", "source_candidate_key"), pa.string()
            )
        )
        schema["prob_true"] = pa.float64()
    else:
        schema.update(structure_template_hash=pa.string(), overflow=pa.bool_())
        if kind == "S4":
            schema.update(entity_key=pa.string(), probs=pa.list_(pa.float64()))
        else:
            schema.update(
                dict.fromkeys(
                    ("group_key", "bucket_id", "structure", "base_protocol", "rendered_input_hash"),
                    pa.string(),
                )
            )
            schema.update(
                requested_k=pa.int64(),
                member_item_ids=pa.list_(pa.string()),
                option_keys=pa.list_(pa.string()),
                calls=pa.int64(),
            )
            if kind == "S1":
                schema["p_group_positive"] = pa.float64()
            else:
                schema["choice_probs"] = pa.list_(pa.float64())
    options = paj.ParseOptions(
        explicit_schema=pa.schema(schema), unexpected_field_behavior="ignore"
    )
    return paj.read_json(path, parse_options=options).to_pylist()


class Development:
    def __init__(self, root, lock):
        self.root = root
        self.e16 = root / E16
        self.e17 = root / E17
        if source_digest(root) != lock:
            raise ValueError("development data or renderer differs from frozen inventory")
        self.protocol = json.loads((self.e17 / "protocol.json").read_text())
        self.tasks = {
            t["id"]: t for t in json.loads((self.e16 / "sample_manifest/tasks.json").read_text())
        }
        self.rates = read_rates(self.e16 / "cost_ledger.jsonl", "task_segment")
        self.segments = read_rates(self.e17 / "cost_ledger.jsonl", "structure_segment")
        self.templates = self.protocol["structure_template_hashes"]
        if any(ST.structure_template_hash(s) != self.templates[s] for s in KINDS.values()):
            raise ValueError("changed structure template")
        self.identity = lock

    def requests(self, task, kinds, sizes):
        meta = self.tasks[task]
        filters = [("nested_slice", "in", ["100", "250"])] if task == "biodex_reaction" else None
        path = self.e16 / "sample_manifest" / meta["parquet_relpath"]
        if file_hash(path) != meta["parquet_sha256"]:
            raise ValueError(f"changed input {task}")
        data = pq.read_table(
            path,
            columns=["candidate_id", "inputs_json", "split", "source_candidate_key"],
            filters=filters,
        ).to_pylist()
        inputs = {r["candidate_id"]: json.loads(r["inputs_json"]) for r in data}
        self.sources = {r["candidate_id"]: r["source_candidate_key"] for r in data}
        if not inputs or len(inputs) != len(data):
            raise ValueError("invalid candidate domain")
        # S4 uses the independent entity split. Keep all S0 requests in the original E16 split.
        atoms = {}
        affected = defaultdict(list)
        pairs = {}
        items = self.e17 / "sample_manifest/items" / f"{task}__S4_score_1d.parquet"
        if "S4" in kinds and items.exists():
            for row in pq.read_table(items, columns=["candidate_id", "split"]).to_pylist():
                cid = row["candidate_id"]
                keys = []
                for prompt in ST.score_requests(meta, inputs[cid]):
                    key = P.sha256_text(P.render_new256_user_content(*prompt))
                    if key in atoms and atoms[key][0] != row["split"]:
                        raise ValueError("entity crosses splits")
                    atoms[key] = (row["split"], prompt)
                    keys.append(key)
                    if not affected[key] or affected[key][-1] != cid:
                        affected[key].append(cid)
                pairs[cid] = tuple(keys)
        for row in data:
            cid = row["candidate_id"]
            prompt = P.build_tdecision_item(PROTOCOL, meta, inputs[cid])
            yield Request(
                task, row["split"], "S0", cid, (cid,), prompt, entities=pairs.get(cid, ())
            )
        for key, (split, prompt) in atoms.items():
            yield Request(task, split, "S4", key, tuple(affected[key]), prompt)
        for k in sizes:
            path = self.e17 / "sample_manifest/groups" / f"{task}__k{k}.parquet"
            if not path.exists():
                continue
            columns = [
                "split",
                "member_candidate_ids",
                "shared_alias",
                "member_alias",
                "group_key",
                "bucket_id",
                "requested_k",
            ]
            for row in pq.read_table(path, columns=columns).to_pylist():
                members = tuple(row["member_candidate_ids"])
                shared = row["shared_alias"]
                args = (
                    meta | {"_shared_alias": shared},
                    inputs[members[0]][shared] if shared else None,
                    [inputs[x][row["member_alias"]] for x in members],
                )
                if k != row["requested_k"] or len(members) > k:
                    raise ValueError("inconsistent group size")
                for kind, render in [
                    ("S1", ST.build_group_existence_item),
                    ("S2", ST.build_count_witness_item),
                ]:
                    if kind in kinds:
                        yield Request(
                            task,
                            row["split"],
                            kind,
                            row["group_key"],
                            members,
                            render(*args) if len(members) > 1 else (),
                            k,
                            row["bucket_id"],
                        )

    def history(self, task, tier, kind, k):
        if kind == "S0":
            path = self.e16 / "predictions" / tier / f"{task}.jsonl"
            field = "candidate_id"
        else:
            folder = self.e17 / "predictions" / tier / KINDS[kind]
            path = (
                folder / "entities" / f"{task}.jsonl"
                if kind == "S4"
                else folder / f"{task}__k{k}.jsonl"
            )
            field = "entity_key" if kind == "S4" else "group_key"
        if not path.exists():
            return {}
        rows = _project(path, kind)
        indexed = {r[field]: r for r in rows}
        if len(rows) != len(indexed):
            raise ValueError(f"duplicate legacy key in {path}")
        return indexed

    def reuse(self, r, tier, row, rendered):
        kind = r.kind
        if kind != "S4" and (row["tier"], row["model"], row["task_id"], row["split"]) != (
            tier,
            "T-Decision-1-" + MODELS[tier],
            r.task,
            r.split,
        ):
            raise ValueError("wrong model or split")
        if row["cached_tokens"] != 0:
            raise ValueError("cached tokens in frozen run")
        if kind == "S0":
            if (
                row["protocol"] != PROTOCOL
                or row["protocol_hash"] != P.protocol_hash(PROTOCOL)[:16]
                or row["source_candidate_key"] != self.sources[r.identity]
            ):
                raise ValueError("wrong pointwise input")
            rate = self.rates[tier]
        else:
            if row["structure_template_hash"] != self.templates[KINDS[kind]]:
                raise ValueError("wrong template")
            if kind != "S4" and (
                row["structure"] != KINDS[kind]
                or row["base_protocol"] != PROTOCOL
                or tuple(row["member_item_ids"]) != r.members
                or row["bucket_id"] != r.bucket
                or row["requested_k"] != r.k
                or row["calls"] != int(not r.singleton)
                or row["option_keys"] != (list(r.prompt[2]) if r.prompt else [])
                or (row["rendered_input_hash"] or "") != rendered
            ):
                raise ValueError(f"changed group or input {r.identity}")
            rate = self.segments.get((tier, KINDS[kind], r.task, r.k), self.segments[tier])
        if row["invalid"] or row.get("overflow") or r.singleton:
            return None
        if kind in ("S0", "S1"):
            p = row["prob_true" if kind == "S0" else "p_group_positive"]
            probs = (1 - p, p)
        else:
            probs = row["choice_probs" if kind == "S2" else "probs"]
        tokens = row["prompt_tokens"]
        if not tokens or tokens < 0:
            raise ValueError("bad legacy token count")
        return {
            "probs": distribution(probs, len(r.prompt[2])),
            "tokens": tokens,
            "rate": rate,
            "mass": row["label_mass"],
            "source": "E16" if kind == "S0" else "E17",
        }
