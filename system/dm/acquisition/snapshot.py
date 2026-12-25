"""Atomic publication and independent replay of projected observations."""

import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from system.dm.backends.loaders.schema import build_bundle

from .common import canonical, digest, file_hash


class Writer:
    def __init__(self, path):
        self.path = path
        self.files = {}

    @contextmanager
    def task(self, task):
        target = self.path / f"{task}.jsonl"
        with target.open("x") as f:

            def save(r, tier, key, rendered, data):
                row = {
                    "tier": tier,
                    "structure": r.kind,
                    "split": r.split,
                    "prompt_tokens": data["tokens"],
                    "rate": data["rate"],
                    "rate_source": data["source"],
                    "fingerprint": key,
                    "rendered_input_hash": rendered,
                    "label_mass": data["mass"],
                }
                p = data["probs"]
                if r.kind == "S0":
                    row.update(candidate_id=r.identity, prob_true=p[1], entity_keys=r.entities)
                elif r.kind == "S4":
                    row.update(entity_key=r.identity, probs=p)
                else:
                    row.update(
                        group_key=r.identity,
                        member_item_ids=r.members,
                        requested_k=r.k,
                        bucket_id=r.bucket,
                    )
                    if r.kind == "S1":
                        row["p_group_positive"] = p[1] if p else None
                    else:
                        row["choice_probs"] = p
                f.write(canonical(row) + "\n")

            yield save
        self.files[task] = file_hash(target)


@contextmanager
def publish(target, metadata):
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        writer = Writer(Path(tmp))
        yield writer
        manifest = metadata | {"files": writer.files, "format": 1}
        (writer.path / "manifest.json").write_text(
            canonical(manifest | {"version": digest(manifest)}) + "\n"
        )
        writer.path.rename(target)


class Snapshot:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "manifest.json").read_text())
        self.version = self.meta.pop("version")
        if self.meta["format"] != 1 or digest(self.meta) != self.version:
            raise ValueError("invalid acquisition manifest")

    def _verified_path(self, task):
        if task not in self.meta["files"] or Path(task).name != task:
            raise ValueError("task outside snapshot")
        path = self.path / f"{task}.jsonl"
        if file_hash(path) != self.meta["files"][task]:
            raise ValueError("snapshot checksum mismatch")
        return path

    def verify(self):
        for task in self.meta["files"]:
            self._verified_path(task)

    def rows(self, task, tiers=None):
        path = self._verified_path(task)
        if tiers is not None and (not tiers or not set(tiers) <= set(self.meta["models"])):
            raise ValueError("unavailable snapshot tier")
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if tiers is None or row["tier"] in tiers:
                    yield row

    def bundle(
        self,
        task,
        split="test",
        tiers=None,
        *,
        items=None,
        calibration=(),
        bucket_specs=(),
        provenance=(),
        rates=None,
    ):
        rows = list(self.rows(task, tiers))
        if split not in ("cal", "test"):
            raise ValueError("unknown split")
        if items is not None and self.meta["source"] == "custom":
            ids = {
                r["candidate_id"] for r in rows if r["structure"] == "S0" and r["split"] == split
            }
            if ids != items.keys():
                raise ValueError("candidate IDs do not match the requested split")
        # Match the historical segment fee convention. Retain raw per-call
        # allocations on disk and pool the new charges by tier/task/structure/k.
        segments = defaultdict(lambda: [0.0, 0])

        def segment(r):
            return r["tier"], r["structure"], r.get("requested_k", 0)

        for row in rows:
            if row["rate_source"] == "measured":
                totals = segments[segment(row)]
                totals[0] += row["rate"] * row["prompt_tokens"]
                totals[1] += row["prompt_tokens"]
        for row in rows:
            if row["rate_source"] == "measured":
                value, tokens = segments[segment(row)]
                row["rate"] = value / tokens
        if (
            items is None
            and self.meta["source"] == "e16_e17_development"
            and task in ("semceb_Q063", "semceb_Q064")
        ):
            if "S4" not in self.meta["structures"]:
                raise ValueError("use the offline loader for the internal entity split")
            atoms = {
                r["entity_key"] for r in rows if r["structure"] == "S4" and r["split"] == split
            }
            items = {
                r["candidate_id"]: {"candidate_id": r["candidate_id"]}
                for r in rows
                if r["structure"] == "S0" and r["entity_keys"] and set(r["entity_keys"]) <= atoms
            }
        points = [
            r
            for r in rows
            if r["structure"] == "S0"
            and (r["split"] == split if items is None else r["candidate_id"] in items)
        ]
        domain = {} if items is None else {k: dict(v) for k, v in items.items()}
        needed = set()
        for row in points:
            cid = row["candidate_id"]
            domain.setdefault(cid, {"candidate_id": cid})["entity_keys"] = row["entity_keys"]
            needed.update(row["entity_keys"])
        groups = [r for r in rows if r["structure"] in ("S1", "S2") and r["split"] == split]
        entities = [r for r in rows if r["structure"] == "S4" and r["entity_key"] in needed]
        expected = set(tiers or self.meta["models"])
        if {(r["tier"], r["entity_key"]) for r in entities} != {
            (t, key) for key in needed for t in expected
        }:
            raise ValueError("incomplete entities")
        if not domain or {(r["tier"], r["candidate_id"]) for r in points} != {
            (t, c) for t in expected for c in domain
        }:
            raise ValueError("incomplete snapshot domain")
        for r in points + groups + entities:
            r["rendered_input_hash"] = r["fingerprint"]
        if rates is None:
            rates = {r["tier"]: r["rate"] for r in points}
        return build_bundle(
            list(domain.values()),
            points,
            groups,
            entities,
            rates=rates,
            provenance=tuple(provenance)
            + (("snapshot", self.version), ("executor", self.meta["executor"])),
            calibration=calibration,
            bucket_specs=bucket_specs,
        )
