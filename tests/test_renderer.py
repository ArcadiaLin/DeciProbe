"""D2_famB_g5 identity recorded from 03fe46d before moving the renderer."""

import json
from pathlib import Path

from system.dm.acquisition.common import ST, P, digest, file_hash
from system.dm.acquisition.engine import settings
from system.dm.render.identity import renderer_digest


def signatures(directory):
    replies = {}
    for operation in ("filter", "join"):
        rows = []
        for i in range(5):
            inputs = {"a": {"text": f"中 \n | [{i}]"}}
            if operation == "join":
                inputs["b"] = {"title": "Shared"}
            rows.append({"id": str(i), "split": "test", "inputs": inputs, "scores": [str(i % 2)]})
        path = directory / f"{operation}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        for witness in ("original", "scoped"):
            dataset = {
                "name": "custom",
                "task_id": "synth",
                "dataset": "example",
                "op": operation,
                "path": str(path),
                "sha256": file_hash(path),
                "bindings": {"a": {"fields": ["text"]}},
                "predicate": "{a.text} is positive",
                "witness_version": witness,
                "rubric": "rate",
                "levels": list("abcde"),
            }
            structures = {"S0": True, "S1": [2, 4], "S2": [2, 4], "S4": True}
            if operation == "join":
                dataset["bindings"]["b"] = {"fields": ["title"]}
                dataset["shared_alias"] = "b"
                dataset["predicate"] = "{a.text} fits {b.title}"
            source, meta, tasks, sizes, _, _ = settings(
                {"dataset": dataset, "models": ["tdec_4b"], "structures": structures}
            )
            sent = []
            for r in source.requests(tasks[0], structures, sizes):
                rendered = r.input_hash()
                sent.append(
                    [
                        r.kind,
                        r.members,
                        rendered,
                        r.fingerprint(meta["models"]["tdec_4b"], rendered),
                    ]
                )
            replies[f"{operation}/{witness}"] = {
                "templates": meta["templates"],
                "model": meta["models"]["tdec_4b"],
                "calls": len(sent),
                "ordered": digest(sent),
            }
    return replies


def test_registered_protocol(tmp_path):
    expected = json.loads((Path(__file__).parent / "fixtures/render.json").read_text())
    assert signatures(tmp_path) == expected


def test_source_compatibility_is_byte_scoped(tmp_path):
    for module in (P, ST):
        original = Path(module.__file__)
        modified = tmp_path / original.name
        modified.write_bytes(original.read_bytes() + b"\n# unreviewed change\n")
        assert renderer_digest(modified) == file_hash(modified)
        assert renderer_digest(modified) != renderer_digest(original)
