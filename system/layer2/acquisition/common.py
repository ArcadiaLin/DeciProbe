"""Label-free physical requests and content addressing."""

import hashlib
import json
from dataclasses import dataclass
from importlib import import_module
from math import isclose, isfinite
from pathlib import Path

# This is the original, byte-frozen renderer, not an experiment runner.
ST = import_module("experiments.e17-operator-structure.src.structures")
P = ST.P
ROOT = Path(__file__).resolve().parents[3]
KINDS = {s[:2]: s for s in ST.STRUCTURE_IDS if not s.startswith("S3")}
MODELS = {"tdec_0p8b": "0.8B", "tdec_2b": "2B", "tdec_4b": "4B", "tdec_9b": "9B"}
PROFILE = "oss-new256-ascii-v1"
PROTOCOL = "D2_famB_g5"


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint_hash(directory):
    paths = sorted(
        [
            *directory.glob("*.safetensors"),
            *directory.glob("*.json"),
            directory / "chat_template.jinja",
            directory / "merges.txt",
        ]
    )
    if not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("missing checkpoint weights")
    return digest({p.name: file_hash(p) for p in paths})


def distribution(p, n):
    if (
        len(p) != n
        or not all(isfinite(x) and 0 <= x <= 1 for x in p)
        or not isclose(sum(p), 1, abs_tol=1e-6)
    ):
        raise ValueError("invalid observation probabilities")
    return tuple(p)


@dataclass(frozen=True, slots=True)
class Request:
    task: str
    split: str
    kind: str
    identity: str
    members: tuple[str, ...]
    prompt: tuple
    k: int = 0
    bucket: str = ""
    entities: tuple[str, ...] = ()

    @property
    def singleton(self):
        return self.kind in ("S1", "S2") and len(self.members) == 1

    def input_hash(self):
        return "" if self.singleton else P.sha256_text(P.render_new256_user_content(*self.prompt))

    def fingerprint(self, model_key, rendered):
        return digest(
            [
                model_key,
                self.task,
                self.split,
                self.kind,
                self.identity,
                # A score is reusable even when a new pair references that entity.
                () if self.kind == "S4" else self.members,
                self.k,
                self.bucket,
                rendered,
                list(self.prompt[2]) if self.prompt else [],
            ]
        )
