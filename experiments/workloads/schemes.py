"""Frozen feature specifications used to build the Workload A tables."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

E16_DIR = Path("runs/e16-bucket-criteria/active_e02_semceb")

DEFAULT_PAID_FEES = {
    "biodex_reaction": 0.9195,
    "esci_exact": 51.093543,
    "fever_supports": 2.1965,
    "fever_refutes": 2.2145,
    "movie_negative": 1.3115,
    "movie_positive": 1.622,
    "enron_entity": 2.2745,
    "enron_pipeline": 2.2775,
}


DEFAULT_SCHEMES = (
    "single",
    "bm25__zero_bucket_then_quantile__k4",
    "keyword_overlap__zero_bucket_then_quantile__k4",
)


@dataclass(frozen=True)
class Scheme:
    """A partition scheme over one proxy feature (None for the single bucket)."""

    name: str
    feature: str | None = None
    zero: bool = False
    edges: tuple[float, ...] = ()
    paid: bool = False

    def bucket_of(self, value: float | None) -> str:
        if self.feature is None:
            return "all"
        if value is None or not isfinite(value):
            return "missing"
        if self.zero and value <= 0:
            return "zero"
        return f"b{bisect_right(self.edges, value)}"

    def assign(self, cids, values: dict[str, float]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for c in cids:
            out[self.bucket_of(values.get(c))].append(c)
        return dict(sorted(out.items()))


def schemes_from_specs(
    bucket_specs: dict[str, dict], names, paid_features=("bge_m3_cos",)
) -> list[Scheme]:
    """Resolve configured scheme names ('single' or E16 bucket-definition names)."""
    out = []
    for n in names:
        if n == "single":
            out.append(Scheme("single"))
            continue
        spec = bucket_specs.get(n)
        if spec is None:
            continue  # unavailable for this task (e.g. no keyword definition)
        out.append(
            Scheme(
                n,
                spec["feature"],
                bool(spec["zero"]),
                tuple(spec["edges"]),
                spec["feature"] in paid_features,
            )
        )
    if not any(s.feature is None for s in out):
        out.insert(0, Scheme("single"))
    return out
