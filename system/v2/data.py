"""Label-free replay inputs for System V2.

Builds a ``ReplayBundle`` from a frozen acquisition snapshot (projected model outputs only),
the E16 lexical/semantic feature table and the cal-derived bucket definitions. No evaluation
label is read here; ``eval/`` keeps the only path to human gold. Paid feature values (e.g.
BGE-M3 cosine) are split out into a vault so the controller sees them only after payment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.parquet as pq

from ..contracts import Candidate, ReplayBundle, group_required_paid_features
from ..layer2.acquisition.snapshot import Snapshot

DEFAULT_SNAPSHOTS = {
    "test": Path("runs/acquisition/external-natural-v1"),
    "cal": Path("runs/acquisition/development-v1"),
}
E16_DIR = Path("runs/e16-bucket-criteria/active_e02_semceb")
FREE_FEATURES = ("bm25", "keyword_overlap", "total_char_len", "constraint_cnt", "tfidf_cos")
PAID_FEATURES = ("bge_m3_cos",)
SEALED_TOKENS = ("sealed_fresh_holdout", "frozen_splits.json", "old_V")
EXT8 = (
    "biodex_reaction",
    "esci_exact",
    "fever_supports",
    "fever_refutes",
    "movie_negative",
    "movie_positive",
    "enron_entity",
    "enron_pipeline",
)
JOIN_TASKS = frozenset({"biodex_reaction"})
# BGE-M3 cosine is a paid view. Default fees (GPU card-seconds for the test slice) follow the
# frozen Main3 accounting basis (experiments/main3/development.yaml,
# paid_bge_m3_cos_test_slice_card_sec); unknown tasks get an infinite fee (never affordable).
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


def paid_group_dependencies(bucket, paid_features, bindings):
    """Include aliased schemes as well as legacy feature-prefixed bucket names."""
    required = set(group_required_paid_features(bucket, paid_features))
    parts = bucket.split("::")
    scheme = parts[1] if len(parts) >= 2 else bucket
    feature = bindings.get(scheme)
    if feature in paid_features:
        required.add(feature)
    return required


def guard_sealed(*paths) -> None:
    for p in paths:
        if any(tok in str(p) for tok in SEALED_TOKENS):
            raise PermissionError(f"sealed confirmation material is not accessible: {p}")


@dataclass(frozen=True)
class FeatureVault:
    """Paid feature values hidden from the controller until B_part pays for them."""

    fees: dict[str, float]
    values: dict[str, dict[str, float]]  # feature -> cid -> value

    def reveal(self, feature: str, cids) -> dict[str, float]:
        v = self.values.get(feature, {})
        return {c: v[c] for c in cids if c in v}


@dataclass(frozen=True)
class TaskData:
    task: str
    split: str
    op: str
    bundle: ReplayBundle  # candidates carry FREE features only
    vault: FeatureVault
    bucket_specs: dict[str, dict]
    endpoints: dict[str, tuple[str, str]]
    provenance: tuple[tuple[str, str], ...]


def load_bucket_specs(task: str, e16_dir=E16_DIR) -> dict[str, dict]:
    """Cal-derived 1-D bucket definitions: name -> {feature, zero, edges}."""
    path = Path(e16_dir) / "bucket_definitions.json"
    if not path.exists():
        return {}
    out = {}
    for name, spec in json.loads(path.read_text()).get(task, {}).items():
        if spec.get("kind") != "1d":
            continue
        out[name] = {
            "feature": spec["feat_name"],
            "zero": bool(spec.get("has_zero_bucket")),
            "variant": spec.get("variant"),
            "edges": [float(x) for x in spec["edges"]],
        }
    return out


def load_features(task: str, split: str, e16_dir=E16_DIR) -> tuple[dict, dict]:
    cols = ["candidate_id", "split", "source_candidate_key", *FREE_FEATURES, *PAID_FEATURES]
    t = pq.read_table(Path(e16_dir) / "features" / f"{task}.parquet", columns=cols).to_pylist()
    feats, keys = {}, {}
    for r in t:
        if r["split"] != split:
            continue
        feats[r["candidate_id"]] = {k: r[k] for k in (*FREE_FEATURES, *PAID_FEATURES) if r[k] is not None}
        keys[r["candidate_id"]] = r["source_candidate_key"]
    return feats, keys


def load_task(
    task: str,
    split: str = "test",
    *,
    snapshot_dir=None,
    e16_dir=E16_DIR,
    tiers=("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"),
    surface=None,
    pricing_w: int = 32,
    paid_feature_fees: dict[str, float] | None = None,
    include_groups: bool = True,
) -> TaskData:
    """Load one task split into a label-free bundle priced by the hardware surface at W."""
    snap_dir = Path(snapshot_dir) if snapshot_dir else DEFAULT_SNAPSHOTS[split]
    guard_sealed(snap_dir, e16_dir)
    snap = Snapshot(snap_dir)
    bundle = snap.bundle(task, split, tuple(tiers), rates=None)
    if not include_groups:
        keep = {a.key for a in bundle.actions if a.kind in ("S0", "S4")}
        bundle = replace(
            bundle,
            actions=tuple(a for a in bundle.actions if a.key in keep),
            observations=tuple(o for o in bundle.observations if o.key in keep),
        )
    if surface is not None:
        acts = []
        for a in bundle.actions:
            singleton = a.kind in ("S1", "S2") and len(a.members) == 1
            c = 0.0 if singleton or a.tokens <= 0 else surface.call_cost(a.tier, a.kind, a.tokens, wave_size=pricing_w)
            acts.append(replace(a, cost=float(c), rate_source=f"surface_w{pricing_w}:{surface.version[:12]}"))
        bundle = replace(bundle, actions=tuple(acts))
    feats, keys = load_features(task, split, e16_dir)
    fees = {"bge_m3_cos": DEFAULT_PAID_FEES.get(task, float("inf"))}
    fees.update(paid_feature_fees or {})
    for f in PAID_FEATURES:  # a paid view is never free: zero/absent fees would leak gated groups
        if not fees.get(f, 0) > 0:
            fees[f] = float("inf")
    vault_vals = {f: {c: v[f] for c, v in feats.items() if f in v} for f in PAID_FEATURES}
    cands = []
    for c in bundle.candidates:
        free = {k: v for k, v in feats.get(c.candidate_id, {}).items() if k in FREE_FEATURES}
        cands.append(Candidate(c.candidate_id, None, tuple(sorted(free.items())), "", c.entities))
    specs = load_bucket_specs(task, e16_dir)
    bindings = {k: v["feature"] for k, v in specs.items()}
    bundle = replace(
        bundle, candidates=tuple(cands), feature_costs=tuple(fees.items()),
        provenance=(*bundle.provenance, ("bucket_features", json.dumps(bindings, sort_keys=True))),
    )
    endpoints = {}
    if task in JOIN_TASKS:
        for cid, key in keys.items():
            if "::" in key:
                left, right = key.split("::", 1)
                endpoints[cid] = (left, right)
    prov = tuple(bundle.provenance) + (
        ("task", task),
        ("split", split),
        ("snapshot_dir", str(snap_dir)),
        ("features", str(Path(e16_dir) / "features" / f"{task}.parquet")),
        ("pricing", f"surface_w{pricing_w}" if surface is not None else "snapshot_rates"),
        ("protocol", str(snap.meta.get("protocol", ""))),
        ("models", json.dumps({t: snap.meta["models"][t] for t in tiers}, sort_keys=True)),
    )
    return TaskData(
        task,
        split,
        "join" if task in JOIN_TASKS else "filter",
        bundle,
        FeatureVault(fees, vault_vals),
        specs,
        endpoints,
        prov,
    )
