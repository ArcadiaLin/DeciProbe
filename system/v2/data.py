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
# Registered 27-predicate Main Workload A metadata (task_id -> {source, op}).
# Label-free structural metadata only; custom tasks may also declare tasks_meta.json in features_dir.
WORKLOAD_TASKS: dict[str, dict[str, str]] = {
    "movie_positive": {"source": "movie", "op": "filter"},
    "movie_negative": {"source": "movie", "op": "filter"},
    "movie_same": {"source": "movie", "op": "join"},
    "movie_opposite": {"source": "movie", "op": "join"},
    "fever_supports": {"source": "fever", "op": "filter"},
    "fever_refutes": {"source": "fever", "op": "filter"},
    "enron_entity": {"source": "enron", "op": "filter"},
    "enron_pipeline": {"source": "enron", "op": "filter"},
    "esci_exact": {"source": "esci", "op": "join"},
    "esci_substitute": {"source": "esci", "op": "join"},
    "esci_complement": {"source": "esci", "op": "join"},
    "esci_irrelevant": {"source": "esci", "op": "join"},
    "biodex_reaction": {"source": "biodex", "op": "join"},
    "ag_business": {"source": "ag_news", "op": "filter"},
    "go_gratitude": {"source": "goemotions", "op": "filter"},
    "go_grief": {"source": "goemotions", "op": "filter"},
    "go_emotion": {"source": "goemotions", "op": "join"},
    "bank_intent": {"source": "banking77", "op": "join"},
    "eurlex_topic": {"source": "multi_eurlex", "op": "join"},
    "eurlex_100159": {"source": "multi_eurlex", "op": "filter"},
    "eurlex_100148": {"source": "multi_eurlex", "op": "filter"},
    "eurlex_100147": {"source": "multi_eurlex", "op": "filter"},
    "eurlex_100156": {"source": "multi_eurlex", "op": "filter"},
    "dblp_scholar": {"source": "dblp_scholar", "op": "join"},
    "amazon_google": {"source": "amazon_google", "op": "join"},
    "pqa_yes": {"source": "pubmedqa", "op": "filter"},
    "pqa_maybe": {"source": "pubmedqa", "op": "filter"},
}
JOIN_TASKS = frozenset(t for t, m in WORKLOAD_TASKS.items() if m["op"] == "join")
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


def resolve_features_dir(
    task: str | None = None,
    *,
    snapshot_dir=None,
    features_dir=None,
    e16_dir=E16_DIR,
) -> Path:
    """Locate the feature & bucket-definition root for a task without touching sealed paths."""
    if features_dir is not None:
        out = Path(features_dir)
        guard_sealed(out)
        return out
    if snapshot_dir is not None:
        sdir = Path(snapshot_dir)
        for cand in (sdir, sdir.parent):
            if task is not None and (cand / "features" / f"{task}.parquet").exists():
                guard_sealed(cand)
                return cand
            if task is None and (cand / "bucket_definitions.json").exists() and (cand / "features").is_dir():
                guard_sealed(cand)
                return cand
    out = Path(e16_dir)
    guard_sealed(out)
    return out


def load_tasks_meta(features_dir=E16_DIR) -> dict[str, dict]:
    """Load optional label-free task metadata (source, op) from features_dir/tasks_meta.json."""
    path = Path(features_dir) / "tasks_meta.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    if isinstance(raw, list):
        return {str(r["id"]): dict(r) for r in raw if "id" in r}
    return {str(k): dict(v) for k, v in raw.items()}


def task_op(task: str, features_dir=E16_DIR) -> str:
    meta = load_tasks_meta(features_dir).get(task) or WORKLOAD_TASKS.get(task)
    if meta and meta.get("op") in ("filter", "join"):
        return str(meta["op"])
    return "join" if task in JOIN_TASKS else "filter"


def task_source(task: str, features_dir=E16_DIR) -> str:
    meta = load_tasks_meta(features_dir).get(task) or WORKLOAD_TASKS.get(task)
    if meta and meta.get("source"):
        return str(meta["source"])
    if meta and meta.get("dataset"):
        return str(meta["dataset"])
    raise ValueError(f"unknown source family for task {task!r}")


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
    fpath = Path(e16_dir) / "features" / f"{task}.parquet"
    avail = set(pq.read_schema(fpath).names)
    req_cols = ["candidate_id", "split"]
    if "source_candidate_key" in avail:
        req_cols.append("source_candidate_key")
    feat_cols = [c for c in (*FREE_FEATURES, *PAID_FEATURES) if c in avail]
    t = pq.read_table(fpath, columns=[*req_cols, *feat_cols], filters=[("split", "=", split)]).to_pylist()
    feats, keys = {}, {}
    for r in t:
        if r["split"] != split:
            continue
        cid = r["candidate_id"]
        feats[cid] = {k: float(r[k]) for k in feat_cols if r[k] is not None and r[k] == r[k]}
        keys[cid] = r.get("source_candidate_key") or cid
    return feats, keys


def _load_default_paid_fees(task: str, features_dir: Path) -> dict[str, float]:
    fees = {"bge_m3_cos": DEFAULT_PAID_FEES.get(task, float("inf"))}
    fee_path = features_dir / "paid_feature_fees.json"
    if fee_path.exists():
        task_fees = json.loads(fee_path.read_text()).get(task, {})
        if isinstance(task_fees, (int, float)):
            fees["bge_m3_cos"] = float(task_fees)
        elif isinstance(task_fees, dict):
            fees.update({str(k): float(v) for k, v in task_fees.items()})
    return fees


def load_task(
    task: str,
    split: str = "test",
    *,
    snapshot_dir=None,
    e16_dir=E16_DIR,
    features_dir=None,
    tiers=("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"),
    surface=None,
    pricing_w: int = 32,
    paid_feature_fees: dict[str, float] | None = None,
    include_groups: bool = True,
) -> TaskData:
    """Load one task split into a label-free bundle priced by the hardware surface at W."""
    snap_dir = Path(snapshot_dir) if snapshot_dir else DEFAULT_SNAPSHOTS[split]
    fdir = resolve_features_dir(task, snapshot_dir=snap_dir, features_dir=features_dir, e16_dir=e16_dir)
    guard_sealed(snap_dir, fdir)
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
    feats, keys = load_features(task, split, fdir)
    fees = _load_default_paid_fees(task, fdir)
    fees.update(paid_feature_fees or {})
    for f in PAID_FEATURES:  # a paid view is never free: zero/absent fees would leak gated groups
        if not fees.get(f, 0) > 0:
            fees[f] = float("inf")
    vault_vals = {f: {c: v[f] for c, v in feats.items() if f in v} for f in PAID_FEATURES}
    cands = []
    for c in bundle.candidates:
        free = {k: v for k, v in feats.get(c.candidate_id, {}).items() if k in FREE_FEATURES}
        cands.append(Candidate(c.candidate_id, None, tuple(sorted(free.items())), "", c.entities))
    specs = load_bucket_specs(task, fdir)
    bindings = {k: v["feature"] for k, v in specs.items()}
    bundle = replace(
        bundle, candidates=tuple(cands), feature_costs=tuple(fees.items()),
        provenance=(*bundle.provenance, ("bucket_features", json.dumps(bindings, sort_keys=True))),
    )
    op = task_op(task, fdir)
    endpoints = {}
    if op == "join":
        for cid, key in keys.items():
            if "::" in key:
                left, right = key.split("::", 1)
                endpoints[cid] = (left, right)
    prov = tuple(bundle.provenance) + (
        ("task", task),
        ("split", split),
        ("snapshot_dir", str(snap_dir)),
        ("features", str(fdir / "features" / f"{task}.parquet")),
        ("pricing", f"surface_w{pricing_w}" if surface is not None else "snapshot_rates"),
        ("protocol", str(snap.meta.get("protocol", ""))),
        ("models", json.dumps({t: snap.meta["models"][t] for t in tiers}, sort_keys=True)),
    )
    return TaskData(
        task,
        split,
        op,
        bundle,
        FeatureVault(fees, vault_vals),
        specs,
        endpoints,
        prov,
    )
