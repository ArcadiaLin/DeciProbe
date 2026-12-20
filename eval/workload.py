"""Offline candidate-domain context-window admission and overflow audit (workload prep & eval).

Implements the pre-sampling, label-blind input-length admission rule documented in
``docs/designs/workload-audit.md`` (§3.4) and ``docs/designs/experimental-workloads.md`` (§4.1):
  * Never truncates raw text and reapplies source labels.
  * Never reads external labels, verdicts or model predictions when admitting/excluding items.
  * Excludes candidates (and, when ``unit_atomic=True``, entire ``split_unit`` clusters) whose
    input lengths exceed the declared content caps. Actual rendered requests are checked
    separately before dataset freeze, using the same renderer and tokenizer as acquisition.
  * Lives strictly in ``eval/`` (offline data preparation & evaluation); ``system/`` keeps its
    runtime ``CostModel.dispatchable`` guard as an independent safety fallback.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import yaml

from system.layer2.acquisition.common import MODELS
from system.layer2.acquisition.custom import Custom
from system.layer2.acquisition.live import Encoder
from system.v2.data import guard_sealed

FORBIDDEN_FIELD_RE = re.compile(
    r"truth|label|target|verdict|^y$|witness|prob|overflow|invalid|score|gold|predict|model_output|answer",
    re.IGNORECASE,
)
DEFAULT_TOKENIZER_PATH = Path("/srv/models/t-tech/T-Decision-1-0.8B")
DEFAULT_INSTRUCTIONS_YAML = Path(__file__).resolve().parents[1] / "docs/designs/workload-instructions.yaml"


@dataclass(frozen=True)
class ContextAdmissionRule:
    """Pre-sampling content limits. Template overhead is an estimate."""

    context_limit: int = 32768
    max_group_size: int = 8
    template_reserve: int = 2368
    max_filter_member_tokens: int = 3800
    max_join_shared_tokens: int = 30000
    max_join_member_tokens: int = 3800
    unit_atomic: bool = True

    def __post_init__(self) -> None:
        if self.context_limit <= 0 or self.template_reserve <= 0 or self.template_reserve >= self.context_limit:
            raise ValueError("invalid context_limit or template_reserve")
        if self.max_group_size < 1:
            raise ValueError("max_group_size must be >= 1")
        if self.max_filter_member_tokens <= 0 or self.max_join_shared_tokens <= 0 or self.max_join_member_tokens <= 0:
            raise ValueError("token caps must be positive")
        if self.max_group_size * self.max_filter_member_tokens > self.max_content_tokens:
            raise ValueError("max_group_size * max_filter_member_tokens exceeds available content budget")
        if self.max_join_shared_tokens > self.max_content_tokens:
            raise ValueError("max_join_shared_tokens exceeds available content budget")

    @property
    def max_content_tokens(self) -> int:
        return self.context_limit - self.template_reserve

    def check_lengths(self, op: str, *, member_tokens: int, shared_tokens: int = 0) -> str | None:
        """Return None if admissible, or a deterministic exclusion reason tag."""
        if member_tokens < 0 or shared_tokens < 0:
            return "negative_token_count"
        if op == "filter":
            if shared_tokens > 0:
                return "unexpected_shared_tokens_in_filter"
            if member_tokens > self.max_filter_member_tokens:
                return "filter_member_exceeds_cap"
            if self.max_group_size * member_tokens > self.max_content_tokens:
                return "filter_group_exceeds_content_budget"
            return None
        if op == "join":
            if shared_tokens > self.max_join_shared_tokens:
                return "join_shared_exceeds_cap"
            if member_tokens > self.max_join_member_tokens:
                return "join_member_exceeds_cap"
            if shared_tokens + self.max_group_size * member_tokens > self.max_content_tokens:
                return "join_group_exceeds_content_budget"
            return None
        raise ValueError(f"unsupported op {op!r}; expected 'filter' or 'join'")

    def admits_lengths(self, op: str, *, member_tokens: int, shared_tokens: int = 0) -> bool:
        return self.check_lengths(op, member_tokens=member_tokens, shared_tokens=shared_tokens) is None

    @classmethod
    def from_instructions_yaml(cls, path: str | Path = DEFAULT_INSTRUCTIONS_YAML) -> ContextAdmissionRule:
        doc = yaml.safe_load(Path(path).read_text())
        cfg = dict((doc.get("inputs") or {}).get("context_admission") or {})
        return cls(**cfg)


DEFAULT_CONTEXT_ADMISSION = ContextAdmissionRule()


@dataclass(frozen=True)
class ContextAdmissionResult:
    admitted: list[dict]
    excluded: list[dict]
    summary: dict


@lru_cache(maxsize=2)
def _load_hf_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def make_token_counter(model_path: str | Path = DEFAULT_TOKENIZER_PATH) -> Callable[[str], int]:
    """Build a single-string token counter using the local T-Decision-1 New256 tokenizer."""
    tok = _load_hf_tokenizer(str(model_path))

    def count_one(text: str) -> int:
        if not text:
            return 0
        return len(tok.encode(text, add_special_tokens=False))

    return count_one


def _task_spec(task_id):
    registry = yaml.safe_load(DEFAULT_INSTRUCTIONS_YAML.read_text())
    task = registry["tasks"].get(task_id)
    if task is None:
        return None
    spec = registry["datasets"][task["input"]]
    return {**spec, "member_alias": registry["inputs"][spec["op"]]["member_alias"]}


def validate_workload_context(cfg, *, rule=DEFAULT_CONTEXT_ADMISSION) -> dict:
    """Check a proposed custom dataset offline, without a store, model calls or outputs."""
    dataset = cfg["dataset"]
    if dataset["name"] != "custom" or "S0" not in cfg["structures"] or not cfg["models"]:
        raise ValueError("expected a projected custom dataset with S0 and model tiers")
    guard_sealed(dataset["path"])
    spec = _task_spec(dataset["task_id"])
    fields = {a: list(b["fields"]) for a, b in dataset["bindings"].items()}
    for names in fields.values():
        _guard_field_names(names)
    if spec is not None and (
        dataset["op"] != spec["op"] or dataset.get("shared_alias") != spec.get("shared_alias")
        or fields != {a: b["fields"] for a, b in spec["bindings"].items()}
    ):
        raise ValueError("dataset does not match task input bindings")
    source = Custom(dataset)
    kinds = cfg["structures"]
    sizes = kinds.get("S1", kinds.get("S2", []))
    if any(k < 2 or k > rule.max_group_size for k in sizes) or kinds.get("S2", sizes) != sizes:
        raise ValueError("incompatible group sizes")
    root = Path(cfg.get("runtime", {}).get("model_root", DEFAULT_TOKENIZER_PATH.parent))
    encoders = {t: Encoder(root / ("T-Decision-1-" + MODELS[t])) for t in cfg["models"]}
    checked, peak = 0, 0
    for r in source.requests(dataset["task_id"], kinds, sizes):
        if r.singleton:
            continue
        for tier, encoder in encoders.items():
            try:
                n = len(encoder.encode((r, r.identity, None)).input_ids)
                if n >= rule.context_limit:
                    raise ValueError("input overflow")
            except ValueError as exc:
                raise ValueError(f"dataset preflight failed for {tier} {r.kind} {r.members}: {exc}") from exc
            checked += 1
            peak = max(peak, n)
    if not checked:
        raise ValueError("empty workload")
    return {"inventory": source.identity, "checked": checked, "max_prompt_tokens": peak}


def action_inventory_hash(actions) -> str:
    """Offline manifest for custom tables, independent of replay pricing."""
    digest = sha256()
    for a in actions:
        fields = (a.key, a.kind, a.tier, a.members, a.tokens, a.k, a.bucket, a.group_key, a.entity_key, a.fingerprint)
        digest.update(json.dumps(fields, ensure_ascii=False).encode())
    return digest.hexdigest()


def _content_length(counter, text):
    # State is JSON-escaped by the frozen New256 renderer.
    escaped = json.dumps(text, ensure_ascii=False)[1:-1]
    raw = counter(text)
    return max(raw, counter(escaped)) if escaped != text else raw


def _guard_field_names(fields: Sequence[str]) -> None:
    for f in fields:
        if FORBIDDEN_FIELD_RE.search(f):
            raise ValueError(f"forbidden non-input field {f!r} in context admission")


def _join_fields(mapping: Mapping, fields: Sequence[str] | None) -> str:
    keys = list(fields) if fields is not None else [k for k in ("text", "law", "review_text") if k in mapping]
    if not keys or any(k not in mapping for k in keys):
        raise ValueError("missing bound input fields")
    if any(isinstance(mapping[k], (Mapping, list, tuple)) for k in keys):
        raise ValueError("expected scalar input fields")
    _guard_field_names(keys)
    parts = [str(mapping[k]) for k in keys if mapping.get(k) is not None and str(mapping[k]) != ""]
    return "\n".join(parts)


def _extract_texts(
    row: Mapping,
    op: str,
    *,
    shared_alias: str = "a",
    member_alias: str | None = None,
    member_fields: Sequence[str] | None = None,
    shared_fields: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Extract (member_text, shared_text) strictly from raw input fields."""
    m_alias = member_alias or ("a" if op == "filter" else "b")
    inp = row.get("inputs")
    if inp is None and "inputs_json" in row and row["inputs_json"] is not None:
        inp = json.loads(row["inputs_json"]) if isinstance(row["inputs_json"], str) else row["inputs_json"]
    if isinstance(inp, Mapping):
        if member_fields and not isinstance(inp.get(m_alias), Mapping):
            raise ValueError("missing bound member alias")
        if shared_fields and not isinstance(inp.get(shared_alias), Mapping):
            raise ValueError("missing bound shared alias")
        if op == "filter":
            m_obj = inp.get(m_alias, inp)
            return (_join_fields(m_obj, member_fields) if isinstance(m_obj, Mapping) else str(m_obj)), ""
        s_obj = inp.get(shared_alias, {})
        m_obj = inp.get(m_alias, {})
        s_txt = _join_fields(s_obj, shared_fields) if isinstance(s_obj, Mapping) else str(s_obj)
        m_txt = _join_fields(m_obj, member_fields) if isinstance(m_obj, Mapping) else str(m_obj)
        return m_txt, s_txt

    if op == "filter":
        fields = list(member_fields) if member_fields is not None else (["text"] if "text" in row else None)
        if fields is None:
            raise ValueError("filter candidate needs 'inputs', 'text', 'member_tokens', or explicit member_fields")
        return _join_fields(row, fields), ""

    if shared_fields is None or member_fields is None:
        raise ValueError("flat join candidate needs 'inputs', token columns, or both shared_fields and member_fields")
    return _join_fields(row, member_fields), _join_fields(row, shared_fields)


def filter_workload_candidates(
    candidates: Iterable[Mapping],
    *,
    op: str | None = None,
    task_id: str | None = None,
    rule: ContextAdmissionRule = DEFAULT_CONTEXT_ADMISSION,
    token_counter: Callable[[str], int] | None = None,
    unit_key: str | None = None,
    id_key: str = "candidate_id",
    shared_alias: str = "a",
    member_alias: str | None = None,
    member_fields: Sequence[str] | None = None,
    shared_fields: Sequence[str] | None = None,
) -> ContextAdmissionResult:
    """Filter raw candidate records a priori by input token length without truncating text.

    If ``member_tokens`` (and ``shared_tokens`` for joins) are already present on a row and no
    explicit ``member_fields`` / ``shared_fields`` override is passed, those counts are used;
    otherwise ``token_counter`` (default: local T-Decision-1-0.8B tokenizer) measures the raw
    input fields. When ``rule.unit_atomic`` and ``unit_key`` are set, any offending record
    excludes its entire ``split_unit`` so shared-entity fanouts are never partially truncated.
    """
    if task_id is not None:
        spec = _task_spec(task_id)
        if spec is None:
            raise ValueError(f"unknown workload task {task_id!r}")
        if op is not None and op != spec["op"]:
            raise ValueError("op disagrees with task binding")
        op = spec["op"]
        member_alias = spec["member_alias"]
        member_fields = spec["bindings"][member_alias]["fields"]
        shared_fields = None
        if op == "join":
            shared_alias = spec["shared_alias"]
            shared_fields = spec["bindings"][shared_alias]["fields"]
        if not rule.unit_atomic or unit_key not in (None, spec["split_unit"]):
            raise ValueError("task requires its declared split_unit")
        unit_key = spec["split_unit"]
    op = op or "filter"
    if op not in ("filter", "join"):
        raise ValueError("invalid workload operator")
    if op == "join" and rule.unit_atomic and unit_key is None:
        unit_key = "split_unit"
    _guard_field_names([id_key, shared_alias, member_alias or ""])
    if member_fields is not None:
        _guard_field_names(member_fields)
    if shared_fields is not None:
        _guard_field_names(shared_fields)
    if unit_key is not None and FORBIDDEN_FIELD_RE.search(unit_key):
        raise ValueError(f"forbidden unit_key {unit_key!r}")

    rows = [dict(r) for r in candidates]
    if task_id is not None and any(r.get("task_id", task_id) != task_id for r in rows):
        raise ValueError("candidate task_id does not match binding")
    counter = token_counter
    measured: list[tuple[str, str | None, int, int, str | None]] = []
    unit_max_shared: dict[str, int] = defaultdict(int)
    unit_max_member: dict[str, int] = defaultdict(int)
    bad_units: dict[str, str] = {}
    all_units: set[str] = set()

    use_precomputed = member_fields is None and shared_fields is None
    seen = set()
    for row in rows:
        for key in (id_key, unit_key):
            if key is not None and (not isinstance(row.get(key), (str, int)) or not str(row[key]).strip()):
                raise ValueError(f"missing or invalid candidate or split_unit key {key}")
        cid = str(row[id_key])
        if cid in seen:
            raise ValueError("duplicate candidate")
        seen.add(cid)
        uid = str(row[unit_key]) if unit_key is not None else None
        if uid is not None:
            all_units.add(uid)
        if use_precomputed and "member_tokens" in row:
            m_tok = row["member_tokens"]
            s_tok = row.get("shared_tokens", None if op == "join" else 0)
            if any(type(x) is not int or x < 0 for x in (s_tok, m_tok)):
                raise ValueError("missing or invalid token counts")
        else:
            if counter is None:
                counter = make_token_counter()
            m_txt, s_txt = _extract_texts(
                row,
                op,
                shared_alias=shared_alias,
                member_alias=member_alias,
                member_fields=member_fields,
                shared_fields=shared_fields,
            )
            m_tok = _content_length(counter, m_txt)
            s_tok = _content_length(counter, s_txt) if op == "join" else 0
        reason = rule.check_lengths(op, member_tokens=m_tok, shared_tokens=s_tok)
        measured.append((cid, uid, m_tok, s_tok, reason))
        if uid is not None:
            unit_max_member[uid] = max(unit_max_member[uid], m_tok)
            unit_max_shared[uid] = max(unit_max_shared[uid], s_tok)
            if reason is not None and uid not in bad_units:
                bad_units[uid] = reason

    if rule.unit_atomic and unit_key is not None:
        for uid in all_units:
            if uid not in bad_units:
                u_reason = rule.check_lengths(
                    op,
                    member_tokens=unit_max_member[uid],
                    shared_tokens=unit_max_shared[uid] if op == "join" else 0,
                )
                if u_reason is not None:
                    bad_units[uid] = f"unit_worst_case:{u_reason}"

    admitted: list[dict] = []
    excluded: list[dict] = []
    max_worst_group = 0
    for row, (cid, uid, m_tok, s_tok, reason) in zip(rows, measured, strict=True):
        eff_reason = reason
        if eff_reason is None and rule.unit_atomic and uid is not None and uid in bad_units:
            eff_reason = f"unit_excluded:{bad_units[uid]}"
        if eff_reason is None:
            admitted.append(row)
            worst = s_tok + rule.max_group_size * m_tok + rule.template_reserve
            max_worst_group = max(max_worst_group, worst)
        else:
            excluded.append({
                "candidate_id": cid,
                "unit_id": uid,
                "member_tokens": m_tok,
                "shared_tokens": s_tok,
                "reason": eff_reason,
            })

    summary = {
        "op": op,
        "task_id": task_id,
        "split_unit": unit_key,
        "n_total": len(rows),
        "n_admitted": len(admitted),
        "n_excluded": len(excluded),
        "n_units_total": len(all_units) if unit_key is not None else None,
        "n_units_admitted": (len(all_units) - len(bad_units)) if unit_key is not None else None,
        "n_units_excluded": len(bad_units) if unit_key is not None else None,
        "estimated_group_tokens": max_worst_group,
        "rule": asdict(rule),
    }
    return ContextAdmissionResult(admitted=admitted, excluded=excluded, summary=summary)


def filter_bundle_tables_by_context(
    candidates: Iterable[Mapping],
    s0: Iterable[Mapping] | None = None,
    groups: Iterable[Mapping] | None = None,
    *,
    op: str | None = None,
    task_id: str | None = None,
    rule: ContextAdmissionRule = DEFAULT_CONTEXT_ADMISSION,
    token_counter: Callable[[str], int] | None = None,
    unit_key: str | None = None,
    member_fields: Sequence[str] | None = None,
    shared_fields: Sequence[str] | None = None,
) -> tuple[list[dict], list[dict] | None, list[dict] | None, ContextAdmissionResult]:
    """Filter candidate, S0 and group tables offline without truncating/splicing any group."""
    res = filter_workload_candidates(
        candidates,
        op=op,
        task_id=task_id,
        rule=rule,
        token_counter=token_counter,
        unit_key=unit_key,
        member_fields=member_fields,
        shared_fields=shared_fields,
    )
    keep_ids = {str(r["candidate_id"]) for r in res.admitted}
    s0_out = None if s0 is None else [dict(r) for r in s0 if str(r["candidate_id"]) in keep_ids]
    groups_out = None
    if groups is not None:
        groups_out = []
        for g in groups:
            mids = [str(c) for c in g.get("member_item_ids", ())]
            # Keep only complete legal groups whose entire member list is admitted.
            if len(mids) > rule.max_group_size or len(mids) != len(set(mids)) or not mids:
                raise ValueError("invalid group members")
            if all(c in keep_ids for c in mids):
                groups_out.append(dict(g))
    return res.admitted, s0_out, groups_out, res


def check_bundle_context_clean(bundle, *, context_limit: int = 32768) -> dict:
    """Check the complete inventory, including actions never dispatched by a policy."""
    actions = bundle.actions
    domain = {c.candidate_id for c in bundle.candidates}
    keys = {a.key for a in actions}
    obs = {o.key: o for o in bundle.observations}
    points = {(a.tier, a.members[0]) for a in actions if a.kind == "S0" and len(a.members) == 1}
    expected = {(t, c) for t in {a.tier for a in actions} for c in domain}
    issues = []
    expected_inventory = dict(bundle.provenance).get("action_inventory")
    if expected_inventory and expected_inventory != action_inventory_hash(actions):
        issues.append("action inventory mismatch")
    if not domain or len(domain) != len(bundle.candidates) or not actions or points != expected:
        issues.append("incomplete candidate or tier coverage")
    if len(keys) != len(actions) or len(obs) != len(bundle.observations) or keys != obs.keys():
        issues.append("duplicate or unmatched actions and observations")
    if len(points) != sum(a.kind == "S0" for a in actions):
        issues.append("duplicate or malformed direct actions")
    over = {"s0": [], "group": [], "other": []}
    for a in actions:
        if not a.members or len(set(a.members)) != len(a.members) or not domain.issuperset(a.members):
            issues.append(f"invalid members: {a.key}")
        group = a.kind in ("S1", "S2")
        if group and len(a.members) == 1 and a.tokens == 0:
            continue  # logical singleton, resolved exclusively by same-tier S0
        if not 0 < a.tokens < context_limit:
            over["group" if group else "s0" if a.kind == "S0" else "other"].append(a.key)
    obs_over = [o.key for o in bundle.observations if o.overflow]
    return {
        "clean": not (issues or any(over.values()) or obs_over),
        "context_limit": context_limit,
        "n_actions_checked": len(actions),
        "issues": issues,
        "s0_overflow_keys": over["s0"],
        "group_overflow_keys": over["group"],
        "other_overflow_keys": over["other"],
        "observation_overflow_keys": obs_over,
    }


def check_result_context_clean(doc: Mapping, *, bundle=None, context_limit: int = 32768,
                               task=None, split=None) -> dict:
    """A clean claim requires the original, complete frozen bundle."""
    unverified = [c for c, r in (doc.get("unverified") or {}).items() if "overflow" in str(r).lower()]
    issues = []
    report = None
    if bundle is None:
        issues.append("missing frozen bundle")
    else:
        report = check_bundle_context_clean(bundle, context_limit=context_limit)
        prov = doc.get("provenance", {})
        binding = dict(bundle.provenance)
        for key, expected in (("task", task), ("split", split), ("snapshot", prov.get("snapshot"))):
            if (key == "snapshot" and binding.get(key) != expected) or (
                expected is not None and any(p.get(key, expected) != expected for p in (prov, binding))
            ):
                issues.append(f"{key} mismatch")
        domain = {c.candidate_id for c in bundle.candidates}
        if domain != set(doc["decisions"]) or not domain.issuperset(doc["returned"]):
            issues.append("domain mismatch")
        ref = doc["config"]["contract"]["reference"]["tier"]
        obs = {o.key: o for o in bundle.observations}
        if domain != {
            a.members[0] for a in bundle.actions
            if a.kind == "S0" and a.tier == ref and a.members and a.key in obs
            and not obs[a.key].invalid and len(obs[a.key].probabilities) == 2
        }:
            issues.append("incomplete valid reference actions")
        actions = {a.key: a for a in bundle.actions}
        for wave in doc["waves"]:
            for r in wave.get("requests", ()):
                a = actions.get(r["key"])
                if a is None or (a.kind, a.tier, a.members) != (r["kind"], r["tier"], tuple(r["members"])):
                    issues.append(f"request mismatch: {r['key']}")
    return {
        "clean": not (unverified or issues) and report["clean"],
        "issues": issues,
        "unverified_overflow_cids": unverified,
        "bundle": report,
    }
