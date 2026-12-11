"""E17 structure prompt builders: S1 group existence, S2 count witness, S3 field
truncation, S4 one-dimensional score.

All structures reuse the E16 `D2_famB_g5` outer contract (`oss-new256-ascii-v1`
single user turn, SGLang v0.5.22 single-step logprob readout). Only the content
of `State` / `Question` / `Options` changes. The E16 prompt module is loaded by
path under a distinct module name so the two `src` packages do not collide.

Positive semantics are identical to S0 for every structure: a member is positive
iff the same (task, candidate) is positive under the E16 pointwise protocol.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
E16_PROMPTS_PATH = REPO_ROOT / "experiments" / "e16-bucket-criteria" / "src" / "prompts.py"


def _load_e16_prompts() -> Any:
    spec = importlib.util.spec_from_file_location("e16_prompts_for_e17", E16_PROMPTS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load E16 prompt module at {E16_PROMPTS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load_e16_prompts()

STRUCTURE_VERSION = "e17_structures_v3"
BASE_PROTOCOL = "D2_famB_g5"

STRUCTURE_IDS: tuple[str, ...] = (
    "S0_pointwise",
    "S1_group_existence",
    "S2_count_witness",
    "S3_field_truncation",
    "S4_score_1d",
)

PRIMITIVE_BY_STRUCTURE: dict[str, str] = {
    "S0_pointwise": "noul",
    "S1_group_existence": "noul",
    "S2_count_witness": "choice",
    "S3_field_truncation": "noul",
    "S4_score_1d": "score",
}

S1_OPTIONS: dict[str, str] = {
    "false": "No item in the group satisfies the condition.",
    "true": "At least one item in the group satisfies the condition.",
}

S4_LEVELS: tuple[str, ...] = (
    "Clearly does not hold; no supporting evidence in the given fields.",
    "Probably does not hold; evidence is weak or contrary.",
    "Undetermined from the given fields.",
    "Probably holds; evidence is suggestive but incomplete.",
    "Clearly holds; the given fields explicitly support it.",
)

_E_RULE = "Use only the supplied fields. Require support for every constraint."
_U_RULE = (
    "Missing evidence does not establish a positive assertion. "
    "For an explicit 'not mentioned' condition, inspect the complete allowed field view."
)


# ---------------------------------------------------------------------------
# Field rendering (mirrors E16 _clean_rec_text block layout, per record)
# ---------------------------------------------------------------------------

def _fields_for_alias(task_meta: dict[str, Any], alias: str) -> list[str]:
    return list(task_meta["bindings"][alias]["fields"])


def _apply_view(values: dict[str, Any], fields: list[str], view: dict[str, Any] | None) -> tuple[list[str], dict[str, Any]]:
    """Apply an S3 truncation view. Returns (kept_fields, possibly char-capped values)."""
    if not view:
        return fields, values
    keep = view.get("keep_fields")
    kept = [c for c in fields if c in keep] if keep else list(fields)
    if not kept:
        raise ValueError(f"Truncation view removed every field (keep_fields={keep!r}, fields={fields!r})")
    cap = view.get("char_cap")
    out = dict(values)
    if cap:
        cap = int(cap)
        for c in kept:
            v = out.get(c)
            if isinstance(v, str) and len(v) > cap:
                out[c] = v[:cap]
    return kept, out


def _render_record_block(
    task_meta: dict[str, Any],
    alias: str,
    values: dict[str, Any],
    header: str,
    view: dict[str, Any] | None = None,
) -> str:
    dataset = str(task_meta["dataset"])
    fields, vals = _apply_view(values, _fields_for_alias(task_meta, alias), view)
    blocks = [
        f"### {alias}.{col} ({P.FIELD_LABELS.get((dataset, col), col)})\n"
        f"{P._render_field(dataset, col, vals.get(col))}"
        for col in fields
    ]
    return f"[{header}]\n" + "\n\n".join(blocks)


def resolve_sides(task_meta: dict[str, Any]) -> tuple[str | None, str]:
    """Return (shared_alias, member_alias).

    For a filter task there is no shared side; members are whole records.
    For a join task the caller decides which alias is shared via
    `task_meta['_shared_alias']` (set by the grouping stage from measured
    rendered lengths); the other alias carries the group members.
    """
    aliases = P._resolve_aliases(task_meta)
    if str(task_meta["op"]) == "filter":
        return None, aliases[0]
    shared = task_meta.get("_shared_alias")
    if shared is None:
        raise ValueError("Join task requires task_meta['_shared_alias'] set by the grouping stage")
    shared = str(shared)
    if shared not in aliases:
        raise ValueError(f"_shared_alias={shared!r} not in task aliases {aliases!r}")
    member = aliases[0] if aliases[1] == shared else aliases[1]
    return shared, member


def rendered_side_len(task_meta: dict[str, Any], alias: str, values: dict[str, Any]) -> int:
    """Rendered character length of one side, used to pick the short (member) side."""
    return len(_render_record_block(task_meta, alias, values, header="X"))


# ---------------------------------------------------------------------------
# S1 / S2: grouped structures
# ---------------------------------------------------------------------------

def _group_state(
    task_meta: dict[str, Any],
    shared_inputs: dict[str, Any] | None,
    member_inputs: list[dict[str, Any]],
) -> str:
    shared_alias, member_alias = resolve_sides(task_meta)
    parts: list[str] = []
    if shared_alias is not None:
        if shared_inputs is None:
            raise ValueError("Join group requires shared-side inputs")
        parts.append(_render_record_block(task_meta, shared_alias, shared_inputs, f"Shared Record ({shared_alias})"))
    for i, mv in enumerate(member_inputs, start=1):
        parts.append(_render_record_block(task_meta, member_alias, mv, f"Item {i} ({member_alias})"))
    return "\n\n".join(parts)


def build_group_existence_item(
    task_meta: dict[str, Any],
    shared_inputs: dict[str, Any] | None,
    member_inputs: list[dict[str, Any]],
) -> tuple[str, str, dict[str, str]]:
    """S1: one binary `noul` call over k members. Option order matches E16 (false, true)."""
    if len(member_inputs) < 2:
        raise ValueError("S1 requires at least 2 members")
    cond = P.format_condition(str(task_meta["op"]), str(task_meta["predicate"]))
    state = _group_state(task_meta, shared_inputs, member_inputs)
    n = len(member_inputs)
    shared_alias, _ = resolve_sides(task_meta)
    scope = (
        f"Items 1..{n} are each paired with the shared record above."
        if shared_alias is not None
        else f"Items 1..{n} are independent records."
    )
    question = (
        f"{scope} Does AT LEAST ONE item satisfy the condition strictly from the given fields? "
        f"Condition: {cond}"
    )
    return state, question, dict(S1_OPTIONS)


def build_count_witness_options(n_members: int) -> dict[str, str]:
    """S2 option set: none / only_1..only_k / multi  (k + 2 options)."""
    opts: dict[str, str] = {"none": "None of the items satisfies the condition."}
    for i in range(1, n_members + 1):
        opts[f"only_{i}"] = f"Exactly one item satisfies the condition, and it is Item {i}."
    opts["multi"] = "Two or more items satisfy the condition."
    return opts


def build_count_witness_item(
    task_meta: dict[str, Any],
    shared_inputs: dict[str, Any] | None,
    member_inputs: list[dict[str, Any]],
) -> tuple[str, str, dict[str, str]]:
    """S2: one `choice` call over k + 2 options, locating a single witness."""
    if len(member_inputs) < 2:
        raise ValueError("S2 requires at least 2 members")
    cond = P.format_condition(str(task_meta["op"]), str(task_meta["predicate"]))
    state = _group_state(task_meta, shared_inputs, member_inputs)
    n = len(member_inputs)
    question = (
        f"Classify how many of Items 1..{n} satisfy the condition, strictly from the given fields. "
        f"Condition: {cond}\n"
        f"[E] {_E_RULE}\n"
        f"[U] {_U_RULE}"
    )
    return state, question, build_count_witness_options(n)


def decode_count_witness(options: dict[str, str], probs: list[float]) -> dict[str, Any]:
    """Map the S2 probability vector onto (p_none, p_multi, witness index, per-member marginals).

    Report bounds for each member in the multi state.
    """
    keys = list(options.keys())
    if len(keys) != len(probs):
        raise ValueError(f"S2 probability vector length {len(probs)} != {len(keys)} options")
    pm = dict(zip(keys, probs))
    n = len(keys) - 2
    p_none = float(pm["none"])
    p_multi = float(pm["multi"])
    only = [float(pm[f"only_{i}"]) for i in range(1, n + 1)]
    # "multi" identifies neither the positions nor the number beyond two.
    bounds = [[o + (p_multi if n == 2 else 0), o + p_multi] for o in only]
    arg = max(range(len(keys)), key=lambda j: probs[j])
    return {
        "p_none": p_none,
        "p_multi": p_multi,
        "p_only": only,
        "argmax_key": keys[arg],
        "witness_index": (int(keys[arg].split("_")[1]) - 1) if keys[arg].startswith("only_") else None,
        "member_probability_bounds": bounds,
        "p_any_positive": float(1.0 - p_none),
    }


# ---------------------------------------------------------------------------
# S3: field truncation (pointwise, reduced shared-side view)
# ---------------------------------------------------------------------------

def build_truncated_pointwise_item(
    task_meta: dict[str, Any],
    inputs: dict[str, dict[str, Any]],
    view: dict[str, Any],
) -> tuple[str, str, dict[str, str]]:
    """S3: identical to S0 `D2_famB_g5` except the configured side is rendered as a short view."""
    aliases = P._resolve_aliases(task_meta)
    if len(aliases) == 1:
        target = aliases[0]
    else:
        shared, member = resolve_sides(task_meta)
        target = shared if view["side"] == "shared" else member
    fields, vals = _apply_view(inputs[target], _fields_for_alias(task_meta, target), view)
    bindings = dict(task_meta["bindings"])
    bindings[target] = {**bindings[target], "fields": fields}
    return P.build_tdecision_item(BASE_PROTOCOL, {**task_meta, "bindings": bindings},
                                  {**inputs, target: vals})


def view_spec_record(task_meta: dict[str, Any], inputs: dict[str, dict[str, Any]], view: dict[str, Any]) -> dict[str, Any]:
    """落盘字段 `view_spec`: which fields survived and the resulting rendered length."""
    op = str(task_meta["op"])
    aliases = P._resolve_aliases(task_meta)
    side = str(view.get("side", "shared"))
    if op == "join":
        shared_alias, member_alias = resolve_sides(task_meta)
        target = shared_alias if side == "shared" else member_alias
    else:
        target = aliases[0]
    full_fields = _fields_for_alias(task_meta, target)
    kept, capped = _apply_view(inputs[target], full_fields, view)
    return {
        "target_alias": target,
        "full_fields": full_fields,
        "kept_fields": kept,
        "char_cap": view.get("char_cap"),
        "full_rendered_len": rendered_side_len(task_meta, target, inputs[target]),
        "view_rendered_len": len(_render_record_block(task_meta, target, capped, "X", view=view)),
    }


# ---------------------------------------------------------------------------
# S4: one-dimensional ordinal score
# ---------------------------------------------------------------------------

def score_requests(task_meta: dict[str, Any], inputs: dict[str, Any]) -> list[tuple]:
    """Return reusable (state, rubric, ordered levels) observations for this pair."""
    tid = task_meta["id"]
    if tid == "rotowire_points20":
        state = P._clean_rec_text(task_meta, inputs)
        options = {
            str(i): label for i, label in enumerate([
                "Points not established", "0-9 points", "10-19 points",
                "20-29 points", "30 or more points",
            ])
        }
        return [(state, "How many points does the report attribute to this player?", options)]
    rubrics = {
        "semceb_Q064": "Rate how detailed and specific this product description is.",
        "semceb_Q063": "Rate how strongly this product description focuses on craft materials.",
    }
    options = {str(i): label for i, label in enumerate(["Very low", "Low", "Moderate", "High", "Very high"])}
    return [(P._render_field(task_meta["dataset"], "description_json", inputs[a]["description_json"]),
             rubrics[tid] + " Use only supplied fields.", options)
            for a in P._resolve_aliases(task_meta)]


def combine_scores(vectors: list[list[float]]) -> tuple[float, bool]:
    if len(vectors) == 1:
        v = vectors[0]
        return sum(v[3:]), max(range(5), key=v.__getitem__) == 0
    left, right = vectors
    greater = sum(p * sum(right[:i]) for i, p in enumerate(left))
    tie = max(range(5), key=left.__getitem__) == max(range(5), key=right.__getitem__)
    return greater, tie


def score_expected_level(probs: list[float]) -> float:
    """Expected ordinal level in [1, 5]; the routing score for S4."""
    if len(probs) != len(S4_LEVELS):
        raise ValueError(f"S4 expects {len(S4_LEVELS)} probabilities, got {len(probs)}")
    return float(sum((i + 1) * p for i, p in enumerate(probs)))


# ---------------------------------------------------------------------------
# Hashes (frozen with the protocol)
# ---------------------------------------------------------------------------

def structure_template_hash(structure_id: str) -> str:
    """Hash of the template text that defines a structure, independent of data."""
    if structure_id == "S1_group_existence":
        payload = {"opts": S1_OPTIONS}
    elif structure_id == "S2_count_witness":
        payload = {"schema": ["none", "only_i", "multi"], "e": _E_RULE, "u": _U_RULE}
    elif structure_id == "S3_field_truncation":
        payload = {"base": BASE_PROTOCOL}
    elif structure_id == "S4_score_1d":
        payload = {"levels": list(S4_LEVELS), "e": _E_RULE, "u": _U_RULE}
    elif structure_id == "S0_pointwise":
        payload = {"base": BASE_PROTOCOL}
    else:
        raise ValueError(f"Unknown structure: {structure_id!r}")
    canon = json.dumps(
        {"source_sha256": P.sha256_text(Path(__file__).read_text()), "v": STRUCTURE_VERSION, "s": structure_id, "p": PRIMITIVE_BY_STRUCTURE[structure_id], **payload},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return P.sha256_text(canon)


def group_key(bucket_id: str, seed: int, k: int, group_index: int) -> str:
    """§5.1 `group_key`: identifies the group construction, independent of tier."""
    return P.sha256_text(f"{STRUCTURE_VERSION}|{bucket_id}|{seed}|{k}|{group_index}")[:32]
