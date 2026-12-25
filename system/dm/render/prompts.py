# Keep the frozen label alphabet, NaN handling and JSON fallback unchanged.
# ruff: noqa: SIM905, PLR0124, BLE001
"""Decision Model (T-Decision-1) prompt builders and wire-format helpers for E16.

Aligned with:
- docs/designs/prompt_structure.md (R/E/U + P/B/D + O modular contract)
- experiments/e14-gold-loss-ladder/src/prompts.py (byte-identical for E14 tasks
  so verified cache reuse of E14 2B/4B/9B predictions passes SHA-256 checks)
- experiments/e10-prototype-v2/prompts_b0.py & experiments/e07-operator-zoo/src/data.py
  (byte-identical for SemCEB D-explore / D-confirm queries so E12 scaled12 2B/4B/9B
  caches and new 0.8B/27B calls see identical inputs)
- /srv/models/t-tech/*/src/tdecision_adapter.py (exact New256 oss-new256-ascii-v1
  single-user-turn wire format and SGLang v0.5.22 /generate payload)
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

PROMPT_VERSION = "e16_dm_v1_e14_aligned"
PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")

DM_PROTOCOL_VARIANTS: tuple[str, ...] = (
    "D1_famA_9seg",
    "D2_famB_g5",
    "D3_spec_9seg_clean",
    "D4_spec_9seg_qpred",
)

# Exact T-Decision-1 New256 ASCII label alphabet (matches official tdecision_adapter.py)
NEW256_LABELS: tuple[str, ...] = tuple(
    """
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN
AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BR BS BT
BU BV BW BX BY CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC
DD DE DF DG DH DI DJ DK DL DM DN DO DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK
EL EM EN EO EP EQ ER ES ET EU EV EW EX EZ FA FB FC FD FE FF FG FH FI FK FL FM FN FO FP FR FS
FT FU FW FX FY GA GB GC GD GE GF GG GH GI GL GM GN GO GP GR GS GT GU GV GW GX GY HA HB HC HD
HE HF HG HH HI HK HL HM HN HO HP HQ HR HS HT HU HV HW HX HY HZ IA IB IC ID IE IF IG IH II IJ
IK IL IM IN IO IP IQ IR IS IT IU IV IW IX IZ JA JB JC JD JE JI JJ JK JM JO JP JR JS JT JU
""".split()
)
NEW256_BINARY_CODES: tuple[str, str] = ("A", "B")

FIELD_LABELS: dict[tuple[str, str], str] = {
    # E14 / E11 external tasks
    ("movie", "review_text"): "Review",
    ("enron", "email_text"): "Email",
    ("fever", "claim_text"): "Claim",
    ("fever", "evidence_text"): "Evidence",
    ("rotowire", "report"): "Game Report",
    ("rotowire", "name"): "Player Name",
    ("esci", "query"): "Shopping Query",
    ("esci", "product_title"): "Product Title",
    ("esci", "product_brand"): "Product Brand",
    ("esci", "product_color"): "Product Color",
    ("esci", "product_bullet_point"): "Product Bullet Points",
    ("esci", "product_description"): "Product Description",
    ("biodex", "title"): "Article Title",
    ("biodex", "fulltext_processed"): "Article Text",
    ("biodex", "name"): "Adverse Reaction",
    # SemCEB development regression (exact match with experiments/e07-operator-zoo/src/data.py)
    ("semceb", "product_title"): "Title",
    ("semceb", "subtitle"): "Subtitle",
    ("semceb", "author"): "Author",
    ("semceb", "features_json"): "Features",
    ("semceb", "description_json"): "Description",
    ("semceb", "details_json"): "Details",
    ("semceb", "review_title"): "Review Title",
    ("semceb", "review_text"): "Review Text",
    ("semceb", "rating"): "Rating",
    ("semceb", "verified_purchase"): "Verified Purchase",
    ("semceb", "helpful_vote"): "Helpful Votes",
    ("semceb", "user_id"): "User ID",
}

DEFAULT_BINARY_OPTIONS: dict[str, str] = {"false": "False", "true": "True"}


def clean_plain(val: Any) -> str:
    """Plain-text rendering matching E14 text_utils.clean_plain byte-for-byte."""
    if val is None or (isinstance(val, float) and val != val):
        return "(empty)"
    text = str(val).strip()
    return text if text else "(empty)"


def render_semceb_field_value(col: str, val: Any) -> str:
    """Render SemCEB column values matching experiments/e07-operator-zoo/src/data.py byte-for-byte."""
    text = "" if val is None or (isinstance(val, float) and val != val) else str(val).strip()
    if not text:
        return "(empty)"
    if not col.endswith("_json"):
        return text
    try:
        obj = json.loads(text)
    except Exception:
        return text
    if isinstance(obj, list):
        items = [str(x).strip() for x in obj if str(x).strip()]
        if not items:
            return "(empty)"
        return "\n".join(f"- {x}" for x in items) if col == "features_json" else "\n".join(items)
    if isinstance(obj, dict):
        lines: list[str] = []
        for k, v in obj.items():
            if isinstance(v, dict):
                lines.append(f"- {k}:")
                for sk, sv in v.items():
                    lines.append(f"  - {sk}: {sv}")
            elif isinstance(v, list):
                lines.append(f"- {k}: " + ", ".join(str(x).strip() for x in v if str(x).strip()))
            else:
                lines.append(f"- {k}: {v}")
        return "\n".join(lines) if lines else "(empty)"
    return str(obj)


def _render_field(dataset: str, col: str, val: Any) -> str:
    if dataset == "semceb":
        return render_semceb_field_value(col, val)
    return clean_plain(val)


def _resolve_aliases(task_meta: dict[str, Any]) -> tuple[str, ...]:
    op = str(task_meta["op"])
    bindings = task_meta["bindings"]
    if op == "filter":
        if "a" in bindings:
            return ("a",)
        keys = list(bindings.keys())
        if len(keys) != 1:
            raise ValueError(f"Filter bindings must have 1 alias, got {keys!r}")
        return (keys[0],)
    if "left_alias" in task_meta and "right_alias" in task_meta:
        return (str(task_meta["left_alias"]), str(task_meta["right_alias"]))
    if "a" in bindings and "b" in bindings and len(bindings) == 2:
        return ("a", "b")
    keys = list(bindings.keys())
    if len(keys) != 2:
        raise ValueError(f"Join bindings must have 2 ordered aliases, got {keys!r}")
    return (keys[0], keys[1])


def format_condition(op: str, raw_pred: str) -> str:
    if op == "filter":
        return PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", raw_pred)
    return PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", raw_pred)


def _json_canon(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _binding_line(task_meta: dict[str, Any]) -> str:
    op = str(task_meta["op"])
    bindings = task_meta["bindings"]
    aliases = _resolve_aliases(task_meta)
    if op == "filter":
        cols = ", ".join(bindings[aliases[0]]["fields"])
        return f"Record := single row; visible fields := {cols}."
    l_alias, r_alias = aliases
    l_cols = ", ".join(bindings[l_alias]["fields"])
    r_cols = ", ".join(bindings[r_alias]["fields"])
    return f"{l_alias} := Left (visible fields := {l_cols}); {r_alias} := Right (visible fields := {r_cols})."


def _famA_data_block(task_meta: dict[str, Any], inputs: dict[str, dict[str, Any]]) -> str:
    op = str(task_meta["op"])
    dataset = str(task_meta["dataset"])
    bindings = task_meta["bindings"]
    aliases = _resolve_aliases(task_meta)
    if op == "filter":
        a0 = aliases[0]
        return "\n".join(
            f"Record.{col}: {_render_field(dataset, col, inputs[a0].get(col))}"
            for col in bindings[a0]["fields"]
        )
    l_alias, r_alias = aliases
    lines = [
        f"Left.{col}: {_render_field(dataset, col, inputs[l_alias].get(col))}"
        for col in bindings[l_alias]["fields"]
    ]
    lines.extend(
        f"Right.{col}: {_render_field(dataset, col, inputs[r_alias].get(col))}"
        for col in bindings[r_alias]["fields"]
    )
    return "\n".join(lines)


def _clean_rec_text(task_meta: dict[str, Any], inputs: dict[str, dict[str, Any]]) -> str:
    op = str(task_meta["op"])
    dataset = str(task_meta["dataset"])
    bindings = task_meta["bindings"]
    aliases = _resolve_aliases(task_meta)
    if op == "filter":
        a0 = aliases[0]
        blocks = [
            f"### {FIELD_LABELS.get((dataset, col), col)} ({col})\n"
            f"{_render_field(dataset, col, inputs[a0].get(col))}"
            for col in bindings[a0]["fields"]
        ]
        return "\n\n".join(blocks)
    l_alias, r_alias = aliases
    l_blocks = [
        f"### {l_alias}.{col} ({FIELD_LABELS.get((dataset, col), col)})\n"
        f"{_render_field(dataset, col, inputs[l_alias].get(col))}"
        for col in bindings[l_alias]["fields"]
    ]
    r_blocks = [
        f"### {r_alias}.{col} ({FIELD_LABELS.get((dataset, col), col)})\n"
        f"{_render_field(dataset, col, inputs[r_alias].get(col))}"
        for col in bindings[r_alias]["fields"]
    ]
    return (
        f"[Left Record ({l_alias})]\n"
        + "\n\n".join(l_blocks)
        + f"\n\n[Right Record ({r_alias})]\n"
        + "\n\n".join(r_blocks)
    )


def semceb_d_item_to_task_and_inputs(
    qid: str, raw_filter: str, d_item: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Convert an E10/E12 `load_d_query_items` record into E16 `(task_meta, inputs)`."""
    if not d_item["is_join"]:
        task_meta = {
            "id": qid,
            "dataset": "semceb",
            "op": "filter",
            "predicate": raw_filter,
            "bindings": {"a": {"fields": list(d_item["cols"])}},
        }
        inputs = {"a": dict(d_item["raw_row"])}
        return task_meta, inputs
    l_alias = str(d_item["l_alias"])
    r_alias = str(d_item["r_alias"])
    # For self-joins where l_alias != r_alias (e.g. p1, p2), keys are distinct.
    task_meta = {
        "id": qid,
        "dataset": "semceb",
        "op": "join",
        "predicate": raw_filter,
        "left_alias": l_alias,
        "right_alias": r_alias,
        "bindings": {
            l_alias: {"fields": list(d_item["l_cols"])},
            r_alias: {"fields": list(d_item["r_cols"])},
        },
    }
    inputs = {
        l_alias: dict(d_item["raw_left"]),
        r_alias: dict(d_item["raw_right"]),
    }
    return task_meta, inputs


def build_tdecision_item(
    variant: str,
    task_meta: dict[str, Any],
    inputs: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, str]]:
    """Build (state, question, options) for T-Decision-1 pointwise noul.

    Frozen protocols:
    - D1_famA_9seg       -> T-Decision-1-9B
    - D4_spec_9seg_qpred -> T-Decision-1-4B
    - D2_famB_g5         -> T-Decision-1-2B
    (T-Decision-1-0.8B and T-Decision-1-27B select from D1/D2/D3/D4 on selection split.)
    """
    is_join = str(task_meta["op"]) == "join"
    cond = format_condition(str(task_meta["op"]), str(task_meta["predicate"]))
    role = (
        "Judge an ordered semantic join."
        if is_join
        else "Judge a semantic filter on a single record."
    )
    e_rule = "Use only the supplied fields. Require support for every constraint."
    u_rule = (
        "Missing evidence does not establish a positive assertion. "
        "For an explicit 'not mentioned' condition, inspect the complete allowed field view."
    )
    binding = _binding_line(task_meta)
    rec_raw = _clean_rec_text(task_meta, inputs)
    rec = rec_raw if is_join else f"[Record Fields]\n{rec_raw}"

    if variant == "D1_famA_9seg":
        state = f"[P] {cond}\n[B] {binding}\n[D]\n{_famA_data_block(task_meta, inputs)}"
        question = f"[R] {role} Does [P] hold?\n[E] {e_rule}\n[U] {u_rule}"
    elif variant == "D2_famB_g5":
        state = rec
        if is_join:
            question = (
                "Does this (Left, Right) record pair satisfy the condition strictly from the given fields? "
                f"Condition: {cond}"
            )
        else:
            question = (
                "Does this record satisfy the condition strictly from the given fields? "
                f"Condition: {cond}"
            )
    elif variant == "D3_spec_9seg_clean":
        state = f"[P] {cond}\n[B] {binding}\n[D]\n{rec}"
        question = (
            f"[R] {role}\n[E] {e_rule}\n[U] {u_rule}\nDoes [P] hold strictly under [E] and [U]?"
        )
    elif variant == "D4_spec_9seg_qpred":
        state = f"[B] {binding}\n[D]\n{rec}"
        question = (
            f"[R] {role}\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}\n"
            f"[P] {cond}\n"
            "Does [P] hold strictly under [E] and [U]?"
        )
    else:
        raise ValueError(f"Unknown T-Decision protocol variant: {variant!r}")

    return state, question, dict(DEFAULT_BINARY_OPTIONS)


def render_new256_user_content(state: str, question: str, options: dict[str, str]) -> str:
    """Render the exact user-turn content passed to tokenizer.apply_chat_template(..., enable_thinking=False)."""
    if not 2 <= len(options) <= len(NEW256_LABELS):
        raise ValueError(f"Expected 2..256 options for New256 contract, got {len(options)}")
    state_str = _json_canon(state)
    codes = NEW256_LABELS[: len(options)]
    choices = [str(v) if v not in (None, "") else str(k) for k, v in options.items()]
    return (
        "Decide using the state below. Return only the label of the best option.\n"
        f"State:\n{state_str}\nQuestion:\n{question}\nOptions:\n"
        + "\n".join(f"{code}: {choice}" for code, choice in zip(codes, choices))
    )


def encode_new256_prompt(
    tokenizer: Any,
    state: str,
    question: str,
    options: dict[str, str],
    profile_token_ids: list[int] | tuple[int, ...] | None = None,
    verify_single_token: bool = False,
) -> tuple[str, list[int], list[int]]:
    """Apply the official single-user-turn chat template (NO system role, enable_thinking=False).

    Returns `(rendered_prompt, input_ids, label_token_ids)` and optionally verifies the
    official New256 single-token extension invariant against `new256-profile.json`.
    """
    user_content = render_new256_user_content(state, question, options)
    codes = NEW256_LABELS[: len(options)]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = [int(x) for x in tokenizer.encode(prompt, add_special_tokens=False)]

    if verify_single_token or profile_token_ids is None:
        exts = tokenizer([prompt + code for code in codes], add_special_tokens=False)["input_ids"]
        if any(not ids or list(ids[:-1]) != input_ids for ids in exts):
            raise ValueError("New256 single-token invariant violated after assistant prefix")
        ext_label_ids = [int(ids[-1]) for ids in exts]
        if profile_token_ids is not None and ext_label_ids != [
            int(x) for x in profile_token_ids[: len(codes)]
        ]:
            raise ValueError("Rendered label token IDs differ from checkpoint new256-profile.json")
        label_ids = ext_label_ids
    else:
        label_ids = [int(x) for x in profile_token_ids[: len(codes)]]

    return prompt, input_ids, label_ids


def build_sglang_generate_payload(input_ids: list[int], label_ids: list[int]) -> dict[str, Any]:
    """Exact SGLang v0.5.22 /generate payload for single-step New256 logprob readout."""
    return {
        "input_ids": [input_ids],
        "token_ids_logprob": [label_ids],
        "return_logprob": True,
        "logprob_start_len": -1,
        "stream": False,
        "sampling_params": {
            "max_new_tokens": 1,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
        },
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rendered_input_hash(variant: str, state: str, question: str, options: dict[str, str]) -> str:
    """Deterministic hash of the exact rendered DM request content for cache-reuse matching."""
    content = render_new256_user_content(state, question, options)
    return sha256_text(f"{PROMPT_VERSION}\n{variant}\n{content}")


def protocol_hash(variant: str) -> str:
    return sha256_text(f"{PROMPT_VERSION}|oss-new256-ascii-v1|{variant}")


def predicate_hash(op: str, predicate: str, bindings: dict[str, Any]) -> str:
    return sha256_text(_json_canon({"op": op, "predicate": predicate, "bindings": bindings}))
