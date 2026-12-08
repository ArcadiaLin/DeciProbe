"""Unified, domain-agnostic prompt builders for E14 (3 DM tiers + 3 Qwen4 tiers).

Design guarantees:
- Qwen4 (off / low / high) share 100% identical (system_prompt, user_prompt) text.
  Only `reasoning_effort` (and `<answer>` prefill for `off`) varies across tiers.
- Enron and Rotowire (system_prompt, user_prompt) are byte-identical to E13's
  `e2_v1_4rules` prompt builder so verified read-only reuse of E13 Qwen4-high
  predictions is cryptographically checkable via SHA-256.
- T-Decision-1 (2B / 4B / 9B) use the exact frozen B0 protocols from
  `docs/designs/model-cost-catalog.md` (`D2_famB_g5`, `D4_spec_9seg_qpred`,
  `D1_famA_9seg`) with clean, domain-agnostic field rendering.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .text_utils import clean_plain

PROMPT_VERSION = "e14_v1_aligned"
ANSWER_TAG_RE = re.compile(r"<answer>\s*(TRUE|FALSE)\s*</answer>", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")

# Exact frozen E02/E13 e2_v1_4rules system prompts
SYSTEM_PROMPT_FILTER = (
    "You are a precise data-filtering judge. Decide whether the given record satisfies the filter condition.\n\n"
    "Rules:\n"
    "1. Rely strictly on the provided record fields; do not assume unsupported facts.\n"
    "2. Output TRUE only if all required constraints are supported by the fields; otherwise output FALSE.\n"
    "3. For negation conditions (e.g., 'does not mention X'), if X is absent from the provided fields, output TRUE.\n"
    "4. Keep your reasoning brief and output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
)

SYSTEM_PROMPT_JOIN = (
    "You are a precise semantic-join judge. Decide whether the (Left, Right) record pair satisfies the join condition.\n\n"
    "Rules:\n"
    "1. Rely strictly on the provided Left and Right fields; do not assume unsupported facts.\n"
    "2. Respect the roles and direction of Left vs Right. Output TRUE only if the stated relationship holds; "
    "do not match merely because both belong to a similar broad category.\n"
    "3. For negation or difference conditions, verify them explicitly against both records.\n"
    "4. Keep your reasoning brief and output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
)

FIELD_LABELS: dict[tuple[str, str], str] = {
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
}


def parse_verdict(text: str | None) -> int | None:
    if not text:
        return None
    matches = ANSWER_TAG_RE.findall(text)
    if not matches:
        return None
    return 1 if matches[-1].upper() == "TRUE" else 0


def format_condition(op: str, raw_pred: str) -> str:
    if op == "filter":
        return PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", raw_pred)
    return PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", raw_pred)


def build_qwen4_messages(task_meta: dict[str, Any], inputs: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) shared by Qwen4 off / low / high.

    Matches E13 `build_e11_prompt` byte-for-byte for E11 tasks (Enron, Rotowire, FEVER).
    """
    op = str(task_meta["op"])
    dataset = str(task_meta["dataset"])
    cond = format_condition(op, str(task_meta["predicate"]))
    bindings = task_meta["bindings"]

    if op == "filter":
        alias = "a"
        fields = list(bindings[alias]["fields"])
        blocks = []
        for col in fields:
            label = FIELD_LABELS.get((dataset, col), col)
            blocks.append(f"### {label} ({col})\n{clean_plain(inputs[alias].get(col))}")
        user_prompt = (
            f"[Condition]\n{cond}\n\n"
            f"[Record Fields]\n" + "\n\n".join(blocks) + "\n\n"
            "[Task]\nDoes the record satisfy [Condition] based strictly on [Record Fields]?\n"
            "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        return SYSTEM_PROMPT_FILTER, user_prompt

    if op == "join":
        l_alias, r_alias = "a", "b"
        l_fields = list(bindings[l_alias]["fields"])
        r_fields = list(bindings[r_alias]["fields"])
        l_blocks = [
            f"### {l_alias}.{col} ({FIELD_LABELS.get((dataset, col), col)})\n"
            f"{clean_plain(inputs[l_alias].get(col))}"
            for col in l_fields
        ]
        r_blocks = [
            f"### {r_alias}.{col} ({FIELD_LABELS.get((dataset, col), col)})\n"
            f"{clean_plain(inputs[r_alias].get(col))}"
            for col in r_fields
        ]
        user_prompt = (
            f"[Condition]\n{cond}\n\n"
            f"[Left Record ({l_alias})]\n" + "\n\n".join(l_blocks) + "\n\n"
            f"[Right Record ({r_alias})]\n" + "\n\n".join(r_blocks) + "\n\n"
            "[Task]\nDoes the (Left, Right) record pair satisfy [Condition] based strictly on the fields above?\n"
            "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        return SYSTEM_PROMPT_JOIN, user_prompt

    raise ValueError(f"Unsupported op={op!r}")


def prompt_sha256(system_prompt: str, user_prompt: str) -> str:
    h = hashlib.sha256()
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\n---USER---\n")
    h.update(user_prompt.encode("utf-8"))
    return h.hexdigest()


def build_qwen4_off_prompt(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    answer_prefix: str = "<answer>",
) -> tuple[str, list[int]]:
    """Build Qwen4 native reasoning_effort='off' prompt + <answer> prefill for 1-tok logprob."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    base = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    full = base + answer_prefix
    input_ids = tokenizer.encode(full, add_special_tokens=False)
    return full, input_ids


def _binding_line(task_meta: dict[str, Any]) -> str:
    op = str(task_meta["op"])
    bindings = task_meta["bindings"]
    if op == "filter":
        cols = ", ".join(bindings["a"]["fields"])
        return f"Record := single row; visible fields := {cols}."
    l_cols = ", ".join(bindings["a"]["fields"])
    r_cols = ", ".join(bindings["b"]["fields"])
    return f"a := Left (visible fields := {l_cols}); b := Right (visible fields := {r_cols})."


def _famA_data_block(task_meta: dict[str, Any], inputs: dict[str, dict[str, Any]]) -> str:
    op = str(task_meta["op"])
    bindings = task_meta["bindings"]
    if op == "filter":
        return "\n".join(
            f"Record.{col}: {clean_plain(inputs['a'].get(col))}"
            for col in bindings["a"]["fields"]
        )
    lines = [
        f"Left.{col}: {clean_plain(inputs['a'].get(col))}"
        for col in bindings["a"]["fields"]
    ]
    lines.extend(
        f"Right.{col}: {clean_plain(inputs['b'].get(col))}"
        for col in bindings["b"]["fields"]
    )
    return "\n".join(lines)


def _clean_rec_text(task_meta: dict[str, Any], inputs: dict[str, dict[str, Any]]) -> str:
    op = str(task_meta["op"])
    dataset = str(task_meta["dataset"])
    bindings = task_meta["bindings"]
    if op == "filter":
        blocks = [
            f"### {FIELD_LABELS.get((dataset, col), col)} ({col})\n{clean_plain(inputs['a'].get(col))}"
            for col in bindings["a"]["fields"]
        ]
        return "\n\n".join(blocks)
    l_blocks = [
        f"### a.{col} ({FIELD_LABELS.get((dataset, col), col)})\n{clean_plain(inputs['a'].get(col))}"
        for col in bindings["a"]["fields"]
    ]
    r_blocks = [
        f"### b.{col} ({FIELD_LABELS.get((dataset, col), col)})\n{clean_plain(inputs['b'].get(col))}"
        for col in bindings["b"]["fields"]
    ]
    return (
        "[Left Record (a)]\n" + "\n\n".join(l_blocks)
        + "\n\n[Right Record (b)]\n" + "\n\n".join(r_blocks)
    )


def build_tdecision_item(
    variant: str,
    task_meta: dict[str, Any],
    inputs: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, str]]:
    """Build (state, question, options) for T-Decision-1 aligned with frozen E10/E12 protocols.

    - D1_famA_9seg       -> T-Decision-1-9B
    - D4_spec_9seg_qpred -> T-Decision-1-4B
    - D2_famB_g5         -> T-Decision-1-2B
    """
    is_join = str(task_meta["op"]) == "join"
    cond = format_condition(str(task_meta["op"]), str(task_meta["predicate"]))
    role = "Judge an ordered semantic join." if is_join else "Judge a semantic filter on a single record."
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
        question = (
            f"[R] {role} Does [P] hold?\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}"
        )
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
        raise ValueError(f"Unknown T-Decision variant: {variant!r}")

    return state, question, {"false": "False", "true": "True"}
