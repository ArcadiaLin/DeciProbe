"""Deterministic, lossless text cleanup utilities for E14 datasets."""
from __future__ import annotations

import html
import re
from typing import Any

_BLOCK_BREAK_RE = re.compile(r"(?i)</?(?:br|p|div|li|tr|h[1-6])\b[^>]*>")
_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and val != val:
        return True
    return False


def clean_plain(val: Any) -> str:
    """Plain-text rendering with trim; empty/null -> '(empty)'."""
    if is_missing(val):
        return "(empty)"
    text = str(val).strip()
    return text if text else "(empty)"


def clean_movie_review(val: Any) -> str:
    """Lossless HTML entity unescape for Rotten Tomatoes reviews (e.g. &#8217; -> ’)."""
    if is_missing(val):
        return "(empty)"
    text = html.unescape(str(val)).replace("\xa0", " ").strip()
    return text if text else "(empty)"


def strip_html_light(val: Any) -> str:
    """Light, deterministic HTML shell stripping for Amazon ESCI product text.

    Preserves all textual content and list/paragraph breaks while removing raw
    markup tags like <p>, <b>, <br>, <li> and decoding HTML entities.
    """
    if is_missing(val):
        return "(empty)"
    text = str(val)
    if not text.strip():
        return "(empty)"
    # Turn structural tags into newlines so adjacent words do not merge
    text = _BLOCK_BREAK_RE.sub("\n", text)
    # Remove remaining inline tags like <b>, <i>, <span>
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()
    return text if text else "(empty)"
