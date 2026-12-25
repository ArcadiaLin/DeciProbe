"""Reject sealed historical splits before offline input preparation."""

SEALED_TOKENS = ("sealed_fresh_holdout", "frozen_splits.json", "old_V")


def guard_sealed(*paths) -> None:
    for p in paths:
        if any(tok in str(p) for tok in SEALED_TOKENS):
            raise PermissionError(f"sealed confirmation material is not accessible: {p}")
