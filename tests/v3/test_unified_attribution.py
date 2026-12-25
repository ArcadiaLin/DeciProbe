"""Post-freeze loss analysis and cross-run eligibility checks."""

from itertools import product

import numpy as np
import pytest

from experiments.v3_unified.attribution import aligned, breakdown
from experiments.v3_unified.metrics import score
from system.v2.contract import QueryContract


def mixed_path():
    return {
        "n": 8,
        "limit": None,
        "result": [1, 3, 5],
        "closed": 1,
        "waves": [
            ["S1", 0, "reduce", [0]],
            ["S0", 0, "verify", [2, 4]],
            ["S0", 0, "scan", [1, 3, 5, 6]],
            ["S0", 1, "upgrade", [3, 4]],
            ["S0", 3, "upgrade", [5, 6]],
        ],
        "events": [{"kind": "reviews", "clipped": 3}, {"kind": "scan"}],
        "epsilon": 2,
    }


@pytest.mark.parametrize("fp", [1, 5])
def test_unknown_reference_envelope_is_exact_for_each_completion_class(fp):
    doc = mixed_path()
    q = QueryContract(l_fp=fp)
    actual = []
    for unknown in product((0, 1), repeat=6):
        # Last tier 3 is the reference. Leave all other bits unrestricted.
        y = np.array([*unknown[:5], 1, 0, unknown[5]], bool)
        ref = score(q, np.asarray(doc["result"]), y)
        row = breakdown(doc | {"ref": ref}, y, fp)
        actual.append(row["loss"])
        assert row["loss"] == ref["loss"] == row["fp_cost"] + row["fn_cost"]
        assert row["missing_loss"] == 2 * (int(y[0]) + int(y[7]))
        assert row["reference_n"] == 2 and row["reference_loss"] == 0
        assert row["group_low_loss"] == 2 * y[2]
        assert row["group_upgrade_loss"] == 2 * y[4]
        assert row["single_low_loss"] == fp * (not y[1])
        assert row["single_upgrade_loss"] == fp * (not y[3])
        assert row["untouched"] == 1 and row["closed"] == 1
        assert row["clipped"] == 3 and row["within"] == (ref["loss"] <= 2)
        assert row["ceiling"] == 2 * fp + 4 * 2 and not row["worst_within"]
    assert min(actual) == 0 and max(actual) == 2 * fp + 4 * 2


def test_loss_analysis_rejects_unsupported_scope_and_inconsistent_receipts():
    doc = mixed_path()
    y = np.zeros(8, bool)
    with pytest.raises(ValueError, match="finite K"):
        breakdown(doc | {"limit": 3}, y, 1)
    with pytest.raises(ValueError, match="unexpected admission"):
        breakdown(doc, y, 1)
    y[5] = True
    with pytest.raises(ValueError, match="admission"):
        breakdown(doc | {"result": [5, 7]}, y, 1)
    with pytest.raises(ValueError, match="attribution"):
        breakdown(doc | {"ref": {"loss": 0}}, y, 1)


def test_static_alignment_skips_different_stopping_rules_and_batchers():
    assert aligned("Stripe/lexical/03", "limit") == "lexical-03"
    assert aligned("B_opt_batch/lexical_9b", "logical") == "lexical-3"
    assert aligned("B_opt_batch/fixed_0p8b", "bal") == "random-0"
    assert aligned("B_opt_batch/fixed_0p8b", "limit") is None
    assert aligned("B64/lexical_2b", "bal") is None
    assert aligned("Adaptive/reuse", "direct") is None
