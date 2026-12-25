"""Read-only diagnostics separate affordable from worthwhile work."""

from itertools import combinations, product

import numpy as np
import pytest

from experiments.v3_unified.routing_audit import cheapest_fresh, route


def test_one_batch_envelope_matches_all_subsets_and_nonmonotone_widths():
    prices = {
        0: np.array([[9, 2, 7], [8, 2, 4], [6, 4, 2], [7, 1, 2]]),
        2: np.array([[9, 2, 3], [9, 2, 1], [8, 2, 1], [9, 3, 1]]),
    }
    for mask in product((False, True), repeat=4):
        active = np.flatnonzero(mask)
        exact = min(
            (
                sum(table[i, w - 1] for i in subset)
                for table in prices.values()
                for w in (1, 2, 3)
                for subset in combinations(active, w)
            ),
            default=None,
        )
        assert cheapest_fresh(prices, np.array(mask)) == exact
    assert cheapest_fresh(prices, np.ones(4, bool)) == 3


def test_use_only_orders_carried_into_new_dispatch_and_actual_grade_changes():
    prices = {0: np.full((4, 2), 5), 3: np.full((4, 2), 7)}
    doc = {
        "n": 4,
        "limit": None,
        "epsilon": None,
        "judged": 2,
        "closed": 0,
        "cap": 22,
        "spent": 17,
        "tune": 7,
        "stop": "no_offered_prefix",
        "seed": 1,
        "program": "Adaptive/value",
        "waves": [["S0", 0, "scan", [0]], ["S0", 3, "anchor", [0]], ["S0", 0, "scan", [1]]],
        "events": [
            {"kind": "information", "after": 0, "direction": "lexical"},
            {"kind": "information", "after": 1, "direction": "reverse"},
            {"kind": "information", "after": 2, "direction": "lexical"},
            {"kind": "information", "after": 3, "direction": "reverse"},
        ],
    }
    s = route(doc, prices)
    assert s["suggestion_changed"] and not s["scan_order_changed"]
    assert s["affordable_at_stop"] and not s["switch"]
    assert s["anchors"] == 1 and s["fresh_left"] == 2
    doc["events"][2]["direction"] = "reverse"
    doc["waves"][2][1] = 3
    w = route(doc | {"spent": 19}, prices)
    assert w["both_lexical_orders"] and w["switch"] and not w["affordable_at_stop"]
    with pytest.raises(ValueError, match="unmatched"):
        route(doc | {"waves": doc["waves"][1:]}, prices)
