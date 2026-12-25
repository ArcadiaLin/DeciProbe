"""Regenerate the synthetic queue signatures from the pre-consolidation tag only.

From a checkout of 03fe46d, set PYTHONPATH=. and pass this script by absolute
path. Standard output is the JSON reference. No real inputs or model calls.
"""

import hashlib
import json

from tests.v3 import test_unified_pointwise as original

native = original.native
records = {}
case = ""


def capture(problem, menu, raw, spec, settings):
    result, trace, mixed = native(problem, menu, raw, spec, settings)
    payload = [trace, result.stop_reason, round(result.exec_cost * original.NS), result.returned]
    assert spec.name not in records[case]
    records[case][spec.name] = hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()
    return result, trace, mixed


original.native = capture
for k, cap, fp in [(None, 80_000, 1), (None, 2_897, 5), (7, 40_000, 1), (23, 3_921, 5)]:
    case = f"{k}-{cap}-{fp}"
    records[case] = {}
    original.test_registered_native_queues_match_every_paid_sub_batch(k, cap, fp)
case = "nonmonotone"
records[case] = {}
original.test_nonmonotone_bills_match_native_tail_repricing()
print(
    json.dumps(
        {"pool": original.adaptive_pointwise.POOL, "cases": records}, sort_keys=True, indent=2
    )
)
