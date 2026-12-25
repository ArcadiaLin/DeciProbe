import ast
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

from eval.metrics import OBJECTIVES, paired_difference, utility
from eval.stats import Interval, bh_with_ci, paired_cluster_bootstrap, paired_dyadic_bootstrap
from system.contracts import QueryContract
from system.layer3.admission import estimate_plan


@pytest.mark.parametrize("limit", [0, 1, 2, 3, None])
def test_paired_difference_matches_totals(limit):
    ids = set(range(3))
    sets = [
        set(s)
        for k in range(4)
        if limit is None or k <= limit
        for s in combinations(sorted(ids), k)
    ]
    for w, y in product(OBJECTIVES.values(), product([0, 1], repeat=3)):
        contract = QueryContract(limit=limit, weights=w, epsilon=0)
        known = dict(enumerate(y))
        positives = {x for x in ids if known[x]}

        def total(s, positives=positives, y=y, w=w):
            return utility(len(positives & s), len(s - positives), sum(y), limit, w)

        for left, right in product(sets, repeat=2):
            expected = total(left) - total(right)
            assert paired_difference(left, right, known, w) == expected
            plan = estimate_plan(
                "paired", 1, contract, left, {x: known[x] for x in left ^ right}, reference=right
            )
            assert plan.paired_delta == expected and plan.utility is None
            full = estimate_plan(
                "absolute",
                1,
                contract,
                left,
                known,
                expected_target=sum(y) if limit is None else min(sum(y), limit),
            )
            assert full.utility == total(left)


def test_paired_bootstrap_and_multiple_tests():
    a = [1, 3, 1, 2, 1, 1]
    b = np.zeros(6)
    left = list("aabbcc")
    right = list("bcacba")
    ci = paired_cluster_bootstrap(left, a, b)
    assert ci.low > 0 and ci.p == 0
    assert ci == paired_cluster_bootstrap(left, a, b)
    dyadic = paired_dyadic_bootstrap(left, right, a, b)
    assert dyadic.clusters == 3 and dyadic.low > 0 and dyadic.difference == 1.5
    assert dyadic == paired_dyadic_bootstrap(right, left, a, b)
    assert bh_with_ci(
        [ci, dyadic, Interval(0.1, -0.1, 0.2, 0.001, 3), Interval(-1, -2, -0.5, 0.3, 10)]
    ) == [True, True, False, False]
    assert not bh_with_ci([paired_cluster_bootstrap([1, 1], [2, 3], [0, 1])])[0]
    with pytest.raises(ValueError):
        paired_dyadic_bootstrap(left, right, a, b[:-1])


def test_dependency_direction():
    root = Path(__file__).resolve().parents[1] / "system"
    # V2 reuses only the infrastructure interfaces listed in system/v2/README.md.
    # Keep the legacy policy, runner and evaluation modules out of V2.
    shared_interfaces = {
        ("system.v2.api", "system.hardware_cost"): {"HardwareCostSurface"},
        ("system.v2.api", "system.layer2.backends.measured"): {"BoundedDM", "LocalDM"},
        ("system.v2.api", "system.layer2.backends.replay"): {"ReplayBackend"},
        ("system.v2.api", "system.layer2.backends.wave_replay"): {
            "DEFAULT_BATCHES_CSV",
            "WaveSurfaceReplayBackend",
            "load_empirical_residual_multipliers",
        },
        ("system.v2.catalog_build", "system.layer2.acquisition.snapshot"): {"Snapshot"},
        ("system.v2.data", "system.layer2.acquisition.snapshot"): {"Snapshot"},
        ("system.v2.certify", "system.layer3.certification"): {"count_interval"},
        # V3 shares the contract, pure group gates and static replay transport.
        # Only the examples and the execution host may see the backend type.
        ("system.v3.examples", "system.v2.contract"): {
            "Budgets",
            "QueryContract",
            "ReferenceProtocol",
        },
        ("system.v3.model", "system.v2.contract"): {"QueryContract"},
        ("system.v3.model", "system.v2.gates"): {"existence", "witness_gate"},
        ("system.v3.examples", "system.layer2.backends.replay"): {"ReplayBackend"},
        ("system.v3.session", "system.layer2.backends.replay"): {"ReplayBackend"},
        # The unified executor shares the frozen gate, budget and hardware
        # formulas. The adapter below also reproduces the existing batching
        # and confidence-band comparators. Keep the V2 engine, policies,
        # evidence store and data loaders out of the V3 selection loop.
        ("system.v3.prefix_cost", "system.hardware_cost"): {
            "HardwareCostSurface",
            "TierCostTable",
            "_interp_1d",
        },
        ("system.v3.unified.score", "system.hardware_cost"): {"HardwareCostSurface"},
        ("system.v3.unified.score", "system.v2.contract"): {"Budgets"},
        ("system.v3.unified.estimation", "system.v2.gates"): {"existence", "witness_gate"},
        ("system.v3.unified.session", "system.v2.gates"): {"existence", "witness_gate"},
        ("system.v3.unified.pointwise", "system.v2.batching"): {
            "BatchParams",
            "beta_H",
            "choose_wave_size",
        },
        ("system.v3.unified.pointwise", "system.v2.catalog"): {"Catalog"},
        ("system.v3.unified.pointwise", "system.v2.controller"): {"bucket_uncertainty"},
        ("system.v3.unified.pointwise", "system.v2.layer1"): {"Bucket"},
        ("system.v3.unified.pointwise", "system.v2.policies"): {"fit_band"},
    }
    for file in root.rglob("*.py"):
        module = "system." + ".".join(file.relative_to(root).with_suffix("").parts)
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                path = node.module or ""
                if node.level:
                    path = ".".join(module.split(".")[: -node.level] + [path])
                names = (
                    [f"{path.rstrip('.')}.{n.name}" for n in node.names]
                    if path.rstrip(".") == "system"
                    else [path]
                )
            else:
                continue
            for name in names:
                assert name.split(".")[0] != "eval"
                if module.startswith("system.v3.unified."):
                    assert name.split(".")[0] not in {"experiments", "tests"}
                if (module, name) in shared_interfaces:
                    assert isinstance(node, ast.ImportFrom)
                    assert {n.name for n in node.names} <= shared_interfaces[module, name]
                    continue
                # Only the command-line entry may delegate to the layer 2 collector.
                if module == "system.acquisition" and name == "system.layer2.acquisition.engine":
                    continue
                if name.startswith("system.") and module != "system.runner":
                    assert name.split(".")[1] in {module.split(".")[1], "contracts"}, (module, name)
