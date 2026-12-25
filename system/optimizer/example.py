"""Small, deterministic example of the optimizer used by the comparison host."""

import numpy as np

from system.contract import Budgets, Contract, QueryContract
from system.physical.menu import Mapping, Menu

from .planner import Knowledge, Optimizer
from .selection import Estimate


def example():
    contract = Contract(QueryContract(limit=1, budgets=Budgets(exec=4e-9)))
    menu = Menu(
        ("a", "b"),
        np.array([0.9, 0.1]),
        {7: np.arange(2)},
        ("tdec_2b", "tdec_9b"),
        {0: np.full((2, 64), 2, dtype=np.int64)},
    )
    knowledge = Knowledge(Mapping(1, {0: (1.0, 0.0)}))
    optimizer = Optimizer(contract, menu, knowledge)

    def read(tier, kind, ids):
        if (tier, kind) != (0, "S0"):
            raise ValueError("unavailable request")
        return np.array([0.9, 0.1])[ids]

    # Synthetic calibration inputs for two complete programs. The other generated
    # programs remain ineligible. The read callback is used only at dispatch.
    decision, frozen = optimizer.optimize(
        7,
        read,
        estimates={
            "B_opt_batch/lexical_2b": Estimate((1,), (2,), (0,), "cal"),
            "Stop": Estimate((-1,), (0,), (1,), "cal"),
        },
    )
    return {
        "source": "synthetic",
        "selected": decision.selected,
        "baseline": decision.baseline,
        "status": decision.status,
        "spent_ns": frozen.spent,
        "returned": [menu.keys[i] for i in frozen.result],
        "stop": frozen.stop,
        "batches": [
            {"kind": w.kind, "tier": menu.tier_names[w.tier], "size": len(w.ids), "fee_ns": w.fee}
            for w in frozen.waves
        ],
    }
