"""Controlled Gemini Decision input quotes and local v2 wave prices. No API client.

All token counts, readouts, shared-layout equivalence and exchange rates in
this fixture are construction inputs. They are not observations of a service.
"""

from __future__ import annotations

import argparse
from fractions import Fraction as F
from pathlib import Path

from experiments.v3_pilot import LOW, PRICING, REF, SURFACE, load, write
from system.contracts import ActionSpec, Observation
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import digest, file_hash
from system.v2.contract import Budgets, QueryContract
from system.v3.confirmation_bounds import Assumptions, Confirmation, hit_bound
from system.v3.contract import Contract, compile_contract
from system.v3.heterogeneous import (
    Aligned,
    Caps,
    DecisionOrder,
    DecisionSession,
    Grant,
    MixedLedger,
    OrderReceipt,
    Resources,
    Slot,
    SlotReading,
    Tariff,
)
from system.v3.waves import Prices

N = 32
SHARED = 1024
PRIVATE = 96
S2_OVERHEAD = 64
TARIFF = Tariff(F(1, 10))
MODEL = "gemini-decision-2"


def layout(j):
    return DecisionOrder(
        MODEL,
        "synthetic-revision",
        "binary",
        "controlled-v1",
        f"synthetic shared input {j}",
        SHARED,
        tuple(
            Slot(f"q{i}", f"{j}/{i}", f"Predicate {i}?", PRIVATE, allow_direct=True)
            for i in range(4)
        ),
        "fixture",
    )


def quotes(surface, order):
    cloud = N * TARIFF.quote(order).usd
    out = {}
    for tier in (LOW, REF):
        c0 = F(surface.call_cost(tier, "S0", SHARED + PRIVATE, N))
        c2 = F(surface.call_cost(tier, "S2", SHARED + 4 * PRIVATE + S2_OVERHEAD, N))
        costs = {"S0": 4 * c0, "closed": c2, "witness": c2 + c0, "expanded": c2 + 4 * c0}
        out[tier] = {
            name: {"gpu_s": str(N * x), "tie_usd_per_gpu_hour": str(3600 * cloud / (N * x))}
            for name, x in costs.items()
        }
    return out


def direct(q):
    return ActionSpec(
        q.candidate,
        "S0",
        REF,
        (q.candidate,),
        SHARED + PRIVATE,
        0,
        fingerprint="local/" + q.candidate,
    )


def mixed(orders, prices, n):
    """A common synthetic bit is confirmed by either backend, exactly one per block."""
    cloud, local = orders[:n], orders[n:]
    batch = [direct(q) for o in local for q in o.slots]
    # Same public shape for every local call. Full W32 waves, one actual-width tail.
    waves = [batch[j : j + 32] for j in range(0, len(batch), 32)]
    gpu = sum((F(prices(a, len(w))) for w in waves for a in w), F())
    cost = Resources(gpu, sum(TARIFF.quote(o).usd for o in cloud))
    p = compile_contract(Contract(QueryContract(op="join", budgets=Budgets(exec=100))))
    grant = Grant("hybrid", frozenset(o.fingerprint for o in cloud))
    domain = frozenset(q.candidate for o in orders for q in o.slots)
    session = DecisionSession(p, MixedLedger(Caps(cost)), TARIFF, grant=grant, domain=domain)

    def signal(c):
        return (0.0, 1.0) if c.endswith("/0") else (1.0, 0.0)

    for order in cloud:
        align = Aligned(
            order.fingerprint, p.query.reference, "synthetic known identity", (1.0, 0.0)
        )
        ticket = session.reserve(order, mapping=align)
        replies = tuple(SlotReading(q.key, signal(q.candidate)) for q in order.slots)
        session.settle(ticket, OrderReceipt(ticket, TARIFF.quote(order).usd, replies))
    for w in waves:
        session.reference_wave(
            w,
            prices,
            lambda actions: tuple(Observation(a.key, signal(a.members[0])) for a in actions),
        )
    if set(session.freeze()) != {f"{j}/0" for j in range(N)} or session.ledger.used() != cost:
        raise ValueError("incorrect synthetic decision, duplicate charge or cost")
    return cost


def example_bound():
    # A different, independent confirmation experiment. No MultiQ slots.
    menu = [
        Confirmation(str(i), p, ((g, 0), (0, d)))
        for i, (p, g, d) in enumerate(
            ((F(4, 5), 2, 3), (F(3, 5), 2, 2), (F(1, 2), 1, 3), (F(2, 5), 2, 1), (F(1, 4), 1, 1))
        )
    ]
    result = {}
    for bins in (None, 16, 128):
        b = hit_bound(
            menu,
            (2, 2),
            [(F(1, 4), F(1, 4)), (F(3, 10), F(1, 5)), (F(1, 2), F(1, 2))],
            2,
            assumptions=Assumptions(True, True, True, True),
            bins=bins,
        )
        result[str(bins)] = {
            "prefix": list(map(str, b.prefix)),
            "upper": str(b.upper),
            "rounding_slack": str(b.rounding_slack),
        }
    return result


def run():
    surface = HardwareCostSurface.load(SURFACE)
    if surface.version != PRICING:
        raise ValueError("changed v2 tariff")
    orders = [layout(j) for j in range(N)]
    prices = Prices(surface.call_cost)
    curve = [mixed(orders, prices, n) for n in range(N + 1)]
    cap = Caps(curve[N // 2], F(3, 2))
    return {
        "scope": "controlled offline input-token tariff and local CPU v2 replay",
        "source": file_hash(Path(__file__)),
        "pricing": PRICING,
        "adapter": file_hash(Path("system/v3/heterogeneous.py")),
        "bounds": file_hash(Path("system/v3/confirmation_bounds.py")),
        "dependencies": {
            p: file_hash(Path(p))
            for p in (
                "system/v3/calibration.py",
                "system/v3/tuning.py",
                "system/v3/contract.py",
                "system/v3/model.py",
                "system/v3/waves.py",
                "system/hardware_cost.py",
                "system/v2/contract.py",
                "experiments/v3_pilot.py",
                "uv.lock",
            )
        },
        "model": MODEL,
        "price_per_million": str(TARIFF.usd_per_million),
        "fingerprints": [o.fingerprint for o in orders],
        "single_tokens": orders[0].separate_tokens,
        "mq_tokens": orders[0].tokens,
        "s2_tokens": SHARED + 4 * PRIVATE + S2_OVERHEAD,
        "local": quotes(surface, orders[0]),
        "curve": [
            {
                "orders": j,
                "gpu_s": str(c.gpu_s),
                "usd": str(c.usd),
                "at_1.50": str(cap.dollars(c)),
                "nondominated": not any(x != c and x.within(c) for x in curve),
            }
            for j, c in enumerate(curve)
        ],
        "feasible_at_middle": [j for j, c in enumerate(curve) if cap.permits(c)],
        "independent_example": example_bound(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.verify:
        if digest(load(args.out)) != digest(result):
            raise ValueError("changed cloud fixture")
        print("PASS independent bounds and 33 synthetic two-resource paths")
    else:
        write(args.out, result)


if __name__ == "__main__":
    main()
