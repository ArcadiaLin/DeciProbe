"""Synthetic priors and permutation used for the recorded queue check."""

import random

import numpy as np

from system.contract import Budgets, QueryContract, ReferenceProtocol
from system.statistics.catalog import Catalog

LO, MID, REF = "tdec_0p8b", "tdec_4b", "tdec_9b"
TIERS = LO, MID, REF


def make_catalog(*, structures=None, pi=0.3, platt=None) -> Catalog:
    rng = np.random.default_rng(0)

    def sig(m1, m0):
        return {
            1: np.sort(np.clip(rng.normal(m1, 0.12, 400), 0, 1)),
            0: np.sort(np.clip(rng.normal(m0, 0.12, 400), 0, 1)),
        }

    return Catalog(
        task="synth",
        reference={"tier": REF, "threshold": 0.5, "protocol": "synth", "tie_rule": "ge"},
        tiers=TIERS,
        platt=platt or {t: (1.0, 0.0) for t in TIERS},
        signal={LO: sig(0.72, 0.22), MID: sig(0.78, 0.18)},
        transitions={},
        selectivity_prior=pi,
        selectivity_n=800,
        map_prior={t: (np.zeros(2), np.eye(2) * 0.25) for t in TIERS},
        structures=structures or {},
    )


def contract(**kw) -> QueryContract:
    b = kw.pop("budgets", None) or Budgets(
        exec=kw.pop("exec", float("inf")), tune=kw.pop("tune", 0.0), part=kw.pop("part", 0.0)
    )
    return QueryContract(
        budgets=b, reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="synth"), **kw
    )


def seeded_permutation(cids, seed: int) -> list[str]:
    order = sorted(cids)
    random.Random(seed).shuffle(order)
    return order
