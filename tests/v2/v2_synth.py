"""Synthetic fixtures for System V2 tests (no data files, no labels in the controller path)."""

from __future__ import annotations

import json
import random

import numpy as np

from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.v2.catalog import Catalog, StructureStats
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol

LO, MID, REF = "tdec_0p8b", "tdec_4b", "tdec_9b"
TIERS = (LO, MID, REF)
RATE = {LO: 1.0, MID: 3.0, REF: 8.0}  # per 1000 tokens


def akey(tier, kind, k, ident):
    return json.dumps([tier, kind, k, ident], separators=(",", ":"))


def make_bundle(
    n=40,
    *,
    seed=0,
    pos_rate=0.3,
    tokens=1000,
    groups=(),  # list of (kind, tier, members tuple, probs tuple)
    feature=True,
    q_override=None,
):
    """Candidates c00..; S0 for each tier; reference truth drives tier scores with noise."""
    rng = random.Random(seed)
    cands, actions, obs = [], [], []
    truth = {}
    for i in range(n):
        cid = f"c{i:03d}"
        y = int(rng.random() < pos_rate)
        truth[cid] = y
        feats = (("bm25", float(rng.random() + y)),) if feature else ()
        cands.append(Candidate(cid, None, feats, "", ()))
        for t in TIERS:
            if t == REF:
                q = 0.9 if y else 0.1
            else:
                noise = 0.25 if t == LO else 0.12
                q = min(0.99, max(0.01, (0.75 if y else 0.2) + rng.uniform(-noise, noise)))
            if q_override and (t, cid) in q_override:
                q = q_override[t, cid]
            k = akey(t, "S0", 0, cid)
            actions.append(ActionSpec(k, "S0", t, (cid,), tokens, RATE[t] * tokens / 1000, fingerprint=k))
            obs.append(Observation(k, (1 - q, q)))
    for kind, tier, members, probs in groups:
        gk = "g" + "-".join(members) + kind
        k = akey(tier, kind, len(members), gk)
        toks = tokens + 100 * len(members)
        actions.append(ActionSpec(k, kind, tier, tuple(members), toks, RATE[tier] * toks / 1000 * 0.5, gk, len(members), "b::s::all", fingerprint=k))
        obs.append(Observation(k, tuple(probs)))
    return ReplayBundle(tuple(cands), tuple(actions), tuple(obs)), truth


def make_catalog(*, structures=None, pi=0.3, platt=None) -> Catalog:
    rng = np.random.default_rng(0)

    def sig(m1, m0):
        return {1: np.sort(np.clip(rng.normal(m1, 0.12, 400), 0, 1)), 0: np.sort(np.clip(rng.normal(m0, 0.12, 400), 0, 1))}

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


def struct_stats(kind, tier, k, *, open_by_class=(0.1, 0.9, 1.0), skip=0.05):
    if kind == "S1":
        branch = {c: {"closed": 1 - o, "open": o} for c, o in zip((0, 1, 2), open_by_class, strict=True)}
    else:
        branch = {0: {"close": 0.85, "one": 0.1, "expand": 0.05}, 1: {"close": 0.1, "one": 0.8, "expand": 0.1}, 2: {"close": 0.05, "one": 0.25, "expand": 0.7}}
    nm = {(c, y): 100 for c in (0, 1, 2) for y in (0, 1)}
    sk = {(c, y): np.linspace(0.05, 0.6, 20) for c in (0, 1, 2) for y in (0, 1)}
    ns = {(c, y): int(100 * skip) for c in (0, 1, 2) for y in (0, 1)}
    return StructureStats(kind, tier, k, (100, 100, 100), branch, nm, sk, ns, 1.0, 9.0, 300)


def contract(**kw) -> QueryContract:
    b = kw.pop("budgets", None) or Budgets(exec=kw.pop("exec", float("inf")), tune=kw.pop("tune", 0.0), part=kw.pop("part", 0.0))
    return QueryContract(budgets=b, reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="synth"), **kw)
