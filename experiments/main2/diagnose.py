"""Supplementary development diagnostics. No new model calls and no threshold fitting."""

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from eval.loaders import load_e16_e17_bundle
from eval.metrics import evaluate
from system.contracts import QueryContract
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import read_rates
from system.layer2.structures import StrictOrderConvolution
from system.layer3.policies import StaticS0, StaticScore
from system.runner import audit_trace, run


@dataclass(frozen=True)
class Band:
    width: float

    def combine(self, left, right):
        p, tie = StrictOrderConvolution().combine(left, right)
        return p, tie or abs(p - 0.5) < self.width


def fanout(bundle, degree, seed):
    """Nested balanced directed subgraphs. Every atom still occurs on both sides."""
    entities = sorted({e for c in bundle.candidates for e in c.entities})
    order = np.random.default_rng(seed).permutation(len(entities))
    rank = dict(zip(entities, order))

    def keep(a, b):
        return 0 < (rank[b] - rank[a]) % len(rank) <= degree

    items = tuple(c for c in bundle.candidates if keep(*c.entities))
    ids = {c.candidate_id for c in items}
    assert len(ids) == len(rank) * degree
    specs = []
    obs = []
    for action, out in zip(bundle.actions, bundle.observations, strict=True):
        members = tuple(i for i in action.members if i in ids)
        if members:
            specs.append(replace(action, members=members))
            obs.append(out)
    return replace(bundle, candidates=items, actions=tuple(specs), observations=tuple(obs))


def scores(cfg):
    for tier in cfg["tiers"]:
        b, t = load_e16_e17_bundle("semceb_Q064", tiers=[tier], snapshot=cfg["snapshot"])
        q = QueryContract(wave_size=cfg["wave_size"])
        for seed in cfg["probes"]["seeds"]:
            for degree in (1, 2, 4, 8, 16, 29):
                sub = fanout(b, degree, seed)
                ids = [i.candidate_id for i in sub.candidates]
                truth = replace(
                    t,
                    labels={x: t.labels[x] for x in ids},
                    clusters={x: t.clusters[x] for x in ids},
                )
                base = run(q, StaticS0(tier), sub)
                m0 = evaluate(base, truth)
                for width in [0, 0.1, 0.2, 0.3, 0.4] if degree == 29 else [0]:
                    out = run(
                        q,
                        StaticScore(tier),
                        sub,
                        combiner=Band(width),
                        admissions={"S4": "Q064 scalar reuse"},
                    )
                    audit_trace(out, sub)
                    assert out.stop_reason == "complete"
                    actions = [a for w in out.traces for a in w.dispatched]
                    assert sum(a.kind == "S4" for a in actions) == 30
                    m = evaluate(out, truth)
                    yield {
                        "tier": tier,
                        "seed": seed,
                        "degree": degree,
                        "width": width,
                        "cr": out.cost / base.cost,
                        "du": (m.utility - m0.utility) / len(ids),
                        "fallback": sum(a.kind == "S0" for a in actions) / len(ids),
                    }


def batches(cfg, ledger):
    """Use E16's pre-existing linear tier rate to backtest the real 4B collection batches."""
    frozen = Snapshot(cfg["snapshot"])
    assert frozen.version == cfg["version"]
    tier = "tdec_4b"
    rows = {}
    for task in frozen.meta["files"]:
        for r in frozen.rows(task, [tier]):
            if r["rate_source"] == "measured":
                rows[r["fingerprint"]] = (task, r["structure"], r["prompt_tokens"])
    rate = read_rates(
        Path("runs/e16-bucket-criteria/active_e02_semceb/cost_ledger.jsonl"), "task_segment"
    )[tier]
    consumed = set()
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for idx, keys, seconds in db.execute(
            "SELECT id,request_keys,seconds FROM attempts ORDER BY id"
        ):
            keys = json.loads(keys)
            if not rows.keys() & set(keys):
                continue
            if consumed.intersection(keys) or not seconds:
                raise ValueError("duplicate or unsettled measurement")
            consumed.update(keys)
            tasks, kinds, tokens = zip(*(rows[key] for key in keys))
            assert len(set(tasks)) == 1 and len(set(kinds)) == 1
            yield {
                "batch": idx,
                "task": tasks[0],
                "kind": kinds[0],
                "size": len(keys),
                "tokens": sum(tokens),
                "actual": seconds,
                "estimate": sum(tokens) * rate / 1e6,
            }
    assert consumed == rows.keys()


def main(folder):
    cfg = json.loads((folder / "manifest.json").read_text())["plan"]
    ledger = Path(cfg["snapshot"]).parent / "observations.sqlite"
    batch = pd.DataFrame(batches(cfg, ledger))
    batch.to_csv(folder / "timing.csv", index=False)
    print(batch.agg({"actual": "sum", "estimate": "sum"}))
    probe = pd.read_csv(folder / "outcomes.csv")
    probe = probe[
        (probe.kind == "S4")
        & (probe.task == "semceb_Q064")
        & (probe["mode"] == "forced")
        & (probe.goal == "U_bal")
    ]
    result = pd.DataFrame(scores(cfg))
    for row in probe.itertuples():
        match = result[(result.tier == row.tier) & (result.degree == 29) & (result.width == 0)]
        assert len(match) == 3 and np.allclose(match.cr, row.cr) and np.allclose(match.du, row.du)
    result.to_csv(folder / "reuse.csv", index=False)
    (folder / "diagnostics.json").write_text(
        json.dumps(
            {
                str(p): sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__), folder / "timing.csv", folder / "reuse.csv"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
