"""§2.4. Matched, paid pilots for a global vs a per-bucket structure decision."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import fsum
from pathlib import Path

import pandas as pd
import yaml

from eval.loaders import load_e16_e17_bundle, load_pair_map
from eval.metrics import evaluate
from eval.stats import paired_cluster_bootstrap, paired_dyadic_bootstrap
from system.contracts import QueryContract
from system.layer2.acquisition.snapshot import Snapshot
from system.layer3.gates import ExistenceGate, SelectiveVerifyGate
from system.layer3.policies import StaticGroups, StaticS0, batch
from system.runner import audit_trace, run

from .run import compact

HERE = Path(__file__).parent
E16 = Path("runs/e16-bucket-criteria/active_e02_semceb")
COSTS = E16 / "features/feature_cost_summary.json"
KINDS = ("S1", "S2")


def group_map(actions):
    indexed = {}
    seen = set()
    for a in actions:
        name = a.bucket.rsplit("::", 1)[-1]
        if not name or seen.intersection(a.members):
            raise ValueError("overlapping or missing buckets")
        seen.update(a.members)
        indexed[name, a.members] = a
    return indexed


def aligned(s1, s2, ids):
    a, b = group_map(s1), group_map(s2)
    if a.keys() != b.keys() or {x for _, members in a for x in members} != set(ids):
        raise ValueError("expected aligned full coverage")
    return [(name, a[name, members], b[name, members]) for name, members in a]


@dataclass(frozen=True)
class PaidChoice:
    tier: str
    k: int
    seed: int
    local: bool
    count: int
    max_ratio: float

    def prepare(self, state, catalog, contract):
        groups = aligned(*(catalog.groups[self.tier, m, self.k] for m in KINDS), state.candidates)
        buckets = {}
        for name, a, b in groups:
            buckets.setdefault(name, []).append((a, b))
        sample = []
        for pairs in buckets.values():
            usable = [pair for pair in pairs if len(pair[0].members) > 1]
            usable.sort(
                key=lambda pair: sha256(f"{self.seed}|{pair[0].group_key}".encode()).digest()
            )
            if len(usable) < 2 * self.count:
                raise ValueError("not enough disjoint pilot groups")
            sample.extend(pair[j % 2] for j, pair in enumerate(usable[: 2 * self.count]))
        state.memory["study"] = (buckets, sample)

    def choose(self, pairs, state, catalog, contract):
        options = [(1.0, "S0")]
        for kind in KINDS:
            selected = [a for a in pairs if a.kind == kind]
            points = [catalog.point[self.tier, x] for a in selected for x in a.members]
            if any(p.key not in catalog.paid for p in points):
                raise ValueError("unpaid probe")
            # Replay the actual fallback set recorded before auditing the skipped members.
            kept = {p for a in selected for p in state.fallbacks[a.key]}
            unsafe = any(
                p.key not in kept
                and contract.gain(state.decisions[p.members[0]].probability) >= -1e-15
                for p in points
            )
            total = fsum(a.cost for a in selected) + fsum(p.cost for p in points if p.key in kept)
            ratio = total / fsum(p.cost for p in points)
            if not unsafe and ratio <= self.max_ratio:
                options.append((ratio, kind))
        return min(options)[1]

    def propose_wave(self, state, catalog, contract):
        buckets, sample = state.memory["study"]
        todo = batch(state, contract, sample, "pilot groups")
        if todo.actions:
            return todo
        todo = batch(
            state,
            contract,
            (catalog.point[self.tier, x] for a in sample for x in a.members),
            "pilot verification",
        )
        if todo.actions:
            return todo
        if "plan" not in state.memory:
            choices = {}
            rest = []
            sampled = {a.members for a in sample}
            for name, pairs in buckets.items():
                pilot = [
                    a for a in sample if not self.local or a.bucket.rsplit("::", 1)[-1] == name
                ]
                kind = self.choose(pilot, state, catalog, contract)
                choices[name] = kind
                for a, b in pairs:
                    if a.members in sampled:
                        continue
                    if kind == "S0" or len(a.members) == 1:
                        rest.extend(catalog.point[self.tier, x] for x in a.members)
                    else:
                        rest.append(a if kind == "S1" else b)
            state.memory["plan"] = rest, json.dumps(choices, sort_keys=True)
        actions, plan = state.memory["plan"]
        return batch(state, contract, actions, "plan " + plan)


def oracle(options, fee, limit, uniform):
    """Offline cost minimum over fixed-per-bucket plans with an observed total loss cap."""
    names = sorted(options)
    plans = []
    for kinds in product(("S0", *KINDS), repeat=len(names)):
        if uniform and len(set(kinds)) != 1:
            continue
        costs, changes = zip(*(options[n][m] for n, m in zip(names, kinds)))
        if sum(changes) >= -limit:
            plans.append(
                (fsum(costs) + (fee if any(k != "S0" for k in kinds) else 0), -sum(changes), kinds)
            )
    cost, neg, kinds = min(plans)
    return cost, -neg, dict(zip(names, kinds))


def score(cfg, task, tier, b, truth, records, pairs, fee):
    base = records[0][-1]
    ref = set(base.returned)
    ids = [c.candidate_id for c in b.candidates]
    eps = cfg["epsilon_per_candidate"]
    by_id = {x: a.bucket.split("::")[-1] for a in b.actions if a.kind == "S1" for x in a.members}
    opts = {name: {} for name in sorted(set(by_id.values()))}
    rows = []
    for mode, k, seed, plan, pilot_cost, out in records:
        returned = set(out.returned)
        delta = {
            x: (int(x in returned) - int(x in ref)) * out.contract.gain(truth.labels[x])
            for x in ids
        }
        if mode in ("S0", *KINDS):
            for name, alternatives in opts.items():
                alternatives[mode] = (
                    fsum(
                        a.cost
                        for w in out.traces
                        for a in w.dispatched
                        if by_id[a.members[0]] == name
                    ),
                    sum(delta[x] for x in ids if by_id[x] == name),
                )
        feature = 0 if mode == "S0" else fee
        m = evaluate(out, truth, reference=base)
        assert m.unknown == 0 and m.paired_delta == sum(delta.values())
        vals = list(delta.values()), [0] * len(ids)
        if pairs:
            left, right = zip(*(pairs[x] for x in ids))
            ci = paired_dyadic_bootstrap(left, right, *vals, **cfg["bootstrap"])
        else:
            ci = paired_cluster_bootstrap(
                [truth.clusters[x] for x in ids], *vals, **cfg["bootstrap"]
            )
        total = out.cost + feature
        rows.append(
            {
                "task": task,
                "tier": tier,
                "k": k,
                "mode": mode,
                "seed": seed,
                "route": plan,
                "n": len(ids),
                "cost": total,
                "baseline": base.cost,
                "feature": feature,
                "pilot": pilot_cost,
                "cr": total / base.cost,
                "du": ci.difference,
                "lo": ci.low,
                "hi": ci.high,
                "changed": len(returned ^ ref),
                "tp": m.tp,
                "fp": m.fp,
                "fn": m.fn,
                "passed": ci.low >= -eps and total < base.cost - 1e-9,
            }
        )
    for uniform in (True, False):
        cost, du, choices = oracle(opts, fee, eps * len(ids), uniform)
        rows.append(
            {
                "task": task,
                "tier": tier,
                "k": k,
                "mode": "best_fixed" if uniform else "best_mix",
                "seed": 0,
                "route": json.dumps(choices, sort_keys=True),
                "cost": cost,
                "cr": cost / base.cost,
                "du": du / len(ids),
                "baseline": base.cost,
                "n": len(ids),
            }
        )
    return rows


def worker(args):
    dest, task, tier, cfg, study = args
    b, truth = load_e16_e17_bundle(task, tiers=[tier], snapshot=cfg["snapshot"])
    pairs = load_pair_map(b) if task in ("semceb_Q068", "semceb_Q083") else {}
    fees = {
        r["task_id"]: r["bge_m3_gpu_card_sec"] for r in json.loads(COSTS.read_text())["by_task"]
    }
    fee = fees[task] if any("::bge_m3_cos__" in a.bucket for a in b.actions) else 0
    budget = fsum(a.cost for a in b.actions) * 1.001 + fee
    index = {a.key: i for i, a in enumerate(b.actions)}
    results = []
    with gzip.open(dest / f"{task}.{tier}.jsonl.gz", "wt") as stream:
        for k in cfg["k"]:
            paths = [("S0", 0, StaticS0(tier))] + [(m, 0, StaticGroups(tier, m, k)) for m in KINDS]
            for seed in cfg["probes"]["seeds"]:
                for mode in ("pooled", "local"):
                    paths.append(
                        (
                            mode,
                            seed,
                            PaidChoice(
                                tier,
                                k,
                                seed,
                                mode == "local",
                                study["pilot_groups_per_structure"],
                                study["max_ratio"],
                            ),
                        )
                    )
            records = []
            samples = {}
            for mode, seed, policy in paths:
                contract = QueryContract(
                    budget=budget - (fee if mode != "S0" else 0), wave_size=cfg["wave_size"]
                )
                out = run(
                    contract,
                    policy,
                    b,
                    s1_gate=ExistenceGate(cfg["s1_threshold"]),
                    s2_gate=SelectiveVerifyGate(*cfg["s2_thresholds"]),
                )
                audit_trace(out, b)
                waves = compact(out, b, index)
                plan = mode
                pilot = []
                if seed:
                    start = next(
                        j for j, w in enumerate(out.traces) if w.reason.startswith("plan ")
                    )
                    pilot = [a for w in out.traces[:start] for a in w.dispatched]
                    plan = out.traces[start].reason[5:]
                    assert samples.setdefault(seed, pilot) == pilot
                stream.write(
                    json.dumps(
                        {
                            "mode": mode,
                            "k": k,
                            "seed": seed,
                            "waves": waves,
                            "returned": out.returned,
                            "budget": budget,
                            "setup": fee if mode != "S0" else 0,
                        }
                    )
                    + "\n"
                )
                records.append((mode, k, seed, plan, fsum(a.cost for a in pilot), out))
            results.extend(score(cfg, task, tier, b, truth, records, pairs, fee))
    return results


def main(dest):
    study = yaml.safe_load((HERE / "questions.yaml").read_text())
    cfg = yaml.safe_load(Path(study["base"]).read_text())
    frozen = Snapshot(cfg["snapshot"])
    if frozen.version != cfg["version"]:
        raise ValueError("wrong snapshot")
    dest.mkdir(parents=True, exist_ok=False)
    jobs = [(dest, t, m, cfg, study) for t in study["full_queries"] for m in cfg["tiers"]]
    manifest = {
        "plan": study,
        "base": cfg,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "hashes": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), HERE / "run.py", COSTS, Path("uv.lock")]
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with ProcessPoolExecutor(12) as pool:
        rows = [r for task in pool.map(worker, jobs) for r in task]
    pd.DataFrame(rows).to_csv(dest / "routing.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
