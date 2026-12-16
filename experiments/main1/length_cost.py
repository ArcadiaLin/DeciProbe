"""Post-hoc Main 1 supplement on the frozen external natural groups. CPU only."""

import json
import subprocess
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.main1.external_gold import DM_TIERS, EXT8_TASKS, PLOT_RC, TIER_LABELS
from experiments.main2.plot import BLUE, GOLD, RED, TEAL, panels, save
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.acquisition.store import store
from system.layer2.backends.loaders.e16_e17 import read_rates

E16 = Path("runs/e16-bucket-criteria/active_e02_semceb")
SAMPLE = E16 / "sample_manifest"
SNAP = Path("runs/acquisition/external-natural-v1")
VERSION = "575dbc25c5b0eb757aa842dd995ad59ea71ef6f77ebf5e9ba30e6d215aa61026"
STORES = [SNAP.with_name(SNAP.name + "-store") / f"gpu{i}.sqlite" for i in (0, 1)]
OUT = Path("runs/main1/length-cost")
FIG = Path("docs/experiments/main1/external-gold/figures")
JOIN = ("biodex_reaction", "esci_exact")
COLORS = [BLUE, TEAL, GOLD, RED]
BANDS = [0, 500, 1000, 2000, 4000, 8000, np.inf]
ST = import_module("experiments.e17-operator-structure.src.structures")


def frozen():
    snap = Snapshot(SNAP)
    if snap.version != VERSION or set(snap.meta["files"]) != set(EXT8_TASKS):
        raise ValueError("unexpected natural development snapshot")
    return snap


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def publish(out, frames, sources, figures, **settings):
    out.mkdir(parents=True, exist_ok=True)
    artifacts = list(figures)
    for name, df in frames.items():
        target = out / f"{name}.csv"
        df.to_csv(target, index=False)
        artifacts.append(target)
    inputs = [
        SNAP / "manifest.json",
        SAMPLE / "tasks.json",
        Path(ST.__file__),
        ST.E16_PROMPTS_PATH,
        *(SAMPLE / "items" / f"{t}.parquet" for t in EXT8_TASKS),
        Path(__file__),
        *sources,
    ]
    manifest = {
        "snapshot": VERSION,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "settings": settings,
        "inputs": {
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p): digest(p) for p in inputs
        },
        "artifacts": {str(p): digest(p) for p in artifacts},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def side_lengths(task, ids):
    """Rendered characters exclude common instructions. Tokens come from actual prompts."""
    meta = next(x for x in json.loads((SAMPLE / "tasks.json").read_text()) if x["id"] == task)
    lengths = {}
    for batch in pq.ParquetFile(SAMPLE / "items" / f"{task}.parquet").iter_batches(
        batch_size=512, columns=["candidate_id", "inputs_json", "group_id", "split"]
    ):
        for row in batch.to_pylist():
            cid = row["candidate_id"]
            if cid not in ids:
                continue
            if row["split"] != "test" or cid in lengths:
                raise ValueError("unexpected candidate split or duplicate")
            data = json.loads(row["inputs_json"])
            # Both natural joins share alias a, keyed by group_id.
            shared = ST.rendered_side_len(meta, "a", data["a"]) if task in JOIN else 0
            member = "b" if task in JOIN else "a"
            lengths[cid] = (
                row["group_id"],
                shared,
                ST.rendered_side_len(meta, member, data[member]),
            )
    if lengths.keys() != ids:
        raise ValueError("missing rendered inputs")
    return lengths


def group_records(snap, task):
    """Yield ordered non-singleton groups with matched S0 readings and length features."""
    rows = list(snap.rows(task))
    points = {t: {} for t in DM_TIERS}
    for row in rows:
        if row["split"] != "test":
            raise ValueError("unexpected split")
        if row["structure"] == "S0":
            points[row["tier"]][row["candidate_id"]] = row
    lengths = side_lengths(task, points[DM_TIERS[0]].keys())
    for row in rows:
        kind = row["structure"]
        if kind == "S0" or len(row["member_item_ids"]) == 1:
            continue
        ids = row["member_item_ids"]
        entities, sh, me = zip(*(lengths[c] for c in ids))
        if task in JOIN and (len(set(entities)) != 1 or len(set(sh)) != 1):
            raise ValueError("group does not share an entity")
        tier = row["tier"]
        pts = [points[tier][c] for c in ids]
        s0 = sum(p["prompt_tokens"] for p in pts)
        info = {
            "task": task,
            "tier": tier,
            "kind": kind,
            "k": row["requested_k"],
            "m": len(ids),
            "bucket": row["bucket_id"].split("::")[-1],
            "shared": sh[0],
            "member": np.mean(me),
            "cluster": entities[0] if task in JOIN else row["group_key"],
            "tokens": row["prompt_tokens"],
            "s0_tokens": s0,
            "group_sec": row["prompt_tokens"] * row["rate"] / 1e6,
            "s0_sec": sum(p["prompt_tokens"] * p["rate"] for p in pts) / 1e6,
        }
        yield info, row, pts


def batch_ledger(snap):
    """Check actual dispatch receipts. A request allocation is not a latency sample."""
    rates = read_rates(E16 / "cost_ledger.jsonl", "task_segment")
    rows = []
    for path in STORES:
        with store(path) as db:
            for i, tier, keys, execution, errors, sec in db.db.execute(
                "SELECT id,model,request_keys,execution,results,seconds FROM attempts ORDER BY id"
            ):
                spec = json.loads(execution)
                task, kind, k = spec["segment"]
                if spec["inventory"] != snap.meta["inventory"] or json.loads(errors) or sec is None:
                    raise ValueError("unmatched or unsettled batch")
                requested = json.loads(keys)
                placeholders = ",".join("?" for _ in requested)
                payload = {
                    key: json.loads(data)
                    for key, data in db.db.execute(
                        f"SELECT key,payload FROM observations WHERE attempt=? AND key IN ({placeholders})",
                        (i, *requested),
                    )
                }
                if len(requested) != len(payload) or set(requested) != payload.keys():
                    raise ValueError("incomplete batch")
                tok = sum(r["tokens"] for r in payload.values())
                billed = sum(r["tokens"] * r["rate"] / 1e6 for r in payload.values())
                if not np.isclose(sec, billed, rtol=1e-9):
                    raise ValueError("batch allocation mismatch")
                rows.append(
                    {
                        "store": path.stem,
                        "batch": i,
                        "task": task,
                        "tier": tier,
                        "kind": kind,
                        "k": k,
                        "n": len(payload),
                        "full": len(payload) == spec["runtime"]["batch_size"],
                        "tokens": tok,
                        "mean_length": tok / len(payload),
                        "seconds": sec,
                        "rate": 1e6 * sec / tok,
                        "predicted": tok * rates[tier] / 1e6,
                    }
                )
    df = pd.DataFrame(rows)
    summary = json.loads(SNAP.with_name(SNAP.name + "-summary.json").read_text())
    if df.n.sum() != summary["counts"]["group_measured"] or not np.isclose(
        df.seconds.sum(), summary["measured_total_card_seconds"], rtol=1e-7
    ):
        raise ValueError("acquisition totals changed")
    return df


def summarize(g):
    out = {
        "groups": len(g),
        "members": g.m.sum(),
        "tok_ratio": g.tokens.sum() / g.s0_tokens.sum(),
        "raw_ratio": g.group_sec.sum() / g.s0_sec.sum(),
        "rate_ratio": (g.group_sec.sum() / g.tokens.sum()) / (g.s0_sec.sum() / g.s0_tokens.sum()),
    }
    for col in ("shared", "member", "tokens"):
        for q in (10, 50, 90):
            out[f"{col}_p{q}"] = g[col].quantile(q / 100)
    return pd.Series(out)


def plot(groups, batches):
    with mpl.rc_context(PLOT_RC):
        fig, l, r = panels("A   BioDEX · shared articles", "B   ESCI · shared queries")
        for ax, task in zip((l, r), JOIN):
            sub = groups[
                (groups.task == task) & (groups.m == groups.k) & (groups.tier == DM_TIERS[2])
            ]
            for (kind, k), g in sub.groupby(["kind", "k"]):
                color = BLUE if kind == "S1" else RED
                share = 100 * g.shared / (g.shared + g.member)
                ax.scatter(
                    share,
                    100 * (1 - g.tokens / g.s0_tokens),
                    s=14,
                    alpha=0.32,
                    c=color,
                    marker="o" if k == 4 else "^",
                    linewidths=0,
                    label=f"{kind}  k={k}",
                )
            ax.set_xlabel("Shared side / (shared + mean member) · characters (%)")
            ax.set_ylabel("Prompt tokens saved before fallback (%)")
            ax.legend(ncol=2, markerscale=1.8)
        save(fig, FIG, "length-sharing")
        fig, l, r = panels("A   S1 · measured batch rates", "B   S2 · measured batch rates")
        for ax, kind in zip((l, r), ("S1", "S2")):
            for tier, color in zip(DM_TIERS, COLORS):
                g = batches[(batches.kind == kind) & (batches.tier == tier)]
                for full, part in g.groupby("full"):
                    ax.scatter(
                        part.mean_length,
                        part.rate,
                        s=13,
                        alpha=0.35,
                        marker="o" if full else "x",
                        color=color,
                    )
                # Connect empirical bands only where full batches exist.
                full = g[g.full]
                bins = pd.cut(full.mean_length, BANDS)
                band = full.groupby(bins, observed=True)[["mean_length", "seconds", "tokens"]].sum()
                ax.plot(
                    full.groupby(bins, observed=True).mean_length.mean(),
                    1e6 * band.seconds / band.tokens,
                    "o-",
                    color=color,
                    label=TIER_LABELS[tier],
                    lw=1.5,
                    ms=4,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([300, 1000, 3000, 10000, 20000], ["300", "1k", "3k", "10k", "20k"])
            ax.set_yticks([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"])
            ax.set_xlabel("Mean prompt tokens per request · log scale")
            ax.set_ylabel("GPU seconds per million tokens · log scale")
            ax.legend(ncol=2)
        save(fig, FIG, "length-rate")


def main():
    snap = frozen()
    batches = batch_ledger(snap)
    groups = pd.DataFrame(info for task in EXT8_TASKS for info, _, _ in group_records(snap, task))
    summary = (
        groups.groupby(["task", "tier", "kind", "k"])
        .apply(summarize, include_groups=False)
        .reset_index()
    )

    def aggregate(keys):
        result = (
            batches.groupby(keys, observed=True)
            .agg(
                batches=("n", "size"),
                requests=("n", "sum"),
                tokens=("tokens", "sum"),
                seconds=("seconds", "sum"),
                predicted=("predicted", "sum"),
            )
            .reset_index()
        )
        result["error"] = result.predicted / result.seconds - 1
        result["rate"] = 1e6 * result.seconds / result.tokens
        return result

    by_batch = aggregate(["task", "tier", "kind", "k", "full"])
    bands = aggregate([pd.cut(batches.mean_length, BANDS), "full"])
    plot(groups, batches)
    publish(
        OUT,
        {
            "group_costs": summary,
            "batches": batches,
            "batch_costs": by_batch,
            "length_bands": bands,
        },
        [*STORES, E16 / "cost_ledger.jsonl", SNAP.with_name(SNAP.name + "-summary.json")],
        [FIG / "length-sharing.png", FIG / "length-rate.png"],
        tiers=DM_TIERS,
        scope="natural non-singletons",
    )


if __name__ == "__main__":
    main()
