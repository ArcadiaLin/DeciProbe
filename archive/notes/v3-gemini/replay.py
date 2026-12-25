"""CPU-only reproducibility. Uses a fresh private directory and never calls collect.py."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from shutil import copyfile, copytree

import spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--negative-control",
        action="store_true",
        help="substitute 9B and 4B for G1/G2 and deterministic synthetic test targets",
    )
    parser.add_argument("--cached-queues", action="store_true")
    args = parser.parse_args()
    home = spec.HERE
    work = spec.WORK
    with tempfile.TemporaryDirectory(prefix="teacher-replay-") as temp:
        root = Path(temp)
        # Copy just the necessary inputs. No writable aliases to previous output.
        for p in home.iterdir():
            if p.suffix == ".py" or p.name in {"protocol.md", "estimands.md", "no9.md"}:
                copyfile(p, root / p.name)
        for name in ("plan.json", "index.json"):
            copyfile(work / name, root / name)
        if args.cached_queues:
            copytree(work / "queues", root / "queues")
        if not args.negative_control:
            copyfile(work / "ledger.jsonl", root / "ledger.jsonl")
        spec.WORK = root
        spec.HERE = root
        # Imports after redirection keep the original files read-only.
        import aggregate
        import anchors
        import appendix
        import check_base
        import frames
        import freeze_outputs
        import no9
        import posthoc
        import scoring
        import select_cal
        import transfer
        from frames import check, file_id, write_json
        from signals import raw_table

        if not args.cached_queues:
            frames.main()
        check_base.main()
        if not args.negative_control:
            anchors.audit()
        else:
            data = {}
            for t in spec.TASKS:
                f = frames.frame(t, "cal")
                ids = anchors.anchor_ids(f)
                raw = raw_table(f)
                data[t] = [{"key": f.keys[j], "p": [raw[3, j], raw[2, j]]} for j in ids]
            anchors.LOG.write_text("SYNTHETIC")
            write_json(
                anchors.OUTPUT,
                {
                    "ledger": file_id(anchors.LOG),
                    "data": data,
                    "cost": [
                        {"task": t, "teacher": m, "tokens": 0}
                        for t in spec.TASKS
                        for m in ("G1", "G2")
                    ],
                    "start": 0,
                    "end": 0,
                    "errors": {},
                    "token_peak": 0,
                    "total_with_reserve": 0,
                },
            )

            def synthetic(f, raw):
                import numpy as np

                return (np.arange(f.n) % 7 < 2).astype(np.int64), [
                    f"{f.split}.{i}" for i in range(f.n)
                ]

            scoring.labels = synthetic
            real_table = scoring.table

            def protect(name, *a, **kw):
                check(name != "eval_gold", "unexpected real gold read in synthetic evaluation")
                return real_table(name, *a, **kw)

            scoring.table = protect
        select_cal.main()
        no9.main()
        freeze_outputs.main()
        scoring.main()
        aggregate.main()
        transfer.main()
        appendix.main()
        if args.negative_control:
            x = aggregate.data("change")
            clone = x[(x.track == "matched") & x.target.str.startswith("G1")]
            check(
                len(clone) > 0 and (clone.delta == 0).all() and (clone.switch == 0).all(),
                "clone effect",
            )
            print("Negative controls OK", len(clone))
            return
        for path in (
            work / "baseline.json",
            work / "matched.json",
            work / "choices" / "lock.json",
            work / "returns" / "lock.json",
            work / "three_tier.json",
        ):
            check(file_id(path) == file_id(root / path.relative_to(work)), "lock mismatch", path)
        check(file_id(root / "appendix.md") == file_id(home / "appendix.md"), "appendix mismatch")
        posthoc.main()
        side = list(posthoc.SIDE.iterdir())
        for p in side:
            check(file_id(p) == file_id(home / "secondary" / p.name), "secondary mismatch", p.name)
        print("Secondary checks OK", len(side), "tables")
        paths = list(scoring.DATA.iterdir())
        for p in paths:
            check(file_id(p) == file_id(home / "data" / p.name), "table mismatch", p.name)
        print("Byte replay OK", len(paths), "artifacts")


if __name__ == "__main__":
    main()
