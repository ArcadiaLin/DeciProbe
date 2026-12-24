# DeciProbe

**Physical planning for semantic filters and joins.** Given a query contract,
decision model primitives, semantic uncertainty, and resource constraints,
how can a database system derive, select, and adapt physical execution plans
that optimize the contracted objective?

DeciProbe treats deployable baselines as candidate plans. A useful outcome
can be a proof that a fixed scan is already optimal, that a group test is
unsafe, or that another observation cannot improve the decision.

DeciProbe 研究语义过滤与语义连接的物理优化。下面的 CPU 示例可以直接观察同一条已付回执下，效用、名额、基线保护和预算如何改变下一步选择。

[研究原则与验收](RESEARCH.md) · [Run the V3 example](system/v3/README.md) · [V2 optimizer](system/v2/README.md) · [论文叙事](paper/method-narrative-draft.md) · [查询契约与公式](paper/优化器系统描述.md)

## Try a decision

Run from the checkout root with Python 3.12+. The V3 demo uses the standard
library, a small synthetic response model and fixed replay prices. It needs
no downloads, API keys, datasets, model weights or GPU.

```bash
python -m system.v3
mkdir -p outputs
python -m system.v3 --html > outputs/deciprobe-v3-demo.html
python -m system.v3 choice
python -m system.v3 choice --loss 5
```

Open `outputs/deciprobe-v3-demo.html` locally to switch between twelve scenarios. The page
shows the model estimates, which request was chosen and the actual replay
charges. It works offline without a web server or JavaScript.

There is one slot and enough budget for one reference call. Candidate `x`
already has a paid low-tier judgment. A new candidate `y` has no direct
evidence yet. The table shows the expected admission gain of each continuation.

| False-positive loss | Stop | Verify `x` | Scan `y` | Selected request |
|---|---:|---:|---:|---|
| 1 | 1.10 | 1.40 | **1.55** | `ref:y` |
| 5 | 0.00 | **1.40** | 1.00 | `ref:x` |

Two more comparisons separate model-based preferences from hard feasibility.

```bash
python -m system.v3 feedback --protect
python -m system.v3 coverage --budget 8
python -m system.v3 coverage --budget 10 --open
python -m system.v3 --json
```

- **Feedback.** The nominal model favors `z` after a first hit. A second model
  favors `y`. Requiring both models to preserve the current plan's expected
  value changes the next request to `y`.
- **Coverage.** A group test costs 4 in expectation and 10 on the most
  expensive branch. At a cap of 8 the planner selects direct scans. At 10
  the group can run, with the entire verification cost reserved before dispatch.

These examples check decisions and accounting on constructed inputs. They
provide no estimate of speedup or accuracy on real workloads.

## What changed on recorded model responses?

In a [two-workload development replay](system/v3/PILOT_RESULTS.md), a four-tier
scan gained 47.2 reference utility units over the calibration-selected
adaptive baseline on AG News. A follow-up check kept the baseline's queue
and used batches of up to 64. That simple change gained 60.6 units over the
same baseline. On BioDEX the wider queue also led on reference utility, while
the four-tier scan scored higher against the external annotations.

These are five-seed averages at one budget and one loss function, using
recorded decisions and A800 v2 batch prices. The follow-up was motivated by
the first results. No live speedup or general advantage is established.

## Code and evidence

| Entry | What you can inspect |
|---|---|
| [V3 prototype](system/v3/README.md) | Conditional plan values, optional baseline protection, paid requests and trace checks |
| [V3 paired replay](system/v3/PILOT.md) | Four-tier allocation and grouping on two development workloads with recorded model responses and A800 v2 batch pricing |
| [V2 implementation](system/v2/README.md) | Catalog, partitioning, calibration, grouped calls, cascades, batch pricing and execution |
| [V3 tests](tests/v3/) | Exact finite examples, failure paths and comparisons with two V2 policies |
| [Workload design](docs/designs/experimental-workloads.md) | Candidate domains, predicates, sources and evaluation scope |
| [Main4 report](docs/experiments/main4/final-report.md) | Historical results under their recorded code, protocols and cost assumptions |

For development, use the [locked environment](uv.lock). These commands run CPU
tests and show the V2 interface. Real workload runs require separate inputs
described in the V2 guide.

```bash
uv sync --locked
uv run --locked python -m pytest -q tests/v3
uv run --locked python -m pytest -q tests/v2
uv run --locked python -m system.v2 --help
```

If your Python executable has a different name, use it in place of `python`.
For an existing collection environment, preserve `--extra collect` when syncing.
The V2 and V3 test directories run on a clean checkout. Some historical
integration tests outside them depend on local data under `runs/`, including
the original hardware cost surface and frozen group manifests.
