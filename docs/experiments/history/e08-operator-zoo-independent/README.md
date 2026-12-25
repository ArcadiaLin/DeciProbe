# E08: independent reverse operator exploration

Authorized 2026-12-01, following the reviewed section 7 protocol. E07 and the source discussion belong to the other agent and are left untouched. Protocol source snapshot, model verification and raw artifacts live in `runs/operator-zoo-independent/v1/`. Results are recorded in `docs/experiments/2026-12-01-operator-zoo-independent.md`.

The model is the specified Qwen3.5-9B, BF16, vLLM, prefix cache disabled. GPU2 and localhost port 30012 avoid E07's GPU1/port30001. No historical 9B predictions or reference answers are used as runtime model outputs.

Run commands from the repository root:

```sh
uv sync --project experiments/e08-operator-zoo-independent
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/lab.py prepare
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/lab.py isolation-check
```

`prepare` is a trusted data custodian: it verifies frozen inputs and exports only allowed task fields to strategy inputs, with labels in separate files. V labels are held by the evaluator. Development commands are executed through a whitelist bubblewrap wrapper; no unrestricted root filesystem mount, E2 output or historical experiment directories are available inside it.

Development and validation are separate phases. No validation feedback may change subsequent methods. All unresolved responses, failed attempts, initialization, calibration and fallback costs remain in the ledger. Absence of significant degradation is not evidence of noninferiority. Pure proxy+full-9B+extra-review strategies have an additive work lower bound relative to full-9B; any claim of savings must still be tested under fair scheduling and caching.

Operator 22 also tests CPU lexical + the approved BGE reranker **before** 9B, with paid 9B fallback only. Its joint probabilities are fitted on D-cal; raw BGE logits are never treated as probabilities. D quality replays of the five fallback ratios are explicitly distinguished from actual end-to-end timing. The zero-fallback output currently equals an all-negative control, so it is not evidence of useful proxy disagreement.

After the BGE scoring job completes:

```sh
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/cheap22.py
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/cost22.py
```

`profile22.py` requires complete paid thinking observations in D-cal and D-select; `devreport22.py` invokes it automatically once available. `uncertainty.py` resamples shared entities, not independent pairs, and reports conditional uncertainty without claiming a noninferiority certificate. Launch commands, mounted inputs, GPU allocation, image IDs and ports are captured in `preflight/e08-*.launch.json`. The model-only BGE container has networking disabled and receives no label files.

Deployable routing is in `policy22.py`, with separate quotas for each query; the earlier pooled-quota reports remain exploratory diagnostics. `query22.py` exports the CAL-learned, label-free policy and evaluates independent query budgets on D-select. It never feeds labels or previously obtained 9B answers into the policy.

Actual paired D execution (run ID must be fresh):

```sh
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/query22.py
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/measure22.py --run-id per-query-paired-v1
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/report_measure22.py
```

The measurement orchestrator uses a separate Qwen3.5-9B service on GPU3/port30013 with the same model, precision, context and cache configuration. Strategy workers have only public D-select inputs, the offline policy/model and their trial output directory. Every candidate trial reruns CPU and cold BGE, with real 9B requests for fallback; repeated baseline answers are not used as runtime inputs. Initialization and synthetic warmup are recorded separately. The two models share GPU3 sequentially for computation; device accounting takes their allocation interval union, rather than counting the same GPU twice. `device_budget22.py` enforces the total per-operator device budget across GPU2 and GPU3.

The shared workload contains three queries. Standalone-query cold-load measurements use `scope22.py` (GPU3/port30016), with `report_scope22.py` for evaluation. These are required to avoid attributing shared BGE loading benefits to a single small query. Collection commands require unused run paths and container names; raw runs are preserved. Reports can be regenerated from completed artifacts without inference.

```sh
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/scope22.py
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/report_scope22.py
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/historical22.py
```

`historical22.py` is a trusted D-only labeling-cost custodian, not a strategy input. It verifies frozen D labels and inventories historical token usage without treating overlapping response latency as GPU time. `tokenize22.py` verifies observable input lengths with no model inference; its CPU cost and return-schema diagnostic remain recorded. The D phase has ended within the approved generation/device budget.

Frozen validation is running with `freeze22.py` and `validate22.py`. Six complete domains (9107 identities) use immutable code and input hashes, label-free bwrap workers, a separate trusted evaluator, and fixed baseline/joint-quarter/single-quarter arms. Only `runs/operator-zoo-independent/v1/validation/operator22-v1/public-status.json` and process state are safe progress inputs during subsequent development. **Do not read scored V reports, row answers, or the separate validation document while developing later operators.** Results are published for the user in a separate validation Markdown file; final reconciliation may inspect them after all D methods freeze.

```sh
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/freeze22.py
uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/validate22.py
```

The collector refuses to overwrite an existing freeze or restart an already-started execution. A live service must be polled through its current process/container, not restarted on an observation timeout. The three-hour budget watchdog stops only this experiment's containers. Only one full V timing pass fits the frozen call budget with complete domains and matched controls; no V timing confidence interval is claimed.
