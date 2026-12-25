# AGENTS.md

## Project Context

This project studies physical optimization of **Semantic Filter** and **Semantic
Join** over a fixed candidate domain. Join covers ordinary two-table pairs.
Self-joins are a special case. The query contract determines what is legal,
what to optimize and when the query is complete. `LIMIT K` allows up to K
results. Exact and minimum counts need separate clauses.

- Start with [the research principles](RESEARCH.md) for new optimizer work.
  Use [the Chinese manuscript](paper/draft.zh.md) to locate claims and
  [the report index](docs/experiments/README.md) to check their scope.
  [Query contracts](docs/designs/query-contracts.md) and [theory](theory/README.md)
  describe requirements and assumptions.
- Develop the optimizer under [system/](system/README.md). The unified entry is
  [Optimizer](system/optimizer/planner.py). Keep the tiny exact examples in
  `system/reference/` separate from the development comparison. Check actual
  defaults in code and [the frozen comparisons](experiments/unified/README.md).
  Call out discrepancies explicitly.
- Keep historical reproduction on the original code, configs and snapshots.
  Follow [the archive instructions](archive/README.md) in a fresh checkout.
  The archived V1/V2 controllers and early experiment runners are not runtime
  dependencies. Shared acquisition and backends live under `system/dm/`.
- Distinguish proposed designs, implemented behavior, CPU replay evidence and
  measured live results. Trace audits check consistency. Comparative experiments
  measure gains. Keep interim checks and exploratory reports traceable alongside
  the main results, with their original status and limitations.

## Research and mechanism acceptance

- Preserve the dependencies in [RESEARCH.md](RESEARCH.md) from Query Contract
  to Optimization Problem, Physical Plan Space, Mechanism Analysis, Physical
  Optimizer and Adaptive Execution. Agents may change internal modules,
  solvers and compiled plans. The V2 layers below describe one implementation.
- State the contract and environment separately. Derive admission, completion,
  costs and comparisons before choosing an algorithm. Scenario names and
  workload profiles are test cases. Route on authorized inputs and paid
  feedback. Never hard-code a winner by task or use hidden test statistics.
  Keep a pilot's fixed assumptions local to that pilot.
- Include deployable baselines as complete plans under the same requirements
  and information rules. When testing a mechanism, reoptimize the remaining
  alternatives where possible. State any restriction on the comparison.
- For each mechanism, give the scope, evidence and decision rule for necessity,
  strict or conditional advantage, equivalence or dominance. Report unresolved
  cases and missing evidence explicitly. A justified decision to keep a simple
  plan or stop searching is a valid result.
- Distinguish opportunities in the plan space, selection error and realized
  results including overhead. Isolate contract changes from environment
  changes and check combinations. A valid outcome may keep the same plan.

## Execution and evidence

The three layers below specify the historical V2 comparison. Preserve its
behavior in reproductions. Use the current [implementation map](system/README.md)
and [supported scope](system/optimizer/README.md) for new work. The same access,
evidence, cost, and frozen-output rules apply to every implementation.

1. **Layer 1** provides evidence views and full-coverage partitions. Keep the
   single-partition option. Estimate selectivity and scan direction from
   permitted priors and paid observations. Unlock paid features only for the
   sampled candidates until the full materialization balance is paid. Apply
   the same visibility rule to groups derived from those features.
2. **Layer 2** executes stateless Decision Model (DM) requests. Compare direct
   row/pair judgment (`noul`, S0) with same-tier existence reduction (`noul`, S1)
   and unique witness reduction (`choice`, S2). Preserve distributions, member
   order, dependencies, residuals and costs. A witness requires same-tier
   direct confirmation before return. Closing a group preserves prior direct
   judgments for its members.
3. **Layer 3** uses a frozen Catalog and query-local evidence to compare scan,
   reduction and noisy upgrade plans across partitions. Revalue by wave,
   reserve before dispatch, settle actual usage, track verification obligations
   and recompute the result set. For finite K, account for displacement and
   shared slots. Document the approximations in action valuation and allocation.

Evaluate physical plan alternatives, marginal result-set value and net online
gains separately. Structural probes, cost prediction,
local MAP calibration and batching support these claims. Entity scoring
(`score`, S4) and post-freeze certification are optional extensions. Short
views (S3) were dropped. Relation closure belongs to the historical prototype.

### Reference and data isolation

- Fix one reference protocol per comparison (default 9B direct judgment).
  Record checkpoint, input identity, prompt, readout, threshold and tie rule.
  Cache the first valid decision within its scope. Failure is unresolved.
  Use the same-tier direct plan to isolate structural effects. Assess fidelity
  to the reference and external-label quality separately, per task.
- `system/` must never import `eval/`. Online policies see only allowed inputs,
  the frozen Catalog and observations paid for in that run. Keep undispatched
  scores, external answers and hindsight plans inaccessible. Build priors on
  the authorized calibration split. Keep updates local until a separately
  versioned Catalog is built. Score frozen outputs in `eval/scoring.py` and `experiments/unified/metrics.py`.
- Support budgets, an absolute utility floor or relative reference tolerance,
  and joint constraints. Compute realized relative utility by paired result-set
  difference so the common unknown-positive term cancels. Separate predicted
  feasibility from realized outcomes. Keep failures, unfulfilled obligations,
  infeasible plans, overspend and stop reasons in reports.

### Resource accounting

| Account | Charge |
|---|---|
| `B_part` | Paid feature and reusable view materialization, including abandoned samples |
| `B_exec` | Initial exploration, scans, structure probes, reductions, upgrades, verification, repair and predicate-specific scoring |
| `B_tune` | Extra reference purchases for local MAP updates, independent or reserved within a local total |
| `B_audit` | Optional selective certification after the result is frozen, default zero |

- In the archived controller, extra paired structure probes compete within `B_exec`. The internal cap
  `probe_alpha` limits incremental probe cost without setting aside a fifth
  budget. Reuse ordinary execution evidence. Charge each call once to its
  initiating purpose, including actual costs of failed calls.
- For the V2 comparison, start from frozen Platt mappings and reuse eligible execution
  pairs for bucket/tier MAP after checking sample count and score coverage.
  Zero tuning funds block new purchases only. Use `calibration: false` for
  frozen-only runs. Sample extra anchors across score bands including rejected
  items. Audit sampling follows its own design.
  Reuse compatible observations with provenance. Certification must leave the
  frozen result unchanged. Run independent trace checks regardless of audit
  budget. Use `experiments/unified/check_path.py` for the unified comparison.
- For historical V2 runs with only a local total, reserve a configurable `tune_share` and release
  unused tuning funds to execution under the declared rule. Explicit caps
  remain independent. Compare allocations at fixed total cost separately
  from results obtained with additional tuning resources.
- The unified solver accepts an explicit tuning ceiling under a shared execution
  cap. See `system/physical/menu.py`. Do not assume the V2 reserve rule.
- Enforce each cap and any declared same-unit pool. Keep GPU-seconds, money
  and anchor counts separate unless an exchange rule was fixed in advance.
  Report CPU scheduling and end-to-end latency separately. Distinguish
  static replay, batch-dependent cost-surface replay and live measurements.
  Separate offline acquisition costs from each policy's simulated spend.

## Working Principles for Agents

1. Preserve reproducibility: record inputs, configurations, code versions, random
   seeds, and artifact provenance.
2. Prefer small, inspectable changes. Avoid large architectural changes that do
   not support the research.
3. Do not silently change experimental configurations, evaluation criteria, or
   baseline behavior.
4. Preserve evidence, tool interactions, and execution traces. Distinguish
   observed facts, authors' claims, and agent judgments.
5. Avoid introducing nondeterminism unless an experiment requires it.
6. Separate experimental mechanisms from baselines. Keep materials, models,
   budgets, and other comparison conditions consistent.
7. Report negative results honestly. Do not change tasks or metrics after the
   fact to obtain favorable results.
8. Confirm hypotheses, data splits, baselines, metrics, and budgets before formal
   experiments, then freeze the configurations.

## Model Resources and Exploration

The local execution pool uses `T-Decision-1-{0.8B,2B,4B,9B}` with lightweight
CPU rules and proxy scorers. Keep generative LLMs out of plan selection and
text rewriting. Causal LLM comparisons belong to external premise validation.

- **Local models**: Inspect the inventory under `/srv/models` and serving
  setup under `infra/` before choosing a backend.
- **External services**: Use APIs only for an authorized external comparison
  or separately budgeted calibration study. Keep credentials private and
  external models outside the execution pool. If the calibration signal
  differs from the reference, validate its mapping on independent paired
  data or define a separate reference experiment. Never substitute it
  directly for a reference judgment or certificate.
- **Autonomy**: Within the authorized task, model pool, and budget, choose and
  combine permitted DM tiers, primitives (`noul`, `choice`, `score`), and
  lightweight preprocessing without requesting permission for routine calls.
- **Experimental consistency**: Resource availability does not override frozen
  baselines, gold labels, model pools, or budgets. Distinguish exploratory runs
  from formal experiments; agree on changes to frozen configurations before
  applying them. Record model/version, prompts, readout protocol, inference
  settings, usage and costs in the declared units for every account.
- **GPU memory cleanup**: After an experiment or temporary exploration completes,
  fails, or is cancelled, release GPU memory occupied by this project's workloads.
  Stop project-owned model-serving containers and GPU processes, including services
  started in earlier sessions, once no ongoing project experiment needs them.
  Unless the user explicitly requests that a service remain running, perform this
  cleanup before reporting completion and verify the release with `nvidia-smi`.
  Confirm ownership before stopping a workload; do not stop other projects' or
  users' workloads. Preserve experiment artifacts, logs, and reproducible startup
  configurations.

## Working Rhythm

These conventions follow the source project's working practices. Complete work
the user has already explicitly authorized without asking for confirmation again.

1. **Discuss experiment code first.** Do not create formal experiment directories,
   add analysis scripts, or launch full-scale experiments without the user's
   agreement. Temporary exploration to answer a question is fine; report the
   findings in the reply.
2. **Update `docs/` only when asked.** Do not add design, discussion, or experiment
   records as incidental cleanup, which may conflict with the user's edits.
3. **Focus on one clear task at a time.** Complete the authorized scope without
   expanding the research or starting the next phase on your own.
4. **Work on `main`.** Commit only when asked, and write all Git commit
   messages in English. Do not create feature branches for commits on your own.

## Repository Layout

| Path | Purpose |
|---|---|
| `paper/` | Manuscript, evidence links and publication tooling |
| `theory/` | Seven topics, proof index and assumptions |
| `docs/designs/` | Query contracts, workload and prompt specifications |
| `docs/discussions/` | Historical research discussions |
| `docs/experiments/` | Main reports, stage checks, comparisons and limitations |
| `experiments/` | Workloads, calibration, mechanism checks, unified host and diagnostics |
| `system/` | Contract, DM, physical menu, statistical estimates, optimizer, execution and finite reference |
| `eval/` | Offline scoring, label isolation, workload admission and statistics |
| `tests/` | CPU regressions, preserved queue signatures and dependency checks |
| `archive/` | Restoration instructions, source pins and early records |
| `infra/` | Local model-serving configurations and runtime infrastructure |
| `references/` | External material metadata and local copies; see its README |
| `.agents/skills/` | Single source of truth for project skills |
| `packages/arxiv2md/` | Standalone HTML-to-Markdown tool used for paper close reading |

Keep external data, models, caches, generated snapshots and run outputs local
according to `.gitignore`. Track source manifests, protocols, configs and code.

## Workloads, Prompts and Comparisons

- Consult `docs/designs/experimental-workloads.md`, `workload-matrix.csv`
  and `workload-audit.md` in the same directory. The 27-predicate workload
  is a proposal. Verify coverage and availability before scheduling. Existing
  `external-natural-v1/test` is development data. Keep SemCEB tasks and
  priors out of the external main analysis. Respect sealed-set access rules
  and never relabel viewed data as independent confirmation.
- Use existing source answers or declared deterministic derivations only.
  Check candidate keys, split units and coverage. Do not generate missing
  labels or infer negatives from unlisted pairs. Keep incomplete coverage
  explicit and outside the fully labeled comparison. Limit replays to legal
  groups. Preserve the distinction between unavailable observations,
  context overflow and structurally ineligible actions.
- Before writing prompts or implementing DM mechanisms, read
  `docs/designs/prompt_structure.md` and `docs/designs/workload-instructions.yaml`.
  Use the task key to resolve the candidate domain, ordered fields, shared
  side and predicate. Keep the predicate identical across direct, grouped
  and fallback requests. Vary predicate and witness wording independently.
  The instruction YAML is a design and preview registry. Acquisition needs
  its own task config. The current comparison is specified in
  `experiments/unified/protocol.py` and `experiments/unified/settings.py`.
- Follow the logical `R/E/U/G → P/B/D/O → A` contract and preserve the frozen
  renderer's physical layout. Match model, tokenizer, protocol, options,
  ordered inputs and request fingerprints before reusing observations.
  Plan missing requests with `python -m system.acquisition plan <config>` before
  collection. Never silently truncate, reorder or splice frozen groups.
- Explain each mechanism's Catalog preconditions, fallback, failure modes and
  net value after exploration and verification. Compare shared-side versus
  member length, fanout, group composition, batch cost and fallback rates.
  T-Decision-1 uses bidirectional attention. Sharing text inside a request
  can amortize work. Cross-request prefix caching gives no such saving.
- Compare against deployable fixed tiers, lexical order, confidence-band
  and interleaved cascades, and probe-then-freeze. Match query contracts,
  eligible actions, seeds and resource caps. Separate best searched static
  and partitioned plans from online performance. Hindsight diagnostics
  must share query-wide resource caps and quota across partitions.
  Never concatenate independently optimized bucket results or select
  plans using test labels online.

## References and Evidence

- `references/refs.bib` is the single source of paper metadata. Do not track PDFs,
  external repository clones, or datasets in Git.
- Use `<year>-<topic>` citekeys without author surnames. Use the same key for a
  paper's PDF, close-reading directory, and literature note.
- Add a paper to `refs.bib` only when it supports an identifiable research
  question, decision, or experiment; explain its purpose in the `note` field.
  Do not reuse the source project's literature rationale or add its papers by
  default.
- Keep agent-generated close readings in `references/papers/<citekey>/` until
  human review determines whether to turn them into formal literature notes.
  Do not put unreviewed conclusions in formal documents or BibTeX notes.
- Read full papers and long literature notes only when the task requires them.
  Record the repository URL and commit when citing code as evidence.

## Agent Skills

- `paper-close-read`: close reading of a single paper from arXiv, a local PDF, or
  existing text. Produces source materials and a narrative analysis of the paper's
  motivation, approach, and contribution, with relevant figures and evidence.
  Read `.agents/skills/paper-close-read/SKILL.md` when using it.

Load skills as needed for the task. Do not migrate sessions, credentials, global
agent settings, or caches.

## Environment and Notebooks

The root project uses Python 3.12+, `pyproject.toml` and `uv.lock`. Run from
the repository root. Use `uv sync --locked` for the default development
environment or `uv sync --locked --extra collect` for acquisition dependencies.
Preserve active extras when syncing. Keep standalone projects in their own
environments.

- Run `uv run --locked python -m pytest -q tests/optimizer` for optimizer changes and targeted
  shared tests for affected paths. Use `uv run --locked python -m pytest -q` for wider
  regression coverage. Run Ruff checks on changed Python files.
- Use `uv run --locked python -m system --help` for CLI entry points.
  Use fresh output directories and preserve frozen snapshots and traces.
- `packages/arxiv2md/` is a standalone uv project. The close-reading wrapper
  explicitly locates and runs it. Install uv before use; the first run may
  download dependencies. The default cache is `.arxiv2md_cache/` at the root.
- The local PDF helper declares its PyMuPDF dependency through PEP 723 and runs
  via `uv run`.
- Declare development and experiment runtime dependencies separately.
- Put reproducible workflows in scripts and build entry points. Use notebooks
  to read artifacts, explore, and plot; they must not be the only way to produce
  reported numbers. Every notebook must run from top to bottom on a fresh kernel.
- Clear cell outputs before committing notebooks for readable diffs. No
  nbstripout Git filter is currently installed. Keep experiment logs in artifacts
  with provenance rather than relying on notebook outputs.
- Export and commit frozen notebook HTML snapshots only when the user asks.

## Math and Mathematical Notation

- Markdown-rendered environments (e.g. VS Code MARKDOWN Preview): Use `$...$` for inline formulas and mathematical variables, and `$$...$$` on separate lines for display formulas. Do not put formulas that need rendering in code blocks or inline code.
- Terminal-based environments (e.g. CLI agents, Codex, Claude Code): Prefer Unicode mathematical symbols and plain-text expressions to ensure readability in terminals without LaTeX rendering support. For example, use `α`, `β`, `Σ`, `→`, `≈`, `≤`, `x²`, and `O(n log n)` rather than `$...$` or `$$...$$`.
- General principle: Prioritize readability and compatibility with the target environment. Do not force LaTeX/Markdown math syntax into terminal-based agent communication.
