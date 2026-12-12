# AGENTS.md

## Project Context

The project, **semantic query optimization**, studies three-layer physical
optimization for **Semantic Filter** and two-table **Semantic Join** queries
(covering both exhaustive and `LIMIT K` queries) within a closed execution space
built on **Decision Model (DM) primitives** (`noul`, `choice`, `score`) and
lightweight preprocessing. The primary objective is to maximize the expected
final-result utility under a hard resource budget (`Cost <= B`), accounting for
all execution, materialization, property-verification, calibration, audit,
fallback, and repair work in measured GPU wall-clock seconds.

Rather than a flat catalog of standalone physical operators, execution is
organized around a shared `Catalog` and three layers:
- **Layer 1 (Evidence Representation & Candidate Partitioning)**: constructs
  evidence views (`RawText`, `ShortText`, `ScoreVec`, `Resolved`) and
  full-coverage candidate partitions.
- **Layer 2 (Judgment Execution)**: statelessly executes a batch using a chosen
  judgment structure and DM tier, returning structured observations, provenance
  dependencies, residuals, and measured costs.
- **Layer 3 (Runtime Control)**: stateful wave-based controller managing
  routing/escalation, relation closure, budget/quota accounting, admission,
  value-of-information (VOI) verification, calibration, circuit breaking,
  stopping, and optional selective quality certification.

For each candidate mechanism, establish its layer interface, `Catalog`
preconditions, advantage regions, and failure boundaries relative to the static
pointwise DM baseline—and verify whether those regions can be identified from
observable or paid-probe information with net gain after accounting for
verification and misadmission costs. Respect the architecture invariants: full
candidate coverage, full cost accounting, evidence provenance isolation,
traceable precondition admission, and no online access to ground-truth labels.

Keep the roles of the research elements explicit:
- Models, primitive interfaces, and their capabilities are given external
  conditions (DM tiers `T-Decision-1-{0.8B,2B,4B,9B}` for optimization; Causal LLMs
  only as external references in premise validation).
- Calibrated judgment probabilities, conditional error distributions and
  correlations, group open rates, fallback rates, and measured GPU wall-clock
  costs are statistics to measure or estimate.
- View selection, partitioning, judgment structure, model tiering, escalation,
  verification, stopping, and optional certification are optimization variables.
- Final-result utility, error loss, budget feasibility, and optional
  certification risk define the objectives and constraints; local prediction
  accuracy alone is not the optimization goal.

The research direction is established; particular model formulations,
calibration/certification designs, and scheduling policies remain subject to
validation. Start with `paper/method-narrative-draft.md` as the primary entry
point for the research narrative, architecture, candidate mechanisms, and
experimental plan; consult documents under `docs/designs/` and experiment
records as supporting references when needed. Distinguish design hypotheses,
agreed decisions, and measured findings.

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

Within the current research scope, optimizer execution uses local **Decision
Model (DM)** tiers (`T-Decision-1-{0.8B,2B,4B,9B}`) together with lightweight CPU
rules or proxy scorers. **Causal LLMs do not enter the optimizer's candidate
space** (nor are generative LLMs used to rewrite text in Layer 1); Causal LLMs
are used only as external reference baselines in premise validation (Experiment
1). Mechanisms depending on cloud-only interfaces or retired models are excluded
from the main architecture.

- **Local models**: Models available under `/srv/models` (with local serving
  setups under `infra/`). Inspect the actual inventory and supported interfaces
  before choosing a serving setup.
- **Online / external reference models**: If an authorized comparison or
  external-reference task requires an online API (e.g., via configured `.env`
  keys), keep it strictly separated from the closed DM optimizer pool and
  explicitly mark it as exploratory or external reference.
- **Autonomy**: Within the authorized task, model pool, and budget, choose and
  combine permitted DM tiers, primitives (`noul`, `choice`, `score`), and
  lightweight preprocessing without requesting permission for routine calls.
- **Experimental consistency**: Resource availability does not override frozen
  baselines, gold labels, model pools, or budgets. Distinguish exploratory runs
  from formal experiments; agree on changes to frozen configurations before
  applying them. Record model/version, prompts, readout protocol, inference
  settings, usage, and measured GPU wall-clock costs (including materialization,
  probing, calibration, audit, fallback, and repair calls).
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
   Initialization only establishes the category directories.
3. **Focus on one clear task at a time.** Complete the authorized scope without
   expanding the research or starting the next phase on your own.
4. **Work on `main`.** Commit only when asked. Do not create feature branches for
   commits on your own.

## Repository Layout

| Path | Purpose |
|---|---|
| `paper/` | Paper drafts; `paper/method-narrative-draft.md` is the primary entry point for the research narrative |
| `docs/discussions/` | Research discussions and comparisons of approaches |
| `docs/designs/` | Method, system, evaluation, and prompt designs (including `prompt_structure.md`) |
| `docs/designs/operators/` | Historical per-operator design documents (`OP-xx`, now mapped onto the three-layer architecture in `paper/method-narrative-draft.md`) |
| `docs/experiments/` | Experimental protocols, results, and limitations |
| `experiments/` | Tracked experiment code, configurations, and analysis scripts |
| `infra/` | Local model-serving configurations and runtime infrastructure |
| `references/` | External material metadata and local copies; see its README |
| `.agents/skills/` | Single source of truth for project skills |
| `packages/arxiv2md/` | Standalone HTML-to-Markdown tool used for paper close reading |

Create `system/` or `eval/` when needed; these names do not imply existing
implementations. Keep external data, models, caches, and run outputs (`data/`,
`cache/`, `runs/`, etc.) local according to `.gitignore`.

## Mechanism Design and Prompt Conventions

- **Prompt structure reference**: Whenever implementing a DM mechanism or writing
  model prompts, consult `docs/designs/prompt_structure.md` and follow its
  modular ordering contract (`R/E/U/G`, `P/B/D/O`, `A`) so inputs remain directly
  comparable with the baseline. Note that `T-Decision-1` introduces
  bidirectional attention, so prefix KV-cache reuse and shared-prefix prefill
  do **not** reduce cost; do not rely on prefix caching as a cost-saving
  assumption.
- **Three-layer alignment**: Organize new mechanisms by layer (Layer 1 evidence
  views/partitioning, Layer 2 stateless judgment structures, Layer 3 stateful
  runtime control) and register their required `Catalog` preconditions and
  evidence-provenance contracts as specified in `paper/method-narrative-draft.md`.
  Treat `docs/designs/operators/` as historical `OP-xx` reference material rather
  than adding flat, cross-layer operator documents by default.
- **Explicit optimization source vs. baseline**: Every candidate mechanism must
  state how it saves measured GPU wall-clock seconds relative to the static
  pointwise DM baseline—strictly through **fewer forward passes** (e.g., group
  judging, relation closure, early stopping), **shorter inputs** (e.g.,
  necessary-condition short views, amortized row-level `score` representations),
  or **smaller DM tiers** (residual escalation)—along with its `Catalog`
  preconditions, admission/probing cost, evidence-isolation rules, fallback
  path, and failure boundaries.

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
  human review determines whether to turn them into notes in `docs/literature/`.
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

There is currently no root Python workspace, shared `.venv`, or lockfile. Do not
assume the source project's `make setup`, `make verify`, or evaluation harness
exists here.

- `packages/arxiv2md/` is a standalone uv project. The close-reading wrapper
  explicitly locates and runs it. Install uv before use; the first run may
  download dependencies. The default cache is `.arxiv2md_cache/` at the root.
- The local PDF helper declares its PyMuPDF dependency through PEP 723 and runs
  via `uv run`.
- If a root uv workspace is introduced, use a shared lockfile and environment,
  and sync from the root. Syncing from a member directory can remove shared
  developer tools. Declare development and experiment runtime dependencies
  separately.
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
