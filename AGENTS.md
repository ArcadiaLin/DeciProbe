# AGENTS.md

## Project Context

The project, **semantic query optimization**, studies how to optimize semantic
queries at scale using a cost model grounded in the expected utility and error
loss of final query results, together with execution resource costs. The objective
is to maximize expected utility under a resource budget, or net expected utility
when resource costs are converted into utility units explicitly.

The research proceeds by constructing candidate physical operators, measuring
their conditional errors and execution costs, and identifying where they offer
an advantage over a fixed baseline. For each operator, establish its task and
input/output contract, structural assumptions, advantage regions, and failure
boundaries. Explain why it helps, under what workload and resource conditions,
and whether those conditions can be predicted from observable or estimated
information. These findings provide the basis for subsequent optimization
algorithms that select and compose operators.

Keep the roles of the research elements explicit:
- Models, interfaces, and their capabilities are given external conditions.
- Judgment probabilities, conditional error distributions and correlations,
  fallback rates, and resource consumption are statistics to measure or estimate.
- Operator selection, composition, information reuse, stopping, and verification
  are optimization variables.
- Final-result utility, error loss, and execution costs define the objectives
  and constraints; local prediction accuracy alone is not the optimization goal.

The research direction is established; particular model formulations and
optimization algorithms remain subject to design and validation. Consult
`docs/designs/three-dimensional-semantic-query-optimization.md`
for the research framework, `docs/designs/prompt_structure.md` for comparable
input organization and token accounting, `docs/designs/operators/` for individual
operator designs, and experiment records for supporting evidence. Distinguish
design hypotheses, agreed decisions, and measured findings.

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

Agents should proactively use the available model resources to investigate
research questions, prototype operators, and test assumptions. Explore different
models, primitives, and combinations when they can reveal useful quality–cost
tradeoffs; do not limit candidate designs to the model used by the baseline.

- **Local models**: Models available under `/srv/models`. Inspect the actual
  inventory and supported interfaces before choosing a model or serving setup.
- **Online models**: LLMs and the Decision Model accessible through the configured
  Gemini API key. Use the project's existing API configuration and clients to
  determine available model IDs and capabilities.
- **Autonomy**: Within the authorized task and budget, choose and combine these
  resources without requesting permission for each model call or routine model
  choice. Use them for exploratory comparisons, representation construction,
  scoring, verification, and other task-relevant mechanisms.
- **Experimental consistency**: Resource availability does not override frozen
  baselines, gold labels, model pools, or budgets. Distinguish exploratory model
  choices from formal experiments; agree on changes to frozen configurations
  before applying them. Record model/version, prompts, inference settings, usage,
  and costs, including representation construction and verification calls.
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
| `docs/discussions/` | Research discussions and comparisons of approaches |
| `docs/designs/` | Method, system, evaluation, and prompt designs (including `prompt_structure.md`) |
| `docs/designs/operators/` | Per-operator detailed design documents (one document per proposed operator) |
| `docs/experiments/` | Experimental protocols, results, and limitations |
| `references/` | External material metadata and local copies; see its README |
| `.agents/skills/` | Single source of truth for project skills |
| `packages/arxiv2md/` | Standalone HTML-to-Markdown tool used for paper close reading |

Create `experiments/`, `system/`, `eval/`, or `paper/` when needed; these names do
not imply existing implementations. Keep external data, models, caches, and run
outputs local according to `.gitignore`.

## Operator Design and Prompt Conventions

- **Prompt structure reference**: Whenever designing a physical operator or
  writing model prompt/API calls (LLM, DM, Reranker, or Embedding), consult
  `docs/designs/prompt_structure.md` first and organize inputs according to its
  modular prefix structure (`R/E/U/G`, `P/B/D/O`, `A`) so prefix cache reuse
  and token costs remain directly comparable with the baseline.
- **Per-operator design documents**: Record detailed operator proposals under
  `docs/designs/operators/` with **one document per operator**.
- **Explicit optimization source vs. baseline**: Every operator design document
  must explicitly state where its optimization over the baseline comes from
  (e.g., fewer text transmissions of `[D]`, shared prefix cache reuse, fewer
  forward passes, amortized row-level representation, early exit/pruning, or
  model/primitive substitution), along with its structural assumptions,
  fallback path, and failure boundaries.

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
