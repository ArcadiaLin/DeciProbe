# E10: Unified B0 Baseline Freeze & Cost–Utility Optimizer Prototype v2

Strictly **D-only** (`frozen_splits.json["dev_queries"]` & `D` entities) prototype implementation for:
- **Phase 0**: Durable archival & SHA-256 verification of prior session `scratch/` artifacts (`runs/archive/scratch-2026-12-02/`).
- **Phase 1**: Unified & frozen B0 prompt/readout protocol across 4 models (`Qwen3.5-9B`, `Tacit-9B`, `Qwen3.8-27B` non-thinking, `gemini-decision-1`) aligned with `docs/designs/prompt_structure.md`.
- **Phase 2**: Scaled-up D-only workload manifest (`N = 600–3,540` items/query) and sealed genuinely disjoint Fresh Holdout V (`runs/e10-prototype-v2/sealed_fresh_holdout_manifest.json`, zero model calls / zero label reads).
- **Phase 3**: Re-test of core operators (`B0-Cal`, `B0-ShortCircuit`, `OP-01`, `OP-05`, `OP-08`, `OP-13a`, `OP-14`, `OP-15b`, `OP-19`, `OP-20`) under the frozen B0 protocol with paired real GPU wall-clock measurements.
- **Phase 4**: Cost–Utility Optimizer Prototype v2 (`optimizer_v2.py`) fixing all E09 defects (calibration & threshold decision variables with OOF probe evaluation, zero-cost null plans, same-sample paired cluster bootstrap & joint-Dirichlet variance estimation, input-length cost regression + safety margin $\delta_B$, proxy-score stratified Horvitz–Thompson probing, sequential stopping with successive elimination, honest violation + penalized regret accounting, and 3 objective formulations).

## Reproducible Commands (D-Only, Durable Paths)

```bash
PY=/home/lzx/projs/textual-view/experiments/e07-operator-zoo/.venv/bin/python

# Unit tests (D-only & sealed-holdout guards, prompt invariants, paired variance, HT unbiasedness, cost regression)
$PY -m unittest discover -s experiments/e10-prototype-v2 -p "test_*.py" -v

# Phase 0: Verify durable archive & SHA-256 manifest
$PY experiments/e10-prototype-v2/phase0_verify_archive.py

# Phase 1: Unified B0 protocol freeze across 4 models
$PY experiments/e10-prototype-v2/phase1_b0_freeze.py

# Phase 2: Build scaled D manifest & seal Fresh Holdout V
$PY experiments/e10-prototype-v2/phase2_scale_and_seal.py

# Phase 3: Re-test core operators under frozen B0 + paired local GPU wall-clock timing
$PY experiments/e10-prototype-v2/phase3_retest_operators.py

# Phase 4: Collect scaled D pool & run Optimizer Prototype v2 (D-explore -> one-shot D-confirm)
$PY experiments/e10-prototype-v2/phase4_collect_scaled_pool.py
$PY experiments/e10-prototype-v2/phase4_run_optimizer.py

# Phase 3b & 4c: Extended scaled-D re-test (OP-17/06/03/02a/10/01) & expanded-pool optimizer comparison
$PY experiments/e10-prototype-v2/phase3b_extended_retest.py
$PY experiments/e10-prototype-v2/phase4c_expanded_optimizer.py
```
