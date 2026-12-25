"""Build a menu mechanically from the authorized physical environment."""

from dataclasses import replace

from ..adapters import baselines
from ..operators.board import comparable_menu
from .portfolio import Strategy, _check_strategy, program
from .universal import REFERENCE_PROGRAMS, reference_program


def library(
    job, bundle, cat, costs, *, include_frozen=True, allow_view=False, quality_scope="hard"
):
    """The caller supplies the largest pilot and anchor purchase it wants to consider.

    Each variant retains the same nominal caps. No compulsory pilot, hidden
    intervention, or opportunity to use observations produced by a competitor.
    """
    job = program(job, quality_scope)
    cfg = job.controls
    available = {
        (a.tier, a.members[0]) for a in bundle.actions if a.kind == "S0" and costs.dispatchable(a)
    }
    ref = job.q.reference.tier
    n = len(bundle.candidates)
    references = ()
    if (
        ref in (cfg.tiers or cat.tiers)
        and ref in job.guarantees.success
        and job.contract.need(n) <= n
        and all((ref, c.candidate_id) in available for c in bundle.candidates)
    ):
        # Admission is decided on the actual program. In particular the full
        # plan can need no audit reserve even when the early plan cannot start.
        references = tuple(
            Strategy(mode, reference_program(job, mode).controls, compilation=mode)
            for mode in REFERENCE_PROGRAMS
        )
    if cfg.completion_only:
        return (Strategy("completion", cfg), *references)
    if cat.notes.get("cold_start") or cat.selectivity_prior is None:
        # No placeholder prior for optional routes. A caller can still add
        # explicit completion-only strategies to a possibly empty menu.
        return references
    plain = replace(
        cfg,
        probe=0,
        probe_tier=None,
        anchors=0,
        local_map=False,
        access="single",
        route_tiers=(),
        reactions=(),
    )
    results = []
    seen = set()

    def put(name, controls):
        if controls not in seen:
            seen.add(controls)
            results.append(Strategy(name, controls))

    put("route", plain)
    put("no_gates", replace(plain, groups=()))
    for t in cfg.tiers or cat.tiers:
        if all((t, c.candidate_id) in available for c in bundle.candidates):
            only = replace(plain, tiers=(t,), groups=(), upgrades=False)
            if job.contract.audit_n and t != ref and ref in (cfg.tiers or cat.tiers):
                # Fix the optional foreground tier. Keep reference S0 available
                # for contractual obligations, including post-freeze issuance.
                only = replace(only, tiers=(t, ref), route_tiers=(t,))
            put("only_" + t, only)
    for feat in ("bm25", "keyword_overlap"):
        if any(s["feature"] == feat for s in cat.bucket_specs.values()) and any(
            feat in dict(c.features) for c in bundle.candidates
        ):
            put("ordered_" + feat, replace(plain, access=feat))
    if cfg.probe:
        put("probe", replace(plain, probe=cfg.probe, probe_tier=cfg.probe_tier, access="auto"))
    if cfg.local_map:
        put("reuse_pairs", replace(plain, local_map=True))
        if cfg.anchors and job.q.budgets.tune:
            put("buy_anchors", replace(plain, local_map=True, anchors=cfg.anchors))
    if allow_view:
        put("materialize", replace(plain, access="paid"))
    if allow_view or cfg.access != "paid":
        put("configured", cfg)
    # Identical Controls can have different coverage obligations. Do not
    # deduplicate compiled programs through the optional-policy control set.
    results.extend(references)
    if include_frozen:
        specs = {
            k: v for k, v in cat.bucket_specs.items() if v["feature"] in ("bm25", "keyword_overlap")
        }
        projected = comparable_menu(job, bundle, cat, costs)
        for name in baselines.eligible(projected, cat, job.q, costs, bucket_specs=specs):
            candidate = Strategy(name)
            try:
                _check_strategy(job, candidate)
            except ValueError:
                continue
            results.append(candidate)
    return tuple(results)
