"""The System V2 optimizer policy (§2.2, §3, §4, §5.1).

Phases:
  explore  uniform seeded sample of size m_0; per wave the tier maximizes Ĝ_init - λ_0 Ĉ_init,
           λ_0 coming from the whole-domain single-bucket frontier;
  select   compare partition schemes by predicted returned utility at the remaining exec budget
           (single bucket always eligible), fix bucket boundaries and scan directions;
  execute  per wave: rebuild bucket plan frontiers (direct / cascade / reduced, closed pools,
           per-candidate re-check units), compute λ, choose each bucket's plan, rank next steps by
           Ĝ/Ĉ, admit amortizable structure probes, pick the adaptive wave size.
"""

from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import replace
from math import ceil, inf, isfinite, sqrt

import numpy as np

from .batching import beta_H, choose_wave_size
from .controller import Engine, Proposal, bucket_uncertainty
from .frontier import DEFER, PlanPoint, allocate, upper_hull
from .layer1 import direction, m0_size, schemes_from_specs
from .layer2 import Request
from .quota import independent_topk, quota_method, screen_units
from .utility import G_first, tau_K
from .valuation import (
    ValuationParams,
    cascade_bins,
    cascade_bonus_net,
    cascade_points,
    reduced_point,
    scan_point,
    signal_branches,
    structure_estimate,
    upgrade_unit_points,
)


class OptimizerPolicy:
    name = "optimizer"

    def __init__(self, *, freeze_after_waves: int = 1):
        self.phase = "explore"
        self.m0: int | None = None
        self.sample: list[str] = []
        self.sample_skipped: dict[str, str] = {}
        self.frozen: dict | None = None
        self.exec_waves = 0
        self.freeze_after_waves = freeze_after_waves
        self._up_cache: dict[str, tuple] = {}
        self._gptr: dict = {}
        self._wcache: dict = {}
        self._group_facts: dict = {}

    # ================================================================== entry
    def propose(self, E: Engine, rec) -> Proposal:
        # Invalidate even windows that will not be consulted in this wave.
        for key, cached in list(self._wcache.items()):
            if cached[3] & E.touched_wave or E.map_version != cached[4]:
                del self._wcache[key]
        rec["phase"] = self.phase
        if self.phase == "explore":
            if E.m.exploration:
                p = self._explore(E, rec)
                if p is not None:
                    return p
            self.phase = "select"
        if self.phase == "select":
            self._select_scheme(E, rec)
            self.phase = "execute"
            rec["phase"] = "select+execute"
        return self._execute(E, rec)

    # ================================================================== helpers
    def _K(self, E):
        return E.contract.K

    def _existing(self, E):
        return E.store.index.positives_desc() if E.contract.K != inf else None

    def _mu(self, E):
        return E.store.index.mu_K() if E.m.mu else 0.0

    def _unit_points(self, E: Engine, unit: str, arrs: dict, pi: float, mu, existing):
        """Plan points of one unit. ``arrs`` maps tier -> cheapest-first per-call cost array.

        Direct plans are offered at several cheapest-first coverage levels so that the frontier
        sees the within-bucket cost heterogeneity that execution exploits (c_max filter).
        """
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        pts = []
        levels = E.P.coverage_levels
        cums = {t: np.cumsum(a) for t, a in arrs.items() if a is not None and len(a)}
        for t in E.tiers:
            if t not in cums:
                continue
            a = arrs[t]
            for f in levels:
                n_f = max(1, ceil(f * len(a) - 1e-9))
                pts.append(
                    scan_point(
                        unit, t, n_f, float(cums[t][n_f - 1]), pi, mu, cat, A, F, K, existing,
                        name=f"direct:{t}:{f:g}", detail={"c_max": float(a[n_f - 1]), "coverage": f},
                    )
                )
        if E.m.cascade_plans and E.m.upgrades:
            for i, lo in enumerate(E.tiers):
                if lo == E.ref.tier or lo not in cums:
                    continue
                his = {hi: float(arrs[hi].mean()) for hi in E.tiers[i + 1 :] if hi in cums}
                if not his:
                    continue
                bins = cascade_bins(cat, lo, list(his), pi, mu, A, F, his, multi_branch=E.P.valuation.multi_branch)
                if not bins:
                    continue
                a = arrs[lo]
                for f in levels:
                    n_f = max(1, ceil(f * len(a) - 1e-9))
                    pts += cascade_points(
                        unit, lo, n_f, float(cums[lo][n_f - 1]), pi, mu, cat, A, F, K, existing, his,
                        max_points=2, bins=bins, tag=f":{f:g}", detail={"c_max": float(a[n_f - 1]), "coverage": f},
                    )
        return pts

    def _bucket_arrays(self, E: Engine, b: str) -> dict:
        return {t: E.sorted_costs(b, t) for t in E.tiers}

    def _allocate(self, E: Engine, points, *, need=None, upgrades=None, budget=None, prebuilt_hulls=None):
        K = E.contract.K
        existing = self._existing(E)
        vp = E.P.valuation
        units = points | (upgrades or {})
        D = inf if E.contract.mode == "utility" else (E.ledger.available("exec") if budget is None else budget)
        req = (None if need is None else max(0.0, need)) if E.contract.mode == "utility" else None
        method = quota_method(units, existing, K, vp.quota_mode, vp.dp_max_items)
        if method == "independent":
            base = float(sum(existing[:int(K)]))
            hulls = {}
            for u, options in units.items():
                refined = [
                    replace(p, G=independent_topk(existing, [p], int(K)) - base + p.G_other)
                    for p in options if p.C > 0
                ]
                hulls[u] = upper_hull(refined, u)
            alloc = allocate(hulls, D, need=req, K=K, existing=existing, independent=True, incremental=False)
        elif method == "mass:screen":
            hulls_mass = {
                u: prebuilt_hulls[u] if (prebuilt_hulls and u in prebuilt_hulls) else upper_hull(options, u)
                for u, options in points.items()
            }
            hulls_mass.update(upgrades or {})
            alloc_mass = allocate(
                hulls_mass, D, need=req, K=K, existing=existing, independent=False, incremental=vp.incremental_quota
            )
            d_screen = (alloc_mass.spent * 1.25 if alloc_mass.feasible else inf) if D == inf else D
            active, act_size = screen_units(hulls_mass, alloc_mass, d_screen)
            if len(existing) + act_size <= K:
                hulls, alloc, method = hulls_mass, alloc_mass, "mass:slack"
            elif act_size <= vp.dp_max_items and active:
                base = float(sum(existing[:int(K)]))
                hulls = {u: [PlanPoint(u, DEFER, 0.0, 0.0)] for u in hulls_mass}
                for u, pts in active.items():
                    refined = [
                        replace(p, G=independent_topk(existing, [p], int(K)) - base + p.G_other)
                        for p in pts if p.C > 0
                    ]
                    hulls[u] = upper_hull(refined, u)
                alloc = allocate(hulls, D, need=req, K=K, existing=existing, independent=True, incremental=False)
                method = "independent"
            else:
                hulls, alloc, method = hulls_mass, alloc_mass, "mass:limit"
        else:
            hulls = {
                u: prebuilt_hulls[u] if (prebuilt_hulls and u in prebuilt_hulls) else upper_hull(options, u)
                for u, options in points.items()
            }
            hulls.update(upgrades or {})
            alloc = allocate(
                hulls, D, need=req, K=K, existing=existing, independent=False, incremental=vp.incremental_quota
            )
        if E.contract.mode != "utility" and need is not None:
            alloc.feasible = alloc.value >= need - 1e-12
        floor = E.contract.utility_floor
        if floor is not None and floor > E.contract.r_tp * min(K, len(E.cands)) + 1e-12:
            alloc.feasible = False
        return hulls, alloc, method

    # ================================================================== exploration
    def _explore(self, E: Engine, rec) -> Proposal | None:
        if self.m0 is None:
            P = E.P
            self.m0 = m0_size(len(E.cands), P.m0_cap, P.m0_floor, P.m0_frac)
            self.sample = E.perm[: self.m0]
            for c in self.sample:
                E.store.items[c].sampled = True
        tiers = list(E.tiers) if E.m.adaptive_init_tier or not E.m.init_tier else [E.m.init_tier]
        raw_rem = [c for c in self.sample if E.scan_available(c) and c not in self.sample_skipped]
        remaining = []
        for c in raw_rem:
            it = E.store.items[c]
            ok_t = [
                t
                for t in tiers
                if E.point.get((t, c)) is not None
                and E.costs.dispatchable(E.point[t, c])
                and t not in it.failed
            ]
            if ok_t:
                remaining.append(c)
            else:
                any_disp = any(
                    E.point.get((t, c)) is not None and E.costs.dispatchable(E.point[t, c])
                    for t in tiers
                )
                reason = "all_tiers_failed" if any_disp else "context_overflow"
                self.sample_skipped[c] = reason
                E.sample_skipped[c] = reason
                E.unverified.setdefault(c, f"explore_{reason}")
        if not remaining:
            if self.sample_skipped:
                rec["explore_skipped"] = dict(self.sample_skipped)
            return None
        mu = self._mu(E)
        existing = self._existing(E)
        pi0 = E.pi_bar()
        arrs = {t: np.sort(np.concatenate([E.sorted_costs(b, t) for b in E.buckets])) for t in E.tiers}
        points = {"all": self._unit_points(E, "all", arrs, pi0, mu, existing)}
        gap = None
        if E.contract.has_floor:
            gap = E.floor_gap(E.predicted_utility({b: pi0 for b in E.buckets}))
            if E.contract.mode == "utility" and gap is not None and gap <= 0:
                rec["explore_end"] = "floor_reached"
                return None
        _, alloc, method = self._allocate(E, points, need=gap)
        lam0 = alloc.lam
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        lead = remaining[0]
        per_item = []
        for t in tiers:
            if t in E.store.items[lead].failed:
                continue
            c = E.c_dir(t, lead)
            if c == inf:
                continue
            _, gf, _ = signal_branches(pi0, t, mu, cat, A, F)
            per_item.append((gf - lam0 * c, -c, t))
        if not per_item:
            return None
        t_lead = max(per_item)[2]
        w, wdiag = choose_wave_size(
            E.P.batch,
            lambda w_: E.c_dir(t_lead, lead, w_),
            K,
            len(E.store.returned()),
            pi0,
            beta_H(E.P.batch, True, False, False),
            len(remaining),
        )
        S = remaining[: max(1, min(w, len(remaining)))]
        gamma = E.tail.gamma()
        avail = E.ledger.available("exec")
        cands = []
        while S:
            cands = []
            for t in tiers:
                acts = [E.point.get((t, c)) for c in S]
                if any(a is None or not E.costs.dispatchable(a) or t in E.store.items[a.members[0]].failed for a in acts):
                    continue
                C = E.costs.wave_total(acts)
                if gamma * C > avail + 1e-12:
                    continue
                pt = scan_point("sample", t, len(S), C, pi0, mu, cat, A, F, K, existing)
                vp = E.P.valuation
                mode = quota_method({"sample": [pt]}, existing, K, vp.quota_mode, vp.dp_max_items)
                G = pt.G
                if mode == "independent":
                    G = independent_topk(existing, [pt], int(K)) - sum(existing[:int(K)])
                cands.append({"tier": t, "G": G, "C": C, "net": G - lam0 * C, "quota": mode})
            if cands:
                break
            if len(S) == 1:
                rec["explore_end"] = "single_item_unaffordable"
                return None
            S = S[: len(S) // 2]
        best = max(cands, key=lambda d: (d["net"], -d["C"]))
        t = best["tier"]
        reqs = [Request(E.point[t, c], "explore", gain=best["G"] / len(S), reason=f"explore:lambda0={lam0:.4g}") for c in S]
        diag = {
            "phase": "explore",
            "lambda0": lam0,
            "quota": method,
            "pi0": pi0,
            "m0": self.m0,
            "batch": wdiag,
            "init_tier_candidates": cands,
            "init_tier": t,
            "adaptive_init_tier": E.m.adaptive_init_tier,
        }
        if self.sample_skipped:
            diag["sample_skipped"] = dict(self.sample_skipped)
        return Proposal(reqs, len(reqs), None, diag)

    # ================================================================== scheme selection
    def _select_scheme(self, E: Engine, rec) -> None:
        names = list(E.m.schemes) if E.m.partition else ["single"]
        if E.m.partition and E.m.paid_view and E.m.paid_view not in names:
            names.append(E.m.paid_view)
        schemes = schemes_from_specs(E.bucket_specs, names, tuple(E.paid_feats))
        sample = [c for c in self.sample if E.store.items[c].status == "judged"]
        mu = self._mu(E)
        existing = self._existing(E)
        pbar = E.pi_bar()
        unjudged = [c for c in E.cands if E.store.items[c].status == "unjudged"]
        evals = []
        for sc in schemes:
            if sc.paid and (not unjudged or not self.sample):
                evals.append({"scheme": sc.name, "skipped": "no_remaining" if not unjudged else "no_sample"})
                continue
            if sc.paid and not E.pay_feature_sample(sc.feature, self.sample):
                evals.append({"scheme": sc.name, "skipped": "part_budget"})
                continue
            vals = E.proxy_values(sc.feature)
            if sc.paid:
                # only sample values are known: bucket sizes are estimated from the sample
                s_assign = sc.assign([c for c in self.sample if c in vals], vals)
                if not s_assign:
                    evals.append({"scheme": sc.name, "skipped": "no_sample_values"})
                    continue
                n_s = sum(len(v) for v in s_assign.values())
                sizes = {b: len(v) / n_s * len(unjudged) for b, v in s_assign.items()}
                all_c = {t: np.asarray([E.item_cost(t, c) for c in unjudged]) for t in E.tiers}
                finite = {t: a[np.isfinite(a)] for t, a in all_c.items()}
                bucket_cost = {}
                for b, sz in sizes.items():
                    count = max(1, round(sz))
                    quantiles = (np.arange(count) + 0.5) / count
                    bucket_cost[b] = {t: np.quantile(a, quantiles) for t, a in finite.items() if a.size}
                bucket_sample = {b: [c for c in v if c in set(sample)] for b, v in s_assign.items()}
            else:
                assign = sc.assign(E.cands, vals)
                sizes, bucket_cost, bucket_sample = {}, {}, {}
                sset = set(sample)
                for b, ids in assign.items():
                    un = [c for c in ids if E.store.items[c].status == "unjudged"]
                    sizes[b] = len(un)
                    arr = {t: np.sort(np.array([E.item_cost(t, c) for c in un], float)) for t in E.tiers}
                    bucket_cost[b] = {t: v[np.isfinite(v)] for t, v in arr.items()}
                    bucket_sample[b] = [c for c in ids if c in sset]
            points, pis = {}, {}
            for b in sizes:
                ps = [E.store.items[c].p for c in bucket_sample[b]]
                pis[b] = (E.P.kappa * pbar + sum(ps)) / (E.P.kappa + len(ps))
                points[b] = self._unit_points(E, b, bucket_cost[b], pis[b], mu, existing)
            gap = None
            if E.contract.has_floor:
                ub_info = {b: (sizes[b], len(bucket_sample[b])) for b in sizes}
                gap = E.floor_gap(E.predicted_utility(pis, unjudged_buckets=ub_info))
            _, alloc, method = self._allocate(E, points, need=gap)
            evals.append(
                {
                    "scheme": sc.name,
                    "quota": method,
                    "value": alloc.value,
                    "spent": alloc.spent,
                    "feasible": alloc.feasible,
                    "gap": gap,
                    "lambda": alloc.lam,
                    "pis": pis,
                    "sizes": sizes,
                    "n_buckets": len(sizes),
                }
            )
        valid = [e for e in evals if "value" in e]

        def _scheme_rank(e: dict) -> tuple:
            if E.contract.mode == "utility":
                gap_rem = max(0.0, (e["gap"] or 0.0) - e["value"])
                if e["feasible"]:
                    return (1, -round(e["spent"], 12), -round(gap_rem, 12), -e["n_buckets"])
                return (0, -round(gap_rem, 12), -round(e["spent"], 12), -e["n_buckets"])
            if E.contract.mode == "dual":
                return (int(bool(e["feasible"])), round(e["value"], 12), -round(e["spent"], 12), -e["n_buckets"])
            return (round(e["value"], 12), -round(e["spent"], 12), -e["n_buckets"])

        best = max(valid, key=_scheme_rank) if valid else {"scheme": "single"}
        chosen = next(s for s in schemes if s.name == best["scheme"])
        if chosen.paid and not E.pay_feature_full(chosen.feature):
            chosen = next(s for s in schemes if s.feature is None)
        vals = E.proxy_values(chosen.feature)
        assign = chosen.assign(E.cands, vals)
        # scan direction: sample rank correlation between proxy and p̂ (reverse only on significant
        # negative evidence); buckets with enough own samples use their own estimate.
        feat = chosen.feature or (E.P.single_proxy if E.m.direction else None)
        directions = {}
        fv = E.proxy_values(feat) if feat else {}
        xs = [fv[c] for c in sample if c in fv]
        ps = [E.store.items[c].p for c in sample if c in fv]
        g_dir = direction(xs, ps, E.P.direction_z) if feat and E.m.direction else (1, 0.0)
        for b, ids in assign.items():
            sb = [c for c in sample if c in set(ids) and c in fv]
            if E.m.direction and feat and len(sb) >= 8:
                directions[b] = direction([fv[c] for c in sb], [E.store.items[c].p for c in sb], E.P.direction_z)
            else:
                directions[b] = g_dir
        E.set_partition(chosen, assign, directions)
        E.refresh_bucket_stats()
        cov = {
            "target_m0": len(self.sample),
            "valid_judged": len(sample),
            "skipped": dict(self.sample_skipped),
            "missing": max(0, len(self.sample) - len(sample)),
            "complete": len(sample) == len(self.sample) and not self.sample_skipped,
            "biased": bool(self.sample_skipped),
        }
        E.stats["sample_coverage"] = cov
        rec["scheme_selection"] = {
            "evaluations": evals,
            "chosen": chosen.name,
            "directions": directions,
            "global_direction": g_dir,
            "sample_coverage": cov,
        }

    # ================================================================== execution
    def _execute(self, E: Engine, rec) -> Proposal:
        self.exec_waves += 1
        if self.frozen is not None:
            return self._execute_frozen(E, rec)
        K = E.contract.K
        vp: ValuationParams = E.P.valuation
        mu = self._mu(E)
        existing = self._existing(E)
        pis = {b: B.local_pi(E.P.kappa_local) for b, B in E.buckets.items()}
        points: dict[str, list[PlanPoint]] = {}
        meta: dict[str, dict] = {}
        for b, B in E.buckets.items():
            if B.n_rem > 0:
                points[b] = self._unit_points(E, b, self._bucket_arrays(E, b), pis[b], mu, existing)
                meta[b] = {"kind": "bucket", "bucket": b}
            cl = E.closed_available(b)
            if cl:
                pc = sum(E.store.items[c].p_closed or 0 for c in cl) / len(cl)
                u = f"{b}|closed"
                carr = {t: np.sort(np.array([c_ for c_ in (E.item_cost(t, c) for c in cl) if c_ != inf], float)) for t in E.tiers}
                points[u] = self._unit_points(E, u, carr, pc, mu, existing)
                meta[u] = {"kind": "closed", "bucket": b, "ids": cl}
        up_units = self._upgrade_units(E, mu) if E.m.upgrades else {}
        pred = E.predicted_utility(pis) if E.contract.has_floor else None
        gap = E.floor_gap(pred) if pred is not None else None
        if E.contract.mode == "utility" and gap is not None and gap <= 0:
            return Proposal([], 0, "floor_reached", {"phase": "execute", "predicted": pred, "floor_gap": gap})
        hulls, alloc, method = self._allocate(E, points, need=gap, upgrades=up_units)
        lam_d = alloc.lam
        # ---- reduced plans: admitted only if Δ_b(s;d) > 0 at λ_d after the physical prescreen
        red_diag = []
        admitted: dict[str, list[PlanPoint]] = {}
        group_windows: dict[tuple, list] = {}
        if E.m.groups:
            for b, B in E.buckets.items():
                if B.n_rem <= 0:
                    continue
                d_pts = {p.tier: p for p in points.get(b, []) if p.name.startswith("direct:") and p.detail.get("coverage") == 1.0}
                for kind, k in E.m.groups:
                    for t in E.tiers:
                        ev = self._eval_reduced(E, b, B, kind, t, k, pis[b], mu, existing, lam_d, d_pts.get(t), vp)
                        if ev is None:
                            continue
                        red_diag.append(ev["diag"])
                        if ev["admitted"]:
                            admitted.setdefault(b, []).append(ev["point"])
                            group_windows[b, kind, t, k] = ev["groups"]
        lam = lam_d
        used_alloc = alloc
        base_points = points
        if admitted:
            combined = points | {b: points.get(b, []) + pts for b, pts in admitted.items()}
            hulls2, alloc2, method2 = self._allocate(E, combined, need=gap, upgrades=up_units)
            ch2 = self._choices(hulls2, alloc2)
            if any(p.structure in ("S1", "S2") for p in ch2.values()):
                hulls, used_alloc, lam, method = hulls2, alloc2, alloc2.lam, method2
                base_points = combined
            # else: no reduction would be dispatched -> keep the groups-off schedule exactly
        d_plan = E.ledger.available("exec")
        boundary_flag = K != inf and (abs(mu - E.last_mu) > 1e-12 or (E.last_returned_n < K <= len(E.store.returned())))
        red_points = {
            (b, p.structure, p.tier, int(p.name.split(":k")[-1])): p
            for b, pts in admitted.items() for p in pts
        }
        prop = self._assemble_execute_wave(
            E, rec, hulls, used_alloc, lam, lam_d, method, meta, pis, mu, existing,
            group_windows, red_points, red_diag, up_units, pred, gap, d_plan, boundary_flag, vp,
        )
        E.last_mu = mu
        E.last_returned_n = len(E.store.returned())
        if E.m.rewave and E.m.local_replan and self.frozen is None:
            def _replan_cb(d_eff: float, wave_empty: bool):
                return self._replan_execute_wave(
                    E, rec, base_points, up_units, hulls, prop, d_eff,
                    wave_empty, meta, pis, mu, existing, group_windows, red_points, red_diag,
                    lam_d, pred, gap, d_plan, boundary_flag, vp,
                )
            prop.replan = _replan_cb
        return prop

    def _assemble_execute_wave(
        self, E: Engine, rec, hulls, used_alloc, lam, lam_d, method, meta, pis, mu, existing,
        group_windows, red_points, red_diag, up_units, pred, gap, d_plan, boundary_flag, vp,
    ) -> Proposal:
        K = E.contract.K
        choices = self._choices(hulls, used_alloc)
        mix, cut = self._fractional_steps(E, hulls, used_alloc.partial, meta, lam, mu, group_windows, pis)
        normal = choices.copy()
        if mix is not None:
            normal.pop(cut["unit"], None)
        reqs, bucket_diag, unit_of = self._next_steps(E, normal, meta, lam, mu, group_windows, pis)

        def priority(r):
            return -(r.gain / max(r.predicted, 1e-15)), r.action.key

        reqs.sort(key=priority)
        if mix is not None:
            for r in mix:
                unit_of[r.action.key] = cut["unit"]
            # Preserve the order within the partial unit, including in a short wave.
            ordered = []
            i = 0
            for r in reqs:
                while i < len(mix) and priority(mix[i]) < priority(r):
                    ordered.append(mix[i])
                    i += 1
                ordered.append(r)
            reqs = ordered + mix[i:]
            bucket_diag[cut["unit"]] = cut
        chosen_units = {u: p.name for u, p in choices.items()}
        unit_counts = Counter(unit_of.values())
        empty_units = {u: name for u, name in chosen_units.items() if unit_counts[u] == 0}
        stop = None
        if not reqs:
            reqs = self._optimistic(E, pis, mu, lam, rec)
            for r in reqs:
                unit_of.setdefault(r.action.key, E.store.items[r.action.members[0]].bucket)
            if not reqs:
                stop = "no_positive_gain" if E.ledger.available("exec") > 0 else "budget_exhausted"
                if all(B.n_rem == 0 for B in E.buckets.values()) and not up_units:
                    stop = "domain_exhausted"
        # ---- adaptive wave size
        lead = reqs[0] if reqs else None
        w, wdiag = (E.P.batch.fixed, {"mode": "none"})
        if lead is not None:
            lb = E.store.items[lead.action.members[0]].bucket
            unc = any(bucket_uncertainty(B, E.P.kappa) > E.P.batch.uncertain_rel_sd for B in E.buckets.values() if B.n_rem)
            ratios = sorted((r.gain / max(r.predicted, 1e-15) for r in reqs[:2]), reverse=True)
            close = len(ratios) == 2 and ratios[0] > 0 and (ratios[0] - ratios[1]) / ratios[0] < E.P.batch.close_ratio
            w, wdiag = choose_wave_size(
                E.P.batch,
                lambda w_: E.costs.call(lead.action, w_),
                K,
                len(E.store.returned()),
                pis.get(lb, 0.2),
                beta_H(E.P.batch, unc, close, boundary_flag),
                len(reqs),
            )
        probes, probe_diag = self._probes(E, choices, lam, mu, pis, reqs[:w], vp) if lam > 0 else ([], {"skipped": "lambda=0"})
        diag = {
            "phase": "execute",
            "lambda": lam,
            "lambda_direct_only": lam_d,
            "cut": cut,
            "mu_K": mu,
            "scheme": E.scheme.name,
            "alloc": {"quota": method, "value": used_alloc.value, "spent": used_alloc.spent, "feasible": used_alloc.feasible, "increments": used_alloc.increments},
            "buckets": bucket_diag,
            "reduced": red_diag,
            "frontier": {
                u: [(p.name, round(float(p.G), 6), round(float(p.C), 6)) for p in h]
                for u, h in hulls.items()
                if not u.startswith("up:")
            },
            "n_upgrade_units": len(up_units),
            "batch": wdiag,
            "probes": probe_diag,
            "predicted": pred,
            "floor_gap": gap,
        }
        if not E.m.rewave and self.exec_waves >= self.freeze_after_waves and self.frozen is None:
            self.frozen = {
                "lam": lam,
                "choices": {u: p for u, p in choices.items() if not u.startswith("up:")},
                "pis": dict(pis),
            }
            diag["frozen"] = True
        prop = Proposal(
            probes + reqs, w, stop, diag, d_plan=d_plan,
            unit_of=unit_of, chosen_units=chosen_units, empty_units=empty_units,
        )
        if E.m.rewave and self.frozen is None:
            funded = {u: hulls[u][j].tier for u, j in used_alloc.reached.items() if j}
            if E.m.cross_plan_retry:
                prop.step_meta = self._build_step_meta(E, reqs, unit_of, choices, hulls, used_alloc.partial, red_points, pis, mu, existing)
                prop.retry_candidates = lambda trimmed_keys: self._cross_plan_pool(
                    E, pis, mu, existing, group_windows, red_points, trimmed_keys, w
                )
            prop.fallback = lambda: self._affordable_step(E, pis, mu, group_windows, funded)
        return prop

    def _replan_execute_wave(
        self, E: Engine, rec, base_points, up_units, hulls, prev_prop: Proposal, d_eff: float,
        wave_empty: bool,
        meta, pis, mu, existing, group_windows, red_points, red_diag, lam_d, pred, gap, d_plan, boundary_flag, vp,
    ) -> Proposal | None:
        w_step = 1 if wave_empty else max(1, min(prev_prop.w, E.P.reference_w))
        look = E.P.scan_lookahead
        pruned: dict[str, list[str]] = {}
        new_points: dict[str, list[PlanPoint]] = {}
        unaffected_hulls: dict[str, list[PlanPoint]] = {}
        for u, raw in base_points.items():
            info = meta.get(u, {})
            b = info.get("bucket", u)
            kept = []
            dropped = []
            ids_cache = None
            for p in raw:
                if p.structure in ("S1", "S2"):
                    k = int(p.name.split(":k")[-1])
                    ok = any(
                        gain > 0 and E.costs.call(g, w_step) + E._followup_amount(g, fr) <= d_eff + 1e-12
                        for g, fr, gain, _ in group_windows.get((b, p.structure, p.tier, k), [])
                        if g.key not in E.used_groups
                    )
                else:
                    if ids_cache is None:
                        ids_cache = list(info["ids"][:look]) if "ids" in info else list(E.next_scan(b, look * 2))
                    c_max = p.detail.get("c_max", inf)
                    ok = any(
                        p.tier not in E.store.items[c].failed
                        and E.c_dir(p.tier, c) <= c_max * (1 + 1e-9)
                        and E.costs.call(E.point[p.tier, c], w_step) <= d_eff + 1e-12
                        for c in ids_cache
                        if E.point.get((p.tier, c)) is not None and E.costs.dispatchable(E.point[p.tier, c])
                    )
                if ok:
                    kept.append(p)
                else:
                    dropped.append(p.name)
            new_points[u] = kept
            if dropped:
                pruned[u] = dropped
            elif u in hulls:
                unaffected_hulls[u] = hulls[u]
        new_upgrades: dict[str, list[PlanPoint]] = {}
        for u, old_hull in up_units.items():
            cid = u[3:]
            raw_u = list(self._up_active[cid][2]) if cid in self._up_active else [p for p in old_hull if p.C > 0]
            kept_u = []
            dropped_u = []
            for p in raw_u:
                a = E.point[p.tier, cid]
                if (
                    a.key in E.dispatched or not E.costs.dispatchable(a)
                    or p.tier in E.store.items[cid].failed
                    or E.costs.call(a, w_step) > d_eff + 1e-12
                ):
                    dropped_u.append(p.name)
                else:
                    kept_u.append(p)
            if dropped_u:
                pruned[u] = dropped_u
                if kept_u:
                    new_upgrades[u] = upper_hull(kept_u, u)
            else:
                new_upgrades[u] = old_hull
        if not pruned and abs(d_eff - d_plan) <= 1e-9:
            return None
        hulls_r, alloc_r, method_r = self._allocate(
            E, new_points, need=gap, upgrades=new_upgrades, budget=d_eff, prebuilt_hulls=unaffected_hulls
        )
        replanned = self._assemble_execute_wave(
            E, rec, hulls_r, alloc_r, alloc_r.lam, lam_d, method_r, meta, pis, mu, existing,
            group_windows, red_points, red_diag, new_upgrades, pred, gap, d_eff, boundary_flag, vp,
        )
        replanned.diag["local_replan"] = {
            "d_plan": d_plan,
            "d_eff": d_eff,
            "old_lambda": prev_prop.diag["lambda"],
            "new_lambda": alloc_r.lam,
            "old_cut": prev_prop.diag["cut"],
            "new_cut": replanned.diag["cut"],
            "pruned_units": len(pruned),
            "pruned": {k: v for k, v in list(pruned.items())[:16]},
        }
        return replanned

    def _build_step_meta(self, E: Engine, reqs, unit_of, choices, hulls, partial, red_points, pis, mu, existing) -> dict:
        K = E.contract.K
        if K == inf:
            return {}
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        cut_pts = {}
        if partial:
            cu, cj, _ = partial
            for p in hulls[cu][cj - 1 : cj + 1]:
                if p.tier is not None:
                    cut_pts[cu, p.structure, p.tier] = p
        out = {}
        for r in reqs:
            u = unit_of.get(r.action.key, "")
            if r.purpose == "upgrade":
                cid = r.action.members[0]
                pts = self._up_active.get(cid, (0.0, [], []))[2]
                pt = next((p for p in pts if p.tier == r.action.tier), None)
                if pt is not None:
                    out[r.action.key] = (pt.admits, pt.replaces, pt.G_other)
            elif r.purpose == "group":
                b = E.store.items[r.action.members[0]].bucket
                rp = red_points.get((b, r.action.kind, r.action.tier, r.action.k))
                if rp is not None:
                    scale = len(r.fresh) / max(1.0, float(rp.detail.get("n", 1)))
                    out[r.action.key] = (tuple((v, cnt * scale) for v, cnt in rp.admits), None, rp.G_other * scale)
            elif r.purpose == "scan":
                p = cut_pts.get((u, "S0", r.action.tier)) or choices.get(u)
                if p is not None and p.structure == "S0" and p.tier == r.action.tier:
                    n = max(1.0, float(p.detail.get("n", 1)))
                    out[r.action.key] = (tuple((v, cnt / n) for v, cnt in p.admits), None, p.G_other / n)
                else:
                    b = E.store.items[r.action.members[0]].bucket
                    pi = pis.get(b, 0.2)
                    pt1 = scan_point(u or b, r.action.tier, 1, 0.0, pi, mu, cat, A, F, K, existing)
                    out[r.action.key] = (pt1.admits, None, 0.0)
        return out

    def _cross_plan_pool(self, E: Engine, pis, mu, existing, group_windows, red_points, trimmed_keys: set[str], w: int):
        """Bounded candidate pool for co-batched cross-plan competition (§4.4.2)."""
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        cap_scan = min(E.P.scan_lookahead, max(w, 16))
        trimmed_cids = [
            E.actions[k].members[0] for k in sorted(trimmed_keys)
            if k in E.actions and E.actions[k].kind == "S0"
        ]
        out: list[tuple[Request, tuple, float | None, float]] = []
        seen_keys: set[str] = set()
        for b, B in E.buckets.items():
            closed = E.closed_available(b)
            pools = [(b, list(E.next_scan(b, cap_scan)), pis[b])]
            if closed:
                pc = sum(E.store.items[c].p_closed or 0 for c in closed) / len(closed)
                pools.append((f"{b}|closed", closed[:cap_scan], pc))
            for unit, ids, pi in pools:
                tier_pts = {}
                for t in E.tiers:
                    pt1 = scan_point(unit, t, 1, 0.0, pi, mu, cat, A, F, K, existing)
                    g1 = pt1.G if K == inf else (pt1.detail["g_first"] if pt1.G <= 0 else pt1.G)
                    if pt1.G <= 0 and unit == b:
                        ucb = self._optimistic_pi(E, B, pi)
                        pt1 = scan_point(unit, t, 1, 0.0, ucb, mu, cat, A, F, K, existing)
                        g1 = pt1.G
                    if g1 > 1e-12:
                        tier_pts[t] = (g1, pt1.admits)
                if not tier_pts:
                    continue
                front = [c for c in trimmed_cids if c in set(ids)]
                front_set = set(front)
                rest = sorted((c for c in ids if c not in front_set), key=lambda c: min(E.c_dir(t, c) for t in tier_pts))
                ordered_ids = (front + rest)[: max(1, min(w, 12))]
                for cid in ordered_ids:
                    for t, (g1, admits) in tier_pts.items():
                        a = E.point.get((t, cid))
                        if a is None or a.key in seen_keys or a.key in E.dispatched or t in E.store.items[cid].failed:
                            continue
                        if not E.costs.dispatchable(a):
                            continue
                        seen_keys.add(a.key)
                        out.append((Request(a, "scan", gain=g1, predicted=E.c_dir(t, cid), reason=f"cross_plan:{unit}:{t}"), admits, None, 0.0))
        if E.m.upgrades:
            active_items = []
            t_set = set(trimmed_cids)
            for cid, (dens, _, pts) in self._up_active.items():
                active_items.append((0 if cid in t_set else 1, -dens, cid, pts))
            active_items.sort()
            for _, _, cid, pts in active_items[: max(w * 2, 32)]:
                for pt in pts:
                    a = E.point.get((pt.tier, cid))
                    if a is None or a.key in seen_keys or a.key in E.dispatched or not E.costs.dispatchable(a):
                        continue
                    seen_keys.add(a.key)
                    out.append((Request(a, "upgrade", gain=pt.G, predicted=pt.C, reason=f"cross_plan:{pt.name}"), pt.admits, pt.replaces, pt.G_other))
        for (b, kind, t, k), groups in group_windows.items():
            rp = red_points.get((b, kind, t, k))
            for a, fresh, gain, cost in groups[:w]:
                if gain <= 1e-12 or a.key in seen_keys or a.key in E.dispatched or not E.costs.dispatchable(a):
                    continue
                seen_keys.add(a.key)
                admits_g, other_g = (), 0.0
                if K != inf and rp is not None:
                    scale = len(fresh) / max(1.0, float(rp.detail.get("n", 1)))
                    admits_g = tuple((v, cnt * scale) for v, cnt in rp.admits)
                    other_g = rp.G_other * scale
                out.append((Request(a, "group", gain=gain, predicted=cost, fresh=fresh, reason=f"cross_plan:reduced:{kind}:{t}:k{k}"), admits_g, None, other_g))
        return out

    def _fractional_steps(self, E, hulls, partial, meta, lam, mu, group_windows, pis):
        if not partial:
            return None, None
        unit, j, theta = partial
        lo, hi = hulls[unit][j - 1:j + 1]
        cut = {"unit": unit, "low": lo.name, "high": hi.name, "theta": theta}
        if not (E.m.rewave and E.m.fractional_dispatch and theta > 0):
            return None, cut
        floor_mode = E.contract.mode == "utility"
        allowance = (1 - theta) * lo.C + theta * hi.C
        if unit.startswith("up:"):
            cut["indivisible"] = True
            if not floor_mode and theta < 1.0 - 1e-12:
                cut["retreated"] = lo.name
                if lo.name == DEFER:
                    return [], cut
                cid = unit[3:]
                req = Request(
                    E.point[lo.tier, cid], "upgrade", gain=lo.G, predicted=lo.C,
                    reason=f"{lo.name} cut_retreat theta={theta:.4g}",
                )
                return [req], cut
            return None, cut
        info = meta[unit]
        b = info.get("bucket", unit)
        if lo.structure != "S0" or hi.structure != "S0":
            cut["indivisible"] = True
            requests: list[Request] = []
            covered: set[str] = set()
            rem = allowance
            for p in (hi, lo):
                if p.name == DEFER or (not floor_mode and rem <= 1e-12):
                    continue
                if p.structure in ("S1", "S2"):
                    k = int(p.name.split(":k")[-1])
                    for g, fr, gain, cost in group_windows.get((b, p.structure, p.tier, k), []):
                        if len(requests) >= E.P.scan_lookahead:
                            break
                        mids = {g.members[x] for x in fr}
                        if mids & covered or gain <= 0 or gain - lam * cost < -1e-12:
                            continue
                        if not floor_mode and cost > rem + 1e-12:
                            continue
                        requests.append(Request(g, "group", gain=gain, predicted=cost, fresh=fr, reason=f"{p.name}:cut"))
                        covered.update(mids)
                        rem -= cost
                else:
                    n = max(1, p.detail.get("n", 1))
                    extra = p.detail.get("upgrade_cost", 0.0) / n
                    ids = info["ids"] if "ids" in info else E.iter_scan(b)
                    for cid in ids:
                        if len(requests) >= E.P.scan_lookahead or (not floor_mode and rem <= 1e-12):
                            break
                        if cid in covered:
                            continue
                        cost_i = E.item_cost(p.tier, cid) + extra
                        if not floor_mode and cost_i > rem + 1e-12:
                            continue
                        before = len(requests)
                        self._scan_req(E, requests, cid, p.tier, p.G / n, extra, 0.0, f"{p.name}:cut", p.detail.get("c_max", inf))
                        if len(requests) > before:
                            covered.add(cid)
                            rem -= requests[-1].predicted
            cut.update(allowance=allowance, proposed=len(requests), plan=hi.name)
            return requests, cut
        n0, n1 = lo.detail.get("n", 0), hi.detail["n"]
        work = (1 - theta) * n0 + theta * n1
        target = ceil(work - 1e-10) if floor_mode else int(work + 1e-10)
        if n0 == 0 and target >= E.P.scan_lookahead:
            return None, cut
        high = min(target, int(theta * n1 + 1e-10)) if n0 else target
        low = min(n0, target - high)
        remaining = [low, high]
        inc_extra = max(0.0, allowance - lo.C) if (not floor_mode and high == 0 and n0 > 0) else 0.0
        ids = info["ids"] if "ids" in info else E.iter_scan(b)
        requests = []
        n_lo_used = n_hi_used = 0
        for cid in ids:
            if len(requests) >= E.P.scan_lookahead:
                break
            if not any(remaining):
                # Heterogeneous fallback when theta * n1 < 1 on DEFER -> hi leaves positive allowance.
                if not floor_mode and n0 == 0 and high == 0 and allowance > 1e-12:
                    n = hi.detail["n"]
                    extra = hi.detail.get("upgrade_cost", 0.0) / n
                    if E.item_cost(hi.tier, cid) + extra <= allowance + 1e-12:
                        before = len(requests)
                        self._scan_req(E, requests, cid, hi.tier, hi.G / n, extra, 0.0, hi.name, hi.detail["c_max"])
                        if len(requests) > before:
                            allowance -= requests[-1].predicted
                            n_hi_used += 1
                    continue
                break
            # Heterogeneous upgrade of a cheap item when integer rounding gave high == 0 above lo.
            if inc_extra > 1e-12 and remaining[0] > 0:
                c_lo = E.item_cost(lo.tier, cid) + lo.detail.get("upgrade_cost", 0.0) / max(1, n0)
                n_h = hi.detail["n"]
                ex_h = hi.detail.get("upgrade_cost", 0.0) / n_h
                c_hi = E.item_cost(hi.tier, cid) + ex_h
                diff = c_hi - c_lo
                if isfinite(c_hi) and 0 < diff <= inc_extra + 1e-12 and c_hi <= allowance + 1e-12:
                    before = len(requests)
                    self._scan_req(E, requests, cid, hi.tier, hi.G / n_h, ex_h, 0.0, hi.name, hi.detail["c_max"])
                    if len(requests) > before:
                        allowance -= requests[-1].predicted
                        inc_extra -= diff
                        remaining[0] -= 1
                        n_hi_used += 1
                        continue
            # Bresenham-style rounding keeps the prefix near its target mix.
            want_high = target > 0 and (len(requests) + 1) * high >= (n_hi_used + 0.5) * target
            for i in (int(want_high), int(not want_high)):
                if not remaining[i]:
                    continue
                p = (lo, hi)[i]
                n = p.detail["n"]
                extra = p.detail.get("upgrade_cost", 0.0) / n
                if not floor_mode and E.item_cost(p.tier, cid) + extra > allowance + 1e-12:
                    continue
                before = len(requests)
                self._scan_req(E, requests, cid, p.tier, p.G / n, extra, 0.0, p.name, p.detail["c_max"])
                if len(requests) > before:
                    allowance -= requests[-1].predicted
                    remaining[i] -= 1
                    if i:
                        n_hi_used += 1
                    else:
                        n_lo_used += 1
                    break
        cut.update(
            target_low=low, target_high=high, proposed_low=n_lo_used,
            proposed_high=n_hi_used, plan=hi.name,
        )
        return requests, cut

    def _choices(self, hulls, alloc) -> dict[str, PlanPoint]:
        out = {}
        for u, h in hulls.items():
            j = alloc.reached.get(u, 0)
            if alloc.partial and alloc.partial[0] == u and alloc.partial[2] > 0:
                j = alloc.partial[1]
            if j > 0:
                out[u] = h[j]
        return out

    # ------------------------------------------------------------------ reduced plans
    def _group_window(self, E: Engine, b, kind, t, k, limit=None):
        """Next eligible frozen groups in scan order (cached until a window member changes)."""
        key = (b, kind, t, k)
        cache_key = (*key, limit or E.P.group_window)
        cached = self._wcache.get(cache_key)
        if cached is not None and not (cached[3] & E.touched_wave) and E.map_version == cached[4]:
            return cached[0], cached[1], cached[2]
        res = self._group_window_scan(E, b, kind, t, k, limit)
        members = {c for g, _, _, _ in res[0] for c in g.members}
        self._wcache[cache_key] = (*res, members | res[3], E.map_version)
        return res[0], res[1], res[2]

    def _group_window_scan(self, E: Engine, b, kind, t, k, limit=None):
        limit = limit or E.P.group_window
        seen_members: set[str] = set()
        covered = set()
        lst = E.group_index.get((b, kind, t, k), [])
        key = (b, kind, t, k)
        i = self._gptr.get(key, 0)
        out, scanned = [], 0
        # A new scan often overlaps most of the prior window. Only reuse
        # one-wave-old facts about the same frozen members, when none was
        # touched. Current locks and conflicts are always rechecked below.
        prev_wave, version, prior = self._group_facts.get(key, (-1, None, {}))
        if prev_wave != E.wave - 1 or version != E.map_version:
            prior = {}
        facts = {}
        self._group_facts[key] = (E.wave, E.map_version, facts)

        def dead(g):  # used, non-dispatchable, or fewer than two members can ever need a same-tier judgment
            if g.key in E.used_groups or not E.costs.dispatchable(g):
                return True
            r_t = E.store.rank[t]
            live = 0
            for c in g.members:
                it = E.store.items[c]
                if (
                    t not in it.ev
                    and t not in it.failed
                    and (it.best is None or E.store.rank[it.best] < r_t)
                ):
                    live += 1
                    if live == 2:
                        return False
            return True

        while i < len(lst) and dead(lst[i]):
            i += 1
        self._gptr[key] = i
        j = i
        while j < len(lst) and scanned < limit:
            g = lst[j]
            j += 1
            if g.key in E.used_groups or not E.costs.dispatchable(g):
                continue
            scanned += 1
            seen_members.update(g.members)
            if g.key in prior and E.touched_wave.isdisjoint(g.members):
                facts[g.key] = prior[g.key]
            else:
                facts[g.key] = None
                if kind == "S1" and E.group_known_positive(g, t):
                    continue  # price known-positive groups directly
                fr = E.fresh_positions(g, t)
                if len(fr) < 2:
                    continue
                cd = [E.c_dir(t, g.members[x]) for x in fr]
                if inf in cd:
                    continue
                cg = E.costs.call(g, E.P.reference_w)
                if cg >= E.P.valuation.rho_max * sum(cd):
                    continue
                facts[g.key] = (fr, cg, cd)
            if facts[g.key] is None:
                continue
            fr, cg, cd = facts[g.key]
            if any(g.members[x] in covered or g.members[x] in E.locked_cids for x in fr):
                continue
            covered.update(g.members[x] for x in fr)
            out.append((g, fr, cg, cd))
        # unused groups left in scan order, extrapolated from the window (no full-list pass)
        remaining = scanned if j >= len(lst) else round((len(lst) - i) * scanned / max(1, j - i))
        return out, scanned, remaining, seen_members

    def _eval_reduced(self, E: Engine, b, B, kind, t, k, pi, mu, existing, lam, d_point, vp):
        stats = E.catalog.structure(kind, t, k)
        if stats is None or d_point is None or not E.group_index.get((b, kind, t, k)):
            return None
        so = B.structs.get((kind, t, k))
        base = {"bucket": b, "kind": kind, "tier": t, "k": k}
        if so is not None and so.exited:
            return {"admitted": False, "diag": base | {"reason": f"exited:{so.exit_reason}"}, "groups": []}
        window, scanned, remaining = self._group_window(E, b, kind, t, k)
        rho_ok = [x for x in window if x[2] / sum(x[3]) < vp.rho_max]
        if not rho_ok:
            return {"admitted": False, "diag": base | {"reason": "physical_prescreen", "window": len(window)}, "groups": []}
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        tau = tau_K(mu, A, F)
        est = structure_estimate(stats, so, pi, tau, k, vp)
        # extrapolate the window to the bucket's remaining eligible groups
        scale = max(1.0, remaining / max(1, scanned))
        n_mem_w = sum(len(x[1]) for x in rho_ok)
        n_mem = min(float(B.n_rem), n_mem_w * scale)
        f = n_mem / max(1, n_mem_w)
        c_groups = f * sum(cg + est.q_verify * sum(cd) for _, _, cg, cd in rho_ok)
        cost_members = f * sum(sum(cd) for _, _, _, cd in rho_ok)
        rest_n = max(0, round(B.n_rem - n_mem))
        rest_cost = max(0.0, B.cost_sum[t] - cost_members)
        lost = 0.0
        if vp.lost_upgrade and E.m.upgrades and t != E.ref.tier:
            i = E.tiers.index(t)
            his = {hi: B.cost_sum[hi] / max(1, B.n_rem) for hi in E.tiers[i + 1 :] if B.cost_sum.get(hi, 0) > 0}
            if his:
                lost = cascade_bonus_net(cascade_bins(cat, t, list(his), pi, mu, A, F, his, lam, multi_branch=vp.multi_branch), lam)
        pt = reduced_point(b, est, n_mem, c_groups, rest_n, rest_cost, pi, mu, cat, A, F, K, existing, lost)
        delta = (pt.G - d_point.G) + lam * (d_point.C - pt.C)
        admitted = delta > 0
        diag = base | {
            "G_s": pt.G,
            "C_s": pt.C,
            "G_d": d_point.G,
            "C_d": d_point.C,
            "delta": delta,
            "lambda": lam,
            "q_verify": est.q_verify,
            "r1": est.r1,
            "r0": est.r0,
            "risk_factor": est.risk_factor,
            "window_groups": len(rho_ok),
            "n_members_est": n_mem,
            "rho_phys_mean": sum(x[2] / sum(x[3]) for x in rho_ok) / len(rho_ok),
            # implied shared-cost fraction under the affine model: ρ = 1 - σ (1 - 1/k)
            "sigma_implied": (1 - sum(x[2] / sum(x[3]) for x in rho_ok) / len(rho_ok)) / max(1e-9, 1 - 1 / k),
            "admitted": admitted,
            "reason": "delta>0" if admitted else "delta<=0",
        }
        per_group = []
        _, gfirst, _ = signal_branches(pi, t, mu, cat, A, F)
        for g, fr, cg, cd in rho_ok:
            m = len(fr)
            du = pt.detail["delta_u_members"] / max(1e-12, pt.detail["n_members"])
            gain = m * gfirst + m * du - lost * est.skip * m
            cost = cg + est.q_verify * sum(cd)
            per_group.append((g, fr, gain, cost))
        return {"admitted": admitted, "point": pt, "diag": diag, "groups": per_group}

    # ------------------------------------------------------------------ upgrades
    def _upgrade_units(self, E: Engine, mu_global: float) -> dict[str, list[PlanPoint]]:
        """Per-candidate re-check units.

        Hulls are cached per candidate and only recomputed for candidates touched since the last
        wave (new evidence, calibration, dispatch) unless the quota boundary values that define
        μ_{-i} moved, which triggers a full refresh. No per-wave full-table re-valuation.
        """
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        idx = E.store.index
        sig = (idx.kth(int(idx.K)), idx.kth(int(idx.K) + 1)) if (E.m.mu and idx.K != inf) else None
        if sig != getattr(self, "_up_sig", "init") or not hasattr(self, "_up_active"):
            todo = [c for (_b, t), cids in E.store.support.items() if t != E.ref.tier for c in cids]
            self._up_active = {}
            self._up_sig = sig
        else:
            todo = list(E.dirty)
        E.dirty.clear()
        for cid in todo:
            it = E.store.items[cid]
            self._up_active.pop(cid, None)
            t = it.best
            if it.status != "judged" or t is None or t == E.ref.tier or it.inflight or it.witness_of:
                continue
            i = E.store.rank.get(t, -1)
            his_t = [hi for hi in E.tiers if E.store.rank.get(hi, -1) > i]
            if not his_t:
                continue
            mu = E.store.mu_minus(cid) if E.m.mu else 0.0
            his = {hi: E.c_dir(hi, cid) for hi in his_t if hi not in it.ev and hi not in it.failed and E.c_dir(hi, cid) != inf}
            pts = upgrade_unit_points(cid, t, it.p, it.p0, mu, his, cat, A, F, multi_branch=E.P.valuation.multi_branch) if his else []
            if pts:
                self._up_active[cid] = (max(p.G / p.C for p in pts), upper_hull(pts, f"up:{cid}"), pts)
        if len(self._up_active) > E.P.max_upgrade_units:
            keep = heapq.nsmallest(E.P.max_upgrade_units, ((-v[0], c) for c, v in self._up_active.items()))
            return {f"up:{c}": self._up_active[c][1] for _, c in keep}
        return {f"up:{cid}": v[1] for cid, v in self._up_active.items()}

    # ------------------------------------------------------------------ next steps
    def _next_steps(self, E: Engine, choices, meta, lam, mu, group_windows, pis):
        reqs: list[Request] = []
        diag = {}
        unit_of: dict[str, str] = {}
        look = E.P.scan_lookahead
        for u, p in sorted(choices.items()):
            start = len(reqs)
            if u.startswith("up:"):
                cid = u[3:]
                a = E.point[p.tier, cid]
                reqs.append(Request(a, "upgrade", gain=p.G, predicted=p.C, reason=f"{p.name} G_up={p.G:.4g} lam={lam:.4g}"))
                unit_of[a.key] = u
                continue
            info = meta.get(u, {})
            b = info.get("bucket", u)
            diag[u] = {"plan": p.name, "G": p.G, "C": p.C, "net": p.G - lam * p.C, "pi": pis.get(b), "n": p.detail.get("n")}
            c_max = p.detail.get("c_max", inf)
            if info.get("kind") == "closed":
                n_plan = p.detail.get("n", 1)
                up_cost = p.detail.get("upgrade_cost", 0.0) / max(1, n_plan)
                g_item = p.G / max(1, n_plan)
                for c in info["ids"][:look]:
                    self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, f"{u}:{p.name}", c_max)
                for r in reqs[start:]:
                    unit_of[r.action.key] = u
                continue
            if p.structure in ("S1", "S2"):
                key = (b, p.structure, p.tier, int(p.name.split(":k")[-1]))
                for g, fr, gain, cost in group_windows.get(key, [])[: max(1, look // max(1, key[3]))]:
                    if gain > 0 and gain - lam * cost >= -1e-12:
                        reqs.append(Request(g, "group", gain=gain, predicted=cost, fresh=fr, reason=f"{p.name}"))
                rest_n = p.detail.get("rest_n", 0)
                if rest_n > 0:
                    _, gfirst, _ = signal_branches(pis[b], p.tier, mu, E.catalog, E.contract.A, E.contract.F)
                    in_groups = {g.members[j] for g, fr, _, _ in group_windows.get(key, []) for j in fr}
                    for c in E.next_scan(b, look):
                        if c in in_groups:
                            continue
                        self._scan_req(E, reqs, c, p.tier, gfirst, 0.0, lam, f"{p.name}:rest")
                for r in reqs[start:]:
                    unit_of[r.action.key] = u
                continue
            # direct / cascade
            n_plan = p.detail.get("n", 1)
            up_cost = p.detail.get("upgrade_cost", 0.0) / max(1, n_plan)
            g_item = p.G / max(1, n_plan)
            # walk the scan order until `look` items pass the plan's cost cap (c_max coverage)
            got = 0
            for c in E.iter_scan(b):
                n0 = len(reqs)
                self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, p.name, c_max)
                got += len(reqs) - n0
                if got >= look:
                    break
            for r in reqs[start:]:
                unit_of[r.action.key] = u
        return reqs, diag, unit_of

    def _scan_req(self, E, reqs, c, tier, g_item, extra_cost, lam, reason, c_max=inf):
        a = E.point.get((tier, c))
        if a is None or not E.costs.dispatchable(a) or tier in E.store.items[c].failed:
            return
        cost = E.c_dir(tier, c)
        if cost > c_max * (1 + 1e-9):
            return
        if g_item > 0 and g_item - lam * (cost + extra_cost) >= -1e-12:
            reqs.append(Request(a, "scan", gain=g_item, predicted=cost + extra_cost, reason=reason))

    def _affordable_step(self, E: Engine, pis, mu, group_windows, funded) -> Request | None:
        """Before stopping, retry indivisible actions at their actual singleton price."""
        avail, gamma = E.ledger.available("exec"), E.tail.gamma()
        best = rank = None

        def consider(unit, a, purpose, gain, fresh=(), plan_cost=None):
            nonlocal best, rank
            if gain <= 0 or a.key in E.dispatched or not E.costs.dispatchable(a):
                return
            price = E.costs.call(a, 1)
            follow = E._followup_amount(a, fresh) if fresh else 0.0
            if gamma * (price + follow) > avail + 1e-12:
                return
            # Prefer the fully funded tier below a fractional cut, then density.
            density = gain / max(plan_cost or price, 1e-15)
            key = (funded.get(unit) == a.tier, density)
            if rank is None or key > rank:
                rank = key
                best = Request(a, purpose, gain=gain, predicted=price, fresh=fresh, reason="affordable_fallback")

        A, F, K = E.contract.A, E.contract.F, E.contract.K
        existing = self._existing(E)
        for b, B in E.buckets.items():
            closed = E.closed_available(b)
            pools = [(b, E.iter_scan(b), pis[b])]
            if closed:
                pc = sum(E.store.items[c].p_closed or 0 for c in closed) / len(closed)
                pools.append((f"{b}|closed", closed, pc))
            for unit, ids, pi in pools:
                gains = {}
                for t in E.tiers:
                    gains[t] = scan_point(unit, t, 1, 0, pi, mu, E.catalog, A, F, K, existing).G
                    if gains[t] <= 0 and unit == b:
                        ucb = self._optimistic_pi(E, B, pi)
                        gains[t] = scan_point(unit, t, 1, 0, ucb, mu, E.catalog, A, F, K, existing).G
                for cid in ids:
                    for t, gain in gains.items():
                        a = E.point.get((t, cid))
                        if a and t not in E.store.items[cid].failed:
                            consider(unit, a, "scan", gain)
        if E.m.upgrades:
            for cid, (_, _, pts) in sorted(self._up_active.items()):
                for pt in pts:
                    consider(pt.unit, E.point[pt.tier, cid], "upgrade", pt.G)
        for (b, *_), groups in group_windows.items():
            for a, fresh, gain, cost in groups:
                consider(b, a, "group", gain, fresh, cost)
        return best

    @staticmethod
    def _optimistic_pi(E, B, pi):
        sd = sqrt(max(pi * (1 - pi), 1e-6) / (E.P.kappa + B.n_sample + 1))
        return min(1.0, pi + E.P.optimistic_z * sd)

    def _optimistic(self, E: Engine, pis, mu, lam, rec) -> list[Request]:
        """Optimistic (UCB) first-judgment gains guard against premature small-sample exits."""
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        out = []
        avail = E.ledger.available("exec")
        for b, B in E.buckets.items():
            if B.n_rem <= 0:
                continue
            pi = pis[b]
            ucb = self._optimistic_pi(E, B, pi)
            best = None
            for t in E.tiers:
                if B.cost_sum[t] <= 0:
                    continue
                c = B.cost_sum[t] / B.n_rem
                h1, f1 = cat.h1f1(t, tau_K(mu, A, F))
                gu = G_first(ucb, h1, f1, mu, A, F)
                if gu - lam * c > 0 and c <= avail and (best is None or (gu - lam * c) / c > best[0]):
                    best = ((gu - lam * c) / c, t, gu)
            if best:
                for c_ in E.next_scan(b, 8):
                    self._scan_req(E, out, c_, best[1], best[2], 0.0, lam, f"optimistic:{b}:ucb={ucb:.3g}")
        if out:
            rec["optimistic"] = len(out)
        return out

    # ------------------------------------------------------------------ probes (§5.1)
    def _probes(self, E: Engine, choices, lam, mu, pis, scheduled, vp):
        alpha = E.m.probe_alpha
        cap = alpha * E.contract.budgets.exec
        diag = {"cap": cap, "used": E.ledger.extra_used(), "considered": []}
        if alpha <= 0 or not E.m.groups or cap - E.ledger.extra_used() <= 0:
            diag["skipped"] = "alpha=0" if alpha <= 0 else "cap_exhausted"
            return [], diag
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        sched = {(r.action.tier, r.action.members[0]) for r in scheduled if r.action.kind == "S0"}
        sched.update((ob["tier"], c) for ob in E.obligations.values() for c in ob["members"])
        # A production group keeps its gate and follow-up reservation. Do not buy
        # redundant pairs for its fresh members before that gate has even run.
        scheduled_groups = {r.action.key for r in scheduled if r.action.kind in ("S1", "S2")}
        grouped = {
            (r.action.tier, r.action.members[j]) for r in scheduled
            if r.action.kind in ("S1", "S2") for j in r.fresh
        }
        out = []
        budget_left = cap - E.ledger.extra_used()
        opt_vp = ValuationParams(
            cascade=vp.cascade,
            conservative_z=-abs(vp.conservative_z),
            struct_prior_n=vp.struct_prior_n,
            rho_max=vp.rho_max,
            risk_factor_bounds=vp.risk_factor_bounds,
            lost_upgrade=vp.lost_upgrade,
        )
        n_probes = 0
        for u, p in sorted(choices.items()):
            if u.startswith("up:") or "|" in u or n_probes >= E.P.probes_per_wave:
                continue
            b = u
            B = E.buckets[b]
            t = p.tier
            for kind, k in E.m.groups:
                stats = cat.structure(kind, t, k)
                if stats is None:
                    continue
                so = B.structs.get((kind, t, k))
                if so is not None and (so.exited or so.paired_n >= E.P.probe_min_pairs):
                    continue
                lst = [
                    g for g in E.group_index.get((b, kind, t, k), [])
                    if g.key not in E.used_groups and g.key not in scheduled_groups
                ]
                if not lst:
                    continue
                pi = pis[b]
                est = structure_estimate(stats, so, pi, tau_K(mu, A, F), k, opt_vp)
                best = None
                for g in lst[:64]:
                    if not E.costs.dispatchable(g) or any((t, c) in grouped for c in g.members):
                        continue
                    cd = [E.c_dir(t, c) for c in g.members]
                    if any(c == inf for c in cd):
                        continue
                    cg = E.costs.call(g, E.P.reference_w)
                    if cg / sum(cd) >= vp.rho_max:
                        continue
                    if any(
                        E.store.items[c].status == "closed"
                        or c in E.group_inflight
                        or c in E.locked_cids
                        or t in E.store.items[c].failed
                        for c in g.members
                    ):
                        continue
                    missing = [c for c in g.members if t not in E.store.items[c].ev and (t, c) not in sched and t not in E.store.items[c].inflight]
                    c_extra = cg + sum(E.c_dir(t, c) for c in missing)
                    if best is None or c_extra < best[0]:
                        best = (c_extra, g, missing, cg, cd)
                if best is None:
                    continue
                c_extra, g, missing, cg, cd = best
                m = len(g.members)
                h1, f1 = cat.h1f1(t, tau_K(mu, A, F))
                admit_branch = pi * h1 * (A - mu) - (1 - pi) * f1 * (F + mu) > 0
                d_gain = m * ((F + mu) * (1 - pi) * min(est.r0, f1) - (A - mu) * pi * min(est.r1, h1)) if admit_branch else 0.0
                d_cost = sum(cd) - (cg + est.q_verify * sum(cd))
                delta_opt = d_gain + lam * d_cost
                # If the bucket currently runs a superior non-direct plan (e.g. cascade or another
                # reduction), deduct its per-item net advantage over same-tier direct (§5.1).
                surplus = 0.0
                if not p.name.startswith(f"direct:{t}:") and B.n_rem > 0:
                    cov_f = float(p.detail.get("coverage", 1.0))
                    arr_t = E.sorted_costs(b, t)
                    if len(arr_t):
                        n_d = max(1, ceil(cov_f * len(arr_t) - 1e-9))
                        d_cov = scan_point(b, t, n_d, float(arr_t[:n_d].sum()), pi, mu, cat, A, F, E.contract.K, self._existing(E))
                        net_cur_item = (p.G - lam * p.C) / max(1, p.detail.get("n", 1))
                        net_dir_item = (d_cov.G - lam * d_cov.C) / n_d
                        surplus = max(0.0, net_cur_item - net_dir_item)
                delta_vs_cur = delta_opt - m * surplus
                per_group_cost = cg + est.q_verify * sum(cd)
                pz1 = pi * h1 + (1.0 - pi) * f1
                quota_groups = (E.contract.K / max(m * pz1, 1e-6)) if (E.contract.K != inf and admit_branch) else inf
                cap_groups = max(0.0, B.n_rem / max(1, m) - 1.0)
                n_rem = min(
                    float(len(lst) - 1),
                    cap_groups,
                    quota_groups,
                    E.ledger.available("exec") / max(per_group_cost, 1e-12),
                )
                lhs = n_rem * max(0.0, delta_vs_cur)
                rhs = lam * c_extra
                row = {
                    "bucket": b,
                    "kind": kind,
                    "tier": t,
                    "k": k,
                    "delta_opt": delta_opt,
                    "delta_vs_current": delta_vs_cur,
                    "n_rem": n_rem,
                    "lhs": lhs,
                    "rhs": rhs,
                    "c_extra": c_extra,
                }
                ok = lhs > rhs and c_extra <= budget_left
                row["admitted"] = ok
                diag["considered"].append(row)
                if not ok:
                    continue
                out.append(Request(g, "probe_group", fresh=tuple(range(m)), extra=True, predicted=cg, reason=f"probe:{kind}:{t}:k{k}", probe_id=g.key))
                for c in missing:
                    sched.add((t, c))
                    out.append(Request(E.point[t, c], "probe_pair", extra=True, predicted=E.c_dir(t, c), reason=f"probe_pair:{g.key[:16]}", probe_id=g.key))
                budget_left -= c_extra
                n_probes += 1
                if n_probes >= E.P.probes_per_wave:
                    break
        return out, diag

    # ------------------------------------------------------------------ frozen execution
    def _execute_frozen(self, E: Engine, rec) -> Proposal:
        """Probe-then-freeze / no re-wave ablation: reuse the first plan and λ."""
        lam = self.frozen["lam"]
        K = E.contract.K
        mu = self._mu(E)
        pis = {b: self.frozen.get("pis", {}).get(b, B.pi_rand) for b, B in E.buckets.items()}
        pred = E.predicted_utility(pis) if E.contract.has_floor else None
        gap = E.floor_gap(pred) if pred is not None else None
        if E.contract.mode == "utility" and gap is not None and gap <= 0:
            return Proposal([], 0, "floor_reached", {"phase": "execute_frozen", "lambda": lam, "predicted": pred, "floor_gap": gap})
        reqs: list[Request] = []
        look = E.P.scan_lookahead
        bucket_diag = {}
        for u, p in sorted(self.frozen["choices"].items()):
            if u.startswith("up:") or p.name == DEFER:
                continue
            n_plan = max(1, p.detail.get("n", 1))
            c_max = p.detail.get("c_max", inf)
            if u.endswith("|closed"):
                b = u.split("|", 1)[0]
                ids = E.closed_available(b)
                if not ids:
                    continue
                up_cost = p.detail.get("upgrade_cost", 0.0) / n_plan
                g_item = p.G / n_plan
                bucket_diag[u] = {"plan": p.name, "frozen": True}
                for c in ids[:look]:
                    self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, f"frozen:{u}:{p.name}", c_max)
                continue
            b = u
            B = E.buckets.get(b)
            if B is None or B.n_rem <= 0:
                continue
            bucket_diag[u] = {"plan": p.name, "frozen": True}
            if p.structure in ("S1", "S2"):
                k = int(p.name.split(":k")[-1])
                so = B.structs.get((p.structure, p.tier, k))
                _, gfirst, _ = signal_branches(pis[b], p.tier, mu, E.catalog, E.contract.A, E.contract.F)
                if so is not None and so.exited:
                    bucket_diag[u]["fallback"] = f"exited:{so.exit_reason}"
                    got = 0
                    for c in E.iter_scan(b):
                        n0 = len(reqs)
                        self._scan_req(E, reqs, c, p.tier, gfirst, 0.0, lam, f"frozen_exit:{p.name}")
                        got += len(reqs) - n0
                        if got >= look:
                            break
                    continue
                window, _, _ = self._group_window(E, b, p.structure, p.tier, k)
                rho_ok = [x for x in window if x[2] / sum(x[3]) < E.P.valuation.rho_max]
                q_verify = float(p.detail.get("q_verify", 1.0))
                n_mem_p = max(1e-12, float(p.detail.get("n_members", 1.0)))
                du = float(p.detail.get("delta_u_members", 0.0)) / n_mem_p
                loss_m = float(p.detail.get("lost_upgrade", 0.0)) / n_mem_p
                for g, fr, cg, cd in rho_ok[: max(1, look // max(1, k))]:
                    m = len(fr)
                    gain = m * (gfirst + du + loss_m)
                    cost = cg + q_verify * sum(cd)
                    if gain > 0 and gain - lam * cost >= -1e-12:
                        reqs.append(Request(g, "group", gain=gain, predicted=cost, fresh=fr, reason=f"frozen:{p.name}"))
                if p.detail.get("rest_n", 0) > 0 or not rho_ok:
                    in_groups = {g.members[j] for g, fr, _, _ in rho_ok for j in fr}
                    for c in E.next_scan(b, look):
                        if c in in_groups:
                            continue
                        self._scan_req(E, reqs, c, p.tier, gfirst, 0.0, lam, f"frozen:{p.name}:rest")
                continue
            up_cost = p.detail.get("upgrade_cost", 0.0) / n_plan
            g_item = p.G / n_plan
            got = 0
            for c in E.iter_scan(b):
                n0 = len(reqs)
                self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, f"frozen:{p.name}", c_max)
                got += len(reqs) - n0
                if got >= look:
                    break
        up_units = self._upgrade_units(E, mu) if E.m.upgrades else {}
        for u, hull in up_units.items():
            # Tiny positive gains can be dominated by DEFER at hull precision.
            # This unit then has no paid upgrade, even with a frozen price.
            if len(hull) < 2:
                continue
            best = max(hull[1:], key=lambda pt: (pt.G - lam * pt.C, -pt.C))
            if best.G - lam * best.C >= 0:
                reqs.append(Request(E.point[best.tier, u[3:]], "upgrade", gain=best.G, predicted=best.C, reason=f"frozen:{best.name}"))
        reqs.sort(key=lambda r: (-(r.gain / max(r.predicted, 1e-15)), r.action.key))
        stop = None
        if not reqs:
            stop = "no_positive_gain" if E.ledger.available("exec") > 0 else "budget_exhausted"
            if all(B.n_rem == 0 for B in E.buckets.values()) and not up_units:
                stop = "domain_exhausted"
        lead = reqs[0] if reqs else None
        w, wdiag = (E.P.batch.fixed, {"mode": "none"})
        if lead is not None:
            lb = E.store.items[lead.action.members[0]].bucket
            unc = any(bucket_uncertainty(B, E.P.kappa) > E.P.batch.uncertain_rel_sd for B in E.buckets.values() if B.n_rem)
            ratios = sorted((r.gain / max(r.predicted, 1e-15) for r in reqs[:2]), reverse=True)
            close = len(ratios) == 2 and ratios[0] > 0 and (ratios[0] - ratios[1]) / ratios[0] < E.P.batch.close_ratio
            boundary = K != inf and (abs(mu - E.last_mu) > 1e-12 or (E.last_returned_n < K <= len(E.store.returned())))
            w, wdiag = choose_wave_size(
                E.P.batch,
                lambda w_: E.costs.call(lead.action, w_),
                K,
                len(E.store.returned()),
                pis.get(lb, 0.2),
                beta_H(E.P.batch, unc, close, boundary),
                len(reqs),
            )
        E.last_mu = mu
        E.last_returned_n = len(E.store.returned())
        return Proposal(reqs, w, stop, {"phase": "execute_frozen", "lambda": lam, "buckets": bucket_diag, "batch": wdiag, "predicted": pred, "floor_gap": gap})
