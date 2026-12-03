#!/usr/bin/env python3
"""Unit tests for E10 Prototype v2: D-only guard, sealed holdout guard, prompt_structure compliance,
paired vs independent variance reduction, input-length cost regression, HT stratified unbiasedness,
sequential stopping, and budget-violation penalty accounting."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CONFIG,
    assert_d_only,
    derive_seed,
    get_d_subsplits,
    load_frozen_splits,
    optimal_tau,
    per_item_utility,
)
from optimizer_v2 import (
    OptimizerConfig,
    PlanData,
    QueryWorkload,
    draw_stratified_probe,
    draw_uniform_probe,
    estimate_paired_utility_stats,
    evaluate_oracle,
    ht_mean,
    make_null_plans,
    predict_remaining_cost,
    run_optimizer_trial,
)
from prompts_b0 import DM_VARIANTS, LLM_VARIANTS, build_gemini_dm_payload, build_llm_prompt, build_tacit_item


class TestE10GuardsAndPrompts(unittest.TestCase):
    def test_d_only_guard_blocks_val_queries_and_v_docs(self) -> None:
        splits = load_frozen_splits()
        val_q = splits["val_queries"][0]
        dev_q = splits["dev_queries"][0]
        with self.assertRaises(RuntimeError):
            assert_d_only(val_q)
        v_doc = splits["doc_ids"]["products_sf1000"]["V"][0]
        with self.assertRaises(RuntimeError):
            assert_d_only(dev_q, [v_doc], "products_sf1000")
        d_doc = splits["doc_ids"]["products_sf1000"]["D"][0]
        assert_d_only(dev_q, [d_doc], "products_sf1000")

    def test_d_subsplits_are_strictly_disjoint(self) -> None:
        for tk in ("products_sf100", "products_sf1000", "reviews_sf1000_cap2000", "reviews_sf100_strat100"):
            sub = get_d_subsplits(tk)
            s1, s2 = set(sub["D-explore"]), set(sub["D-confirm"])
            self.assertEqual(len(s1 & s2), 0, f"Overlap in {tk}")
            self.assertEqual(len(s1) + len(s2), len(sub["D-all"]))

    def test_prompt_structure_prefix_order_invariants(self) -> None:
        dummy_join = {
            "is_join": True,
            "cond": "P(p1, p2) holds",
            "l_alias": "p1",
            "l_cols": ["description_json"],
            "r_alias": "p2",
            "r_cols": ["description_json"],
            "rec_text": "[Left Record (p1)]\nfoo\n\n[Right Record (p2)]\nbar",
            "raw_left": {"description_json": "foo"},
            "raw_right": {"description_json": "bar"},
        }
        for var, meta in LLM_VARIANTS.items():
            b = build_llm_prompt(var, dummy_join)
            if meta["prompt_structure_compliant"]:
                # Verify R -> E -> U -> G in system and P -> B -> D -> O in user
                s, u = b["system"], b["user"]
                self.assertLess(s.index("[R]"), s.index("[E]"))
                self.assertLess(s.index("[E]"), s.index("[U]"))
                self.assertLess(s.index("[U]"), s.index("[G]"))
                self.assertLess(u.index("[P]"), u.index("[B]"))
                self.assertLess(u.index("[B]"), u.index("[D]"))
                self.assertLess(u.index("[D]"), u.index("[O]"))

        for var, meta in DM_VARIANTS.items():
            t = build_tacit_item(var, dummy_join)
            g = build_gemini_dm_payload(var, dummy_join)
            self.assertIn("state", t)
            self.assertIn("input", g)
            if meta["prompt_structure_compliant"]:
                self.assertIn("[B]", g["input"])
                self.assertIn("[D]", g["input"])
                self.assertIn("[R]", g["questions"]["verdict"]["instructions"])
                self.assertIn("[E]", g["questions"]["verdict"]["instructions"])
                self.assertIn("[U]", g["questions"]["verdict"]["instructions"])


class TestOptimizerV2Math(unittest.TestCase):
    def _make_synthetic_workload(self, n: int = 2000, pi: float = 0.04, seed: int = 42) -> QueryWorkload:
        rng = np.random.default_rng(seed)
        y = (rng.random(n) < pi).astype(int)
        # Proxy strongly correlated with y
        proxy = np.clip(0.15 + 0.65 * y + rng.normal(0, 0.22, size=n), 0.01, 0.99)
        static_len = rng.uniform(200.0, 1800.0, size=n)
        # Strong B0 plan: high AUC, cost linear in static_len
        p_b0 = np.clip(0.10 + 0.78 * y + rng.normal(0, 0.14, size=n), 0.01, 0.99)
        c_b0 = 80.0 + 0.35 * static_len + rng.normal(0, 3.0, size=n)
        # Cheaper packed plan: slightly lower AUC, 0.65x cost
        p_pack = np.clip(0.12 + 0.72 * y + rng.normal(0, 0.16, size=n), 0.01, 0.99)
        c_pack = 50.0 + 0.22 * static_len + rng.normal(0, 2.5, size=n)
        # Weak uncalibrated cheap plan (biased high)
        p_weak = np.clip(0.60 + 0.20 * y + rng.normal(0, 0.15, size=n), 0.01, 0.99)
        c_weak = 30.0 + 0.10 * static_len

        plans = make_null_plans(n)
        plans["B0"] = PlanData("B0", p_b0, c_b0, static_len)
        plans["PACK"] = PlanData("PACK", p_pack, c_pack, static_len)
        plans["WEAK"] = PlanData("WEAK", p_weak, c_weak, static_len)
        clusters = [f"c_{i % 60}" for i in range(n)]
        return QueryWorkload("Q_SYN", y, clusters, proxy, proxy_cost_total=float(n * 8.0), b0_plan_name="B0", plans=plans)

    def test_ht_stratified_unbiasedness_and_positive_enrichment(self) -> None:
        wl = self._make_synthetic_workload(n=3000, pi=0.03, seed=101)
        true_pi = float(wl.y_true.mean())
        ests_u, ests_s = [], []
        pos_u, pos_s = [], []
        rng = np.random.default_rng(7)
        for _ in range(300):
            pu = draw_uniform_probe(len(wl.y_true), 60, rng)
            ps = draw_stratified_probe(wl.proxy_scores, 60, rng)
            ests_u.append(ht_mean(wl.y_true[pu.indices], pu.weights))
            ests_s.append(ht_mean(wl.y_true[ps.indices], ps.weights))
            pos_u.append(int(wl.y_true[pu.indices].sum()))
            pos_s.append(int(wl.y_true[ps.indices].sum()))
        # Unbiasedness of HT stratified estimator
        self.assertAlmostEqual(float(np.mean(ests_s)), true_pi, delta=0.004)
        # Stratified probe dramatically enriches positive counts on sparse query!
        self.assertGreater(float(np.mean(pos_s)), 2.5 * float(np.mean(pos_u)))

    def test_input_length_regression_beats_probe_mean_under_length_shift(self) -> None:
        n = 1000
        static_len = np.linspace(200.0, 2000.0, n)
        actual_cost = 100.0 + 0.40 * static_len
        plan = PlanData("P", np.full(n, 0.5), actual_cost, static_len)
        # Deliberately skewed probe (short items only) vs long remaining items
        probe_idx = np.arange(0, 100)
        rem_idx = np.arange(100, n)
        true_rem = float(actual_cost[rem_idx].sum())
        err_mean = abs(predict_remaining_cost(plan, probe_idx, rem_idx, "probe_mean") - true_rem) / true_rem
        err_reg = abs(predict_remaining_cost(plan, probe_idx, rem_idx, "length_regression") - true_rem) / true_rem
        self.assertLess(err_reg, 0.005)
        self.assertGreater(err_mean, 0.30)

    def test_paired_estimator_reduces_difference_variance_vs_e09_indep_beta(self) -> None:
        wl = self._make_synthetic_workload(n=2000, pi=0.45, seed=202)
        obj = CONFIG["objectives"]["balanced"]
        rng = np.random.default_rng(11)
        probe = draw_uniform_probe(len(wl.y_true), 80, rng)
        p_idx = probe.indices
        y_p = wl.y_true[p_idx]
        # Two highly correlated plans (B0 and PACK)
        pred_a = (wl.plans["B0"].probs[p_idx] >= optimal_tau(obj)).astype(int)
        pred_b = (wl.plans["PACK"].probs[p_idx] >= optimal_tau(obj)).astype(int)
        u_mat = np.vstack([per_item_utility(y_p, pred_a, obj), per_item_utility(y_p, pred_b, obj)])
        pred_mat = np.vstack([pred_a, pred_b])
        cl_p = [wl.clusters[i] for i in p_idx]

        st_ind = estimate_paired_utility_stats(
            ["B0", "PACK"], u_mat, y_p, pred_mat, probe, cl_p, obj, estimator="e09_indep_beta", seed=9
        )
        st_dir = estimate_paired_utility_stats(
            ["B0", "PACK"], u_mat, y_p, pred_mat, probe, cl_p, obj, estimator="paired_joint_dirichlet", seed=9
        )
        st_boot = estimate_paired_utility_stats(
            ["B0", "PACK"], u_mat, y_p, pred_mat, probe, cl_p, obj, estimator="paired_cluster_bootstrap", seed=9
        )
        # Paired difference std must be strictly smaller than independent Beta diff std!
        self.assertLess(st_dir["diff_std"][0, 1], st_ind["diff_std"][0, 1])
        self.assertLess(st_boot["diff_std"][0, 1], st_ind["diff_std"][0, 1])

    def test_end_to_end_optimizer_trial_and_determinism(self) -> None:
        wl = self._make_synthetic_workload(n=2000, pi=0.05, seed=303)
        obj = CONFIG["objectives"]["balanced"]
        b_abs = 0.80 * float(wl.plans["B0"].actual_cost.sum())
        cfg = OptimizerConfig(name="v2_default", probe_strategy="proxy_stratified", sequential=True, n_boot_draws=200)
        r1 = run_optimizer_trial(wl, b_abs, obj, cfg, seed=derive_seed("test", 1))
        r2 = run_optimizer_trial(wl, b_abs, obj, cfg, seed=derive_seed("test", 1))
        self.assertEqual(r1["chosen_plan"], r2["chosen_plan"])
        self.assertEqual(r1["actual_u"], r2["actual_u"])
        self.assertFalse(r1["violated"])
        orc = evaluate_oracle(wl, b_abs, obj)
        self.assertGreaterEqual(orc["utility"], r1["actual_u"] - 1e-6)


if __name__ == "__main__":
    unittest.main()
