"""Unit tests for E14 text cleanup, prompt rendering, split zero-overlap, cost ledger, and metrics."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src.cost_ledger import aggregate_cost_ledger, append_ledger_event, load_ledger_events  # noqa: E402
from src.dataset_builder import DEFAULT_CONFIG, build_all_datasets  # noqa: E402
from src.metrics import (  # noqa: E402
    apply_platt,
    compute_classification_metrics,
    fit_platt,
    mark_pareto_frontier,
    optimal_tau,
    per_item_error_loss,
    per_item_utility,
    per_item_utility_regret,
)
from src.prompts import (  # noqa: E402
    build_qwen4_messages,
    build_tdecision_item,
    parse_verdict,
    prompt_sha256,
)
from src.runners import repair_and_load_jsonl  # noqa: E402
from src.text_utils import clean_movie_review, strip_html_light  # noqa: E402


class TestE14Core(unittest.TestCase):
    def test_text_cleanup(self) -> None:
        self.assertEqual(clean_movie_review("It&#8217;s great&#46;&#46;&#46;"), "It’s great...")
        self.assertEqual(clean_movie_review(None), "(empty)")
        html_raw = "<p><b>Description:</b><br>Size:&nbsp;10ft &amp; durable</p><ul><li>Item 1</li></ul>"
        cleaned = strip_html_light(html_raw)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("<br>", cleaned)
        self.assertIn("Description:", cleaned)
        self.assertIn("Size: 10ft & durable", cleaned)
        self.assertIn("Item 1", cleaned)
        self.assertEqual(strip_html_light(float("nan")), "(empty)")

    def test_prompt_rendering_and_e13_identity(self) -> None:
        cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        # Filter prompt check
        f_meta = {
            "id": "movie_positive",
            "dataset": "movie",
            "op": "filter",
            "predicate": cfg["tasks"][0]["predicate"],
            "bindings": {"a": {"fields": ["review_text"]}},
        }
        sys_p, usr_p = build_qwen4_messages(f_meta, {"a": {"review_text": "Great movie!"}})
        self.assertIn("data-filtering judge", sys_p)
        self.assertIn("### Review (review_text)", usr_p)
        self.assertNotIn("{a.review_text}", usr_p)

        # Join prompt check (ESCI)
        j_meta = {
            "id": "esci_exact",
            "dataset": "esci",
            "op": "join",
            "predicate": cfg["tasks"][5]["predicate"],
            "bindings": {
                "a": {"fields": ["query"]},
                "b": {"fields": ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]},
            },
        }
        sys_j, usr_j = build_qwen4_messages(
            j_meta,
            {
                "a": {"query": "10ft usb-c cable"},
                "b": {
                    "product_title": "Anker 10ft USB-C Cable",
                    "product_brand": "Anker",
                    "product_color": "Black",
                    "product_bullet_point": "10ft braided cable",
                    "product_description": "(empty)",
                },
            },
        )
        self.assertIn("semantic-join judge", sys_j)
        self.assertNotIn("{a.query}", usr_j)
        self.assertNotIn("{b.product_title}", usr_j)

        # DM variants check (D1 / D2 / D4)
        for v in ("D1_famA_9seg", "D2_famB_g5", "D4_spec_9seg_qpred"):
            st, q, opts = build_tdecision_item(v, j_meta, {"a": {"query": "q"}, "b": {"product_title": "t", "product_brand": "b", "product_color": "c", "product_bullet_point": "bp", "product_description": "d"}})
            self.assertEqual(opts, {"false": "False", "true": "True"})
            self.assertTrue(len(st) > 10 and len(q) > 10)

        # Verify parse_verdict
        self.assertEqual(parse_verdict("Reasoning...\n<answer>TRUE</answer>"), 1)
        self.assertEqual(parse_verdict("<answer>false</answer>"), 0)
        self.assertIsNone(parse_verdict("truncated without tag"))

        # Verify byte-identical SHA-256 against E13 prompts on Enron & Rotowire
        import importlib.util
        e13_p = REPO_ROOT / "experiments/e13-qwen4-oracle/src/prompts.py"
        if e13_p.exists():
            spec = importlib.util.spec_from_file_location("e13_p_test", e13_p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            enron_meta = {
                "id": "enron_entity_sf1000",
                "dataset": "enron",
                "op": "filter",
                "predicate": cfg["tasks"][2]["predicate"],
                "bindings": {"a": {"fields": ["email_text"]}},
            }
            s14, u14 = build_qwen4_messages(enron_meta, {"a": {"email_text": "LJM Raptor deal"}})
            s13, u13 = mod.build_e11_prompt(
                enron_meta,
                {"predicate": enron_meta["predicate"], "inputs": {"a": {"email_text": "LJM Raptor deal"}}},
            )
            self.assertEqual(prompt_sha256(s14, u14), prompt_sha256(s13, u13))

            roto_meta = {
                "id": "rotowire_points20_sf728",
                "dataset": "rotowire",
                "op": "join",
                "predicate": cfg["tasks"][4]["predicate"],
                "bindings": {"a": {"fields": ["report"]}, "b": {"fields": ["name"]}},
            }
            s14, u14 = build_qwen4_messages(roto_meta, {"a": {"report": "LeBron scored 30."}, "b": {"name": "LeBron James"}})
            s13, u13 = mod.build_e11_prompt(
                roto_meta,
                {"predicate": roto_meta["predicate"], "inputs": {"a": {"report": "LeBron scored 30."}, "b": {"name": "LeBron James"}}},
            )
            self.assertEqual(prompt_sha256(s14, u14), prompt_sha256(s13, u13))

    def test_cost_ledger_3layers_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            append_ledger_event(lp, {"event_type": "cold_start", "server": "qwen4", "model": "q4", "tp": 2, "wall_sec": 100.0, "gpu_card_sec": 200.0})
            seg1 = {
                "event_type": "task_segment",
                "segment_id": "s1",
                "tier": "tdec_9b",
                "task_id": "movie_positive",
                "tp": 1,
                "items_written": 1000,
                "calls_initial": 1000,
                "calls_repair": 0,
                "input_tokens": 300000,
                "cached_tokens": 0,
                "output_tokens": 0,
                "wall_sec": 18.0,
                "gpu_card_sec": 18.0,
                "cpu_sec": 2.0,
            }
            seg2 = {
                "event_type": "task_segment",
                "segment_id": "s2",
                "tier": "qwen4_high",
                "task_id": "movie_positive",
                "tp": 2,
                "items_written": 1000,
                "calls_initial": 1000,
                "calls_repair": 2,
                "input_tokens": 300000,
                "cached_tokens": 150000,
                "output_tokens": 120000,
                "wall_sec": 150.0,
                "gpu_card_sec": 300.0,
                "cpu_sec": 5.0,
                "spec_accept_length": 2.5,
            }
            append_ledger_event(lp, seg1)
            append_ledger_event(lp, seg1)  # duplicate segment_id must be deduplicated
            append_ledger_event(lp, seg2)

            summary = aggregate_cost_ledger(load_ledger_events(lp), base_gpu_price_per_hr=1.50, reference_tier="tdec_9b")
            self.assertEqual(summary["cold_starts"]["total_gpu_card_sec"], 200.0)
            self.assertEqual(summary["by_tier"]["tdec_9b"]["items_written"], 1000)
            self.assertAlmostEqual(summary["by_tier"]["tdec_9b"]["gpu_ms_per_op"], 18.0)
            self.assertAlmostEqual(summary["by_tier"]["qwen4_high"]["gpu_ms_per_op"], 300.0)
            self.assertAlmostEqual(summary["by_tier"]["qwen4_high"]["kappa_workload_global"], 300.0 / 18.0, places=5)
            self.assertAlmostEqual(summary["by_tier"]["qwen4_high"]["usd_per_1k_ops_base"], (300.0 / 3600.0) * 1.50, places=6)
            self.assertAlmostEqual(summary["by_tier"]["qwen4_high"]["opportunity_usd_per_1k"]["u=0.25"], summary["by_tier"]["qwen4_high"]["usd_per_1k_ops_base"] * 4.0, places=6)

    def test_metrics_platt_pareto_and_jsonl_recovery(self) -> None:
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        cal = fit_platt(p, y)
        pc = apply_platt(p, cal)
        self.assertTrue(np.all((pc > 0) & (pc < 1)))
        obj = {"R_TP": 1.0, "L_FP": 5.0, "L_FN": 1.0}
        self.assertAlmostEqual(optimal_tau(obj), 5.0 / 7.0)
        u = per_item_utility(y, (p >= 0.5).astype(int), obj)
        self.assertAlmostEqual(float(u.mean()), 0.5)
        self.assertAlmostEqual(float(per_item_error_loss(y, (p >= 0.5).astype(int), obj).mean()), 0.0)
        self.assertAlmostEqual(float(per_item_utility_regret(y, (p >= 0.5).astype(int), obj).mean()), 0.0)
        cm = compute_classification_metrics(y, (p >= 0.5).astype(int), p)
        self.assertEqual(cm["accuracy"], 1.0)
        self.assertEqual(cm["auc"], 1.0)

        # Pareto test
        pf = mark_pareto_frontier([1.0, 2.0, 2.5, 5.0], [0.5, 0.7, 0.6, 0.9])
        self.assertEqual(pf, [True, True, False, True])

        # JSONL trailing truncation recovery
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "out.jsonl"
            jp.write_bytes(b'{"candidate_id":"a","verdict":1}\n{"candidate_id":"b","verdict":')
            done = repair_and_load_jsonl(jp)
            self.assertEqual(list(done.keys()), ["a"])
            self.assertEqual(len(jp.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
