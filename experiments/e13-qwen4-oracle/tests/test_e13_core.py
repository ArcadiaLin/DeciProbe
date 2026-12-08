"""Unit tests for E13 Qwen4-35B-A3B oracle labeling, prompts, provenance, and 3-layer cost ledger."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(EXP_DIR))

from scripts.run_stage import load_done_keys  # noqa: E402
from src.cost_ledger import aggregate_cost_ledger, append_ledger_event, record_cold_start_event  # noqa: E402
from src.llm_client import parse_sglang_metrics  # noqa: E402
from src.prompts import (  # noqa: E402
    PROMPT_VERSION,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_e11_prompt,
    build_semceb_filter_prompt,
    build_semceb_join_prompt,
    parse_verdict,
)
from src.provenance import (  # noqa: E402
    freeze_or_verify_stage_manifest,
    read_jsonl_records,
    repair_jsonl_append_boundary,
)
from src.workloads import (  # noqa: E402
    list_e11_jobs,
    list_semceb_jobs,
    load_semceb_tables,
    materialize_e11_tasks,
)


class TestE13Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = yaml.safe_load((EXP_DIR / "config/default.yaml").read_text(encoding="utf-8"))
        cls.e02_dir = (EXP_DIR / cls.cfg["paths"]["e02_dir"]).resolve()
        cls.e11_exp_dir = (EXP_DIR / cls.cfg["paths"]["e11_experiment_dir"]).resolve()
        cls.e11_val_root = (EXP_DIR / cls.cfg["paths"]["e11_validation_root"]).resolve()

    def test_parse_verdict(self) -> None:
        self.assertEqual(parse_verdict("<answer>TRUE</answer>"), 1)
        self.assertEqual(parse_verdict("<answer> false </answer>"), 0)
        self.assertEqual(parse_verdict("Draft <answer>FALSE</answer> final <answer>TRUE</answer>"), 1)
        self.assertIsNone(parse_verdict("I think it is true"))
        self.assertIsNone(parse_verdict(""))
        self.assertIsNone(parse_verdict(None))

    def test_semceb_prompt_exact_parity_with_e02(self) -> None:
        jobs = list_semceb_jobs(self.e02_dir)
        self.assertEqual(len(jobs), 89)
        self.assertEqual(sum(j.expected_count for j in jobs), 666223)

        tables = load_semceb_tables(self.e02_dir)
        # Filter prompt with JSON expansion
        q_filt = next(j.meta for j in jobs if j.query_id == "Q000")
        row_p = tables[q_filt["left_table"]].iloc[0].to_dict()
        p_txt = build_semceb_filter_prompt(q_filt, row_p)
        self.assertIn("[Condition]", p_txt)
        self.assertIn("### Description (description_json)", p_txt)
        self.assertIn("<answer>TRUE</answer> or <answer>FALSE</answer>", p_txt)

        # Join prompt
        q_join = next(j.meta for j in jobs if j.op == "join")
        l_row = tables[q_join["left_table"]].iloc[0].to_dict()
        r_row = tables[q_join["right_table"]].iloc[1].to_dict()
        j_txt = build_semceb_join_prompt(q_join, l_row, r_row)
        self.assertIn("[Left Record (", j_txt)
        self.assertIn("[Right Record (", j_txt)

    def test_e11_workloads_and_lossless_prompts(self) -> None:
        jobs = list_e11_jobs(self.e11_exp_dir, self.e11_val_root)
        self.assertEqual(len(jobs), 9)
        self.assertEqual(sum(j.expected_count for j in jobs), 21699)

        # Spot-check filter (fever) & join (biodex) prompt building and left-anchor grouping
        fever_job = next(j for j in jobs if j.query_id == "fever_supports_sf1000")
        fever_tasks = materialize_e11_tasks(fever_job, self.e11_exp_dir, self.e11_val_root)
        self.assertEqual(len(fever_tasks), 1000)
        self.assertEqual(fever_tasks[0].system_prompt, SYSTEM_PROMPT_FILTER)
        self.assertIn("### Claim (claim_text)", fever_tasks[0].user_prompt)
        self.assertIn("### Evidence (evidence_text)", fever_tasks[0].user_prompt)
        self.assertIn("-LRB-", fever_tasks[0].user_prompt)  # lossless preservation!
        self.assertNotIn("source_label", fever_tasks[0].user_prompt)

        biodex_job = next(j for j in jobs if j.query_id == "biodex_reaction_sf100")
        biodex_tasks = materialize_e11_tasks(biodex_job, self.e11_exp_dir, self.e11_val_root)
        self.assertEqual(len(biodex_tasks), 10000)
        self.assertEqual(biodex_tasks[0].system_prompt, SYSTEM_PROMPT_JOIN)
        self.assertIn("[Left Record (a)]", biodex_tasks[0].user_prompt)
        self.assertIn("### a.fulltext_processed (Article Full Text)", biodex_tasks[0].user_prompt)
        self.assertIn("### b.name (Adverse Reaction)", biodex_tasks[0].user_prompt)
        # Verify strictly contiguous 100 left-anchor groups (100 transitions-1 == 99)
        transitions = sum(
            1
            for i in range(1, len(biodex_tasks))
            if biodex_tasks[i].left_doc_id != biodex_tasks[i - 1].left_doc_id
        )
        self.assertEqual(transitions, 99)

    def test_resume_corruption_recovery_and_provenance_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td)
            fp, _ = freeze_or_verify_stage_manifest(
                raw_dir, "stage1_e11", self.cfg, {"k": "v1"}
            )
            # Re-verify with identical config passes
            fp2, _ = freeze_or_verify_stage_manifest(
                raw_dir, "stage1_e11", self.cfg, {"k": "v1"}
            )
            self.assertEqual(fp, fp2)
            # Changing config raises RuntimeError
            with self.assertRaises(RuntimeError):
                freeze_or_verify_stage_manifest(raw_dir, "stage1_e11", self.cfg, {"k": "v2"})

            # Corrupted trailing line recovery & done key loading
            jpath = raw_dir / "movie_positive_sf1000.jsonl"
            ev_path = raw_dir / "corrupted_lines.jsonl"
            ok_rec = {
                "query_id": "movie_positive_sf1000",
                "slice": "e11_movie_filter",
                "left_doc_id": "doc_0",
                "right_doc_id": "",
                "verdict": 1,
                "model": self.cfg["llm"]["model"],
                "prompt_version": PROMPT_VERSION,
                "run_fingerprint": fp,
            }
            fail_rec = dict(ok_rec, left_doc_id="doc_1", verdict=None)
            jpath.write_text(
                json.dumps(ok_rec) + "\n" + json.dumps(fail_rec) + "\n{\"truncated\": ",
                encoding="utf-8",
            )
            corrupted = repair_jsonl_append_boundary(jpath, ev_path)
            self.assertEqual(len(corrupted), 1)
            self.assertTrue(jpath.read_bytes().endswith(b"\n"))
            self.assertTrue(ev_path.exists())

            done = load_done_keys(
                jpath,
                expected_query_id="movie_positive_sf1000",
                expected_slice="e11_movie_filter",
                expected_fingerprint=fp,
                expected_model=self.cfg["llm"]["model"],
                expected_prompt_version=PROMPT_VERSION,
            )
            # doc_0 done, doc_1 (verdict=None) NOT done so it will retry!
            self.assertEqual(done, {("doc_0", "")})

            # Provenance mismatch on resume must raise
            with self.assertRaises(RuntimeError):
                load_done_keys(
                    jpath,
                    expected_query_id="movie_positive_sf1000",
                    expected_slice="e11_movie_filter",
                    expected_fingerprint="wrong_fp",
                    expected_model=self.cfg["llm"]["model"],
                    expected_prompt_version=PROMPT_VERSION,
                )

    def test_cost_ledger_3layer_aggregation_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "cost_ledger.jsonl"
            record_cold_start_event(
                ledger, stage="stage1_e11", tp=2, gpu_ids=[2, 3], wall_sec=200.0
            )
            seg1 = {
                "event_type": "labeling_segment",
                "segment_id": "seg-1",
                "stage": "stage1_e11",
                "slice": "e11_biodex_join",
                "query_id": "biodex_reaction_sf100",
                "op": "join",
                "tp": 2,
                "gpu_ids": [2, 3],
                "items_completed": 500,
                "items_failed": 0,
                "calls_total": 505,
                "calls_initial": 500,
                "calls_repair": 5,
                "input_tokens": 2_000_000,
                "cached_tokens": 1_800_000,
                "output_tokens": 50_000,
                "output_tokens_initial": 49_950,
                "output_tokens_repair": 50,
                "wall_sec": 50.0,
                "gpu_card_sec": 100.0,
                "cpu_sec": 3.0,
                "spec_accept_length": 2.5,
                "vram_mib": {"gpu_2_mib": 71000, "gpu_3_mib": 71000},
                "host_ram_mib": {"used_mib": 54000},
            }
            seg2 = dict(seg1, segment_id="seg-2", wall_sec=50.0, gpu_card_sec=100.0, spec_accept_length=2.7)
            append_ledger_event(ledger, seg1)
            append_ledger_event(ledger, seg1)  # duplicate segment_id must NOT double-count!
            append_ledger_event(ledger, seg2)

            summary = aggregate_cost_ledger(ledger, self.cfg["cost_model"])
            # Cold start separated
            self.assertEqual(summary["cold_start_summary"]["count"], 1)
            self.assertAlmostEqual(summary["cold_start_summary"]["gpu_card_sec"], 400.0)
            # Steady state summed across seg1 + seg2 ONLY (1000 items, 200 gpu_card_sec)
            ov = summary["steady_state_overall"]
            self.assertEqual(ov["items_completed"], 1000)
            self.assertEqual(ov["calls_initial"], 1000)
            self.assertEqual(ov["calls_repair"], 10)
            self.assertAlmostEqual(ov["cache_hit_rate"], 0.9)
            self.assertAlmostEqual(ov["gpu_ms_per_op"], 200.0)
            self.assertAlmostEqual(ov["spec_accept_length_mean"], 2.6)
            # Layer 2: 200 gpu_card_sec @ $1.50/hr = $0.08333 for 1000 items
            self.assertAlmostEqual(ov["layer2_usd_base_150"]["usd_total"], 200.0 / 3600.0 * 1.50, places=4)
            # Sensitivity at u=0.50 is exactly 2x u=1.00
            u100 = ov["layer2_sensitivity"]["usd_1.50_per_hr"]["u_1.00"]["usd_per_1k_ops"]
            u050 = ov["layer2_sensitivity"]["usd_1.50_per_hr"]["u_0.50"]["usd_per_1k_ops"]
            self.assertAlmostEqual(u050, 2.0 * u100, places=4)

    def test_parse_sglang_metrics(self) -> None:
        sample = (
            "# HELP sglang:spec_accept_length Avg accept len\n"
            'sglang:spec_accept_length{model_name="qwen4-35b-a3b"} 2.64\n'
            'sglang:cache_hit_rate{model_name="qwen4-35b-a3b"} 0.812\n'
        )
        m = parse_sglang_metrics(sample)
        self.assertAlmostEqual(m["sglang:spec_accept_length"], 2.64)
        self.assertAlmostEqual(m["sglang:cache_hit_rate"], 0.812)


if __name__ == "__main__":
    unittest.main()
