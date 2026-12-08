"""Protocol and statistical behavior, without model calls or GPU allocation."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utility_analysis import cluster_draws, cluster_swap_pvalues, crossfit_probabilities, item_utility, quantile_partition, run_analysis
from src.utility_inference import RequestBudgetExhausted, Transport, load_records, score_generation, score_probability
from src.utility_protocol import SYSTEM, build_messages, freeze_manifest, load_config, parse_answer, probability_prompt
from src.utility_reporting import write_report


class FakeTransport:
    def __init__(self, response):
        self.response, self.calls = response, []

    def post(self, url, payload, context):
        self.calls.append((url, payload, context))
        return self.response, ["mock-trace"]


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages) + ("<think></think>" if kwargs["reasoning_effort"] == "off" else "<think>")


class ProtocolTests(unittest.TestCase):
    def test_common_semantics_without_reasoning_length_hint(self):
        meta = {"predicate": "a.x matches b.y", "bindings": {"a": {"fields": ["x"]}, "b": {"fields": ["y"]}}}
        system, user = build_messages(meta, {"a": {"x": "data"}, "b": {"y": "other"}})
        self.assertEqual(system, SYSTEM)
        self.assertNotIn("brief", system.lower())
        self.assertTrue(user.index("[P]") < user.index("[B]") < user.index("[D]") < user.index("[O]"))
        self.assertNotIn("tdec", user)

    def test_failed_or_ambiguous_generation_is_not_repaired(self):
        self.assertEqual(parse_answer("<answer>TRUE</answer>", "stop"), (1, None))
        for content, finish in [("<answer>TRUE</answer><answer>FALSE</answer>", "stop"),
                                ("<answer>TRUE</answer>", "length"), ("TRUE", "stop")]:
            self.assertEqual(parse_answer(content, finish)[0], -1)
        transport = FakeTransport({"choices": [{"message": {"content": "TRUE", "reasoning_content": "reason"}, "finish_reason": "stop"}]})
        row = score_generation(transport, {"base_url": "mock", "served_name": "test"}, {"effort": "low"},
                               {"temperature": 0, "max_tokens": 8192}, "system", "user", {})
        self.assertTrue(row["invalid"])
        self.assertEqual(len(transport.calls), 1)
        self.assertFalse(row["repaired"])

    def test_thinking_changes_only_effort_in_generation_payload(self):
        response = {"choices": [{"message": {"content": "<answer>FALSE</answer>"}, "finish_reason": "stop"}]}
        transport = FakeTransport(response)
        for effort in ("off", "low"):
            score_generation(transport, {"base_url": "mock", "served_name": "test"}, {"effort": effort},
                             {"temperature": 0, "max_tokens": 8192}, SYSTEM, "identical", {})
        a, b = [copy.deepcopy(x[1]) for x in transport.calls]
        self.assertNotEqual(a.pop("chat_template_kwargs"), b.pop("chat_template_kwargs"))
        self.assertEqual(a, b)

    def test_readout_reuses_reasoning_without_source_answer(self):
        text = probability_prompt(FakeTokenizer(), SYSTEM, "same data", "low", "The evidence is absent.")
        self.assertTrue(text.endswith("The evidence is absent.</think>\n<answer>"))
        for reasoning in (None, "", "foo</think><answer>TRUE"):
            with self.assertRaises(ValueError):
                probability_prompt(FakeTokenizer(), SYSTEM, "same data", "low", reasoning)
        transport = FakeTransport({})
        row = score_probability(transport, {}, {"effort": "low", "reasoning_source": "source"}, {},
                                None, SYSTEM, "data", {}, {"finish_reason": "length"})
        self.assertTrue(row["invalid"])
        self.assertFalse(transport.calls)

    def test_configuration_and_resume_identity(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset"
            (data / "items").mkdir(parents=True)
            meta = {"id": "tiny", "predicate": "a.x is positive", "bindings": {"a": {"fields": ["x"]}}}
            (data / "tasks.json").write_text(json.dumps([meta]))
            pd.DataFrame([{"candidate_id": "one", "label": 1, "split": "test", "group_id": "g",
                           "inputs_json": '{"a":{"x":"value"}}'}]).to_parquet(data / "items/tiny.parquet")
            cfg["paths"]["dataset_dir"], cfg["paths"]["run_dir"] = str(data), str(root / "run")
            cfg["sampling"]["tasks"] = ["tiny"]
            first = freeze_manifest(cfg)
            self.assertEqual(freeze_manifest(cfg)["protocol_id"], first["protocol_id"])
            cfg["inference"]["max_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "changed"):
                freeze_manifest(cfg)
            p = root / "rows.jsonl"
            p.write_text(json.dumps({"candidate_id": "one", "protocol_id": "old"}) + "\n")
            with self.assertRaises(ValueError):
                load_records(p, "new")

    def test_transport_accounts_for_every_attempt_and_bounds_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            transport = Transport(trace, {"transport_attempts": 2, "timeout_s": 1}, 2)

            class Response:
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def read(self): return b'{"ok":true}'

            with patch.object(transport.opener, "open", side_effect=[OSError("mock failure"), Response()]):
                result, ids = transport.post("http://mock", {"x": "data"}, {})
            rows = [json.loads(x) for x in trace.read_text().splitlines()]
            self.assertTrue(result["ok"])
            self.assertEqual(len(ids), 2)
            self.assertIn("error", rows[0])
            self.assertIn("response", rows[1])
            with self.assertRaises(RequestBudgetExhausted):
                transport.post("http://mock", {}, {})


class UtilityStatsTests(unittest.TestCase):
    def test_utility_counts_invalid_outputs_as_failures(self):
        obj = {"R_TP": 1., "L_FP": 5., "L_FN": 1.}
        np.testing.assert_array_equal(item_utility(np.array([1, 0, 1, 0, 1]), np.array([1, 1, 0, 0, -1]), obj), [1, -5, -1, 0, -5])

    def test_cluster_test_does_not_turn_duplicate_rows_into_independent_evidence(self):
        # One improving group, one regressing group: repeating each 100 times adds no groups.
        values = np.column_stack([np.zeros(200), np.repeat([1., -0.5], 100)])
        boot, sums = cluster_draws(values, np.repeat(["a", "b"], 100), 200, 42)
        self.assertEqual(boot.shape, (200, 1, 2))
        p = cluster_swap_pvalues(sums, values.mean(0), 200, [(0, 1)], 999, 42)[0]
        self.assertGreater(p, .2)
        single, _ = cluster_draws(values, np.repeat("one", 200), 10, 42)
        self.assertTrue(np.isnan(single).all())

    def test_calibration_does_not_fit_on_its_evaluation_fold(self):
        p = np.array([.1, .3, .7, .9, .2, .4, .6, .8])
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        splits = np.array(["cal"] * 4 + ["test"] * 4)
        groups = np.arange(8).astype(str)
        a = crossfit_probabilities(p, y, splits, groups)
        yy = y.copy(); yy[4:] = 1 - yy[4:]
        b = crossfit_probabilities(p, yy, splits, groups)
        np.testing.assert_allclose(a[4:], b[4:])
        groups[4] = groups[0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            crossfit_probabilities(p, y, splits, groups)

    def test_quantile_edges_collapse_ties_and_keep_missing(self):
        labels, info = quantile_partition(pd.Series([0] * 90 + list(range(10)) + [np.nan]))
        self.assertEqual(labels.iloc[-1], "missing")
        self.assertLess(len(info["bins"]), 4)
        _, constant = quantile_partition(pd.Series([1, 1, 1]))
        json.dumps(constant)  # NumPy scalar boundaries must round-trip through JSON.

    def test_complete_current_analysis_keeps_failures_and_excludes_cost(self):
        cfg = load_config()
        cfg["analysis"].update(n_boot=20, n_permutations=19, min_items=2, min_groups=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "items").mkdir(parents=True)
            cfg["paths"].update(run_dir=str(root / "run"), dataset_dir=str(dataset),
                                 historical_features=str(root / "features.parquet"), reference_tokenizer=str(root / "tokenizer"))
            for model in cfg["models"].values():
                model["model_dir"] = str(root / "model")
            cfg["sampling"]["tasks"] = ["tiny"]
            meta = {"id": "tiny", "predicate": "a.x is positive", "bindings": {"a": {"fields": ["x"]}}}
            (dataset / "tasks.json").write_text(json.dumps([meta]))
            rows = [{"candidate_id": f"c{i}", "task_id": "tiny", "label": i % 2,
                     "split": "cal" if i < 8 else "test", "group_id": f"g{i}",
                     "inputs_json": '{"a":{"x":"data"}}',
                     **{feature: i for feature in cfg["analysis"]["features"]}} for i in range(16)]
            pd.DataFrame(rows).to_parquet(dataset / "items/tiny.parquet")
            pd.DataFrame(rows).to_parquet(root / "features.parquet")
            manifest = freeze_manifest(cfg)
            for tier in cfg["tiers"]:
                path = root / "run/predictions" / tier / "tiny.jsonl"
                path.parent.mkdir(parents=True)
                records = []
                for i in range(16):
                    invalid = tier == "qwen4_low_generate" and i == 0
                    records.append({"candidate_id": f"c{i}", "protocol_id": manifest["protocol_id"],
                                    "invalid": invalid, "verdict": -1 if invalid else i % 2,
                                    "prob_true": (.8 if i % 2 else .2) if "generate" not in tier else None})
                path.write_text("\n".join(map(json.dumps, records)) + "\n")
            result = run_analysis(cfg, "current")
            out = Path(result["output_dir"])
            metrics = pd.read_csv(out / "bucket_metrics.csv")
            self.assertFalse(any("usd" in c or "gpu" in c or "latency" in c for c in metrics))
            low = metrics[(metrics.tier == "qwen4_low_generate") & (metrics.feature == "overall") &
                          (metrics.objective == "U_bal") & (metrics["mode"] == "fixed")].iloc[0]
            self.assertEqual(low["n"], 16)
            self.assertEqual(low["invalid"], 1)
            self.assertEqual(low["utility"], (8 - 2) / 16)
            report = write_report(out)
            self.assertTrue(report.exists())
            boundaries = json.loads((out / "bin_definitions.json").read_text())
            self.assertIn("y", boundaries["tiny::total_char_len__x__bm25"])


if __name__ == "__main__":
    unittest.main()
