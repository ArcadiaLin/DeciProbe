"""Unit tests for E15 feature extraction, statistical tests, and binning invariants."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src.binning_analysis import (  # noqa: E402
    benjamini_hochberg,
    cohens_h,
    group_bootstrap_delta_ci,
    mcnemar_exact_pvalue,
)
from src.features import (  # noqa: E402
    bm25_pair_scores,
    extract_entity_terms,
    sentence_length_std,
    tfidf_cosine_pairs,
)


class TestE15Core(unittest.TestCase):
    def test_lexical_features(self) -> None:
        qs = ["usb cable 10ft", "blue cotton shirt"]
        ds = ["anker braided usb cable 10ft fast charging", "red leather shoes running"]
        b = bm25_pair_scores(qs, ds)
        t = tfidf_cosine_pairs(qs, ds)
        self.assertGreater(b[0], b[1])
        self.assertGreater(t[0], t[1])
        self.assertGreater(sentence_length_std("Short. This is a much longer sentence with many extra words here."), 1.0)
        self.assertIn("lebron", extract_entity_terms("LeBron James scored 30 points."))

    def test_stats_helpers(self) -> None:
        # Exact McNemar: 20 fixes vs 2 regressions -> highly significant
        err_a = np.array([1] * 20 + [0] * 2 + [0] * 50)
        err_b = np.array([0] * 20 + [1] * 2 + [0] * 50)
        p = mcnemar_exact_pvalue(err_a, err_b)
        self.assertLess(p, 0.001)
        # BH-FDR monotonicity & bounds
        q = benjamini_hochberg([0.001, 0.02, 0.5, 0.9])
        self.assertEqual(len(q), 4)
        self.assertLess(q[0], 0.01)
        self.assertLessEqual(q[0], q[1])
        self.assertLessEqual(q[3], 1.0)
        # Group bootstrap CI
        diff = np.array([1.0] * 40 + [0.0] * 40)
        groups = np.array([f"g{i // 2}" for i in range(80)])
        pt, lo, hi = group_bootstrap_delta_ci(diff, groups, n_boot=500, seed=42)
        self.assertAlmostEqual(pt, 0.5, places=6)
        self.assertLess(lo, pt)
        self.assertGreater(hi, pt)
        self.assertGreater(cohens_h(0.30, 0.15), 0.30)


if __name__ == "__main__":
    unittest.main()
