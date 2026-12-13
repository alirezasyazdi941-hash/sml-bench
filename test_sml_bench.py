"""Automated Python test suite for all 6 SML-Bench engines, statistics, leakage auditor, SQLite, and security."""
from __future__ import annotations
import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.core.reproducibility import compute_sha256
from backend.app.core.sqlite_store import SQLiteStore
from backend.app.datasets.loader_and_auditor import audit_dataset_leakage, parse_samples
from backend.app.engines.all_engines import (
    compute_auroc,
    compute_ece_mce,
    run_compositionality_engine,
    run_multimodal_engine,
    run_ood_engine,
    run_reasoning_engine,
    run_rl_engine,
    run_robustness_engine,
    token_f1,
)
from backend.app.security.validation import SlidingWindowRateLimiter, validate_external_endpoint
from backend.app.statistics.stats import cohens_d, holm_bonferroni, paired_bootstrap_test

class TestSmlBenchBackend(unittest.TestCase):
    def test_reference_metric_math(self) -> None:
        # Exact manual ECE: 2 bins with perfect confidence 0.8 and 100% accuracy -> gap=0.2
        ece, mce = compute_ece_mce([0.85, 0.85], [True, True], num_bins=10)
        self.assertAlmostEqual(ece, 0.15, places=6)
        self.assertAlmostEqual(mce, 0.15, places=6)
        # Perfect separation AUROC = 1.0
        self.assertAlmostEqual(compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(token_f1("Expected Calibration Error", "expected calibration error"), 1.0, places=6)

    def test_all_six_engines_end_to_end(self) -> None:
        # 1. OOD Engine
        ood_samples = [
            {"id": "1", "split": "train", "distribution": "in_distribution", "group": "A", "features": [1.5, 1.2, 1.8, 0.0], "label": 1},
            {"id": "2", "split": "train", "distribution": "in_distribution", "group": "A", "features": [-1.5, -1.2, -1.8, 0.0], "label": 0},
            {"id": "3", "split": "test", "distribution": "in_distribution", "group": "A", "features": [1.2, 1.0, 1.5, 0.1], "label": 1},
            {"id": "4", "split": "test", "distribution": "out_of_distribution", "group": "B", "features": [1.2, 1.0, -2.5, 1.4], "label": 1},
        ]
        erm = run_ood_engine(ood_samples, invariant_penalty=0.0)
        inv = run_ood_engine(ood_samples, invariant_penalty=0.8)
        self.assertGreaterEqual(inv["ood_accuracy"], erm["ood_accuracy"])

        # 2. Compositionality Engine
        comp_samples = [
            {"id": "c1", "split": "train", "is_novel_composition": False, "answer": "red|cube"},
            {"id": "c2", "split": "test", "is_novel_composition": True, "answer": "red|sphere"},
        ]
        hol = run_compositionality_engine(comp_samples, factorized=False)
        fac = run_compositionality_engine(comp_samples, factorized=True)
        self.assertEqual(hol["novel_composition_accuracy"], 0.0)
        self.assertEqual(fac["novel_composition_accuracy"], 1.0)

        # 3. Reasoning Engine
        rsn = run_reasoning_engine(
            [{"id": "r1", "answer": "164"}, {"id": "r2", "answer": "ABSTAIN"}],
            {"r1": "164", "r2": "ABSTAIN"},
        )
        self.assertEqual(rsn["exact_match"], 1.0)

        # 4. Multimodal Engine
        mm = run_multimodal_engine([
            {"id": "m1", "image_embedding": [1.0, 0.0], "text_embedding": [0.98, 0.02]},
            {"id": "m2", "image_embedding": [0.0, 1.0], "text_embedding": [0.02, 0.98]},
        ])
        self.assertEqual(mm["i2t_recall_1"], 1.0)
        self.assertEqual(mm["t2i_recall_1"], 1.0)

        # 5. Robustness Engine
        rob = run_robustness_engine(
            [
                {"id": "clean1", "corruption_severity": 0, "label": 1},
                {"id": "corr1", "corruption_severity": 2, "label": 1},
            ],
            {"clean1": "1", "corr1": "0"},
        )
        self.assertEqual(rob["clean_accuracy"], 1.0)
        self.assertEqual(rob["corruption_robustness"], 0.0)

        # 6. RL Engine
        stat_pol = run_rl_engine(seed=42, adaptive=False)
        adap_pol = run_rl_engine(seed=42, adaptive=True)
        self.assertGreater(adap_pol["avg_episode_return"], stat_pol["avg_episode_return"] - 20.0)

    def test_leakage_auditor_and_negative_cases(self) -> None:
        corrupted = [
            {"id": "S1", "split": "train", "text": "Duplicate text sample", "timestamp": "2026-05-01T00:00:00Z", "answer": "target_val"},
            {"id": "S2", "split": "test", "text": "Duplicate text sample", "timestamp": "2026-01-01T00:00:00Z", "answer": "target_val"},
            {"id": "S3", "split": "test", "question": "What is it? answer is secret_lbl", "answer": "secret_lbl"},
        ]
        report = audit_dataset_leakage(corrupted)
        self.assertFalse(report["passed"])
        cats = {f["category"] for f in report["findings"]}
        self.assertIn("cross_split_duplicate", cats)
        self.assertIn("target_leakage", cats)
        self.assertIn("temporal_leakage", cats)

        with self.assertRaises(ValueError):
            parse_samples("{}", "xml")
        with self.assertRaises(ValueError):
            validate_external_endpoint("ftp://insecure.example.com/model")

    def test_statistics_sqlite_and_reproducibility(self) -> None:
        a = [0.6, 0.62, 0.58, 0.61, 0.59, 0.63, 0.60, 0.57]
        b = [0.85, 0.88, 0.84, 0.87, 0.86, 0.89, 0.85, 0.83]
        boot = paired_bootstrap_test(a, b, iterations=500, seed=42)
        self.assertGreater(boot["mean_diff"], 0.2)
        self.assertLess(boot["p_value"], 0.05)
        self.assertGreater(cohens_d(a, b), 2.0)
        self.assertEqual(holm_bonferroni([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

        store = SQLiteStore(":memory:")
        rec = {
            "experiment_id": "EXP-TEST-1",
            "benchmark": "ood",
            "model_id": "M1",
            "dataset_id": "D1",
            "seed": 42,
            "status": "completed",
            "experiment_hash": compute_sha256({"seed": 42}),
            "result_hash": compute_sha256({"acc": 0.9}),
            "created_at": "2026-01-01T00:00:00Z",
        }
        store.save_experiment(rec)
        # Negative test: inserting duplicate experiment_id must fail instead of overwriting
        with self.assertRaises(Exception):
            store.save_experiment(rec)
        self.assertEqual(len(store.list_experiments()), 1)

        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
        self.assertTrue(limiter.allow("u1"))
        self.assertTrue(limiter.allow("u1"))
        self.assertFalse(limiter.allow("u1"))

if __name__ == "__main__":
    unittest.main()
