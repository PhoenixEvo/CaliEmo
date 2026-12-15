"""Unit tests for Step 1 Q2 foundation: taxonomy graphs and calibrated evaluation."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.core.data_audit import LABEL_NAMES, load_split
from src.q2.evaluation import (
    apply_temperature_scaling,
    binarize_probabilities,
    compute_calibration_metrics,
    compute_exact_metrics,
    compute_semantic_f1,
    fit_greedy_thresholds,
    fit_shrunk_thresholds,
    fit_temperature_scaling,
    holm_bonferroni_adjust,
    paired_bootstrap_test,
    select_shrinkage_kappa_cv,
)
from src.q2.taxonomy import (
    GOEMOTIONS_LABELS,
    SEMEVAL2018_LABELS,
    UIT_VSMEC_LABELS,
    VIGO_LABELS,
    build_randomized_signed_graphs,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
    compute_sample_affective_similarity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestQ2Taxonomy(unittest.TestCase):
    def test_vigo_labels_match_canonical_c3_order(self) -> None:
        self.assertEqual(list(VIGO_LABELS), list(LABEL_NAMES))
        self.assertEqual(set(VIGO_LABELS), set(GOEMOTIONS_LABELS))
        self.assertEqual(len(SEMEVAL2018_LABELS), 11)
        self.assertEqual(len(UIT_VSMEC_LABELS), 7)

    def test_external_similarity_matrices_all_four_benchmarks(self) -> None:
        for labels in (VIGO_LABELS, GOEMOTIONS_LABELS, SEMEVAL2018_LABELS, UIT_VSMEC_LABELS):
            for scheme in ("hierarchical", "plutchik", "identity"):
                sim = build_taxonomy_similarity_matrix(labels, scheme=scheme)
                k = len(labels)
                self.assertEqual(sim.shape, (k, k))
                np.testing.assert_allclose(sim, sim.T, atol=1e-12)
                np.testing.assert_allclose(np.diag(sim), np.ones(k), atol=1e-12)
                self.assertTrue(np.all((sim >= 0.0) & (sim <= 1.0)))

        # Verify meaningful affective proximity vs opposite valence on ViGoEmotions.
        sim_h = build_taxonomy_similarity_matrix(VIGO_LABELS, scheme="hierarchical")
        idx = {name: i for i, name in enumerate(VIGO_LABELS)}
        self.assertGreater(sim_h[idx["anger"], idx["annoyance"]], 0.5)
        self.assertGreater(sim_h[idx["sadness"], idx["grief"]], 0.5)
        self.assertEqual(sim_h[idx["anger"], idx["joy"]], 0.0)
        self.assertEqual(sim_h[idx["neutral"], idx["joy"]], 0.0)

    def test_signed_graph_leakage_guard_and_structure(self) -> None:
        rng = np.random.default_rng(7)
        y = np.zeros((200, 4), dtype=np.int8)
        # Class 0 entails class 1 strongly; class 3 ("neutral") excludes 0, 1, 2.
        y[:80, 0] = 1
        y[:75, 1] = 1
        y[80:140, 2] = 1
        y[140:, 3] = 1
        labels = ("grief", "sadness", "joy", "neutral")

        with self.assertRaises(ValueError):
            build_signed_label_graphs(y, labels, source_split="validation")
        with self.assertRaises(ValueError):
            build_signed_label_graphs(y, labels, source_split="test")

        graphs = build_signed_label_graphs(
            y, labels, source_split="train", pos_threshold=0.1, neg_pmi_threshold=-0.2
        )
        np.testing.assert_allclose(np.diag(graphs.a_pos), 0.0)
        np.testing.assert_allclose(np.diag(graphs.a_neg), 0.0)
        # Grief -> sadness should be positive; neutral <-> others should be in a_neg and zero in a_pos.
        self.assertGreater(graphs.a_pos[0, 1], 0.0)
        self.assertEqual(graphs.a_pos[3].sum(), 0.0)
        self.assertGreater(graphs.a_neg[3, 0], 0.0)
        self.assertGreater(graphs.a_neg[0, 3], 0.0)

        rand_graphs = build_randomized_signed_graphs(graphs, seed=123)
        self.assertEqual(np.count_nonzero(rand_graphs.a_pos), np.count_nonzero(graphs.a_pos))
        self.assertEqual(np.count_nonzero(rand_graphs.a_neg), np.count_nonzero(graphs.a_neg))
        np.testing.assert_allclose(np.diag(rand_graphs.a_pos), 0.0)
        np.testing.assert_allclose(np.diag(rand_graphs.a_neg), 0.0)

    def test_sample_affective_similarity_orders_close_over_opposite(self) -> None:
        sim_h = build_taxonomy_similarity_matrix(VIGO_LABELS, scheme="hierarchical")
        idx = {name: i for i, name in enumerate(VIGO_LABELS)}
        y = np.zeros((3, len(VIGO_LABELS)), dtype=np.int8)
        y[0, idx["anger"]] = 1
        y[1, idx["annoyance"]] = 1
        y[2, idx["joy"]] = 1

        omega = compute_sample_affective_similarity(y, sim_h)
        self.assertAlmostEqual(omega[0, 0], 1.0)
        self.assertGreater(omega[0, 1], omega[0, 2])
        self.assertEqual(omega[0, 2], 0.0)


class TestQ2Evaluation(unittest.TestCase):
    def test_semantic_f1_identity_equals_exact_macro_f1(self) -> None:
        rng = np.random.default_rng(42)
        y = (rng.random((120, 11)) > 0.8).astype(np.int8)
        probs = rng.random((120, 11))
        preds = binarize_probabilities(probs, 0.5)

        exact, _, _ = compute_exact_metrics(y, probs, 0.5, label_names=SEMEVAL2018_LABELS, weak_k=4)
        sem_id = compute_semantic_f1(y, preds, np.eye(11))
        self.assertAlmostEqual(sem_id["macro_semantic_f1"], exact["macro_f1"], places=12)
        self.assertAlmostEqual(sem_id["macro_semantic_precision"], exact["macro_precision"], places=12)
        self.assertAlmostEqual(sem_id["macro_semantic_recall"], exact["macro_recall"], places=12)

        # With real external similarity matrix, Semantic F1 >= Exact F1.
        sim_tax = build_taxonomy_similarity_matrix(SEMEVAL2018_LABELS, scheme="hierarchical")
        sem_tax = compute_semantic_f1(y, preds, sim_tax)
        self.assertGreaterEqual(sem_tax["macro_semantic_f1"], exact["macro_f1"] - 1e-12)
        self.assertTrue(0.0 <= sem_tax["zero_similarity_fp_rate"] <= 1.0)

    def test_leakage_guards_refuse_test_split(self) -> None:
        rng = np.random.default_rng(0)
        y = (rng.random((50, 7)) > 0.7).astype(np.int8)
        p = rng.random((50, 7))
        with self.assertRaises(ValueError):
            fit_greedy_thresholds(p, y, source_split="test")
        with self.assertRaises(ValueError):
            fit_shrunk_thresholds(p, y, source_split="test")
        with self.assertRaises(ValueError):
            select_shrinkage_kappa_cv(p, y, source_split="test")
        with self.assertRaises(ValueError):
            fit_temperature_scaling(p, y, source_split="test")

    def test_temperature_scaling_improves_overconfident_nll(self) -> None:
        rng = np.random.default_rng(11)
        logits = rng.normal(0.0, 1.5, size=(400, 7))
        true_probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.random(true_probs.shape) < true_probs).astype(np.int8)
        # Artificially overconfident predictions (T_true = 2.5).
        overconf_probs = 1.0 / (1.0 + np.exp(-logits * 2.5))

        before = compute_calibration_metrics(y, overconf_probs)
        temp = fit_temperature_scaling(overconf_probs, y, source_split="validation")
        calibrated = apply_temperature_scaling(overconf_probs, temp)
        after = compute_calibration_metrics(y, calibrated)

        self.assertGreater(temp, 1.5)
        self.assertLess(after["nll_soft_bce"], before["nll_soft_bce"])
        self.assertLess(after["micro_ece"], before["micro_ece"])

    def test_shrunk_thresholds_and_nested_cv_work_for_arbitrary_k(self) -> None:
        rng = np.random.default_rng(99)
        logits = rng.normal(-1.0, 1.2, size=(300, 11))
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.random(probs.shape) < probs).astype(np.int8)

        fit_res = fit_shrunk_thresholds(probs, y, source_split="validation", kappa=50.0)
        self.assertEqual(fit_res.thresholds.shape, (11,))
        self.assertTrue(np.all((fit_res.thresholds >= 0.15) & (fit_res.thresholds <= 0.85)))

        best_kappa, scores = select_shrinkage_kappa_cv(
            probs, y, source_split="validation", candidate_kappas=(0.0, 25.0, 100.0), num_folds=3
        )
        self.assertIn(best_kappa, (0.0, 25.0, 100.0))
        self.assertEqual(len(scores), 3)

    def test_paired_bootstrap_and_holm_adjustment(self) -> None:
        rng = np.random.default_rng(7)
        y = (rng.random((100, 5)) > 0.7).astype(np.int8)
        base = (rng.random((100, 5)) > 0.5).astype(np.int8)
        treat = y.copy()
        res = paired_bootstrap_test(
            y,
            base,
            treat,
            lambda yt, yp: compute_semantic_f1(yt, yp, np.eye(5))["macro_semantic_f1"],
            iterations=200,
            seed=42,
        )
        self.assertGreater(res["point_delta"], 0.0)
        self.assertLess(res["p_raw"], 0.05)

        adj = holm_bonferroni_adjust([0.01, 0.04, 0.20, 0.50])
        self.assertAlmostEqual(adj[0], 0.04)
        self.assertAlmostEqual(adj[1], 0.12)
        self.assertAlmostEqual(adj[2], 0.40)
        self.assertAlmostEqual(adj[3], 0.50)

    def test_canonical_vigoemotions_signed_graph_sanity(self) -> None:
        train_path = REPO_ROOT / "data" / "vigoemotions" / "train.csv"
        if not train_path.exists():
            self.skipTest("Canonical ViGoEmotions train.csv not present")
        train_split = load_split(train_path, "train")
        graphs = build_signed_label_graphs(
            train_split.targets, VIGO_LABELS, source_split="train"
        )
        idx = {name: i for i, name in enumerate(VIGO_LABELS)}
        self.assertEqual(graphs.num_train_samples, 16531)
        # Neutral should have zero positive edges and full soft exclusion in a_neg.
        self.assertEqual(graphs.a_pos[idx["neutral"]].sum(), 0.0)
        self.assertGreater(graphs.a_neg[idx["neutral"]].sum(), 0.0)
        self.assertGreater(graphs.metadata["pos_nonzero_edges"], 0)
        self.assertGreater(graphs.metadata["neg_nonzero_edges"], 0)

    def test_mve_analyzer_end_to_end_on_synthetic_seed_folders(self) -> None:
        import tempfile
        from scripts.q2_analyze_mve import analyze_mve_directory

        rng = np.random.default_rng(77)
        k = len(SEMEVAL2018_LABELS)
        vt = (rng.random((60, k)) > 0.72).astype(np.int8)
        tt = (rng.random((60, k)) > 0.72).astype(np.int8)
        for col in range(k):
            vt[col, col] = 1
            tt[col, col] = 1

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for prefix, signal in (("base_run", 0.15), ("treat_run", 0.75)):
                for seed in (42, 1):
                    d = root / f"{prefix}_s{seed}"
                    d.mkdir(parents=True)
                    vp = np.clip(vt * signal + rng.random((60, k)) * (1.0 - signal), 0.01, 0.99)
                    tp = np.clip(tt * signal + rng.random((60, k)) * (1.0 - signal), 0.01, 0.99)
                    np.save(d / "val_probs.npy", vp.astype(np.float32))
                    np.save(d / "test_probs.npy", tp.astype(np.float32))
                    np.save(d / "val_targets.npy", vt)
                    np.save(d / "test_targets.npy", tt)

            report = analyze_mve_directory(
                [root],
                dataset="semeval2018",
                baseline_prefix="base_run",
                iterations=100,
                seed=42,
            )
            self.assertIn("base_run", report["groups"])
            self.assertIn("treat_run", report["groups"])
            self.assertEqual(len(report["paired_contrasts"]), 3)
            for row in report["paired_contrasts"]:
                self.assertGreater(row["point_delta"], 0.0)
                self.assertIn("p_holm", row)


if __name__ == "__main__":
    unittest.main()
