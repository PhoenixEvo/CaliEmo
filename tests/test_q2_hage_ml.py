"""Unit tests and CPU end-to-end smoke test for Step 2 (HAGE-ML & unified datasets)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from scripts.q2_train_hage import train_and_evaluate
from src.q2.datasets import Q2DatasetBundle, Q2SplitData, load_vigoemotions_bundle
from src.q2.hage_ml import (
    AffectiveDistanceMultiLabelContrastiveLoss,
    HAGELossConfig,
    HAGEMLLoss,
    HAGEMLModel,
    compute_batch_affective_similarity_torch,
)
from src.q2.taxonomy import (
    SEMEVAL2018_LABELS,
    UIT_VSMEC_LABELS,
    VIGO_LABELS,
    build_randomized_signed_graphs,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
    compute_sample_affective_similarity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _TinyBackbone(nn.Module):
    """Lightweight deterministic backbone for fast CPU unit tests."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _DummyTokenizer:
    def __call__(
        self,
        text: str,
        *,
        truncation: bool = True,
        max_length: int = 16,
        padding: str = "max_length",
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        tokens = [1 + (ord(ch) % 120) for ch in str(text)[:max_length]]
        if not tokens:
            tokens = [1]
        attn = [1] * len(tokens)
        while len(tokens) < max_length:
            tokens.append(0)
            attn.append(0)
        return {
            "input_ids": torch.tensor([tokens], dtype=torch.long),
            "attention_mask": torch.tensor([attn], dtype=torch.long),
        }


class TestHAGEMLComponents(unittest.TestCase):
    def test_vectorized_torch_similarity_matches_numpy_reference(self) -> None:
        sim_h = build_taxonomy_similarity_matrix(VIGO_LABELS, scheme="hierarchical")
        rng = np.random.default_rng(17)
        targets = (rng.random((16, len(VIGO_LABELS))) > 0.88).astype(np.int8)
        # Include an intentionally empty row to test edge case parity.
        targets[0, :] = 0
        targets[1, :] = 0

        ref = compute_sample_affective_similarity(targets, sim_h)
        got = compute_batch_affective_similarity_torch(
            torch.tensor(targets, dtype=torch.float32),
            torch.tensor(sim_h, dtype=torch.float32),
        ).numpy()
        np.testing.assert_allclose(got, ref, atol=1e-6)

    def test_all_graph_modes_and_losses_have_finite_gradients(self) -> None:
        rng = np.random.default_rng(42)
        num_labels = len(SEMEVAL2018_LABELS)
        train_y = (rng.random((120, num_labels)) > 0.7).astype(np.int8)
        # Ensure every class has >= 1 positive.
        for col in range(num_labels):
            train_y[col, col] = 1

        graphs = build_signed_label_graphs(
            train_y, SEMEVAL2018_LABELS, source_split="train", neutral_label=None
        )
        sim_tax = build_taxonomy_similarity_matrix(SEMEVAL2018_LABELS, scheme="hierarchical")

        input_ids = torch.randint(1, 100, (8, 12))
        attention_mask = torch.ones((8, 12), dtype=torch.long)
        attention_mask[:, -2:] = 0
        batch_y = torch.tensor(train_y[:8], dtype=torch.float32)

        for mode in ("full", "no_neg", "no_pos", "none", "randomized"):
            g_use = build_randomized_signed_graphs(graphs, seed=7) if mode == "randomized" else graphs
            model = HAGEMLModel(
                model_name="tiny",
                num_labels=num_labels,
                a_pos=g_use.a_pos,
                a_neg=g_use.a_neg,
                graph_mode=mode,
                use_label_attention=True,
                num_attn_heads=4,
                dropout=0.1,
                proj_dim=16,
                backbone=_TinyBackbone(hidden_size=32),
            )
            criterion = HAGEMLLoss(
                train_y,
                sim_tax,
                HAGELossConfig(primary_loss="asl_cb", ad_con_weight=0.15, rdrop_alpha=0.2),
            )
            out_a = model(input_ids=input_ids, attention_mask=attention_mask)
            out_b = model(input_ids=input_ids, attention_mask=attention_mask)
            self.assertEqual(out_a.logits.shape, (8, num_labels))
            losses = criterion(out_a, batch_y, out_b=out_b)
            self.assertTrue(torch.isfinite(losses["loss"]).item())
            losses["loss"].backward()
            grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
            self.assertTrue(len(grad_norms) > 0 and all(np.isfinite(grad_norms)))

    def test_ad_contrastive_uniform_vs_taxonomic(self) -> None:
        sim_tax = build_taxonomy_similarity_matrix(VIGO_LABELS, scheme="hierarchical")
        loss_tax = AffectiveDistanceMultiLabelContrastiveLoss(sim_tax, uniform_mode=False)
        loss_uni = AffectiveDistanceMultiLabelContrastiveLoss(sim_tax, uniform_mode=True)
        idx = {n: i for i, n in enumerate(VIGO_LABELS)}

        # Batch with anger (0), annoyance (1), joy (2), admiration (3).
        y = torch.zeros((4, len(VIGO_LABELS)))
        y[0, idx["anger"]] = 1.0
        y[1, idx["annoyance"]] = 1.0
        y[2, idx["joy"]] = 1.0
        y[3, idx["admiration"]] = 1.0
        proj = torch.randn(4, 16, requires_grad=True)

        # In uniform mode, no pair shares an exact label -> zero loss; in taxonomic mode,
        # anger<->annoyance and joy<->admiration form valid soft positives -> positive loss!
        self.assertAlmostEqual(float(loss_uni(proj, y).item()), 0.0, places=6)
        val_tax = loss_tax(proj, y)
        self.assertGreater(float(val_tax.item()), 0.0)
        val_tax.backward()
        self.assertTrue(torch.isfinite(proj.grad).all().item())

    def test_vigoemotions_loader_refuses_extended_path(self) -> None:
        with self.assertRaises(ValueError):
            load_vigoemotions_bundle(
                REPO_ROOT / "data" / "vigoemotions_extended",
                REPO_ROOT / "docs",
            )

    def test_end_to_end_cpu_train_and_export_multilabel_and_singlelabel(self) -> None:
        rng = np.random.default_rng(123)
        tokenizer = _DummyTokenizer()

        # 1. Multi-label synthetic smoke test (11 classes, SemEval-2018 taxonomy)
        k_ml = len(SEMEVAL2018_LABELS)
        def _mk_ml_split(name: str, n: int) -> Q2SplitData:
            y = (rng.random((n, k_ml)) > 0.72).astype(np.int8)
            for col in range(k_ml):
                y[col % n, col] = 1
            texts = tuple(f"tweet sample {name} {i} happy sad" for i in range(n))
            ids = tuple(f"{name}_{i}" for i in range(n))
            return Q2SplitData(name, ids, texts, texts, y)

        ml_bundle = Q2DatasetBundle(
            name="semeval2018_smoke",
            task_type="multi_label",
            label_names=SEMEVAL2018_LABELS,
            neutral_label=None,
            train=_mk_ml_split("train", 48),
            validation=_mk_ml_split("validation", 30),
            test=_mk_ml_split("test", 30),
            metadata={},
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ml_run"
            res = train_and_evaluate(
                ml_bundle,
                tokenizer,
                output_dir=out_dir,
                model_name="tiny",
                backbone=_TinyBackbone(hidden_size=32),
                graph_mode="full",
                primary_loss="wbce",
                ad_con_weight=0.1,
                max_length=16,
                batch_size=16,
                eval_batch_size=16,
                epochs=2,
                num_workers=0,
                seed=42,
            )
            self.assertTrue((out_dir / "val_probs.npy").is_file())
            self.assertTrue((out_dir / "test_probs.npy").is_file())
            self.assertTrue((out_dir / "metrics.json").is_file())
            loaded = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertIn("shrunk_eb", loaded["evaluation"])
            self.assertIn("calibration", loaded["evaluation"])
            self.assertEqual(res["best_epoch"], loaded["best_epoch"])

        # 2. Single-label synthetic smoke test (7 classes, UIT-VSMEC taxonomy)
        k_sl = len(UIT_VSMEC_LABELS)
        def _mk_sl_split(name: str, n: int) -> Q2SplitData:
            y = np.zeros((n, k_sl), dtype=np.int8)
            for i in range(n):
                y[i, i % k_sl] = 1
            texts = tuple(f"facebook comment {name} {i}" for i in range(n))
            ids = tuple(f"{name}_{i}" for i in range(n))
            return Q2SplitData(name, ids, texts, texts, y)

        sl_bundle = Q2DatasetBundle(
            name="uit_vsmec_smoke",
            task_type="single_label",
            label_names=UIT_VSMEC_LABELS,
            neutral_label="other",
            train=_mk_sl_split("train", 35),
            validation=_mk_sl_split("validation", 21),
            test=_mk_sl_split("test", 21),
            metadata={},
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sl_run"
            res_sl = train_and_evaluate(
                sl_bundle,
                tokenizer,
                output_dir=out_dir,
                model_name="tiny",
                backbone=_TinyBackbone(hidden_size=32),
                graph_mode="full",
                primary_loss="ce",
                ad_con_weight=0.05,
                max_length=16,
                batch_size=16,
                eval_batch_size=16,
                epochs=2,
                num_workers=0,
                seed=42,
            )
            self.assertEqual(res_sl["evaluation"]["task_type"], "single_label")
            self.assertIn("test_weighted_f1", res_sl["evaluation"])


if __name__ == "__main__":
    unittest.main()
