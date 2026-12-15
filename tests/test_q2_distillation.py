"""Unit tests for CHeD-Emo: multi-label OOF folds, teacher fusion, and distillation loss."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from scripts.q2_train_ched_student import train_ched_student
from src.q2.datasets import Q2DatasetBundle, Q2SplitData
from src.q2.distillation import (
    CHeDDistillationLoss,
    build_inner_train_val_split,
    build_multilabel_folds,
    fit_oof_convex_teacher_weights,
    fuse_calibrated_teacher_probs,
    prior_align_oof_probabilities,
)
from src.q2.taxonomy import SEMEVAL2018_LABELS


class _TinyBackbone(nn.Module):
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
        return SimpleNamespace(last_hidden_state=torch.tanh(self.proj(self.embed(input_ids))))


class _DummyTok:
    def __call__(self, text: str, *, truncation: bool = True, max_length: int = 16, padding: str = "max_length", return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        toks = [1 + (ord(c) % 100) for c in str(text)[:max_length]] or [1]
        attn = [1] * len(toks)
        while len(toks) < max_length:
            toks.append(0)
            attn.append(0)
        return {
            "input_ids": torch.tensor([toks], dtype=torch.long),
            "attention_mask": torch.tensor([attn], dtype=torch.long),
        }


class TestCHeDDistillation(unittest.TestCase):
    def test_multilabel_folds_balanced_and_disjoint(self) -> None:
        rng = np.random.default_rng(42)
        y = (rng.random((250, 11)) > 0.85).astype(np.int8)
        # Rare class with exactly 10 positives -> should get ~2 per fold in 5-fold.
        y[:, 0] = 0
        y[:10, 0] = 1
        folds = build_multilabel_folds(y, num_folds=5, seed=42)
        self.assertEqual(folds.shape, (250,))
        self.assertEqual(set(folds.tolist()), {0, 1, 2, 3, 4})
        for f in range(5):
            self.assertEqual(int(y[folds == f, 0].sum()), 2)

        non_f0 = np.flatnonzero(folds != 0)
        it, iv = build_inner_train_val_split(non_f0, y, val_fraction=0.10, seed=7)
        self.assertEqual(len(set(it.tolist()) & set(iv.tolist())), 0)
        self.assertEqual(len(it) + len(iv), len(non_f0))

    def test_ched_loss_proper_scoring_minimizer_and_gradients(self) -> None:
        rng = np.random.default_rng(1)
        train_y = (rng.random((60, 11)) > 0.75).astype(np.int8)
        for c in range(11):
            train_y[c, c] = 1
        loss_fn = CHeDDistillationLoss(train_y, alpha=1.0, distill_temperature=1.5, rdrop_alpha=0.1)

        soft_q = torch.tensor(rng.uniform(0.05, 0.95, size=(12, 11)), dtype=torch.float32)
        hard_y = (soft_q > 0.5).float()
        opt_logits = torch.log(soft_q / (1.0 - soft_q)).detach().requires_grad_(True)
        bad_logits = torch.zeros_like(opt_logits, requires_grad=True)

        l_opt = loss_fn(opt_logits, hard_y, soft_q)["soft_loss"]
        l_bad = loss_fn(bad_logits, hard_y, soft_q)["soft_loss"]
        self.assertLess(float(l_opt.item()), float(l_bad.item()))

        l_tot = loss_fn(bad_logits, hard_y, soft_q, logits_b=bad_logits * 0.9)["loss"]
        l_tot.backward()
        self.assertTrue(torch.isfinite(bad_logits.grad).all().item())

        fused = fuse_calibrated_teacher_probs([soft_q.numpy(), soft_q.numpy()], [0.8, 1.5], [0.5, 0.5])
        self.assertEqual(fused.shape, (12, 11))
        self.assertTrue(np.all((fused > 0.0) & (fused < 1.0)))

    def test_oof_convex_teacher_weights_simplex_leakage_and_optimality(self) -> None:
        rng = np.random.default_rng(7)
        y = (rng.random((200, 6)) > 0.7).astype(np.int8)
        good_t = np.clip(y * 0.85 + (1 - y) * 0.12 + rng.normal(0, 0.03, y.shape), 0.02, 0.98)
        noisy_t = np.clip(rng.uniform(0.2, 0.8, size=y.shape), 0.02, 0.98)

        with self.assertRaises(ValueError):
            fit_oof_convex_teacher_weights(y, [good_t, noisy_t], source_split="test")

        w_opt, diag = fit_oof_convex_teacher_weights(y, [good_t, noisy_t], source_split="oof", task_type="multi_label")
        self.assertAlmostEqual(float(w_opt.sum()), 1.0, places=6)
        self.assertGreater(float(w_opt[0]), 0.90)
        self.assertLessEqual(diag["optimal_weight_oof_nll"], diag["equal_weight_oof_nll"] + 1e-9)
        self.assertLessEqual(diag["optimal_weight_oof_nll"], diag["best_single_teacher_oof_nll"] + 1e-9)

        # Single-label softmax case.
        y_sl = np.zeros((150, 5), dtype=np.int8)
        y_sl[np.arange(150), rng.integers(0, 5, size=150)] = 1
        t1 = y_sl * 0.75 + (1 - y_sl) * (0.25 / 4.0)
        t2 = np.full_like(t1, 0.2)
        w_sl, d_sl = fit_oof_convex_teacher_weights(y_sl, [t1, t2], source_split="oof", task_type="single_label")
        self.assertAlmostEqual(float(w_sl.sum()), 1.0, places=6)
        self.assertGreater(float(w_sl[0]), 0.95)
        self.assertLess(d_sl["optimal_weight_oof_nll"], d_sl["equal_weight_oof_nll"])

        # Prior-alignment removes synthetic WBCE logit shift strictly on OOF.
        shifted_z = np.log(good_t / (1.0 - good_t)) + 2.5
        shifted_p = 1.0 / (1.0 + np.exp(-shifted_z))
        with self.assertRaises(ValueError):
            prior_align_oof_probabilities(y, shifted_p, source_split="validation")
        aligned_oof, [aligned_hold] = prior_align_oof_probabilities(
            y, shifted_p, [shifted_p], source_split="oof", task_type="multi_label"
        )
        raw_nll = float(-np.mean(y * np.log(np.clip(shifted_p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(shifted_p, 1e-6, 1 - 1e-6))))
        cal_nll = float(-np.mean(y * np.log(np.clip(aligned_oof, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(aligned_oof, 1e-6, 1 - 1e-6))))
        self.assertLess(cal_nll, raw_nll)
        self.assertEqual(aligned_hold.shape, shifted_p.shape)

    def test_end_to_end_cpu_ched_student_smoke(self) -> None:
        rng = np.random.default_rng(99)
        k = len(SEMEVAL2018_LABELS)

        def _mk(name: str, n: int) -> Q2SplitData:
            y = (rng.random((n, k)) > 0.72).astype(np.int8)
            for c in range(k):
                y[c % n, c] = 1
            txts = tuple(f"text {name} {i}" for i in range(n))
            ids = tuple(f"{name}_{i}" for i in range(n))
            return Q2SplitData(name, ids, txts, txts, y)

        bundle = Q2DatasetBundle("ched_smoke", "multi_label", SEMEVAL2018_LABELS, None, _mk("train", 36), _mk("validation", 24), _mk("test", 24), {})
        soft_train = np.clip(bundle.train.targets * 0.8 + 0.1, 0.05, 0.95).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "student"
            res = train_ched_student(
                bundle,
                _DummyTok(),
                soft_train,
                output_dir=out_dir,
                model_name="tiny",
                backbone=_TinyBackbone(hidden_size=32),
                alpha=0.5,
                distill_temperature=1.5,
                max_length=16,
                batch_size=12,
                eval_batch_size=12,
                epochs=2,
                num_workers=0,
                use_fp16=False,
                seed=42,
            )
            self.assertTrue((out_dir / "val_probs.npy").is_file())
            self.assertTrue((out_dir / "test_probs.npy").is_file())
            self.assertIn("shrunk_eb", res["evaluation"])


if __name__ == "__main__":
    unittest.main()
