"""Unit tests for Step 3: Zero-OOV emoji/emoticon extraction and PRAGMO-HAGE model."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.core.data_audit import load_split
from src.q2.emoji_cache import (
    SymbolEmbeddingLookup,
    audit_symbol_coverage,
    extract_affective_symbols,
    symbol_to_gloss,
    unicode_to_twemoji_code,
)
from src.q2.hage_ml import HAGELossConfig
from src.q2.pragmo_hage import PRAGMOHAGELoss, PRAGMOHAGEModel
from src.q2.taxonomy import (
    SEMEVAL2018_LABELS,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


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


class TestEmojiCacheZeroOOV(unittest.TestCase):
    def test_extracts_unicode_and_vietnamese_emoticons_without_url_false_positives(self) -> None:
        sample = "Hom nay vui qua :)) nhung 12:30 di lam https://example.com/a:b \U0001F602 \U0001F643 T_T"
        syms = extract_affective_symbols(sample, include_emoticons=True)
        raw_tokens = [s.raw_token for s in syms]
        self.assertIn(":))", raw_tokens)
        self.assertIn("\U0001F602", raw_tokens)
        self.assertIn("\U0001F643", raw_tokens)
        self.assertIn("T_T", raw_tokens)
        # Ensure timestamps and URL slashes are NOT misclassified as emoticons.
        self.assertEqual(len(syms), 4)

        for sym in syms:
            gloss = symbol_to_gloss(sym.canonical_unicode)
            self.assertTrue(len(gloss.strip()) > 0)

        self.assertEqual(unicode_to_twemoji_code("\U0001F602"), "1f602")
        self.assertEqual(unicode_to_twemoji_code("\U00002764\U0000FE0F", strip_fe0f=True), "2764")

    def test_lookup_save_load_and_unseen_symbol_zero_oov_fallback(self) -> None:
        vocab = {"\U0001F602": 0, "\U0001F62D": 1}
        embs = np.array([[1.0, 0.0, 0.5, 0.2], [0.0, 1.0, -0.5, 0.8]], dtype=np.float32)
        lookup = SymbolEmbeddingLookup(vocab, embs)

        with tempfile.TemporaryDirectory() as tmp:
            lookup.save(tmp, extra_metadata={"source": "unit_test"})
            reloaded = SymbolEmbeddingLookup.load(tmp)

        # Emoji-absent text -> presence = 0.0 and all-zero mask.
        e0, m0, p0 = reloaded.encode_text_symbols("plain vietnamese text without symbols", max_symbols=4)
        self.assertEqual(p0, 0.0)
        self.assertEqual(float(m0.sum()), 0.0)
        np.testing.assert_allclose(e0, 0.0)

        # Unseen Unicode emoji -> fallback_vec (strictly non-zero, zero-OOV guarantee).
        e1, m1, p1 = reloaded.encode_text_symbols("modern emoji \U0001FAE0", max_symbols=4)
        self.assertEqual(p1, 1.0)
        self.assertEqual(float(m1[0]), 1.0)
        self.assertGreater(float(np.linalg.norm(e1[0])), 0.0)

    def test_canonical_vigoemotions_test_zero_oov_audit(self) -> None:
        test_path = REPO_ROOT / "data" / "vigoemotions" / "test.csv"
        if not test_path.exists():
            self.skipTest("Canonical ViGoEmotions test.csv not present")
        split = load_split(test_path, "test")
        audit = audit_symbol_coverage(
            split.frame["text"].astype(str).tolist(),
            docs_dir=REPO_ROOT / "docs",
            include_emoticons=True,
        )
        self.assertEqual(audit["total_comments"], 2067)
        self.assertEqual(audit["comments_with_unicode_emoji"], 536)
        self.assertEqual(audit["zero_oov_gloss_coverage_pct"], 100.0)
        self.assertGreaterEqual(audit["comments_with_any_symbol"], 536)


class TestPRAGMOHAGEModel(unittest.TestCase):
    def _build_fixture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        k = len(SEMEVAL2018_LABELS)
        train_y = (rng.random((80, k)) > 0.72).astype(np.int8)
        for col in range(k):
            train_y[col, col] = 1
        graphs = build_signed_label_graphs(
            train_y, SEMEVAL2018_LABELS, source_split="train", neutral_label=None
        )
        sim_tax = build_taxonomy_similarity_matrix(SEMEVAL2018_LABELS, scheme="hierarchical")
        return train_y, graphs.a_pos, graphs.a_neg, sim_tax

    def test_exact_zero_perturbation_invariant_when_presence_is_zero(self) -> None:
        _, a_pos, a_neg, _ = self._build_fixture()
        model = PRAGMOHAGEModel(
            model_name="tiny",
            num_labels=len(SEMEVAL2018_LABELS),
            a_pos=a_pos,
            a_neg=a_neg,
            symbol_dim=16,
            fusion_mode="full",
            graph_mode="full",
            num_attn_heads=4,
            dropout=0.0,
            proj_dim=16,
            backbone=_TinyBackbone(hidden_size=32),
        )
        model.eval()
        input_ids = torch.randint(1, 100, (4, 10))
        attention_mask = torch.ones((4, 10), dtype=torch.long)

        # Rows 0 and 2 have NO emoji (presence=0); rows 1 and 3 HAVE emoji (presence=1).
        sym_embs = torch.randn(4, 4, 16)
        sym_mask = torch.tensor(
            [[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.float32
        )
        sym_pres = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            symbol_embs=sym_embs,
            symbol_mask=sym_mask,
            symbol_presence=sym_pres,
            compute_counterfactual=True,
        )
        # Hard mathematical guarantee: for m_e == 0, gate == 0 and fused_repr == pooled_text identically!
        self.assertEqual(float(out.gate_mean[0].item()), 0.0)
        self.assertEqual(float(out.gate_mean[2].item()), 0.0)
        torch.testing.assert_close(out.fused_repr[0], out.pooled_text[0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out.fused_repr[2], out.pooled_text[2], atol=0.0, rtol=0.0)
        assert out.stripped_logits is not None
        torch.testing.assert_close(out.logits[0], out.stripped_logits[0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out.logits[2], out.stripped_logits[2], atol=0.0, rtol=0.0)

        # Meanwhile, emoji-present rows (1 and 3) MUST receive non-zero gate modulation!
        self.assertGreater(float(out.gate_mean[1].item()), 0.0)
        self.assertGreater(float(out.gate_mean[3].item()), 0.0)

    def test_all_fusion_modes_counterfactual_and_random_control_gradients(self) -> None:
        train_y, a_pos, a_neg, sim_tax = self._build_fixture()
        input_ids = torch.randint(1, 100, (6, 10))
        attention_mask = torch.ones((6, 10), dtype=torch.long)
        sym_embs = torch.randn(6, 4, 16)
        sym_mask = torch.tensor(
            [
                [1, 1, 0, 0],
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 0],
                [1, 1, 1, 0],
                [0, 0, 0, 0],
            ],
            dtype=torch.float32,
        )
        sym_pres = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        batch_y = torch.tensor(train_y[:6], dtype=torch.float32)

        for mode in ("full", "no_mask", "concat_only", "off"):
            model = PRAGMOHAGEModel(
                model_name="tiny",
                num_labels=len(SEMEVAL2018_LABELS),
                a_pos=a_pos,
                a_neg=a_neg,
                symbol_dim=16,
                fusion_mode=mode,
                graph_mode="full",
                num_attn_heads=4,
                dropout=0.1,
                proj_dim=16,
                backbone=_TinyBackbone(hidden_size=32),
            )
            criterion = PRAGMOHAGELoss(
                train_y,
                sim_tax,
                HAGELossConfig(primary_loss="wbce", ad_con_weight=0.1),
                cf_weight=0.05,
                cf_margin=0.01,
            )
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                symbol_embs=sym_embs,
                symbol_mask=sym_mask,
                symbol_presence=sym_pres,
                compute_counterfactual=True,
                random_emoji_control=(mode == "full"),
            )
            losses = criterion(out, batch_y, sym_pres)
            self.assertTrue(torch.isfinite(losses["loss"]).item())
            losses["loss"].backward()
            grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
            self.assertTrue(len(grad_norms) > 0 and all(np.isfinite(grad_norms)))

    def test_end_to_end_cpu_pragmo_train_and_random_control_export(self) -> None:
        from scripts.q2_train_pragmo import train_and_evaluate_pragmo
        from src.q2.datasets import Q2DatasetBundle, Q2SplitData

        rng = np.random.default_rng(55)
        k = len(SEMEVAL2018_LABELS)

        def _mk_split(name: str, n: int) -> Q2SplitData:
            y = (rng.random((n, k)) > 0.72).astype(np.int8)
            for col in range(k):
                y[col % n, col] = 1
            texts = tuple(
                f"tweet {name} {i} :))" if i % 2 == 0 else f"plain tweet {name} {i}"
                for i in range(n)
            )
            ids = tuple(f"{name}_{i}" for i in range(n))
            return Q2SplitData(name, ids, texts, texts, y)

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

        lookup = SymbolEmbeddingLookup(
            {"\U0001F602": 0, "\U0001F62D": 1},
            rng.normal(0.0, 1.0, size=(2, 16)).astype(np.float32),
        )
        bundle = Q2DatasetBundle(
            name="pragmo_smoke",
            task_type="multi_label",
            label_names=SEMEVAL2018_LABELS,
            neutral_label=None,
            train=_mk_split("train", 36),
            validation=_mk_split("validation", 24),
            test=_mk_split("test", 24),
            metadata={},
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pragmo_run"
            res = train_and_evaluate_pragmo(
                bundle,
                _DummyTok(),
                lookup,
                output_dir=out_dir,
                model_name="tiny",
                backbone=_TinyBackbone(hidden_size=32),
                fusion_mode="full",
                graph_mode="full",
                max_length=16,
                max_symbols=4,
                batch_size=12,
                eval_batch_size=12,
                epochs=2,
                num_workers=0,
                seed=42,
            )
            self.assertEqual(res["gate_stats"]["max_abs_gate_symbol_absent"], 0.0)
            self.assertGreater(res["gate_stats"]["mean_gate_symbol_present"], 0.0)
            self.assertIn("any_symbol_present", res["subgroups"])
            self.assertIn("any_symbol_present", res["random_emoji_disconfirming_control"])
            self.assertTrue((out_dir / "test_probs_random_emoji_control.npy").is_file())


if __name__ == "__main__":
    unittest.main()
