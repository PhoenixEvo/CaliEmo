"""Unified Q2 training & evaluation runner for PRAGMO-HAGE (Kaggle T4x2, Modal A100, CPU).

Automatically builds/loads a compact Zero-OOV Visual-Lexical symbol cache (Twemoji PNG +
frozen CLIP/SigLIP + CLDR/Vietnamese glosses), trains PRAGMO-HAGE with presence-masked
congruence-incongruity gating and dual-signed label graphs, and evaluates:
1. Full-test Exact F1, Weak-K F1, mAP, Semantic F1 (Hierarchical & Plutchik), ECE, Temp Scaling,
   Greedy vs. Nested-CV Empirical-Bayes Shrunk Thresholding.
2. Symbol-present vs. symbol-absent AND Unicode-emoji-present vs. absent subgroup metrics
   (using frozen full-validation thresholds, zero test-subset tuning).
3. Automatic test-time Random-Emoji Disconfirming Control on the best checkpoint (zero extra
   training cost) to prove semantic reliance vs. head capacity.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.q2_train_hage import _evaluate_predictions, set_global_seed
from src.q2.datasets import Q2DatasetBundle, Q2SplitData, load_q2_dataset
from src.q2.emoji_cache import (
    SymbolEmbeddingLookup,
    build_clip_visual_lexical_cache,
    extract_affective_symbols,
)
from src.q2.evaluation import (
    binarize_probabilities,
    compute_exact_metrics,
    compute_semantic_f1,
)
from src.q2.hage_ml import HAGELossConfig
from src.q2.pragmo_hage import PRAGMOHAGELoss, PRAGMOHAGEModel, PRAGMOHAGEOutput
from src.q2.taxonomy import (
    build_randomized_signed_graphs,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
)


class Q2SymbolTextDataset(Dataset):
    """Dataset returning tokenized text + pre-extracted Zero-OOV symbol tensors."""

    def __init__(
        self,
        split: Q2SplitData,
        tokenizer: Any,
        symbol_lookup: SymbolEmbeddingLookup,
        *,
        max_length: int = 160,
        max_symbols: int = 8,
    ) -> None:
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.max_symbols = int(max_symbols)

        # Precompute symbol tensors once per split so DataLoader stays fast on GPU.
        n = len(split.raw_texts)
        self.symbol_embs = np.zeros((n, max_symbols, symbol_lookup.dim), dtype=np.float32)
        self.symbol_masks = np.zeros((n, max_symbols), dtype=np.float32)
        self.symbol_presence = np.zeros((n,), dtype=np.float32)
        self.unicode_presence = np.zeros((n,), dtype=np.float32)

        for idx, raw in enumerate(split.raw_texts):
            embs, mask, pres = symbol_lookup.encode_text_symbols(raw, max_symbols=max_symbols)
            self.symbol_embs[idx] = embs
            self.symbol_masks[idx] = mask
            self.symbol_presence[idx] = pres
            if pres > 0.5:
                u_syms = extract_affective_symbols(raw, include_emoticons=False)
                if u_syms:
                    self.unicode_presence[idx] = 1.0

    def __len__(self) -> int:
        return len(self.split.model_texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        encoded = self.tokenizer(
            self.split.model_texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "symbol_embs": torch.from_numpy(self.symbol_embs[idx]),
            "symbol_mask": torch.from_numpy(self.symbol_masks[idx]),
            "symbol_presence": torch.tensor(self.symbol_presence[idx], dtype=torch.float32),
            "targets": torch.tensor(self.split.targets[idx], dtype=torch.float32),
        }


class _PRAGMOTupleWrapper(nn.Module):
    """Wraps PRAGMOHAGEModel for clean DataParallel scatter/gather on Kaggle T4x2."""

    def __init__(self, model: PRAGMOHAGEModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        symbol_embs: torch.Tensor,
        symbol_mask: torch.Tensor,
        symbol_presence: torch.Tensor,
        compute_counterfactual: bool = False,
        random_emoji_control: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            symbol_embs=symbol_embs,
            symbol_mask=symbol_mask,
            symbol_presence=symbol_presence,
            compute_counterfactual=compute_counterfactual,
            random_emoji_control=random_emoji_control,
        )
        stripped = out.stripped_logits if out.stripped_logits is not None else out.logits
        return (
            out.logits,
            out.pooled_text,
            out.fused_repr,
            out.contrastive_proj,
            out.label_states,
            out.gate_mean,
            stripped,
        )


def _unwrap_pragmo(raw: tuple[torch.Tensor, ...], has_cf: bool) -> PRAGMOHAGEOutput:
    return PRAGMOHAGEOutput(
        logits=raw[0],
        pooled_text=raw[1],
        fused_repr=raw[2],
        contrastive_proj=raw[3],
        label_states=raw[4],
        gate_mean=raw[5],
        stripped_logits=raw[6] if has_cf else None,
    )


@torch.no_grad()
def predict_pragmo(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    task_type: str = "multi_label",
    use_amp: bool = False,
    random_emoji_control: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    gates_list: list[np.ndarray] = []
    for batch in loader:
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            raw = model(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                symbol_embs=batch["symbol_embs"].to(device, non_blocking=True),
                symbol_mask=batch["symbol_mask"].to(device, non_blocking=True),
                symbol_presence=batch["symbol_presence"].to(device, non_blocking=True),
                compute_counterfactual=False,
                random_emoji_control=random_emoji_control,
            )
            logits = raw[0] if isinstance(raw, tuple) else raw.logits
            gate_mean = raw[5] if isinstance(raw, tuple) else raw.gate_mean
        probs = torch.softmax(logits.float(), dim=-1) if task_type == "single_label" else torch.sigmoid(logits.float())
        probs_list.append(probs.cpu().numpy())
        targets_list.append(batch["targets"].numpy())
        gates_list.append(gate_mean.float().cpu().numpy())
    return (
        np.concatenate(probs_list, axis=0),
        np.concatenate(targets_list, axis=0).astype(np.int8),
        np.concatenate(gates_list, axis=0),
    )


def _evaluate_subgroup(
    targets: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    thresholds: np.ndarray | float,
    label_names: tuple[str, ...],
    task_type: str,
) -> dict[str, Any]:
    idx = np.flatnonzero(mask > 0.5)
    if len(idx) == 0:
        return {"count": 0}
    sub_y = targets[idx]
    sub_p = probs[idx]
    sim_h = build_taxonomy_similarity_matrix(label_names, scheme="hierarchical")
    if task_type == "single_label":
        preds = np.zeros_like(sub_y)
        preds[np.arange(len(sub_y)), sub_p.argmax(axis=1)] = 1
        exact, _, _ = compute_exact_metrics(sub_y, preds.astype(np.float64), 0.5, label_names=label_names)
    else:
        exact, _, preds = compute_exact_metrics(sub_y, sub_p, thresholds, label_names=label_names)
    sem = compute_semantic_f1(sub_y, preds, sim_h)
    return {
        "count": int(len(idx)),
        "macro_f1": float(exact["macro_f1"]),
        "micro_f1": float(exact["micro_f1"]),
        "macro_ap": float(exact["macro_ap"]),
        "macro_semantic_f1": float(sem["macro_semantic_f1"]),
        "zero_sim_fp_rate": float(sem["zero_similarity_fp_rate"]),
    }


def train_and_evaluate_pragmo(
    bundle: Q2DatasetBundle,
    tokenizer: Any,
    symbol_lookup: SymbolEmbeddingLookup,
    *,
    output_dir: Path,
    model_name: str = "uitnlp/visobert",
    revision: str | None = None,
    backbone: nn.Module | None = None,
    fusion_mode: str = "full",
    graph_mode: str = "full",
    use_label_attention: bool = True,
    primary_loss: str = "wbce",
    ad_con_weight: float = 0.10,
    ad_con_uniform_mode: bool = False,
    cf_weight: float = 0.05,
    cf_margin: float = 0.25,
    rdrop_alpha: float = 0.0,
    pos_threshold: float = 0.08,
    neg_pmi_threshold: float = -1.0,
    dropout: float = 0.2,
    max_length: int = 160,
    max_symbols: int = 8,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    learning_rate: float = 5e-5,
    head_lr_multiplier: float = 2.0,
    weight_decay: float = 0.01,
    epochs: int = 12,
    warmup_ratio: float = 0.10,
    early_stopping_patience: int = 3,
    grad_clip: float = 1.0,
    seed: int = 42,
    use_fp16: bool = False,
    num_workers: int = 2,
    save_checkpoint: bool = False,
) -> dict[str, Any]:
    set_global_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0

    signed_graphs = build_signed_label_graphs(
        bundle.train.targets,
        bundle.label_names,
        source_split="train",
        pos_threshold=pos_threshold,
        neg_pmi_threshold=neg_pmi_threshold,
        neutral_label=bundle.neutral_label,
    )
    if graph_mode == "randomized":
        signed_graphs = build_randomized_signed_graphs(signed_graphs, seed=seed)

    sim_tax = build_taxonomy_similarity_matrix(bundle.label_names, scheme="hierarchical")

    base_model = PRAGMOHAGEModel(
        model_name=model_name,
        num_labels=len(bundle.label_names),
        a_pos=signed_graphs.a_pos,
        a_neg=signed_graphs.a_neg,
        symbol_dim=symbol_lookup.dim,
        fusion_mode=fusion_mode,
        graph_mode=graph_mode,
        use_label_attention=use_label_attention,
        dropout=dropout,
        backbone=backbone,
        revision=revision,
    ).to(device)

    wrapped: nn.Module = _PRAGMOTupleWrapper(base_model)
    if n_gpus > 1:
        wrapped = nn.DataParallel(wrapped)

    loss_cfg = HAGELossConfig(
        primary_loss="ce" if bundle.task_type == "single_label" else primary_loss,
        task_type=bundle.task_type,
        ad_con_weight=ad_con_weight,
        ad_con_uniform_mode=ad_con_uniform_mode,
        rdrop_alpha=rdrop_alpha,
    )
    criterion = PRAGMOHAGELoss(
        bundle.train.targets,
        sim_tax,
        loss_cfg,
        cf_weight=cf_weight if fusion_mode != "off" else 0.0,
        cf_margin=cf_margin,
    ).to(device)

    train_ds = Q2SymbolTextDataset(bundle.train, tokenizer, symbol_lookup, max_length=max_length, max_symbols=max_symbols)
    val_ds = Q2SymbolTextDataset(bundle.validation, tokenizer, symbol_lookup, max_length=max_length, max_symbols=max_symbols)
    test_ds = Q2SymbolTextDataset(bundle.test, tokenizer, symbol_lookup, max_length=max_length, max_symbols=max_symbols)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)

    encoder_params = [p for n, p in base_model.named_parameters() if p.requires_grad and n.startswith("text_encoder.")]
    head_params = [p for n, p in base_model.named_parameters() if p.requires_grad and not n.startswith("text_encoder.")]

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": learning_rate},
            {"params": head_params, "lr": learning_rate * head_lr_multiplier},
        ],
        weight_decay=weight_decay,
    )
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16 and device.type == "cuda")

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    start_time = time.time()
    use_cf = cf_weight > 0.0 and fusion_mode != "off"

    for epoch in range(1, epochs + 1):
        wrapped.train()
        running_loss = 0.0
        running_cf = 0.0
        steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            symbol_embs = batch["symbol_embs"].to(device, non_blocking=True)
            symbol_mask = batch["symbol_mask"].to(device, non_blocking=True)
            symbol_presence = batch["symbol_presence"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_fp16 and device.type == "cuda"):
                out_a = _unwrap_pragmo(
                    wrapped(
                        input_ids,
                        attention_mask,
                        symbol_embs,
                        symbol_mask,
                        symbol_presence,
                        use_cf,
                        False,
                    ),
                    has_cf=use_cf,
                )
                out_b = (
                    _unwrap_pragmo(
                        wrapped(
                            input_ids,
                            attention_mask,
                            symbol_embs,
                            symbol_mask,
                            symbol_presence,
                            False,
                            False,
                        ),
                        has_cf=False,
                    )
                    if rdrop_alpha > 0.0
                    else None
                )
                losses = criterion(out_a, targets, symbol_presence, out_b=out_b)
                loss = losses["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.detach().cpu())
            running_cf += float(losses["cf_loss"].detach().cpu())
            steps += 1

        val_probs, val_targets, _ = predict_pragmo(
            wrapped, val_loader, device, task_type=bundle.task_type, use_amp=use_fp16
        )
        if bundle.task_type == "single_label":
            val_preds = np.zeros_like(val_targets)
            val_preds[np.arange(len(val_targets)), val_probs.argmax(axis=1)] = 1
            val_exact, _, _ = compute_exact_metrics(val_targets, val_preds.astype(np.float64), 0.5)
        else:
            val_exact, _, _ = compute_exact_metrics(val_targets, val_probs, 0.5)
        val_score = float(val_exact["macro_f1"])

        rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(steps, 1), 6),
            "train_cf_loss": round(running_cf / max(steps, 1), 6),
            "val_macro_f1_0_5": round(val_score, 6),
            "val_macro_ap": round(float(val_exact["macro_ap"]), 6),
        }
        history.append(rec)
        if val_score > best_score or best_state is None:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        else:
            no_improve += 1

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] loss={rec['train_loss']:.4f} cf={rec['train_cf_loss']:.4f} "
            f"val_mf1@0.5={val_score:.4f} val_mAP={rec['val_macro_ap']:.4f} best_ep={best_epoch}"
        )
        if no_improve >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch}")
            break

    assert best_state is not None
    base_model.load_state_dict(best_state)
    if save_checkpoint:
        torch.save(best_state, output_dir / "best_model.pt")

    val_probs, val_targets, _ = predict_pragmo(wrapped, val_loader, device, task_type=bundle.task_type, use_amp=use_fp16)
    test_probs, test_targets, test_gates = predict_pragmo(
        wrapped, test_loader, device, task_type=bundle.task_type, use_amp=use_fp16
    )

    np.save(output_dir / "val_probs.npy", val_probs.astype(np.float32))
    np.save(output_dir / "val_targets.npy", val_targets.astype(np.int8))
    np.save(output_dir / "test_probs.npy", test_probs.astype(np.float32))
    np.save(output_dir / "test_targets.npy", test_targets.astype(np.int8))
    np.save(output_dir / "test_gate_means.npy", test_gates.astype(np.float32))

    eval_summary = _evaluate_predictions(
        val_probs,
        val_targets,
        test_probs,
        test_targets,
        label_names=bundle.label_names,
        task_type=bundle.task_type,
        seed=seed,
    )

    # Subgroup evaluations using frozen full-validation thresholds (no test subset tuning).
    frozen_tau: np.ndarray | float = (
        np.asarray(eval_summary["shrunk_eb"]["thresholds"], dtype=np.float64)
        if bundle.task_type == "multi_label"
        else 0.5
    )
    subgroups = {
        "any_symbol_present": _evaluate_subgroup(
            test_targets, test_probs, test_ds.symbol_presence, frozen_tau, bundle.label_names, bundle.task_type
        ),
        "any_symbol_absent": _evaluate_subgroup(
            test_targets, test_probs, 1.0 - test_ds.symbol_presence, frozen_tau, bundle.label_names, bundle.task_type
        ),
        "unicode_emoji_present": _evaluate_subgroup(
            test_targets, test_probs, test_ds.unicode_presence, frozen_tau, bundle.label_names, bundle.task_type
        ),
        "unicode_emoji_absent": _evaluate_subgroup(
            test_targets, test_probs, 1.0 - test_ds.unicode_presence, frozen_tau, bundle.label_names, bundle.task_type
        ),
    }

    # Automatic Disconfirming Test: Random-Emoji Control at test time (no extra training).
    random_control_summary: dict[str, Any] = {}
    if fusion_mode != "off":
        set_global_seed(seed + 1000)
        rand_probs, _, _ = predict_pragmo(
            wrapped,
            test_loader,
            device,
            task_type=bundle.task_type,
            use_amp=use_fp16,
            random_emoji_control=True,
        )
        np.save(output_dir / "test_probs_random_emoji_control.npy", rand_probs.astype(np.float32))
        random_control_summary = {
            "full_test": _evaluate_subgroup(
                test_targets, rand_probs, np.ones_like(test_ds.symbol_presence), frozen_tau, bundle.label_names, bundle.task_type
            ),
            "any_symbol_present": _evaluate_subgroup(
                test_targets, rand_probs, test_ds.symbol_presence, frozen_tau, bundle.label_names, bundle.task_type
            ),
            "any_symbol_absent": _evaluate_subgroup(
                test_targets, rand_probs, 1.0 - test_ds.symbol_presence, frozen_tau, bundle.label_names, bundle.task_type
            ),
        }

    present_mask = test_ds.symbol_presence > 0.5
    absent_mask = ~present_mask
    gate_stats = {
        "mean_gate_symbol_present": float(test_gates[present_mask].mean()) if present_mask.any() else 0.0,
        "mean_gate_symbol_absent": float(test_gates[absent_mask].mean()) if absent_mask.any() else 0.0,
        "max_abs_gate_symbol_absent": float(np.abs(test_gates[absent_mask]).max()) if absent_mask.any() else 0.0,
    }

    result = {
        "dataset": bundle.name,
        "model_name": model_name,
        "fusion_mode": fusion_mode,
        "graph_mode": graph_mode,
        "use_label_attention": use_label_attention,
        "primary_loss": loss_cfg.primary_loss,
        "ad_con_weight": ad_con_weight,
        "cf_weight": cf_weight,
        "rdrop_alpha": rdrop_alpha,
        "seed": seed,
        "device": str(device),
        "n_gpus": n_gpus,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "gate_stats": gate_stats,
        "evaluation": eval_summary,
        "subgroups": subgroups,
        "random_emoji_disconfirming_control": random_control_summary,
        "history": history,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate unified PRAGMO-HAGE.")
    parser.add_argument("--dataset", default="vigoemotions", choices=["vigoemotions", "goemotions", "semeval2018", "uit_vsmec"])
    parser.add_argument("--data-dir", default="data/vigoemotions")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--text-policy", default="preserve_emoji", choices=["preserve_emoji", "emoji_to_text", "raw"])
    parser.add_argument("--symbol-cache-dir", default=None, help="Existing Zero-OOV symbol cache dir; built on the fly if absent.")
    parser.add_argument("--clip-model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--no-fetch-pngs", action="store_true")
    parser.add_argument("--model-name", default="uitnlp/visobert")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--use-fast-tokenizer", action="store_true")
    parser.add_argument("--fusion-mode", default="full", choices=["full", "no_mask", "concat_only", "off"])
    parser.add_argument("--graph-mode", default="full", choices=["full", "no_neg", "no_pos", "none", "randomized"])
    parser.add_argument("--no-label-attention", action="store_true")
    parser.add_argument("--primary-loss", default="wbce", choices=["wbce", "bce", "asl_cb", "ce"])
    parser.add_argument("--ad-con-weight", type=float, default=0.10)
    parser.add_argument("--ad-con-uniform", action="store_true")
    parser.add_argument("--cf-weight", type=float, default=0.05)
    parser.add_argument("--cf-margin", type=float, default=0.25)
    parser.add_argument("--rdrop-alpha", type=float, default=0.0)
    parser.add_argument("--neg-pmi-threshold", type=float, default=-1.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--max-symbols", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--head-lr-multiplier", type=float, default=2.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    args = parse_args()
    bundle = load_q2_dataset(
        args.dataset,
        data_dir=args.data_dir,
        docs_dir=args.docs_dir,
        text_policy=args.text_policy,
    )

    cache_path = Path(args.symbol_cache_dir) if args.symbol_cache_dir else (Path(args.output_dir) / "_symbol_cache")
    if (cache_path / "symbol_vocab.json").is_file() and (cache_path / "symbol_embeddings.npz").is_file():
        lookup = SymbolEmbeddingLookup.load(cache_path)
    else:
        all_raw = list(bundle.train.raw_texts) + list(bundle.validation.raw_texts) + list(bundle.test.raw_texts)
        unique_syms = sorted(
            {
                sym.canonical_unicode
                for txt in all_raw
                for sym in extract_affective_symbols(txt, include_emoticons=True)
            }
        )
        lookup, cache_stats = build_clip_visual_lexical_cache(
            unique_syms,
            docs_dir=args.docs_dir,
            clip_model_name=args.clip_model_name,
            fetch_visual_pngs=not args.no_fetch_pngs,
        )
        lookup.save(cache_path, extra_metadata=cache_stats)
        print("Built Zero-OOV symbol cache:", json.dumps(cache_stats))

    tok_kwargs: dict[str, Any] = {"use_fast": bool(args.use_fast_tokenizer)}
    if args.revision:
        tok_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tok_kwargs)

    result = train_and_evaluate_pragmo(
        bundle,
        tokenizer,
        lookup,
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        revision=args.revision,
        fusion_mode=args.fusion_mode,
        graph_mode=args.graph_mode,
        use_label_attention=not args.no_label_attention,
        primary_loss=args.primary_loss,
        ad_con_weight=args.ad_con_weight,
        ad_con_uniform_mode=args.ad_con_uniform,
        cf_weight=args.cf_weight,
        cf_margin=args.cf_margin,
        rdrop_alpha=args.rdrop_alpha,
        neg_pmi_threshold=args.neg_pmi_threshold,
        dropout=args.dropout,
        max_length=args.max_length,
        max_symbols=args.max_symbols,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        head_lr_multiplier=args.head_lr_multiplier,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        seed=args.seed,
        use_fp16=args.fp16,
        num_workers=args.num_workers,
        save_checkpoint=args.save_checkpoint,
    )
    print(json.dumps({"evaluation": result["evaluation"], "subgroups": result["subgroups"], "gate_stats": result["gate_stats"]}, indent=2))


if __name__ == "__main__":
    main()
