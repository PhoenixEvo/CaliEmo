"""Unified Q2 training & evaluation runner for HAGE-ML (Kaggle T4x2, Modal A100, and CPU).

Supports all four public Q2 benchmarks (vigoemotions, goemotions, semeval2018, uit_vsmec),
all HAGE-ML ablation modes, automatic multi-GPU DataParallel on Kaggle T4x2, AMP fp16/bf16,
and full Q2 evaluation (Exact F1, Weak-K F1, mAP, Semantic F1, ECE, Temperature Scaling,
and nested-CV Empirical-Bayes Shrunk Thresholding).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.q2.datasets import Q2DatasetBundle, Q2TextDataset, load_q2_dataset
from src.q2.evaluation import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    compute_exact_metrics,
    compute_semantic_f1,
    fit_greedy_thresholds,
    fit_shrunk_thresholds,
    fit_temperature_scaling,
    select_shrinkage_kappa_cv,
)
from src.q2.hage_ml import HAGELossConfig, HAGEMLLoss, HAGEMLModel, HAGEOutput
from src.q2.taxonomy import (
    build_randomized_signed_graphs,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _TupleForwardWrapper(nn.Module):
    """Wraps HAGEMLModel so nn.DataParallel cleanly gathers plain tensor tuples on T4x2."""

    def __init__(self, model: HAGEMLModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits, out.pooled_text, out.contrastive_proj, out.label_states


def _unwrap_output(raw: tuple[torch.Tensor, ...]) -> HAGEOutput:
    return HAGEOutput(
        logits=raw[0],
        pooled_text=raw[1],
        contrastive_proj=raw[2],
        label_states=raw[3],
    )


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    task_type: str = "multi_label",
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            raw = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = raw[0] if isinstance(raw, tuple) else raw.logits
        if task_type == "single_label":
            probs = torch.softmax(logits.float(), dim=-1)
        else:
            probs = torch.sigmoid(logits.float())
        probs_list.append(probs.cpu().numpy())
        targets_list.append(batch["targets"].numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0).astype(np.int8)


def _evaluate_predictions(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    test_probs: np.ndarray,
    test_targets: np.ndarray,
    *,
    label_names: tuple[str, ...],
    task_type: str,
    seed: int,
) -> dict[str, Any]:
    sim_hier = build_taxonomy_similarity_matrix(label_names, scheme="hierarchical")
    sim_plut = build_taxonomy_similarity_matrix(label_names, scheme="plutchik")
    weak_k = min(8, len(label_names))

    if task_type == "single_label":
        val_preds = np.zeros_like(val_targets)
        val_preds[np.arange(len(val_targets)), val_probs.argmax(axis=1)] = 1
        test_preds = np.zeros_like(test_targets)
        test_preds[np.arange(len(test_targets)), test_probs.argmax(axis=1)] = 1

        # Evaluate via argmax one-hot predictions using exact & semantic F1.
        val_exact, _, _ = compute_exact_metrics(val_targets, val_preds.astype(np.float64), 0.5, label_names=label_names, weak_k=weak_k)
        test_exact, _, _ = compute_exact_metrics(test_targets, test_preds.astype(np.float64), 0.5, label_names=label_names, weak_k=weak_k)
        # Recompute mAP on continuous probabilities.
        test_cont, _, _ = compute_exact_metrics(test_targets, test_probs, 0.5, label_names=label_names, weak_k=weak_k)
        test_exact["macro_ap"] = test_cont["macro_ap"]
        test_exact["micro_ap"] = test_cont["micro_ap"]
        sem_h = compute_semantic_f1(test_targets, test_preds, sim_hier)
        sem_p = compute_semantic_f1(test_targets, test_preds, sim_plut)
        cal_raw = compute_calibration_metrics(test_targets, test_probs)
        return {
            "task_type": task_type,
            "val_macro_f1": float(val_exact["macro_f1"]),
            "test_macro_f1": float(test_exact["macro_f1"]),
            "test_weighted_f1": float(test_exact["weighted_f1"]),
            "test_micro_f1": float(test_exact["micro_f1"]),
            "test_macro_ap": float(test_exact["macro_ap"]),
            "test_sem_f1_hier": float(sem_h["macro_semantic_f1"]),
            "test_sem_f1_plut": float(sem_p["macro_semantic_f1"]),
            "calibration_raw": cal_raw,
        }

    # Multi-label protocol: fixed-0.5, greedy val-tuned, and nested-CV EB shrunk thresholds.
    test_fixed, _, _ = compute_exact_metrics(test_targets, test_probs, 0.5, label_names=label_names, weak_k=weak_k)
    greedy_tau = fit_greedy_thresholds(val_probs, val_targets, source_split="validation")
    val_greedy, _, _ = compute_exact_metrics(val_targets, val_probs, greedy_tau, label_names=label_names, weak_k=weak_k)
    test_greedy, _, test_preds_greedy = compute_exact_metrics(
        test_targets, test_probs, greedy_tau, label_names=label_names, weak_k=weak_k
    )

    best_kappa, cv_scores = select_shrinkage_kappa_cv(
        val_probs, val_targets, source_split="validation", num_folds=5, seed=seed
    )
    shrunk_fit = fit_shrunk_thresholds(
        val_probs, val_targets, source_split="validation", kappa=best_kappa, smoothing_eps=1.0
    )
    val_shrunk, _, _ = compute_exact_metrics(
        val_targets, val_probs, shrunk_fit.thresholds, label_names=label_names, weak_k=weak_k
    )
    test_shrunk, _, test_preds_shrunk = compute_exact_metrics(
        test_targets, test_probs, shrunk_fit.thresholds, label_names=label_names, weak_k=weak_k
    )

    sem_h_greedy = compute_semantic_f1(test_targets, test_preds_greedy, sim_hier)
    sem_p_greedy = compute_semantic_f1(test_targets, test_preds_greedy, sim_plut)
    sem_h_shrunk = compute_semantic_f1(test_targets, test_preds_shrunk, sim_hier)
    sem_p_shrunk = compute_semantic_f1(test_targets, test_preds_shrunk, sim_plut)

    cal_raw = compute_calibration_metrics(test_targets, test_probs)
    temp = fit_temperature_scaling(val_probs, val_targets, source_split="validation")
    cal_scaled = compute_calibration_metrics(
        test_targets, apply_temperature_scaling(test_probs, temp)
    )

    return {
        "task_type": task_type,
        "test_fixed_0_5": {
            "macro_f1": float(test_fixed["macro_f1"]),
            "micro_f1": float(test_fixed["micro_f1"]),
            "macro_ap": float(test_fixed["macro_ap"]),
        },
        "greedy": {
            "val_macro_f1": float(val_greedy["macro_f1"]),
            "test_macro_f1": float(test_greedy["macro_f1"]),
            "val_minus_test_gap": float(val_greedy["macro_f1"] - test_greedy["macro_f1"]),
            "test_micro_f1": float(test_greedy["micro_f1"]),
            "test_weak_k_f1": float(test_greedy["weak_k_f1"]),
            "test_macro_ap": float(test_greedy["macro_ap"]),
            "test_sem_f1_hier": float(sem_h_greedy["macro_semantic_f1"]),
            "test_sem_f1_plut": float(sem_p_greedy["macro_semantic_f1"]),
            "test_zero_sim_fp_rate": float(sem_h_greedy["zero_similarity_fp_rate"]),
            "thresholds": [round(float(x), 4) for x in greedy_tau],
        },
        "shrunk_eb": {
            "selected_kappa": float(best_kappa),
            "global_prior_tau": float(shrunk_fit.global_prior),
            "val_macro_f1": float(val_shrunk["macro_f1"]),
            "test_macro_f1": float(test_shrunk["macro_f1"]),
            "val_minus_test_gap": float(val_shrunk["macro_f1"] - test_shrunk["macro_f1"]),
            "test_micro_f1": float(test_shrunk["micro_f1"]),
            "test_weak_k_f1": float(test_shrunk["weak_k_f1"]),
            "test_sem_f1_hier": float(sem_h_shrunk["macro_semantic_f1"]),
            "test_sem_f1_plut": float(sem_p_shrunk["macro_semantic_f1"]),
            "test_zero_sim_fp_rate": float(sem_h_shrunk["zero_similarity_fp_rate"]),
            "thresholds": [round(float(x), 4) for x in shrunk_fit.thresholds],
            "cv_scores": {str(k): float(v) for k, v in cv_scores.items()},
        },
        "calibration": {
            "raw": cal_raw,
            "fitted_temperature": float(temp),
            "scaled": cal_scaled,
        },
    }


def train_and_evaluate(
    bundle: Q2DatasetBundle,
    tokenizer: Any,
    *,
    output_dir: Path,
    model_name: str = "uitnlp/visobert",
    revision: str | None = None,
    backbone: nn.Module | None = None,
    graph_mode: str = "full",
    use_label_attention: bool = True,
    primary_loss: str = "wbce",
    ad_con_weight: float = 0.10,
    ad_con_temperature: float = 0.10,
    ad_con_uniform_mode: bool = False,
    rdrop_alpha: float = 0.0,
    pos_threshold: float = 0.08,
    neg_pmi_threshold: float = -1.0,
    dropout: float = 0.2,
    max_length: int = 160,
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
    """Train one HAGE-ML seed cleanly and export canonical Q2 probabilities & metrics."""
    set_global_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0

    # Strictly estimate dual-signed graphs from TRAIN split only.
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

    # External decoupled taxonomy similarity for AD-Contrastive loss.
    sim_tax = build_taxonomy_similarity_matrix(bundle.label_names, scheme="hierarchical")

    base_model = HAGEMLModel(
        model_name=model_name,
        num_labels=len(bundle.label_names),
        a_pos=signed_graphs.a_pos,
        a_neg=signed_graphs.a_neg,
        graph_mode=graph_mode,
        use_label_attention=use_label_attention,
        dropout=dropout,
        backbone=backbone,
        revision=revision,
    ).to(device)

    wrapped: nn.Module = _TupleForwardWrapper(base_model)
    if n_gpus > 1:
        wrapped = nn.DataParallel(wrapped)

    loss_cfg = HAGELossConfig(
        primary_loss="ce" if bundle.task_type == "single_label" else primary_loss,
        task_type=bundle.task_type,
        ad_con_weight=ad_con_weight,
        ad_con_temperature=ad_con_temperature,
        ad_con_uniform_mode=ad_con_uniform_mode,
        rdrop_alpha=rdrop_alpha,
    )
    criterion = HAGEMLLoss(bundle.train.targets, sim_tax, loss_cfg).to(device)

    train_ds = Q2TextDataset(bundle.train, tokenizer, max_length=max_length)
    val_ds = Q2TextDataset(bundle.validation, tokenizer, max_length=max_length)
    test_ds = Q2TextDataset(bundle.test, tokenizer, max_length=max_length)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    # Separate learning rate for newly initialized label-graph/attention heads vs pretrained encoder.
    encoder_params = []
    head_params = []
    for name, param in base_model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("text_encoder."):
            encoder_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": learning_rate},
            {"params": head_params, "lr": learning_rate * head_lr_multiplier},
        ],
        weight_decay=weight_decay,
    )
    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16 and device.type == "cuda")

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        wrapped.train()
        running_loss = 0.0
        running_cls = 0.0
        running_con = 0.0
        steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_fp16 and device.type == "cuda"):
                out_a = _unwrap_output(wrapped(input_ids=input_ids, attention_mask=attention_mask))
                out_b = (
                    _unwrap_output(wrapped(input_ids=input_ids, attention_mask=attention_mask))
                    if rdrop_alpha > 0.0
                    else None
                )
                losses = criterion(out_a, targets, out_b=out_b)
                loss = losses["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.detach().cpu())
            running_cls += float(losses["cls_loss"].detach().cpu())
            running_con += float(losses["ad_con_loss"].detach().cpu())
            steps += 1

        val_probs, val_targets = predict_probabilities(
            wrapped, val_loader, device, task_type=bundle.task_type, use_amp=use_fp16
        )
        if bundle.task_type == "single_label":
            val_preds = np.zeros_like(val_targets)
            val_preds[np.arange(len(val_targets)), val_probs.argmax(axis=1)] = 1
            val_exact, _, _ = compute_exact_metrics(val_targets, val_preds.astype(np.float64), 0.5)
            val_score = float(val_exact["macro_f1"])
        else:
            val_exact, _, _ = compute_exact_metrics(val_targets, val_probs, 0.5)
            # Use threshold-free Macro mAP + fixed-0.5 MF1 check: track val_macro_f1_0.5 for
            # parity with AMI 2027 (or val_macro_ap when fixed-0.5 is zero in early epochs).
            val_score = float(val_exact["macro_f1"])

        epoch_rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(steps, 1), 6),
            "train_cls_loss": round(running_cls / max(steps, 1), 6),
            "train_ad_con_loss": round(running_con / max(steps, 1), 6),
            "val_macro_f1_0_5": round(val_score, 6),
            "val_macro_ap": round(float(val_exact["macro_ap"]), 6),
        }
        history.append(epoch_rec)

        improved = val_score > best_score
        if improved or best_state is None:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        else:
            no_improve += 1

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] loss={epoch_rec['train_loss']:.4f} "
            f"cls={epoch_rec['train_cls_loss']:.4f} con={epoch_rec['train_ad_con_loss']:.4f} "
            f"val_mf1@0.5={val_score:.4f} val_mAP={epoch_rec['val_macro_ap']:.4f} "
            f"best_ep={best_epoch}"
        )
        if no_improve >= early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={early_stopping_patience})")
            break

    assert best_state is not None
    base_model.load_state_dict(best_state)
    if save_checkpoint:
        torch.save(best_state, output_dir / "best_model.pt")

    val_probs, val_targets = predict_probabilities(
        wrapped, val_loader, device, task_type=bundle.task_type, use_amp=use_fp16
    )
    test_probs, test_targets = predict_probabilities(
        wrapped, test_loader, device, task_type=bundle.task_type, use_amp=use_fp16
    )

    np.save(output_dir / "val_probs.npy", val_probs.astype(np.float32))
    np.save(output_dir / "val_targets.npy", val_targets.astype(np.int8))
    np.save(output_dir / "test_probs.npy", test_probs.astype(np.float32))
    np.save(output_dir / "test_targets.npy", test_targets.astype(np.int8))

    eval_summary = _evaluate_predictions(
        val_probs,
        val_targets,
        test_probs,
        test_targets,
        label_names=bundle.label_names,
        task_type=bundle.task_type,
        seed=seed,
    )
    elapsed = time.time() - start_time
    result = {
        "dataset": bundle.name,
        "model_name": model_name,
        "graph_mode": graph_mode,
        "use_label_attention": use_label_attention,
        "primary_loss": loss_cfg.primary_loss,
        "ad_con_weight": ad_con_weight,
        "ad_con_uniform_mode": ad_con_uniform_mode,
        "rdrop_alpha": rdrop_alpha,
        "seed": seed,
        "device": str(device),
        "n_gpus": n_gpus,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(elapsed, 2),
        "signed_graph_metadata": signed_graphs.metadata,
        "history": history,
        "evaluation": eval_summary,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate HAGE-ML on Q2 benchmarks.")
    parser.add_argument("--dataset", default="vigoemotions", choices=["vigoemotions", "goemotions", "semeval2018", "uit_vsmec"])
    parser.add_argument("--data-dir", default="data/vigoemotions")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--text-policy", default="preserve_emoji", choices=["preserve_emoji", "emoji_to_text", "raw"])
    parser.add_argument("--model-name", default="uitnlp/visobert")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--use-fast-tokenizer", action="store_true")
    parser.add_argument("--graph-mode", default="full", choices=["full", "no_neg", "no_pos", "none", "randomized"])
    parser.add_argument("--no-label-attention", action="store_true")
    parser.add_argument("--primary-loss", default="wbce", choices=["wbce", "bce", "asl_cb", "ce"])
    parser.add_argument("--ad-con-weight", type=float, default=0.10)
    parser.add_argument("--ad-con-temperature", type=float, default=0.10)
    parser.add_argument("--ad-con-uniform", action="store_true")
    parser.add_argument("--rdrop-alpha", type=float, default=0.0)
    parser.add_argument("--pos-threshold", type=float, default=0.08)
    parser.add_argument("--neg-pmi-threshold", type=float, default=-1.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--head-lr-multiplier", type=float, default=2.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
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
    tok_kwargs: dict[str, Any] = {"use_fast": bool(args.use_fast_tokenizer)}
    if args.revision:
        tok_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tok_kwargs)

    result = train_and_evaluate(
        bundle,
        tokenizer,
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        revision=args.revision,
        graph_mode=args.graph_mode,
        use_label_attention=not args.no_label_attention,
        primary_loss=args.primary_loss,
        ad_con_weight=args.ad_con_weight,
        ad_con_temperature=args.ad_con_temperature,
        ad_con_uniform_mode=args.ad_con_uniform,
        rdrop_alpha=args.rdrop_alpha,
        pos_threshold=args.pos_threshold,
        neg_pmi_threshold=args.neg_pmi_threshold,
        dropout=args.dropout,
        max_length=args.max_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        head_lr_multiplier=args.head_lr_multiplier,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        early_stopping_patience=args.patience,
        seed=args.seed,
        use_fp16=args.fp16,
        num_workers=args.num_workers,
        save_checkpoint=args.save_checkpoint,
    )
    print(json.dumps(result["evaluation"], indent=2))


if __name__ == "__main__":
    main()
