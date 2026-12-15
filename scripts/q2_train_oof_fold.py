"""Leakage-free single-fold OOF teacher trainer (CafeBERT encoder or Qwen2.5-7B LoRA LLM).

Strict zero-leakage protocol:
- Partitions ONLY the official ``train`` split into ``num_folds`` stratified folds.
- For fold ``f``, carves a 10% internal validation slice from ``train[fold != f]`` for
  early stopping AND fold temperature calibration T^(f).
- NEVER touches official ``val.csv`` or ``test.csv`` during training, checkpoint selection,
  or OOF temperature fitting!
- Exports pure out-of-fold raw & calibrated probabilities on ``train[fold == f]``, PLUS
  predictions on official ``val`` and ``test`` (for the full K-fold teacher benchmark).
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
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.q2_train_hage import set_global_seed
from scripts.q2_train_llm_lora import LoRAMultiLabelLLM, predict_llm
from src.core.model import masked_mean_pool
from src.q2.datasets import Q2SplitData, Q2TextDataset, load_q2_dataset
from src.q2.distillation import build_inner_train_val_split, build_multilabel_folds
from src.q2.evaluation import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    compute_exact_metrics,
    fit_temperature_scaling,
)
from src.q2.hage_ml import compute_wbce_pos_weight


class _MeanPooledEncoderClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.2) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=config)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(int(config.hidden_size), num_labels))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = masked_mean_pool(out.last_hidden_state, attention_mask)
        return self.head(pooled)


def _slice_split(split: Q2SplitData, indices: np.ndarray, name: str) -> Q2SplitData:
    idx_list = indices.tolist()
    return Q2SplitData(
        split_name=name,
        ids=tuple(split.ids[i] for i in idx_list),
        raw_texts=tuple(split.raw_texts[i] for i in idx_list),
        model_texts=tuple(split.model_texts[i] for i in idx_list),
        targets=split.targets[indices],
    )


@torch.no_grad()
def _predict_encoder(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    task_type: str = "multi_label",
    use_fp16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_fp16 and device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits.float(), dim=-1) if task_type == "single_label" else torch.sigmoid(logits.float())
        probs_list.append(probs.cpu().numpy())
        targets_list.append(batch["targets"].numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0).astype(np.int8)


def main() -> None:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

    parser = argparse.ArgumentParser(description="Train one strictly leakage-free OOF teacher fold.")
    parser.add_argument("--teacher-type", required=True, choices=["encoder", "llm_lora"])
    parser.add_argument("--dataset", default="vigoemotions", choices=["vigoemotions", "goemotions", "semeval2018", "uit_vsmec"])
    parser.add_argument("--data-dir", default="data/vigoemotions")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--text-policy", default="preserve_emoji", choices=["preserve_emoji", "emoji_to_text", "raw"])
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--fold-idx", type=int, required=True)
    parser.add_argument("--fold-seed", type=int, default=42)
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    seed = args.train_seed if args.train_seed is not None else (args.fold_seed + args.fold_idx * 17)
    set_global_seed(seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = load_q2_dataset(
        args.dataset,
        data_dir=args.data_dir,
        docs_dir=args.docs_dir,
        text_policy=args.text_policy,
    )
    fold_ids = build_multilabel_folds(bundle.train.targets, num_folds=args.num_folds, seed=args.fold_seed)
    oof_indices = np.flatnonzero(fold_ids == args.fold_idx)
    non_oof_indices = np.flatnonzero(fold_ids != args.fold_idx)
    inner_train_idx, inner_val_idx = build_inner_train_val_split(
        non_oof_indices, bundle.train.targets, val_fraction=0.10, seed=args.fold_seed + args.fold_idx
    )

    inner_train_split = _slice_split(bundle.train, inner_train_idx, "inner_train")
    inner_val_split = _slice_split(bundle.train, inner_val_idx, "inner_val")
    oof_split = _slice_split(bundle.train, oof_indices, "oof_holdout")

    is_llm = args.teacher_type == "llm_lora"
    if is_llm:
        from peft import LoraConfig, get_peft_model

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        base_llm = AutoModel.from_pretrained(args.model_name, torch_dtype=dtype)
        base_llm.config.use_cache = False
        if hasattr(base_llm, "gradient_checkpointing_enable"):
            base_llm.gradient_checkpointing_enable()
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_backbone = get_peft_model(base_llm, lora_cfg)
        model: nn.Module = LoRAMultiLabelLLM(
            peft_backbone, int(base_llm.config.hidden_size), len(bundle.label_names), pooling="mean", dropout=0.1
        ).to(device)
    else:
        use_fast = not any(k in args.model_name.lower() for k in ("visobert", "cafebert"))
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=use_fast)
        model = _MeanPooledEncoderClassifier(args.model_name, len(bundle.label_names), dropout=0.2).to(device)

    train_loader = DataLoader(Q2TextDataset(inner_train_split, tokenizer, max_length=args.max_length), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    inner_val_loader = DataLoader(Q2TextDataset(inner_val_split, tokenizer, max_length=args.max_length), batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    oof_loader = DataLoader(Q2TextDataset(oof_split, tokenizer, max_length=args.max_length), batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(Q2TextDataset(bundle.validation, tokenizer, max_length=args.max_length), batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(Q2TextDataset(bundle.test, tokenizer, max_length=args.max_length), batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    if bundle.task_type == "single_label":
        criterion: nn.Module = nn.CrossEntropyLoss().to(device)
    else:
        pos_w = torch.tensor(compute_wbce_pos_weight(inner_train_split.targets), dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    steps_per_ep = max((len(train_loader) + args.grad_accum - 1) // args.grad_accum, 1)
    total_steps = steps_per_ep * args.epochs
    if is_llm:
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=(not is_llm) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if is_llm else torch.float16

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        n_b = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
            if bundle.task_type == "single_label":
                loss = criterion(logits.float(), targets.argmax(dim=-1).long())
            else:
                loss = criterion(logits.float(), targets.float())

            if is_llm:
                (loss / args.grad_accum).backward()
            else:
                scaler.scale(loss / args.grad_accum).backward()

            running += float(loss.detach().cpu())
            n_b += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                if is_llm:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                else:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        if is_llm:
            iv_probs, iv_targets = predict_llm(model, inner_val_loader, device, task_type=bundle.task_type)
        else:
            iv_probs, iv_targets = _predict_encoder(model, inner_val_loader, device, task_type=bundle.task_type)
        iv_m, _, _ = compute_exact_metrics(iv_targets, iv_probs, 0.5)
        # Select checkpoint by threshold-free macro_ap on internal val (best for soft distillation!).
        score = float(iv_m["macro_ap"])
        print(
            f"[OOF {args.teacher_type} f{args.fold_idx}/{args.num_folds} ep{epoch:02d}] "
            f"loss={running / max(n_b, 1):.4f} inner_val_mAP={score:.4f} inner_val_mf1@0.5={iv_m['macro_f1']:.4f}"
        )
        if score > best_score or best_state is None:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            if is_llm:
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if "lora_" in k or k.startswith("classifier.")
                }
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping fold {args.fold_idx} at epoch {epoch}")
                break

    assert best_state is not None
    model.load_state_dict(best_state, strict=(not is_llm))

    pred_fn = (
        (lambda ldr: predict_llm(model, ldr, device, task_type=bundle.task_type))
        if is_llm
        else (lambda ldr: _predict_encoder(model, ldr, device, task_type=bundle.task_type))
    )
    iv_probs, iv_targets = pred_fn(inner_val_loader)
    oof_probs, oof_targets = pred_fn(oof_loader)
    val_probs, val_targets = pred_fn(val_loader)
    test_probs, test_targets = pred_fn(test_loader)

    # Fit fold temperature strictly on internal validation slice (zero val.csv or oof leakage!).
    fold_temp = fit_temperature_scaling(
        iv_probs, iv_targets, source_split="validation", task_type=bundle.task_type
    )
    oof_probs_cal = apply_temperature_scaling(oof_probs, fold_temp, task_type=bundle.task_type)
    oof_m, _, _ = compute_exact_metrics(oof_targets, oof_probs, 0.5)
    oof_cal_raw = compute_calibration_metrics(oof_targets, oof_probs)
    oof_cal_scaled = compute_calibration_metrics(oof_targets, oof_probs_cal)

    np.save(out_dir / "oof_indices.npy", oof_indices.astype(np.int64))
    np.save(out_dir / "oof_probs_raw.npy", oof_probs.astype(np.float32))
    np.save(out_dir / "oof_probs_cal.npy", oof_probs_cal.astype(np.float32))
    np.save(out_dir / "val_probs_raw.npy", val_probs.astype(np.float32))
    np.save(
        out_dir / "val_probs_cal.npy",
        apply_temperature_scaling(val_probs, fold_temp, task_type=bundle.task_type).astype(np.float32),
    )
    np.save(out_dir / "test_probs_raw.npy", test_probs.astype(np.float32))
    np.save(
        out_dir / "test_probs_cal.npy",
        apply_temperature_scaling(test_probs, fold_temp, task_type=bundle.task_type).astype(np.float32),
    )
    np.save(out_dir / "val_targets.npy", val_targets.astype(np.int8))
    np.save(out_dir / "test_targets.npy", test_targets.astype(np.int8))

    meta = {
        "teacher_type": args.teacher_type,
        "model_name": args.model_name,
        "dataset": args.dataset,
        "num_folds": args.num_folds,
        "fold_idx": args.fold_idx,
        "fold_seed": args.fold_seed,
        "train_seed": seed,
        "best_epoch": best_epoch,
        "inner_val_best_map": round(best_score, 6),
        "fitted_inner_temperature": round(float(fold_temp), 6),
        "oof_rows": int(len(oof_indices)),
        "oof_macro_ap": round(float(oof_m["macro_ap"]), 6),
        "oof_macro_f1_0_5": round(float(oof_m["macro_f1"]), 6),
        "oof_nll_raw": round(float(oof_cal_raw["nll_soft_bce"]), 6),
        "oof_nll_cal": round(float(oof_cal_scaled["nll_soft_bce"]), 6),
        "oof_ece_raw": round(float(oof_cal_raw["macro_ece"]), 6),
        "oof_ece_cal": round(float(oof_cal_scaled["macro_ece"]), 6),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "fold_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("DONE OOF fold:", json.dumps(meta))


if __name__ == "__main__":
    main()
