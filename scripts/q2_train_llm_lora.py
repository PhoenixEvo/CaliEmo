"""Lightweight LoRA multi-label classifier trainer for 7B-9B LLMs on A100 (bf16).

Designed for clean diagnostic and full benchmark runs (e.g., Qwen/Qwen2.5-7B-Instruct,
meta-llama/Llama-3.1-8B-Instruct, google/gemma-2-9b-it) exporting the exact same
canonical ``val_probs.npy``, ``test_probs.npy``, and ``metrics.json`` format as
``scripts/q2_train_hage.py`` for direct paired bootstrap comparison.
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
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.q2_train_hage import _evaluate_predictions, set_global_seed
from src.q2.datasets import Q2TextDataset, load_q2_dataset
from src.q2.evaluation import compute_exact_metrics
from src.q2.hage_ml import compute_wbce_pos_weight


class LoRAMultiLabelLLM(nn.Module):
    """Causal LLM backbone + LoRA adapters + masked mean/last pooling + linear multi-label head."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_labels: int,
        *,
        pooling: str = "mean",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state  # (B, L, H)
        if self.pooling == "last":
            lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
            batch_idx = torch.arange(hidden.size(0), device=hidden.device)
            pooled = hidden[batch_idx, lengths]
        else:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(self.dropout(pooled.float()))


@torch.no_grad()
def predict_llm(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    task_type: str = "multi_label",
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits.float(), dim=-1) if task_type == "single_label" else torch.sigmoid(logits.float())
        probs_list.append(probs.cpu().numpy())
        targets_list.append(batch["targets"].numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0).astype(np.int8)


def main() -> None:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

    parser = argparse.ArgumentParser(description="Fine-tune LoRA multi-label LLM classifier on Q2 benchmarks.")
    parser.add_argument("--dataset", default="vigoemotions", choices=["vigoemotions", "goemotions", "semeval2018", "uit_vsmec"])
    parser.add_argument("--data-dir", default="data/vigoemotions")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--text-policy", default="raw", choices=["preserve_emoji", "emoji_to_text", "raw"])
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--pooling", default="mean", choices=["mean", "last"])
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model

    set_global_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = load_q2_dataset(
        args.dataset,
        data_dir=args.data_dir,
        docs_dir=args.docs_dir,
        text_policy=args.text_policy,
    )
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
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_backbone = get_peft_model(base_llm, lora_cfg)
    peft_backbone.print_trainable_parameters()

    hidden_size = int(base_llm.config.hidden_size)
    model = LoRAMultiLabelLLM(
        peft_backbone,
        hidden_size=hidden_size,
        num_labels=len(bundle.label_names),
        pooling=args.pooling,
        dropout=0.1,
    ).to(device)

    if bundle.task_type == "single_label":
        criterion: nn.Module = nn.CrossEntropyLoss().to(device)
    else:
        pos_w = torch.tensor(compute_wbce_pos_weight(bundle.train.targets), dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    train_ds = Q2TextDataset(bundle.train, tokenizer, max_length=args.max_length)
    val_ds = Q2TextDataset(bundle.validation, tokenizer, max_length=args.max_length)
    test_ds = Q2TextDataset(bundle.test, tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = max((len(train_loader) + args.grad_accum - 1) // args.grad_accum, 1)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_head_and_lora: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
            if bundle.task_type == "single_label":
                loss = criterion(logits.float(), targets.argmax(dim=-1).long())
            else:
                loss = criterion(logits.float(), targets.float())

            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach().cpu())
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_probs, val_targets = predict_llm(model, val_loader, device, task_type=bundle.task_type)
        if bundle.task_type == "single_label":
            vp = np.zeros_like(val_targets)
            vp[np.arange(len(val_targets)), val_probs.argmax(axis=1)] = 1
            val_exact, _, _ = compute_exact_metrics(val_targets, vp.astype(np.float64), 0.5)
        else:
            val_exact, _, _ = compute_exact_metrics(val_targets, val_probs, 0.5)
        val_score = float(val_exact["macro_f1"])

        rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n_batches, 1), 6),
            "val_macro_f1_0_5": round(val_score, 6),
            "val_macro_ap": round(float(val_exact["macro_ap"]), 6),
        }
        history.append(rec)
        print(
            f"[LLM Epoch {epoch:02d}/{args.epochs:02d}] loss={rec['train_loss']:.4f} "
            f"val_mf1@0.5={val_score:.4f} val_mAP={rec['val_macro_ap']:.4f}"
        )
        if val_score > best_score or best_head_and_lora is None:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            best_head_and_lora = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if "lora_" in k or k.startswith("classifier.")
            }
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    assert best_head_and_lora is not None
    model.load_state_dict(best_head_and_lora, strict=False)

    val_probs, val_targets = predict_llm(model, val_loader, device, task_type=bundle.task_type)
    test_probs, test_targets = predict_llm(model, test_loader, device, task_type=bundle.task_type)

    np.save(out_dir / "val_probs.npy", val_probs.astype(np.float32))
    np.save(out_dir / "val_targets.npy", val_targets.astype(np.int8))
    np.save(out_dir / "test_probs.npy", test_probs.astype(np.float32))
    np.save(out_dir / "test_targets.npy", test_targets.astype(np.int8))

    eval_summary = _evaluate_predictions(
        val_probs,
        val_targets,
        test_probs,
        test_targets,
        label_names=bundle.label_names,
        task_type=bundle.task_type,
        seed=args.seed,
    )
    result = {
        "dataset": bundle.name,
        "model_name": args.model_name,
        "pooling": args.pooling,
        "lora_r": args.lora_r,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(time.time() - t0, 2),
        "history": history,
        "evaluation": eval_summary,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(eval_summary, indent=2))


if __name__ == "__main__":
    main()
