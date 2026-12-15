"""Train compact 97M ViSoBERT (or PRAGMO-2d) student via CHeD-Emo calibrated soft distillation.

Exports canonical ``val_probs.npy``, ``test_probs.npy``, ``val_targets.npy``,
``test_targets.npy``, and ``metrics.json`` directly compatible with ``scripts/q2_analyze_mve.py``.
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
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.q2_train_hage import _evaluate_predictions, set_global_seed
from src.core.model import masked_mean_pool
from src.q2.datasets import Q2DatasetBundle, Q2SplitData, load_q2_dataset
from src.q2.distillation import CHeDDistillationLoss
from src.q2.emoji_cache import SymbolEmbeddingLookup
from src.q2.evaluation import compute_exact_metrics
from src.q2.pragmo_hage import ContextAwareEmojiEncoder, PresenceGatedIncongruityFusion


class _DistillDataset(Dataset):
    def __init__(
        self,
        split: Q2SplitData,
        tokenizer: Any,
        *,
        soft_targets: np.ndarray | None = None,
        symbol_lookup: SymbolEmbeddingLookup | None = None,
        max_length: int = 160,
        max_symbols: int = 8,
    ) -> None:
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.soft_targets = (
            soft_targets.astype(np.float32)
            if soft_targets is not None
            else split.targets.astype(np.float32)
        )
        self.use_symbols = symbol_lookup is not None
        if symbol_lookup is not None:
            n = len(split.raw_texts)
            self.sym_embs = np.zeros((n, max_symbols, symbol_lookup.dim), dtype=np.float32)
            self.sym_masks = np.zeros((n, max_symbols), dtype=np.float32)
            self.sym_pres = np.zeros((n,), dtype=np.float32)
            for i, txt in enumerate(split.raw_texts):
                e, m, p = symbol_lookup.encode_text_symbols(txt, max_symbols=max_symbols)
                self.sym_embs[i] = e
                self.sym_masks[i] = m
                self.sym_pres[i] = p

    def __len__(self) -> int:
        return len(self.split.model_texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        enc = self.tokenizer(
            self.split.model_texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item: dict[str, Any] = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "targets": torch.tensor(self.split.targets[idx], dtype=torch.float32),
            "soft_targets": torch.tensor(self.soft_targets[idx], dtype=torch.float32),
        }
        if self.use_symbols:
            item["symbol_embs"] = torch.from_numpy(self.sym_embs[idx])
            item["symbol_mask"] = torch.from_numpy(self.sym_masks[idx])
            item["symbol_presence"] = torch.tensor(self.sym_pres[idx], dtype=torch.float32)
        return item


class CHeDStudentModel(nn.Module):
    """Compact 97M encoder student with optional presence-masked Zero-OOV PRAGMO-2d branch."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        *,
        revision: str | None = None,
        dropout: float = 0.2,
        symbol_dim: int | None = None,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if backbone is not None:
            self.encoder = backbone
            hidden_size = int(getattr(backbone.config, "hidden_size"))
        else:
            kwargs: dict[str, Any] = {}
            if revision:
                kwargs["revision"] = revision
            config = AutoConfig.from_pretrained(model_name, **kwargs)
            self.encoder = AutoModel.from_pretrained(model_name, config=config, **kwargs)
            hidden_size = int(config.hidden_size)

        self.use_pragmo2d = symbol_dim is not None
        if symbol_dim is not None:
            self.emoji_encoder = ContextAwareEmojiEncoder(symbol_dim, hidden_size, dropout=dropout)
            self.fusion = PresenceGatedIncongruityFusion(hidden_size, fusion_mode="concat_only", dropout=dropout)
        else:
            self.emoji_encoder = None
            self.fusion = None

        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_labels))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        symbol_embs: torch.Tensor | None = None,
        symbol_mask: torch.Tensor | None = None,
        symbol_presence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = masked_mean_pool(out.last_hidden_state, attention_mask)
        if self.use_pragmo2d and symbol_embs is not None and symbol_mask is not None and symbol_presence is not None:
            assert self.emoji_encoder is not None and self.fusion is not None
            h_e = self.emoji_encoder(pooled, symbol_embs, symbol_mask)
            pooled, _ = self.fusion(pooled, h_e, symbol_presence)
        return self.classifier(pooled)


@torch.no_grad()
def _predict_student(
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
        kwargs: dict[str, Any] = {
            "input_ids": batch["input_ids"].to(device, non_blocking=True),
            "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        }
        if "symbol_embs" in batch:
            kwargs["symbol_embs"] = batch["symbol_embs"].to(device, non_blocking=True)
            kwargs["symbol_mask"] = batch["symbol_mask"].to(device, non_blocking=True)
            kwargs["symbol_presence"] = batch["symbol_presence"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_fp16 and device.type == "cuda"):
            logits = model(**kwargs)
        probs = torch.softmax(logits.float(), dim=-1) if task_type == "single_label" else torch.sigmoid(logits.float())
        probs_list.append(probs.cpu().numpy())
        targets_list.append(batch["targets"].numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0).astype(np.int8)


def train_ched_student(
    bundle: Q2DatasetBundle,
    tokenizer: Any,
    train_soft_targets: np.ndarray,
    *,
    output_dir: Path,
    model_name: str = "uitnlp/visobert",
    revision: str | None = None,
    backbone: nn.Module | None = None,
    symbol_lookup: SymbolEmbeddingLookup | None = None,
    alpha: float = 0.50,
    distill_temperature: float = 1.5,
    soft_pos_weight_scale: float = 0.0,
    rdrop_alpha: float = 0.0,
    dropout: float = 0.2,
    max_length: int = 160,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    epochs: int = 12,
    patience: int = 3,
    seed: int = 42,
    use_fp16: bool = True,
    num_workers: int = 2,
) -> dict[str, Any]:
    set_global_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if train_soft_targets.shape != bundle.train.targets.shape:
        raise ValueError(
            f"train_soft_targets shape {train_soft_targets.shape} != train targets {bundle.train.targets.shape}"
        )

    model = CHeDStudentModel(
        model_name=model_name,
        num_labels=len(bundle.label_names),
        revision=revision,
        dropout=dropout,
        symbol_dim=symbol_lookup.dim if symbol_lookup is not None else None,
        backbone=backbone,
    ).to(device)

    criterion = CHeDDistillationLoss(
        bundle.train.targets,
        alpha=alpha,
        distill_temperature=distill_temperature,
        use_wbce_for_hard=True,
        soft_pos_weight_scale=soft_pos_weight_scale,
        rdrop_alpha=rdrop_alpha,
        task_type=bundle.task_type,
    ).to(device)

    train_ds = _DistillDataset(bundle.train, tokenizer, soft_targets=train_soft_targets, symbol_lookup=symbol_lookup, max_length=max_length)
    val_ds = _DistillDataset(bundle.validation, tokenizer, symbol_lookup=symbol_lookup, max_length=max_length)
    test_ds = _DistillDataset(bundle.test, tokenizer, symbol_lookup=symbol_lookup, max_length=max_length)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16 and device.type == "cuda")

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        run_tot, run_h, run_s, steps = 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            kwargs: dict[str, Any] = {
                "input_ids": batch["input_ids"].to(device, non_blocking=True),
                "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
            }
            if "symbol_embs" in batch:
                kwargs["symbol_embs"] = batch["symbol_embs"].to(device, non_blocking=True)
                kwargs["symbol_mask"] = batch["symbol_mask"].to(device, non_blocking=True)
                kwargs["symbol_presence"] = batch["symbol_presence"].to(device, non_blocking=True)
            hard_y = batch["targets"].to(device, non_blocking=True)
            soft_y = batch["soft_targets"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_fp16 and device.type == "cuda"):
                logits_a = model(**kwargs)
                logits_b = model(**kwargs) if rdrop_alpha > 0.0 else None
            losses = criterion(logits_a, hard_y, soft_y, logits_b=logits_b)
            loss = losses["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            run_tot += float(loss.detach().cpu())
            run_h += float(losses["hard_loss"].detach().cpu())
            run_s += float(losses["soft_loss"].detach().cpu())
            steps += 1

        val_probs, val_targets = _predict_student(model, val_loader, device, task_type=bundle.task_type, use_fp16=use_fp16)
        if bundle.task_type == "single_label":
            vp = np.zeros_like(val_targets)
            vp[np.arange(len(val_targets)), val_probs.argmax(axis=1)] = 1
            val_m, _, _ = compute_exact_metrics(val_targets, vp.astype(np.float64), 0.5)
            val_score = float(val_m["macro_f1"])
        else:
            val_m, _, _ = compute_exact_metrics(val_targets, val_probs, 0.5)
            # Threshold-free val_macro_ap tracks soft-distilled ranking quality cleanly without 0.5 bias.
            val_score = float(val_m["macro_ap"])

        rec = {
            "epoch": epoch,
            "train_loss": round(run_tot / max(steps, 1), 6),
            "hard_loss": round(run_h / max(steps, 1), 6),
            "soft_loss": round(run_s / max(steps, 1), 6),
            "val_macro_ap": round(float(val_m["macro_ap"]), 6),
            "val_macro_f1_0_5": round(float(val_m["macro_f1"]), 6),
        }
        history.append(rec)
        print(
            f"[CHeD Student ep{epoch:02d}/{epochs:02d}] loss={rec['train_loss']:.4f} "
            f"(hard={rec['hard_loss']:.4f}, soft={rec['soft_loss']:.4f}) "
            f"val_mAP={rec['val_macro_ap']:.4f} val_mf1@0.5={rec['val_macro_f1_0_5']:.4f}"
        )
        if val_score > best_score or best_state is None:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    val_probs, val_targets = _predict_student(model, val_loader, device, task_type=bundle.task_type, use_fp16=use_fp16)
    test_probs, test_targets = _predict_student(model, test_loader, device, task_type=bundle.task_type, use_fp16=use_fp16)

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
    result = {
        "dataset": bundle.name,
        "model_name": model_name,
        "use_pragmo2d": symbol_lookup is not None,
        "alpha": alpha,
        "distill_temperature": distill_temperature,
        "rdrop_alpha": rdrop_alpha,
        "seed": seed,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(time.time() - t0, 2),
        "history": history,
        "evaluation": eval_summary,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    parser = argparse.ArgumentParser(description="Train compact CHeD-Emo student from OOF soft targets.")
    parser.add_argument("--dataset", default="vigoemotions", choices=["vigoemotions", "goemotions", "semeval2018", "uit_vsmec"])
    parser.add_argument("--data-dir", default="data/vigoemotions")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--text-policy", default="preserve_emoji", choices=["preserve_emoji", "emoji_to_text", "raw"])
    parser.add_argument("--model-name", default="uitnlp/visobert")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--soft-targets-path", required=True)
    parser.add_argument("--symbol-cache-dir", default=None)
    parser.add_argument("--alpha", type=float, default=0.50)
    parser.add_argument("--distill-temperature", type=float, default=1.5)
    parser.add_argument("--soft-pos-weight-scale", type=float, default=0.0)
    parser.add_argument("--rdrop-alpha", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    bundle = load_q2_dataset(args.dataset, data_dir=args.data_dir, docs_dir=args.docs_dir, text_policy=args.text_policy)
    soft_targets = np.load(args.soft_targets_path).astype(np.float32)
    lookup = SymbolEmbeddingLookup.load(args.symbol_cache_dir) if args.symbol_cache_dir else None

    use_fast = not any(k in args.model_name.lower() for k in ("visobert", "cafebert"))
    tok_kwargs: dict[str, Any] = {"use_fast": use_fast}
    if args.revision:
        tok_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tok_kwargs)

    res = train_ched_student(
        bundle,
        tokenizer,
        soft_targets,
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        revision=args.revision,
        symbol_lookup=lookup,
        alpha=args.alpha,
        distill_temperature=args.distill_temperature,
        soft_pos_weight_scale=args.soft_pos_weight_scale,
        rdrop_alpha=args.rdrop_alpha,
        max_length=args.max_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        use_fp16=args.fp16,
    )
    print(json.dumps(res["evaluation"], indent=2))


if __name__ == "__main__":
    main()
