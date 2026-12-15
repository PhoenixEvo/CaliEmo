"""CHeD-Emo: Leakage-free multi-label OOF stratification, teacher calibration, and soft distillation."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.q2.evaluation import apply_temperature_scaling
from src.q2.hage_ml import compute_wbce_pos_weight, rdrop_kl_loss


def build_multilabel_folds(
    targets: np.ndarray,
    num_folds: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic rare-label-first multi-label stratified K-fold assignment.

    Returns an integer array ``fold_ids`` of shape ``(N,)`` with values in
    ``{0, ..., num_folds - 1}`` covering every row exactly once while balancing
    both minority label counts and total fold sizes.
    """
    y = np.asarray(targets, dtype=np.int8)
    if y.ndim != 2:
        raise ValueError(f"Expected 2D binary targets, got shape {y.shape}")
    n_samples, num_labels = y.shape
    if num_folds < 2 or num_folds > n_samples:
        raise ValueError(f"Invalid num_folds={num_folds} for n_samples={n_samples}")

    rng = np.random.default_rng(seed)
    fold_ids = np.full(n_samples, -1, dtype=np.int64)
    fold_label_counts = np.zeros((num_folds, num_labels), dtype=np.int64)
    fold_sizes = np.zeros(num_folds, dtype=np.int64)

    # Assign samples ordered by their rarest positive label first (greedy iterative stratification).
    class_totals = y.sum(axis=0)
    unassigned = np.ones(n_samples, dtype=bool)

    # Order labels from rarest to most common.
    label_order = np.argsort(class_totals, kind="mergesort")
    for col in label_order:
        candidates = np.flatnonzero(unassigned & (y[:, col] == 1))
        if len(candidates) == 0:
            continue
        rng.shuffle(candidates)
        for row_idx in candidates:
            # Pick fold with fewest samples of this rare label; break ties by smallest fold size.
            col_counts = fold_label_counts[:, col]
            min_c = col_counts.min()
            tied = np.flatnonzero(col_counts == min_c)
            if len(tied) > 1:
                min_sz = fold_sizes[tied].min()
                tied = tied[fold_sizes[tied] == min_sz]
            chosen = int(tied[0]) if len(tied) == 1 else int(rng.choice(tied))
            fold_ids[row_idx] = chosen
            fold_label_counts[chosen] += y[row_idx]
            fold_sizes[chosen] += 1
            unassigned[row_idx] = False

    # Assign any remaining all-zero rows to smallest folds.
    remaining = np.flatnonzero(unassigned)
    rng.shuffle(remaining)
    for row_idx in remaining:
        chosen = int(np.argmin(fold_sizes))
        fold_ids[row_idx] = chosen
        fold_sizes[chosen] += 1
        unassigned[row_idx] = False

    assert np.all((fold_ids >= 0) & (fold_ids < num_folds))
    return fold_ids


def build_inner_train_val_split(
    train_indices: np.ndarray,
    targets: np.ndarray,
    *,
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve a strictly internal validation slice from fold-train indices (zero val.csv leakage)."""
    num_sub_folds = max(2, int(round(1.0 / max(val_fraction, 0.02))))
    sub_folds = build_multilabel_folds(targets[train_indices], num_folds=num_sub_folds, seed=seed)
    inner_val_mask = sub_folds == 0
    return train_indices[~inner_val_mask], train_indices[inner_val_mask]


def prior_align_oof_probabilities(
    oof_targets: np.ndarray,
    oof_probs: np.ndarray,
    apply_probs_list: Sequence[np.ndarray] = (),
    *,
    source_split: str,
    task_type: str = "multi_label",
    l2_reg: float = 1e-4,
    eps: float = 1e-6,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Remove per-class WBCE pos_weight prior shift via strictly train-OOF Platt calibration.

    Fits (a_c, b_c) exclusively on ``oof_probs`` against ``oof_targets`` (never touching
    validation or test labels) and applies the exact same affine logit map to any held-out
    probability arrays in ``apply_probs_list``. For ``single_label``, returns inputs unchanged.
    """
    from scipy.optimize import minimize

    if source_split != "oof":
        raise ValueError(
            "OOF prior alignment requires source_split='oof' (train-only OOF); "
            f"received {source_split!r}"
        )
    if task_type == "single_label":
        return np.asarray(oof_probs, dtype=np.float32), [np.asarray(p, dtype=np.float32) for p in apply_probs_list]

    y = np.asarray(oof_targets, dtype=np.float64)
    p_oof = np.clip(np.asarray(oof_probs, dtype=np.float64), eps, 1.0 - eps)
    z_oof = np.log(p_oof / (1.0 - p_oof))
    z_apply = [
        np.log(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps) / (1.0 - np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)))
        for p in apply_probs_list
    ]

    cal_oof = np.zeros_like(p_oof)
    cal_apply = [np.zeros_like(z) for z in z_apply]
    for col in range(y.shape[1]):
        zc = z_oof[:, col]
        yc = y[:, col]

        def _nll(ab: np.ndarray) -> float:
            a, b = ab
            s = np.clip(a * zc + b, -40.0, 40.0)
            return float(np.mean(np.logaddexp(0.0, s) - yc * s) + l2_reg * ((a - 1.0) ** 2 + b ** 2))

        res = minimize(_nll, x0=np.array([1.0, 0.0]), bounds=[(0.1, 10.0), (-8.0, 8.0)], method="L-BFGS-B")
        a_opt, b_opt = float(res.x[0]), float(res.x[1])
        cal_oof[:, col] = 1.0 / (1.0 + np.exp(-np.clip(a_opt * zc + b_opt, -40.0, 40.0)))
        for idx, za in enumerate(z_apply):
            cal_apply[idx][:, col] = 1.0 / (1.0 + np.exp(-np.clip(a_opt * za[:, col] + b_opt, -40.0, 40.0)))

    return cal_oof.astype(np.float32), [arr.astype(np.float32) for arr in cal_apply]


def fit_oof_convex_teacher_weights(
    oof_targets: np.ndarray,
    teacher_oof_probs_list: Sequence[np.ndarray],
    *,
    source_split: str,
    task_type: str = "multi_label",
    eps: float = 1e-7,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve strictly convex proper-scoring simplex stacking on OOF teacher probabilities.

    Finds unique global optimum w* in the M-simplex minimizing out-of-fold NLL:
        w* = argmin_{w in Delta_M} L_proper(Y_train, sum_m w_m * Q^(m)_oof)
    Zero hyperparameters, strictly zero validation/test leakage.
    """
    from scipy.optimize import minimize

    if source_split != "oof":
        raise ValueError(
            "OOF convex teacher stacking requires source_split='oof' (train-only OOF); "
            f"received {source_split!r}"
        )
    if len(teacher_oof_probs_list) < 2:
        raise ValueError("fit_oof_convex_teacher_weights requires at least 2 teachers")

    y = np.asarray(oof_targets, dtype=np.float64)
    stack = np.stack(
        [np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps) for p in teacher_oof_probs_list],
        axis=0,
    )  # (M, N, K)
    m = stack.shape[0]
    if stack.shape[1:] != y.shape:
        raise ValueError(f"Teacher OOF shape {stack.shape[1:]} != targets shape {y.shape}")

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        pm = np.clip(np.tensordot(w, stack, axes=([0], [0])), eps, 1.0 - eps)
        if task_type == "single_label":
            n = float(y.shape[0])
            loss = float(-np.sum(y * np.log(pm)) / n)
            d_pm = -(y / pm) / n
        else:
            nk = float(y.size)
            loss = float(-np.sum(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm)) / nk)
            d_pm = -((y / pm) - ((1.0 - y) / (1.0 - pm))) / nk
        grad = np.tensordot(stack, d_pm, axes=([1, 2], [0, 1]))
        return loss, grad

    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    eq_nll, _ = _loss_and_grad(w0)
    indiv_nlls = [float(_loss_and_grad(np.eye(m)[idx])[0]) for idx in range(m)]

    res = minimize(
        _loss_and_grad,
        x0=w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(m)}],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    w_opt = w_opt / np.maximum(w_opt.sum(), 1e-12)
    opt_nll, _ = _loss_and_grad(w_opt)

    diag = {
        "equal_weight_oof_nll": float(eq_nll),
        "optimal_weight_oof_nll": float(opt_nll),
        "best_single_teacher_oof_nll": float(min(indiv_nlls)),
        "converged": bool(res.success),
    }
    return w_opt.astype(np.float64), diag


def fuse_calibrated_teacher_probs(
    teacher_probs_list: Sequence[np.ndarray],
    teacher_temps_list: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Apply per-teacher temperature scaling (if provided) and fuse via weighted average."""
    if not teacher_probs_list:
        raise ValueError("teacher_probs_list must be non-empty")
    m = len(teacher_probs_list)
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)

    fused = np.zeros_like(teacher_probs_list[0], dtype=np.float64)
    for idx, probs in enumerate(teacher_probs_list):
        if teacher_temps_list is not None:
            cal = apply_temperature_scaling(probs, float(teacher_temps_list[idx]))
        else:
            cal = np.asarray(probs, dtype=np.float64)
        fused += w[idx] * cal
    return np.clip(fused, 1e-6, 1.0 - 1e-6).astype(np.float32)


def _probs_to_logits_torch(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = probs.float().clamp(eps, 1.0 - eps)
    return torch.log(p / (1.0 - p))


class CHeDDistillationLoss(nn.Module):
    """Dual-target multi-label Bernoulli distillation loss (Hard WBCE + Calibrated Soft-KD + R-Drop).

    Computes all terms strictly in fp32 for AMP stability:
      L = (1 - alpha) * L_hard(z, y) + alpha * T_d^2 * SoftBCE(z / T_d, sigma(logit(q_cal) / T_d))
          + rdrop_alpha * KL(z_a, z_b)
    When ``alpha == 0.0``, reduces identically to pure hard-label classification loss.
    """

    def __init__(
        self,
        train_targets: np.ndarray,
        *,
        alpha: float = 0.50,
        distill_temperature: float = 1.5,
        use_wbce_for_hard: bool = True,
        soft_pos_weight_scale: float = 0.0,
        rdrop_alpha: float = 0.0,
        task_type: str = "multi_label",
    ) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
        if distill_temperature <= 0.0:
            raise ValueError("distill_temperature must be strictly positive")
        self.alpha = float(alpha)
        self.distill_temperature = float(distill_temperature)
        self.rdrop_alpha = float(rdrop_alpha)
        self.task_type = task_type

        if task_type == "single_label":
            self.hard_loss: nn.Module = nn.CrossEntropyLoss()
            self.register_buffer("soft_class_weight", None)
        else:
            if use_wbce_for_hard:
                pos_w = torch.tensor(compute_wbce_pos_weight(train_targets), dtype=torch.float32)
                self.hard_loss = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            else:
                self.hard_loss = nn.BCEWithLogitsLoss()

            if soft_pos_weight_scale > 0.0:
                # Optional gentle inverse-frequency boost for rare classes in soft distillation.
                counts = np.maximum(train_targets.sum(axis=0).astype(np.float64), 1.0)
                inv = np.power(counts.mean() / counts, soft_pos_weight_scale)
                inv = inv / inv.mean()
                self.register_buffer("soft_class_weight", torch.tensor(inv, dtype=torch.float32))
            else:
                self.register_buffer("soft_class_weight", None)

    def _hard_term(self, logits: torch.Tensor, hard_targets: torch.Tensor) -> torch.Tensor:
        if self.task_type == "single_label":
            return self.hard_loss(logits.float(), hard_targets.argmax(dim=-1).long())
        return self.hard_loss(logits.float(), hard_targets.float())

    def _soft_term(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        td = self.distill_temperature
        if self.task_type == "single_label":
            # Soft cross-entropy at temperature T_d.
            t_logits = torch.log(soft_targets.float().clamp_min(1e-7)) / td
            t_probs = F.softmax(t_logits, dim=-1)
            s_log_probs = F.log_softmax(logits.float() / td, dim=-1)
            return -(t_probs * s_log_probs).sum(dim=-1).mean() * (td * td)

        # Multi-label Bernoulli KD at temperature T_d (exact minimizer at sigma(z) == q_cal).
        teacher_logits = _probs_to_logits_torch(soft_targets)
        teacher_probs_t = torch.sigmoid(teacher_logits / td)
        student_logits_t = logits.float() / td
        elem = F.binary_cross_entropy_with_logits(student_logits_t, teacher_probs_t, reduction="none")
        if self.soft_class_weight is not None:
            elem = elem * self.soft_class_weight.view(1, -1)
        return elem.mean() * (td * td)

    def forward(
        self,
        logits_a: torch.Tensor,
        hard_targets: torch.Tensor,
        soft_targets: torch.Tensor,
        logits_b: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=logits_a.device.type, enabled=False):
            if logits_b is not None:
                hard_val = 0.5 * (
                    self._hard_term(logits_a, hard_targets) + self._hard_term(logits_b, hard_targets)
                )
                soft_val = (
                    0.5
                    * (
                        self._soft_term(logits_a, soft_targets)
                        + self._soft_term(logits_b, soft_targets)
                    )
                    if self.alpha > 0.0
                    else logits_a.new_tensor(0.0, dtype=torch.float32)
                )
                kl_val = rdrop_kl_loss(logits_a, logits_b, task_type=self.task_type)
            else:
                hard_val = self._hard_term(logits_a, hard_targets)
                soft_val = (
                    self._soft_term(logits_a, soft_targets)
                    if self.alpha > 0.0
                    else logits_a.new_tensor(0.0, dtype=torch.float32)
                )
                kl_val = logits_a.new_tensor(0.0, dtype=torch.float32)

            total = (1.0 - self.alpha) * hard_val + self.alpha * soft_val + self.rdrop_alpha * kl_val
            return {
                "loss": total,
                "hard_loss": hard_val,
                "soft_loss": soft_val,
                "rdrop_loss": kl_val,
            }
