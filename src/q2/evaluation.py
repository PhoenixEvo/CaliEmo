"""Multi-dataset Q2 evaluation: Exact metrics, Semantic F1, Calibration, and OOF/Shrunk Thresholding.

Design principles:
1. Arbitrary number of classes K (supports 28-class ViGoEmotions/GoEmotions,
   11-class SemEval-2018 E-c, and 7-class UIT-VSMEC).
2. Strict leakage guards on every validation-only fit (thresholds, shrinkage kappa,
   temperature scaling).
3. Exact mathematical identity: compute_semantic_f1(..., similarity_matrix=np.eye(K))
   matches Exact Macro-F1 to floating-point precision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    label_ranking_average_precision_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class ThresholdFitResult:
    """Result container for validation/OOF threshold optimization."""

    thresholds: np.ndarray
    raw_thresholds: np.ndarray
    global_prior: float
    kappa: float
    smoothing_eps: float
    source_split: str
    support: np.ndarray


def _validate_arrays(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    allow_soft_targets: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 2 or p.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got targets={y.shape}, probs={p.shape}")
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: targets={y.shape} != probs={p.shape}")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Inputs contain NaN or infinity")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("Probabilities must lie in [0, 1]")
    if allow_soft_targets:
        if np.any(y < 0.0) or np.any(y > 1.0):
            raise ValueError("Soft targets must lie in [0, 1]")
    else:
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("Hard targets must be binary {0, 1}")
    return y, p


def binarize_probabilities(
    probabilities: np.ndarray,
    thresholds: float | np.ndarray,
) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probabilities, got shape {probs.shape}")
    num_labels = probs.shape[1]
    if np.isscalar(thresholds):
        thresh = np.full(num_labels, float(thresholds), dtype=np.float64)
    else:
        thresh = np.asarray(thresholds, dtype=np.float64)
    if thresh.shape != (num_labels,):
        raise ValueError(f"Threshold shape {thresh.shape} != ({num_labels},)")
    return (probs >= thresh.reshape(1, -1)).astype(np.int8)


def compute_exact_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    thresholds: float | np.ndarray,
    *,
    label_names: Sequence[str] | None = None,
    weak_k: int = 8,
    weak_indices: Sequence[int] | None = None,
) -> tuple[dict[str, float | int], pd.DataFrame, np.ndarray]:
    """Compute exact multi-label metrics for arbitrary K."""
    y, probs = _validate_arrays(targets, probabilities, allow_soft_targets=False)
    y_int = y.astype(np.int8)
    num_labels = y_int.shape[1]
    preds = binarize_probabilities(probs, thresholds)

    precision, recall, per_f1, support = precision_recall_fscore_support(
        y_int, preds, average=None, zero_division=0
    )
    support = support.astype(int)

    if weak_indices is not None:
        weak_idx = np.asarray(weak_indices, dtype=int)
    else:
        k = min(int(weak_k), num_labels)
        weak_idx = np.argsort(per_f1)[:k]

    per_class_ap = np.zeros(num_labels, dtype=np.float64)
    for col in range(num_labels):
        if y_int[:, col].sum() > 0:
            per_class_ap[col] = float(average_precision_score(y_int[:, col], probs[:, col]))
        else:
            per_class_ap[col] = 0.0

    metrics: dict[str, float | int] = {
        "macro_f1": float(f1_score(y_int, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_int, preds, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(y_int, preds, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_int, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_int, preds, average="macro", zero_division=0)),
        "weak_k_f1": float(np.mean(per_f1[weak_idx])) if len(weak_idx) > 0 else 0.0,
        "macro_ap": float(np.mean(per_class_ap)),
        "micro_ap": float(average_precision_score(y_int, probs, average="micro")),
        "lrap": float(label_ranking_average_precision_score(y_int, probs)),
        "hamming_loss": float(hamming_loss(y_int, preds)),
        "subset_accuracy": float(accuracy_score(y_int, preds)),
        "comments": int(y_int.shape[0]),
        "positive_support": int(support.sum()),
    }
    names = list(label_names) if label_names is not None else [f"label_{i}" for i in range(num_labels)]
    per_class = pd.DataFrame(
        {
            "label_id": np.arange(num_labels),
            "label": names,
            "precision": precision,
            "recall": recall,
            "f1": per_f1,
            "ap": per_class_ap,
            "support": support,
        }
    )
    return metrics, per_class, preds


def compute_semantic_f1(
    targets: np.ndarray,
    predictions: np.ndarray,
    similarity_matrix: np.ndarray,
) -> dict[str, float]:
    """Compute Semantic F1 under fuzzy class boundaries (Chochlakis et al., arXiv:2509.21633).

    Returns:
    - ``macro_semantic_f1`` / ``macro_semantic_precision`` / ``macro_semantic_recall``:
      Per-class soft precision/recall where every predicted label k gets credit
      max_{j in Y_n} S[k, j] and every gold label k gets credit max_{i in Yhat_n} S[k, i].
      Satisfies the exact identity: when S = I_K, macro_semantic_f1 == exact macro_f1.
    - ``sample_semantic_f1`` / ``sample_semantic_precision`` / ``sample_semantic_recall``:
      Comment-averaged two-step soft precision/recall harmonic mean.
    - ``zero_similarity_fp_rate``:
      Fraction of predicted false positives whose max similarity to any gold label on
      that comment is 0.0 (cross-valence or neutral-vs-affective severe errors).
    """
    y = np.asarray(targets, dtype=np.int8)
    yhat = np.asarray(predictions, dtype=np.int8)
    s = np.asarray(similarity_matrix, dtype=np.float64)
    if y.ndim != 2 or yhat.shape != y.shape:
        raise ValueError(f"Expected matching 2D binary arrays, got {y.shape} vs {yhat.shape}")
    num_samples, num_labels = y.shape
    if s.shape != (num_labels, num_labels):
        raise ValueError(f"Expected similarity_matrix shape {(num_labels, num_labels)}, got {s.shape}")
    if np.any(s < 0.0) or np.any(s > 1.0):
        raise ValueError("similarity_matrix entries must lie in [0, 1]")

    # Vectorized best-match similarity per (sample, class):
    # best_gold_match[n, k] = max_{j: y[n, j] == 1} S[k, j]  (0 if row n has no gold labels)
    # best_pred_match[n, k] = max_{i: yhat[n, i] == 1} S[k, i] (0 if row n has no pred labels)
    y_bool = y.astype(bool)
    yhat_bool = yhat.astype(bool)

    best_gold_match = np.zeros((num_samples, num_labels), dtype=np.float64)
    best_pred_match = np.zeros((num_samples, num_labels), dtype=np.float64)

    for k in range(num_labels):
        row_sim = s[k]  # (K,)
        # Mask absent labels to 0.0 since S >= 0.
        best_gold_match[:, k] = (y_bool * row_sim[None, :]).max(axis=1)
        best_pred_match[:, k] = (yhat_bool * row_sim[None, :]).max(axis=1)

    # Per-class Semantic Precision, Recall, F1 (reduces identically to Exact Macro-F1 when S=I)
    pred_counts = yhat_bool.sum(axis=0).astype(np.float64)
    gold_counts = y_bool.sum(axis=0).astype(np.float64)

    soft_tp_prec = (yhat_bool * best_gold_match).sum(axis=0)
    soft_tp_rec = (y_bool * best_pred_match).sum(axis=0)

    class_prec = np.where(pred_counts > 0.0, soft_tp_prec / np.maximum(pred_counts, 1.0), 0.0)
    class_rec = np.where(gold_counts > 0.0, soft_tp_rec / np.maximum(gold_counts, 1.0), 0.0)
    denom = class_prec + class_rec
    class_f1 = np.where(denom > 0.0, 2.0 * class_prec * class_rec / np.maximum(denom, 1e-12), 0.0)

    # Comment-level (sample-averaged) Semantic Precision, Recall, F1
    row_pred_counts = yhat_bool.sum(axis=1).astype(np.float64)
    row_gold_counts = y_bool.sum(axis=1).astype(np.float64)
    both_empty = (row_pred_counts == 0.0) & (row_gold_counts == 0.0)

    row_prec = np.where(
        both_empty,
        1.0,
        np.where(
            row_pred_counts > 0.0,
            (yhat_bool * best_gold_match).sum(axis=1) / np.maximum(row_pred_counts, 1.0),
            0.0,
        ),
    )
    row_rec = np.where(
        both_empty,
        1.0,
        np.where(
            row_gold_counts > 0.0,
            (y_bool * best_pred_match).sum(axis=1) / np.maximum(row_gold_counts, 1.0),
            0.0,
        ),
    )
    row_denom = row_prec + row_rec
    row_f1 = np.where(row_denom > 0.0, 2.0 * row_prec * row_rec / np.maximum(row_denom, 1e-12), 0.0)

    # Severe false-positive rate (zero-similarity false positives / total false positives)
    fp_mask = yhat_bool & (~y_bool)
    total_fp = int(fp_mask.sum())
    if total_fp > 0:
        severe_fp = int((fp_mask & (best_gold_match <= 1e-12)).sum())
        zero_sim_fp_rate = float(severe_fp / total_fp)
    else:
        zero_sim_fp_rate = 0.0

    return {
        "macro_semantic_f1": float(np.mean(class_f1)),
        "macro_semantic_precision": float(np.mean(class_prec)),
        "macro_semantic_recall": float(np.mean(class_rec)),
        "sample_semantic_f1": float(np.mean(row_f1)),
        "sample_semantic_precision": float(np.mean(row_prec)),
        "sample_semantic_recall": float(np.mean(row_rec)),
        "zero_similarity_fp_rate": zero_sim_fp_rate,
    }


def _binary_ece_1d(targets_1d: np.ndarray, probs_1d: np.ndarray, num_bins: int = 15) -> float:
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = float(len(probs_1d))
    if total == 0.0:
        return 0.0
    ece = 0.0
    for idx in range(num_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == num_bins - 1:
            mask = (probs_1d >= low) & (probs_1d <= high)
        else:
            mask = (probs_1d >= low) & (probs_1d < high)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(probs_1d[mask].mean())
        avg_acc = float(targets_1d[mask].mean())
        ece += (count / total) * abs(avg_conf - avg_acc)
    return float(ece)


def compute_calibration_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    num_bins: int = 15,
    allow_soft_targets: bool = False,
) -> dict[str, float]:
    """Compute multi-label ECE (micro & macro), Brier score, and binary NLL (SoftBCE)."""
    y, p = _validate_arrays(targets, probabilities, allow_soft_targets=allow_soft_targets)
    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    brier = float(np.mean((p - y) ** 2))
    micro_ece = _binary_ece_1d(y.ravel(), p.ravel(), num_bins=num_bins)
    per_class_ece = np.array(
        [_binary_ece_1d(y[:, col], p[:, col], num_bins=num_bins) for col in range(y.shape[1])],
        dtype=np.float64,
    )
    return {
        "nll_soft_bce": nll,
        "brier_score": brier,
        "micro_ece": micro_ece,
        "macro_ece": float(np.mean(per_class_ece)),
        "max_class_ece": float(np.max(per_class_ece)),
    }


def _probs_to_logits(probabilities: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / np.maximum(exps.sum(axis=1, keepdims=True), 1e-12)


def apply_temperature_scaling(
    probabilities: np.ndarray,
    temperature: float | np.ndarray,
    *,
    task_type: str = "multi_label",
) -> np.ndarray:
    """Apply scalar or per-class temperature scaling (Bernoulli logit or multiclass softmax)."""
    temp = np.asarray(temperature, dtype=np.float64)
    if np.any(temp <= 0.0):
        raise ValueError("temperature must be strictly positive")
    if task_type == "single_label":
        log_p = np.log(np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1.0))
        return _softmax_np(log_p / temp)
    logits = _probs_to_logits(probabilities)
    return _sigmoid(logits / temp)


def fit_temperature_scaling(
    validation_probabilities: np.ndarray,
    validation_targets: np.ndarray,
    *,
    source_split: str,
    bounds: tuple[float, float] = (0.1, 10.0),
    task_type: str = "multi_label",
) -> float:
    """Fit global post-hoc temperature T > 0 minimizing validation NLL (Bernoulli or multiclass)."""
    if source_split not in {"validation", "oof"}:
        raise ValueError(
            "Temperature scaling requires source_split in {'validation', 'oof'}; "
            f"received {source_split!r}"
        )
    y, p = _validate_arrays(validation_targets, validation_probabilities, allow_soft_targets=True)
    if task_type == "single_label":
        log_p = np.log(np.clip(p, 1e-7, 1.0))

        def _obj_mc(temp: float) -> float:
            scaled = np.clip(_softmax_np(log_p / temp), 1e-7, 1.0)
            return float(-np.mean(np.sum(y * np.log(scaled), axis=1)))

        result = minimize_scalar(_obj_mc, bounds=bounds, method="bounded")
        return float(result.x)

    logits = _probs_to_logits(p)

    def _objective(temp: float) -> float:
        scaled = np.clip(_sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(scaled) + (1.0 - y) * np.log(1.0 - scaled)))

    result = minimize_scalar(_objective, bounds=bounds, method="bounded")
    return float(result.x)


def _smoothed_binary_f1(y_true: np.ndarray, y_pred: np.ndarray, eps: float) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2.0 * tp + fp + fn + 2.0 * eps
    if denom <= 0.0:
        return 0.0
    return float((2.0 * tp + eps) / denom)


def fit_greedy_thresholds(
    validation_probabilities: np.ndarray,
    validation_targets: np.ndarray,
    *,
    source_split: str,
    minimum_positives: int = 10,
    clip_bounds: tuple[float, float] = (0.15, 0.85),
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Standard AMI 2027 per-class greedy grid threshold optimizer (for direct comparison)."""
    if source_split not in {"validation", "oof"}:
        raise ValueError(
            "Threshold fitting requires source_split in {'validation', 'oof'}; "
            f"received {source_split!r}"
        )
    y, p = _validate_arrays(validation_targets, validation_probabilities, allow_soft_targets=False)
    y_int = y.astype(np.int8)
    search_grid = grid if grid is not None else np.arange(0.05, 0.95, 0.01)
    preds_all = p[None, :, :] >= search_grid[:, None, None]  # (G, N, K)
    y_b = y_int[None, :, :].astype(bool)
    tp = np.sum(y_b & preds_all, axis=1, dtype=np.float64)
    fp = np.sum((~y_b) & preds_all, axis=1, dtype=np.float64)
    fn = np.sum(y_b & (~preds_all), axis=1, dtype=np.float64)
    denom = 2.0 * tp + fp + fn
    f1_grid = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    support = y_int.sum(axis=0)
    best_tau = search_grid[np.argmax(f1_grid, axis=0)]
    thresholds = np.where(support >= minimum_positives, np.clip(best_tau, clip_bounds[0], clip_bounds[1]), 0.5).astype(np.float64)
    return thresholds


def fit_shrunk_thresholds(
    validation_probabilities: np.ndarray,
    validation_targets: np.ndarray,
    *,
    source_split: str,
    kappa: float = 50.0,
    smoothing_eps: float = 1.0,
    minimum_positives: int = 5,
    clip_bounds: tuple[float, float] = (0.15, 0.85),
    grid: np.ndarray | None = None,
) -> ThresholdFitResult:
    """Fit Empirical-Bayes support-shrunk smoothed-F1 thresholds strictly on val/OOF.

    1. Fit a global scalar prior threshold tau_0 maximizing Macro-F1 across all classes.
    2. For each class k, fit raw threshold tau_hat_k maximizing smoothed binary F1
       (2*TP + eps) / (2*TP + FP + FN + 2*eps) to prevent extreme-boundary spikes.
    3. Shrink tau_hat_k toward tau_0 proportionally to positive support n_k:
       tau_k* = clip( (n_k / (n_k + kappa)) * tau_hat_k + (kappa / (n_k + kappa)) * tau_0 ).
    """
    if source_split not in {"validation", "oof"}:
        raise ValueError(
            "Threshold fitting requires source_split in {'validation', 'oof'}; "
            f"received {source_split!r}"
        )
    if kappa < 0.0 or smoothing_eps < 0.0:
        raise ValueError("kappa and smoothing_eps must be non-negative")

    y, p = _validate_arrays(validation_targets, validation_probabilities, allow_soft_targets=False)
    y_int = y.astype(np.int8)
    num_labels = y_int.shape[1]
    search_grid = grid if grid is not None else np.arange(0.05, 0.95, 0.01)

    # Vectorized grid search over all thresholds simultaneously: (G, N, K) -> exact match to loop.
    g_len = len(search_grid)
    preds_all = p[None, :, :] >= search_grid[:, None, None]  # (G, N, K)
    y_b = y_int[None, :, :].astype(bool)
    tp = np.sum(y_b & preds_all, axis=1, dtype=np.float64)  # (G, K)
    fp = np.sum((~y_b) & preds_all, axis=1, dtype=np.float64)
    fn = np.sum(y_b & (~preds_all), axis=1, dtype=np.float64)
    denom = 2.0 * tp + fp + fn + 2.0 * smoothing_eps
    f1_grid = np.where(denom > 0.0, (2.0 * tp + smoothing_eps) / np.maximum(denom, 1e-12), 0.0)

    # Step 1: Global threshold prior tau_0 maximizing smoothed Macro-F1 (first argmax breaks ties lowest).
    macro_smooth = f1_grid.mean(axis=1)  # (G,)
    global_prior = float(np.clip(search_grid[int(np.argmax(macro_smooth))], clip_bounds[0], clip_bounds[1]))

    # Step 2 & 3: Per-class smoothed threshold + Empirical-Bayes shrinkage.
    support = y_int.sum(axis=0).astype(int)
    best_idx = np.argmax(f1_grid, axis=0)  # (K,)
    raw_thresholds = np.where(support >= minimum_positives, search_grid[best_idx], global_prior).astype(np.float64)
    weights = np.where(support >= minimum_positives, support / np.maximum(support + kappa, 1e-12), 0.0)
    shrunk_thresholds = np.clip(weights * raw_thresholds + (1.0 - weights) * global_prior, clip_bounds[0], clip_bounds[1])

    return ThresholdFitResult(
        thresholds=shrunk_thresholds,
        raw_thresholds=raw_thresholds,
        global_prior=global_prior,
        kappa=float(kappa),
        smoothing_eps=float(smoothing_eps),
        source_split=source_split,
        support=support,
    )


def select_shrinkage_kappa_cv(
    validation_probabilities: np.ndarray,
    validation_targets: np.ndarray,
    *,
    source_split: str,
    candidate_kappas: Sequence[float] = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0),
    smoothing_eps: float = 1.0,
    num_folds: int = 5,
    seed: int = 42,
) -> tuple[float, dict[float, float]]:
    """Select shrinkage hyperparameter kappa via nested K-fold CV strictly inside val/OOF."""
    if source_split not in {"validation", "oof"}:
        raise ValueError(
            "Nested CV kappa selection requires source_split in {'validation', 'oof'}; "
            f"received {source_split!r}"
        )
    y, p = _validate_arrays(validation_targets, validation_probabilities, allow_soft_targets=False)
    y_int = y.astype(np.int8)
    n_rows = y_int.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_rows)
    folds = np.array_split(indices, num_folds)

    cv_scores: dict[float, float] = {}
    for kappa in candidate_kappas:
        oof_preds = np.zeros_like(y_int)
        for fold_idx in range(num_folds):
            holdout_idx = folds[fold_idx]
            fit_idx = np.concatenate([folds[j] for j in range(num_folds) if j != fold_idx])
            fitted = fit_shrunk_thresholds(
                p[fit_idx],
                y_int[fit_idx],
                source_split=source_split,
                kappa=float(kappa),
                smoothing_eps=smoothing_eps,
            )
            oof_preds[holdout_idx] = binarize_probabilities(p[holdout_idx], fitted.thresholds)
        cv_scores[float(kappa)] = float(f1_score(y_int, oof_preds, average="macro", zero_division=0))

    # Break ties toward larger kappa (stronger regularization).
    best_kappa = max(cv_scores.keys(), key=lambda k: (cv_scores[k], k))
    return float(best_kappa), cv_scores


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni family-wise error adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        val = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_test(
    targets: np.ndarray,
    baseline_output: np.ndarray,
    treatment_output: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    iterations: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired comment-level bootstrap CI and two-sided centered p-value."""
    y = np.asarray(targets)
    base = np.asarray(baseline_output)
    treat = np.asarray(treatment_output)
    if y.shape[0] != base.shape[0] or y.shape[0] != treat.shape[0]:
        raise ValueError("Row counts must match for paired bootstrap")

    n_rows = y.shape[0]
    base_score = float(metric_fn(y, base))
    treat_score = float(metric_fn(y, treat))
    point_delta = treat_score - base_score

    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations, dtype=np.float64)
    for idx in range(iterations):
        sample = rng.integers(0, n_rows, size=n_rows)
        deltas[idx] = float(metric_fn(y[sample], treat[sample])) - float(
            metric_fn(y[sample], base[sample])
        )

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    centered = deltas - point_delta
    extreme = int(np.sum(np.abs(centered) >= abs(point_delta)))
    p_value = float((extreme + 1) / (iterations + 1))

    return {
        "baseline": base_score,
        "treatment": treat_score,
        "point_delta": float(point_delta),
        "bootstrap_mean": float(np.mean(deltas)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_raw": p_value,
    }
