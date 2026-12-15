"""External affective taxonomies and training-only signed label graphs.

This module provides:
1. Canonical label lists for the four public Q2 benchmarks:
   - ViGoEmotions (28 Vietnamese fine-grained multi-label emotions)
   - GoEmotions (28 English fine-grained multi-label emotions)
   - SemEval-2018 Task 1 E-c (11 multi-label Twitter emotions)
   - UIT-VSMEC (7 single-label Vietnamese social media emotions)
2. Decoupled external psychological similarity matrices (hierarchical Ekman/valence
   and continuous Plutchik wheel) for Semantic F1 and affective-distance supervision.
3. Training-split-only Dual-Signed Asymmetric Label Graphs (A_pos for directional
   entailment / co-occurrence, A_neg for mutual exclusion / negative PMI), plus
   density-matched randomized graphs for disconfirming ablations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Exact 28-label index order matching docs/label_dict.json and src/core/data_audit.py.
VIGO_LABELS: tuple[str, ...] = (
    "amusement",
    "excitement",
    "joy",
    "love",
    "desire",
    "optimism",
    "caring",
    "pride",
    "admiration",
    "gratitude",
    "relief",
    "approval",
    "realization",
    "surprise",
    "curiosity",
    "confusion",
    "fear",
    "nervousness",
    "remorse",
    "embarrassment",
    "disappointment",
    "sadness",
    "grief",
    "disgust",
    "anger",
    "annoyance",
    "disapproval",
    "neutral",
)

# Standard Hugging Face google-research-datasets/go_emotions alphabetical order.
GOEMOTIONS_LABELS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

SEMEVAL2018_LABELS: tuple[str, ...] = (
    "anger",
    "anticipation",
    "disgust",
    "fear",
    "joy",
    "love",
    "optimism",
    "pessimism",
    "sadness",
    "surprise",
    "trust",
)

UIT_VSMEC_LABELS: tuple[str, ...] = (
    "enjoyment",
    "sadness",
    "fear",
    "anger",
    "disgust",
    "surprise",
    "other",
)

# Official GoEmotions Ekman grouping (Demszky et al., ACL 2020) extended cleanly to
# SemEval-2018 and UIT-VSMEC label names (case-insensitive lowercase keys).
EKMAN_GROUP: dict[str, str] = {
    "admiration": "joy",
    "amusement": "joy",
    "approval": "joy",
    "caring": "joy",
    "desire": "joy",
    "enjoyment": "joy",
    "excitement": "joy",
    "gratitude": "joy",
    "joy": "joy",
    "love": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "trust": "joy",
    "anticipation": "surprise",
    "confusion": "surprise",
    "curiosity": "surprise",
    "realization": "surprise",
    "surprise": "surprise",
    "fear": "fear",
    "nervousness": "fear",
    "disappointment": "sadness",
    "embarrassment": "sadness",
    "grief": "sadness",
    "pessimism": "sadness",
    "remorse": "sadness",
    "sadness": "sadness",
    "disgust": "disgust",
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "neutral": "neutral",
    "other": "neutral",
}

SENTIMENT_GROUP: dict[str, str] = {
    "admiration": "positive",
    "amusement": "positive",
    "approval": "positive",
    "caring": "positive",
    "desire": "positive",
    "enjoyment": "positive",
    "excitement": "positive",
    "gratitude": "positive",
    "joy": "positive",
    "love": "positive",
    "optimism": "positive",
    "pride": "positive",
    "relief": "positive",
    "trust": "positive",
    "anticipation": "ambiguous",
    "confusion": "ambiguous",
    "curiosity": "ambiguous",
    "realization": "ambiguous",
    "surprise": "ambiguous",
    "anger": "negative",
    "annoyance": "negative",
    "disappointment": "negative",
    "disapproval": "negative",
    "disgust": "negative",
    "embarrassment": "negative",
    "fear": "negative",
    "grief": "negative",
    "nervousness": "negative",
    "pessimism": "negative",
    "remorse": "negative",
    "sadness": "negative",
    "neutral": "neutral",
    "other": "neutral",
}

# Standard Plutchik circumplex angles (degrees):
# joy=0, trust=45, fear=90, surprise=135, sadness=180, disgust=225, anger=270, anticipation=315.
# None denotes orthogonal neutral/other states (similarity 0 with affective labels).
PLUTCHIK_ANGLE_DEG: dict[str, float | None] = {
    "joy": 0.0,
    "enjoyment": 0.0,
    "amusement": 5.0,
    "excitement": 350.0,
    "pride": 10.0,
    "relief": 20.0,
    "love": 22.5,
    "admiration": 35.0,
    "gratitude": 30.0,
    "caring": 35.0,
    "approval": 40.0,
    "trust": 45.0,
    "optimism": 337.5,
    "desire": 330.0,
    "anticipation": 315.0,
    "curiosity": 320.0,
    "fear": 90.0,
    "nervousness": 95.0,
    "surprise": 135.0,
    "realization": 140.0,
    "confusion": 125.0,
    "sadness": 180.0,
    "grief": 180.0,
    "disappointment": 165.0,
    "pessimism": 175.0,
    "remorse": 202.5,
    "embarrassment": 195.0,
    "disgust": 225.0,
    "anger": 270.0,
    "annoyance": 275.0,
    "disapproval": 247.5,
    "neutral": None,
    "other": None,
}


@dataclass(frozen=True)
class SignedLabelGraphs:
    """Dual-signed asymmetric label adjacency matrices derived strictly from train."""

    label_names: tuple[str, ...]
    a_pos: np.ndarray
    a_neg: np.ndarray
    conditional_probs: np.ndarray
    pmi: np.ndarray
    class_support: np.ndarray
    num_train_samples: int
    metadata: dict[str, float | int | str | None]


def build_taxonomy_similarity_matrix(
    label_names: Sequence[str],
    *,
    scheme: str = "hierarchical",
    same_ekman_weight: float = 0.65,
    same_sentiment_weight: float = 0.30,
) -> np.ndarray:
    """Build a symmetric, unit-diagonal external similarity matrix S in [0, 1].

    Schemes:
    - ``hierarchical``: GoEmotions Ekman + sentiment hierarchy (decoupled from data).
    - ``plutchik``: Continuous positive-cosine similarity on Plutchik's emotion wheel.
    - ``identity``: Exact identity matrix I_K (recovers exact F1 under Semantic F1).
    """
    names = [name.strip().lower() for name in label_names]
    num_labels = len(names)
    if num_labels == 0:
        raise ValueError("label_names must be non-empty")
    if scheme not in {"hierarchical", "plutchik", "identity"}:
        raise ValueError(f"Unsupported taxonomy scheme: {scheme!r}")

    sim = np.eye(num_labels, dtype=np.float64)
    if scheme == "identity":
        return sim

    if scheme == "hierarchical":
        for i, name_i in enumerate(names):
            if name_i not in EKMAN_GROUP or name_i not in SENTIMENT_GROUP:
                raise KeyError(f"Label {name_i!r} missing from external taxonomy tables")
            for j in range(i + 1, num_labels):
                name_j = names[j]
                if name_j not in EKMAN_GROUP or name_j not in SENTIMENT_GROUP:
                    raise KeyError(f"Label {name_j!r} missing from external taxonomy tables")
                if EKMAN_GROUP[name_i] == "neutral" or EKMAN_GROUP[name_j] == "neutral":
                    val = 0.0
                elif EKMAN_GROUP[name_i] == EKMAN_GROUP[name_j]:
                    val = float(same_ekman_weight)
                elif SENTIMENT_GROUP[name_i] == SENTIMENT_GROUP[name_j]:
                    val = float(same_sentiment_weight)
                else:
                    val = 0.0
                sim[i, j] = val
                sim[j, i] = val
        return sim

    # Continuous Plutchik circumplex similarity
    for i, name_i in enumerate(names):
        if name_i not in PLUTCHIK_ANGLE_DEG:
            raise KeyError(f"Label {name_i!r} missing from Plutchik wheel angles")
        angle_i = PLUTCHIK_ANGLE_DEG[name_i]
        for j in range(i + 1, num_labels):
            name_j = names[j]
            if name_j not in PLUTCHIK_ANGLE_DEG:
                raise KeyError(f"Label {name_j!r} missing from Plutchik wheel angles")
            angle_j = PLUTCHIK_ANGLE_DEG[name_j]
            if angle_i is None or angle_j is None:
                val = 0.0
            else:
                delta_rad = math.radians(abs(angle_i - angle_j))
                # Damp off-diagonal identical angles (e.g. sadness/grief) slightly below 1.0
                # so exact match (1.0) remains strictly superior to near-synonyms (<=0.85).
                raw_cos = max(0.0, math.cos(delta_rad))
                val = 0.85 * raw_cos
            sim[i, j] = val
            sim[j, i] = val
    return sim


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    row_sums = matrix.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 0.0, row_sums, 1.0)
    return matrix / safe


def build_signed_label_graphs(
    train_targets: np.ndarray,
    label_names: Sequence[str],
    *,
    source_split: str,
    laplace_alpha: float = 1.0,
    pos_threshold: float = 0.08,
    neg_pmi_threshold: float = -0.50,
    pmi_scale: float = 3.0,
    neutral_label: str | None = "neutral",
    neutral_exclusion_weight: float = 1.0,
    row_normalize: bool = True,
) -> SignedLabelGraphs:
    """Construct dual-signed asymmetric label graphs (A+, A-) strictly from train.

    - A_pos[i, j] models directional entailment/co-occurrence P(y_j=1 | y_i=1) for i != j.
    - A_neg[i, j] models soft mutual exclusion from negative PMI (plus explicit
      neutral-vs-emotion exclusion when ``neutral_label`` is present).
    """
    if source_split != "train":
        raise ValueError(
            "Signed label graphs must be estimated strictly from source_split='train'; "
            f"received {source_split!r}"
        )
    targets = np.asarray(train_targets, dtype=np.float64)
    if targets.ndim != 2:
        raise ValueError(f"Expected 2D train_targets, got shape {targets.shape}")
    num_samples, num_labels = targets.shape
    if len(label_names) != num_labels:
        raise ValueError(
            f"len(label_names)={len(label_names)} != train_targets columns={num_labels}"
        )
    if not np.isin(targets, (0.0, 1.0)).all():
        raise ValueError("train_targets must be binary {0, 1}")
    if laplace_alpha < 0.0:
        raise ValueError("laplace_alpha must be non-negative")

    counts = targets.sum(axis=0)  # (K,)
    cooc = targets.T @ targets  # (K, K)

    # Asymmetric conditional probability P(j | i) = (C_ij + alpha) / (n_i + 2 * alpha)
    denom = np.maximum(counts[:, None] + 2.0 * laplace_alpha, 1e-12)
    cond_probs = (cooc + laplace_alpha) / denom
    np.fill_diagonal(cond_probs, 0.0)

    # Smoothed PMI(i, j) = log( P(i, j) / (P(i) P(j)) )
    p_i = (counts + laplace_alpha) / (num_samples + 2.0 * laplace_alpha)
    p_ij = (cooc + laplace_alpha) / (num_samples + 4.0 * laplace_alpha)
    expected = np.maximum(np.outer(p_i, p_i), 1e-12)
    pmi = np.log(np.maximum(p_ij, 1e-12) / expected)
    np.fill_diagonal(pmi, 0.0)

    # Positive entailment adjacency (asymmetric): keep pairs with strong conditional prob
    # AND positive association (PMI > 0) so globally frequent classes do not dominate.
    a_pos = np.where((cond_probs >= pos_threshold) & (pmi > 0.0), cond_probs, 0.0)
    np.fill_diagonal(a_pos, 0.0)

    # Negative exclusion adjacency: pairs with strong negative PMI.
    neg_strength = np.clip(-pmi / max(pmi_scale, 1e-6), 0.0, 1.0)
    a_neg = np.where(pmi <= neg_pmi_threshold, neg_strength, 0.0)
    np.fill_diagonal(a_neg, 0.0)

    # Enforce explicit neutral-vs-affective soft exclusion edges if present.
    lowered = [name.strip().lower() for name in label_names]
    neutral_idx: int | None = None
    if neutral_label is not None and neutral_label.strip().lower() in lowered:
        neutral_idx = lowered.index(neutral_label.strip().lower())
        w = float(np.clip(neutral_exclusion_weight, 0.0, 1.0))
        for j in range(num_labels):
            if j == neutral_idx:
                continue
            a_neg[neutral_idx, j] = max(a_neg[neutral_idx, j], w)
            a_neg[j, neutral_idx] = max(a_neg[j, neutral_idx], w)
            a_pos[neutral_idx, j] = 0.0
            a_pos[j, neutral_idx] = 0.0

    if row_normalize:
        a_pos = _row_normalize(a_pos)
        a_neg = _row_normalize(a_neg)

    metadata: dict[str, float | int | str | None] = {
        "source_split": source_split,
        "laplace_alpha": float(laplace_alpha),
        "pos_threshold": float(pos_threshold),
        "neg_pmi_threshold": float(neg_pmi_threshold),
        "pmi_scale": float(pmi_scale),
        "neutral_label": neutral_label,
        "neutral_index": neutral_idx,
        "pos_nonzero_edges": int(np.count_nonzero(a_pos)),
        "neg_nonzero_edges": int(np.count_nonzero(a_neg)),
        "pos_density": float(np.count_nonzero(a_pos) / max(num_labels * (num_labels - 1), 1)),
        "neg_density": float(np.count_nonzero(a_neg) / max(num_labels * (num_labels - 1), 1)),
    }
    return SignedLabelGraphs(
        label_names=tuple(label_names),
        a_pos=a_pos,
        a_neg=a_neg,
        conditional_probs=cond_probs,
        pmi=pmi,
        class_support=counts.astype(int),
        num_train_samples=int(num_samples),
        metadata=metadata,
    )


def build_randomized_signed_graphs(
    graphs: SignedLabelGraphs,
    *,
    seed: int = 42,
    row_normalize: bool = True,
) -> SignedLabelGraphs:
    """Create edge-density-matched randomized signed graphs for disconfirming ablations.

    Randomly permutes off-diagonal weights within each row of ``a_pos`` and ``a_neg``
    independently, preserving row sparsity and weight distribution while destroying
    true affective label topology.
    """
    rng = np.random.default_rng(seed)
    num_labels = len(graphs.label_names)

    def _permute_rows(mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mat)
        for i in range(num_labels):
            off_diag = [j for j in range(num_labels) if j != i]
            vals = mat[i, off_diag].copy()
            rng.shuffle(vals)
            out[i, off_diag] = vals
        return _row_normalize(out) if row_normalize else out

    rand_pos = _permute_rows(graphs.a_pos)
    rand_neg = _permute_rows(graphs.a_neg)
    meta = dict(graphs.metadata)
    meta["randomized_seed"] = int(seed)
    return SignedLabelGraphs(
        label_names=graphs.label_names,
        a_pos=rand_pos,
        a_neg=rand_neg,
        conditional_probs=graphs.conditional_probs,
        pmi=graphs.pmi,
        class_support=graphs.class_support,
        num_train_samples=graphs.num_train_samples,
        metadata=meta,
    )


def compute_sample_affective_similarity(
    targets: np.ndarray,
    similarity_matrix: np.ndarray,
) -> np.ndarray:
    """Compute pairwise continuous affective similarity omega_{ab} in [0, 1] for a batch.

    For two non-empty label sets Y_a and Y_b, defines symmetric soft overlap:
      sim(a -> b) = mean_{i in Y_a} max_{j in Y_b} S_{ij}
      omega_{ab}  = 0.5 * (sim(a -> b) + sim(b -> a))
    When S = I_K, omega_{ab} equals exact symmetric set overlap; when S = S_tax,
    affectively close emotions (e.g., anger and annoyance) receive smooth partial
    similarity instead of hard-negative repulsion.
    """
    y = np.asarray(targets, dtype=np.float64)
    s = np.asarray(similarity_matrix, dtype=np.float64)
    if y.ndim != 2 or s.ndim != 2 or s.shape[0] != s.shape[1] or y.shape[1] != s.shape[0]:
        raise ValueError(f"Incompatible shapes: targets={y.shape}, similarity={s.shape}")

    batch_size = y.shape[0]
    omega = np.eye(batch_size, dtype=np.float64)
    active_sets = [np.flatnonzero(y[idx] > 0.5) for idx in range(batch_size)]

    for a in range(batch_size):
        set_a = active_sets[a]
        for b in range(a + 1, batch_size):
            set_b = active_sets[b]
            if len(set_a) == 0 and len(set_b) == 0:
                val = 1.0
            elif len(set_a) == 0 or len(set_b) == 0:
                val = 0.0
            else:
                sub = s[np.ix_(set_a, set_b)]
                sim_ab = float(sub.max(axis=1).mean())
                sim_ba = float(sub.max(axis=0).mean())
                val = 0.5 * (sim_ab + sim_ba)
            omega[a, b] = val
            omega[b, a] = val
    return omega
