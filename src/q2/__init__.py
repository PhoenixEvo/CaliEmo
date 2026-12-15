"""Q2 journal research package.

Pure-NumPy modules (taxonomy, evaluation, emoji_cache) are exported eagerly;
PyTorch modules (datasets, hage_ml, pragmo_hage) should be imported directly
from their submodules to keep CPU-only audit scripts lightweight.
"""
from __future__ import annotations

from .emoji_cache import (
    ExtractedSymbol,
    SymbolEmbeddingLookup,
    audit_symbol_coverage,
    extract_affective_symbols,
    symbol_to_gloss,
)
from .evaluation import (
    ThresholdFitResult,
    apply_temperature_scaling,
    binarize_probabilities,
    compute_calibration_metrics,
    compute_exact_metrics,
    compute_semantic_f1,
    fit_greedy_thresholds,
    fit_shrunk_thresholds,
    fit_temperature_scaling,
    holm_bonferroni_adjust,
    paired_bootstrap_test,
    select_shrinkage_kappa_cv,
)
from .taxonomy import (
    GOEMOTIONS_LABELS,
    SEMEVAL2018_LABELS,
    UIT_VSMEC_LABELS,
    VIGO_LABELS,
    SignedLabelGraphs,
    build_randomized_signed_graphs,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
    compute_sample_affective_similarity,
)

__all__ = [
    "VIGO_LABELS",
    "GOEMOTIONS_LABELS",
    "SEMEVAL2018_LABELS",
    "UIT_VSMEC_LABELS",
    "SignedLabelGraphs",
    "build_taxonomy_similarity_matrix",
    "build_signed_label_graphs",
    "build_randomized_signed_graphs",
    "compute_sample_affective_similarity",
    "ThresholdFitResult",
    "binarize_probabilities",
    "compute_exact_metrics",
    "compute_semantic_f1",
    "compute_calibration_metrics",
    "fit_temperature_scaling",
    "apply_temperature_scaling",
    "fit_greedy_thresholds",
    "fit_shrunk_thresholds",
    "select_shrinkage_kappa_cv",
    "paired_bootstrap_test",
    "holm_bonferroni_adjust",
    "ExtractedSymbol",
    "SymbolEmbeddingLookup",
    "audit_symbol_coverage",
    "extract_affective_symbols",
    "symbol_to_gloss",
]
