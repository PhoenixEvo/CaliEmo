"""Shared pooling utilities for compact Transformer encoders."""
from __future__ import annotations

import torch


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute non-padding mean-pooled sentence embeddings."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (last_hidden_state * mask).sum(dim=1) / denominator


__all__ = ["masked_mean_pool"]
