"""PRAGMO-EMO & unified PRAGMO-HAGE architecture.

Combines:
1. Context-Aware Emoji Attention over Zero-OOV visual-lexical symbol sequences.
2. Presence-Masked Congruence-Incongruity Residual Gate:
     z_int = [h_t; h_e; h_t * h_e; |h_t - h_e|]
     g     = m_e * sigmoid(W_g z_int + b_g)
     h_f   = h_t + g * GELU(W_f z_int + b_f)
   Mathematical guarantee: when m_e == 0 (emoji-absent utterance), g == 0 and
   h_f == h_t identically (zero perturbation on emoji-free comments).
3. Unified HAGE-ML head (Label-Query Cross-Attention + Dual-Signed Label Graph A+/A-).
4. Lightweight head-only Counterfactual Emoji-Intervention Regularizer (zero extra
   Transformer encoder FLOPs) + test-time Random-Emoji disconfirming control.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.core.model import masked_mean_pool
from src.q2.hage_ml import (
    DualSignedLabelGraphLayer,
    HAGELossConfig,
    HAGEMLLoss,
    HAGEOutput,
    LabelQueryCrossAttention,
)


class PRAGMOHAGEOutput(NamedTuple):
    logits: torch.Tensor  # (B, K)
    pooled_text: torch.Tensor  # (B, d)
    fused_repr: torch.Tensor  # (B, d)
    contrastive_proj: torch.Tensor  # (B, d_proj)
    label_states: torch.Tensor  # (B, K, d)
    gate_mean: torch.Tensor  # (B,) mean gate magnitude per sample (0.0 when m_e=0)
    stripped_logits: torch.Tensor | None  # (B, K) counterfactual head pass with m_e=0


class ContextAwareEmojiEncoder(nn.Module):
    """Text-conditioned attention pooling over up to M visual-lexical symbol embeddings."""

    def __init__(self, symbol_dim: int, hidden_size: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(symbol_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size),
        )
        self.scale = float(hidden_size) ** -0.5

    def forward(
        self,
        pooled_text: torch.Tensor,
        symbol_embs: torch.Tensor,
        symbol_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return context-pooled emoji representation h_e (B, d); exact 0 when no symbols."""
        with torch.amp.autocast(device_type=pooled_text.device.type, enabled=False):
            pt = pooled_text.float()
            u = self.proj(symbol_embs.float())  # (B, M, d)
            scores = torch.einsum("bd,bmd->bm", pt, u) * self.scale
            valid = symbol_mask > 0.5
            has_any = valid.any(dim=1)

            # Safe fp32 softmax avoiding NaN or fp16 overflow on emoji-absent rows.
            safe_scores = scores.masked_fill(~valid, -1e9)
            attn = torch.softmax(safe_scores, dim=-1)
            attn = attn * valid.to(dtype=attn.dtype)
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            h_e = torch.einsum("bm,bmd->bd", attn, u)
            return (h_e * has_any.to(dtype=h_e.dtype).unsqueeze(-1)).to(dtype=pooled_text.dtype)


class PresenceGatedIncongruityFusion(nn.Module):
    """Hard presence-masked congruence (h_t * h_e) + incongruity (|h_t - h_e|) residual gate."""

    VALID_MODES = ("full", "no_mask", "concat_only", "off")

    def __init__(
        self,
        hidden_size: int,
        *,
        fusion_mode: str = "full",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if fusion_mode not in self.VALID_MODES:
            raise ValueError(f"fusion_mode must be in {self.VALID_MODES}, got {fusion_mode!r}")
        self.fusion_mode = fusion_mode
        self.hidden_size = int(hidden_size)
        in_dim = hidden_size * 2 if fusion_mode == "concat_only" else hidden_size * 4

        self.gate_proj = nn.Linear(in_dim, hidden_size)
        # Initialize gate bias slightly negative so early training trusts pretrained text first.
        nn.init.constant_(self.gate_proj.bias, -1.5)
        self.update_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        pooled_text: torch.Tensor,
        emoji_repr: torch.Tensor,
        presence_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fusion_mode == "off":
            return pooled_text, pooled_text.new_zeros(pooled_text.size(0))

        if self.fusion_mode == "concat_only":
            z_int = torch.cat([pooled_text, emoji_repr], dim=-1)
        else:
            congruence = pooled_text * emoji_repr
            incongruity = torch.abs(pooled_text - emoji_repr)
            z_int = torch.cat([pooled_text, emoji_repr, congruence, incongruity], dim=-1)

        gate = torch.sigmoid(self.gate_proj(z_int))
        if self.fusion_mode != "no_mask":
            m = presence_mask.to(dtype=gate.dtype).view(-1, 1)
            gate = gate * m

        update = self.update_proj(z_int)
        fused = pooled_text + gate * update
        gate_mean = gate.mean(dim=-1)
        return fused, gate_mean


class PRAGMOHAGEModel(nn.Module):
    """Unified PRAGMO-EMO + HAGE-ML architecture for Q2 fine-grained emotion recognition."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        a_pos: np.ndarray,
        a_neg: np.ndarray,
        symbol_dim: int,
        *,
        fusion_mode: str = "full",
        graph_mode: str = "full",
        use_label_attention: bool = True,
        num_attn_heads: int = 8,
        dropout: float = 0.2,
        proj_dim: int = 256,
        backbone: nn.Module | None = None,
        hidden_size: int | None = None,
        revision: str | None = None,
    ) -> None:
        super().__init__()
        if backbone is not None:
            self.text_encoder = backbone
            if hidden_size is None:
                hidden_size = int(getattr(backbone.config, "hidden_size"))
        else:
            kwargs: dict[str, Any] = {}
            if revision:
                kwargs["revision"] = revision
            config = AutoConfig.from_pretrained(model_name, **kwargs)
            self.text_encoder = AutoModel.from_pretrained(model_name, config=config, **kwargs)
            hidden_size = int(config.hidden_size)

        self.num_labels = int(num_labels)
        self.hidden_size = int(hidden_size)
        self.fusion_mode = fusion_mode
        self.graph_mode = graph_mode
        self.use_label_attention = bool(use_label_attention)

        self.emoji_encoder = ContextAwareEmojiEncoder(
            symbol_dim=symbol_dim,
            hidden_size=self.hidden_size,
            dropout=dropout,
        )
        self.fusion = PresenceGatedIncongruityFusion(
            hidden_size=self.hidden_size,
            fusion_mode=fusion_mode,
            dropout=dropout,
        )

        if self.use_label_attention:
            self.label_attn = LabelQueryCrossAttention(
                num_labels=self.num_labels,
                hidden_size=self.hidden_size,
                num_heads=num_attn_heads,
                dropout=dropout,
            )
            self.label_graph = DualSignedLabelGraphLayer(
                hidden_size=self.hidden_size,
                a_pos=a_pos,
                a_neg=a_neg,
                graph_mode=graph_mode,
                dropout=dropout,
            )
            self.head_dropout = nn.Dropout(dropout)
            self.class_weight = nn.Parameter(torch.empty(self.num_labels, self.hidden_size))
            self.class_bias = nn.Parameter(torch.zeros(self.num_labels))
            nn.init.xavier_uniform_(self.class_weight)
            self.flat_classifier = None
        else:
            self.label_attn = None
            self.label_graph = None
            self.head_dropout = None
            self.class_weight = None
            self.class_bias = None
            self.flat_classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.hidden_size, self.num_labels),
            )

        self.contrastive_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, proj_dim),
        )

    def _decode_head(
        self,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor,
        anchor_repr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_label_attention:
            assert self.label_attn is not None and self.label_graph is not None
            assert self.head_dropout is not None and self.class_weight is not None
            label_states = self.label_attn(token_states, attention_mask, anchor_repr)
            label_states = self.label_graph(label_states)
            logits = (
                torch.einsum("bkd,kd->bk", self.head_dropout(label_states), self.class_weight)
                + self.class_bias
            )
            return logits, label_states

        assert self.flat_classifier is not None
        logits = self.flat_classifier(anchor_repr)
        label_states = anchor_repr.unsqueeze(1).expand(-1, self.num_labels, -1)
        return logits, label_states

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        symbol_embs: torch.Tensor,
        symbol_mask: torch.Tensor,
        symbol_presence: torch.Tensor,
        *,
        compute_counterfactual: bool = False,
        random_emoji_control: bool = False,
    ) -> PRAGMOHAGEOutput:
        encoded = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        token_states = encoded.last_hidden_state
        pooled_text = masked_mean_pool(token_states, attention_mask)

        embs_in = symbol_embs
        if random_emoji_control:
            # Disconfirming test: permute emoji embeddings across emoji-present rows (or
            # draw unit-norm random vectors matched to input scale) while preserving m_e=1.
            present_idx = torch.nonzero(symbol_presence > 0.5, as_tuple=False).view(-1)
            embs_in = symbol_embs.clone()
            if present_idx.numel() > 1:
                perm = present_idx[torch.randperm(present_idx.numel(), device=symbol_embs.device)]
                embs_in[present_idx] = symbol_embs[perm]
            elif present_idx.numel() == 1:
                embs_in[present_idx] = torch.randn_like(embs_in[present_idx])

        emoji_repr = self.emoji_encoder(pooled_text, embs_in, symbol_mask)
        fused_repr, gate_mean = self.fusion(pooled_text, emoji_repr, symbol_presence)

        logits, label_states = self._decode_head(token_states, attention_mask, fused_repr)
        contrastive_proj = self.contrastive_head(fused_repr)

        stripped_logits: torch.Tensor | None = None
        if compute_counterfactual:
            # Zero extra Transformer FLOPs: run lightweight head with m_e=0 (anchor=pooled_text).
            stripped_logits, _ = self._decode_head(token_states, attention_mask, pooled_text)

        return PRAGMOHAGEOutput(
            logits=logits,
            pooled_text=pooled_text,
            fused_repr=fused_repr,
            contrastive_proj=contrastive_proj,
            label_states=label_states,
            gate_mean=gate_mean,
            stripped_logits=stripped_logits,
        )


def counterfactual_emoji_trust_region_loss(
    fused_logits: torch.Tensor,
    stripped_logits: torch.Tensor,
    symbol_presence: torch.Tensor,
    *,
    margin: float = 0.25,
    task_type: str = "multi_label",
) -> torch.Tensor:
    """Trust-region counterfactual regularizer over emoji-present utterances.

    Penalizes excessive uncalibrated divergence between emoji-fused and emoji-stripped
    predictions beyond a pragmatic margin (preventing noisy decorative emojis from
    destabilizing multi-label probabilities while allowing genuine incongruity shifts).
    """
    present = symbol_presence > 0.5
    if not present.any():
        return fused_logits.new_tensor(0.0, dtype=torch.float32)

    with torch.amp.autocast(device_type=fused_logits.device.type, enabled=False):
        fa = fused_logits[present].float()
        fb = stripped_logits[present].detach().float()

        if task_type == "single_label":
            pa = F.log_softmax(fa, dim=-1)
            pb = F.softmax(fb, dim=-1)
            div = F.kl_div(pa, pb, reduction="none").sum(dim=-1)
        else:
            pa = torch.sigmoid(fa).clamp(1e-6, 1.0 - 1e-6)
            pb = torch.sigmoid(fb).clamp(1e-6, 1.0 - 1e-6)
            div = (pa * torch.log(pa / pb) + (1.0 - pa) * torch.log((1.0 - pa) / (1.0 - pb))).mean(dim=-1)

        excess = F.relu(div - margin)
        return excess.mean()


class PRAGMOHAGELoss(nn.Module):
    """Unified loss for PRAGMO-HAGE = HAGEMLLoss + Counterfactual Emoji Regularizer."""

    def __init__(
        self,
        train_targets: np.ndarray,
        similarity_matrix: np.ndarray,
        config: HAGELossConfig,
        *,
        cf_weight: float = 0.05,
        cf_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.base_loss = HAGEMLLoss(train_targets, similarity_matrix, config)
        self.cf_weight = float(cf_weight)
        self.cf_margin = float(cf_margin)
        self.task_type = config.task_type

    def forward(
        self,
        out_a: PRAGMOHAGEOutput,
        targets: torch.Tensor,
        symbol_presence: torch.Tensor,
        out_b: PRAGMOHAGEOutput | None = None,
    ) -> dict[str, torch.Tensor]:
        hage_a = HAGEOutput(out_a.logits, out_a.pooled_text, out_a.contrastive_proj, out_a.label_states)
        hage_b = (
            HAGEOutput(out_b.logits, out_b.pooled_text, out_b.contrastive_proj, out_b.label_states)
            if out_b is not None
            else None
        )
        parts = self.base_loss(hage_a, targets, out_b=hage_b)

        cf_val = out_a.logits.new_tensor(0.0)
        if self.cf_weight > 0.0 and out_a.stripped_logits is not None:
            cf_val = counterfactual_emoji_trust_region_loss(
                out_a.logits,
                out_a.stripped_logits,
                symbol_presence,
                margin=self.cf_margin,
                task_type=self.task_type,
            )

        total = parts["loss"] + self.cf_weight * cf_val
        return {
            "loss": total,
            "cls_loss": parts["cls_loss"],
            "ad_con_loss": parts["ad_con_loss"],
            "rdrop_loss": parts["rdrop_loss"],
            "cf_loss": cf_val,
        }
