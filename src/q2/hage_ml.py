"""HAGE-ML: Dual-Signed Asymmetric Label-Graph & Affective-Distance Multi-Label Model.

Components:
1. ``LabelQueryCrossAttention``: K learnable label queries cross-attend over token
   hidden states H (B, L, d), fused with masked mean-pooled text via a residual path.
2. ``DualSignedLabelGraphLayer``: Propagates positive directional entailment (A_pos)
   and soft negative mutual exclusion (A_neg) with learnable bounded gates. Supports
   clean ablation modes: ``full``, ``no_neg``, ``no_pos``, ``none``, ``randomized``.
3. ``AffectiveDistanceMultiLabelContrastiveLoss``: Vectorized PyTorch multi-label
   contrastive objective weighting positives by soft taxonomic overlap omega_{ab} and
   attenuating negative repulsion for semantically close emotions (fixing false-negative
   collapse observed in TACO and MulSupCon).
4. ``HAGEMLLoss``: Combines primary classification loss (wbce, bce, asl_cb, ce) with
   optional R-Drop KL regularization and affective-distance contrastive supervision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.core.losses import AsymmetricLoss, effective_number_class_weights
from src.core.model import masked_mean_pool


class HAGEOutput(NamedTuple):
    logits: torch.Tensor  # (B, K)
    pooled_text: torch.Tensor  # (B, d)
    contrastive_proj: torch.Tensor  # (B, d_proj)
    label_states: torch.Tensor  # (B, K, d)


class LabelQueryCrossAttention(nn.Module):
    """Cross-attend K learnable label queries over token hidden states without sequence bloat."""

    def __init__(
        self,
        num_labels: int,
        hidden_size: int,
        *,
        num_heads: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            # Fallback to largest divisor <= num_heads for small test hidden sizes.
            divisors = [h for h in range(num_heads, 0, -1) if hidden_size % h == 0]
            num_heads = divisors[0]
        self.num_labels = int(num_labels)
        self.hidden_size = int(hidden_size)
        self.label_queries = nn.Parameter(torch.empty(num_labels, hidden_size))
        nn.init.normal_(self.label_queries, mean=0.0, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor,
        pooled_text: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = token_states.size(0)
        queries = self.label_queries.unsqueeze(0).expand(batch_size, -1, -1)
        # MultiheadAttention expects True at PAD positions.
        key_padding_mask = attention_mask == 0
        # Guard against rare all-padding edge cases.
        all_masked = key_padding_mask.all(dim=1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked, 0] = False

        attn_out, _ = self.cross_attn(
            query=queries,
            key=token_states,
            value=token_states,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        # Residual anchors each label representation on pooled_text for smooth early gradients.
        fused = pooled_text.unsqueeze(1) + self.dropout(attn_out)
        return self.norm(fused)


class DualSignedLabelGraphLayer(nn.Module):
    """Asymmetric positive entailment (A_pos) and soft negative exclusion (A_neg) layer."""

    VALID_MODES = ("full", "no_neg", "no_pos", "none", "randomized")

    def __init__(
        self,
        hidden_size: int,
        a_pos: np.ndarray,
        a_neg: np.ndarray,
        *,
        graph_mode: str = "full",
        dropout: float = 0.2,
        init_gate: float = 0.15,
    ) -> None:
        super().__init__()
        if graph_mode not in self.VALID_MODES:
            raise ValueError(f"graph_mode must be in {self.VALID_MODES}, got {graph_mode!r}")
        self.graph_mode = graph_mode
        self.register_buffer("a_pos", torch.tensor(a_pos, dtype=torch.float32))
        self.register_buffer("a_neg", torch.tensor(a_neg, dtype=torch.float32))

        self.w_pos = nn.Linear(hidden_size, hidden_size)
        self.w_neg = nn.Linear(hidden_size, hidden_size)
        # Initialize softplus raw gate so softplus(raw) ~= init_gate.
        init_raw = float(np.log(np.expm1(max(init_gate, 1e-4))))
        self.raw_gate_pos = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        self.raw_gate_neg = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, label_states: torch.Tensor) -> torch.Tensor:
        if self.graph_mode == "none":
            return label_states

        delta = torch.zeros_like(label_states)
        if self.graph_mode in {"full", "no_neg", "randomized"}:
            # Propagate incoming entailment: A_pos^T aggregates messages from source j -> target i
            # when A_pos[j, i] = P(y_i=1 | y_j=1).
            agg_pos = torch.einsum("ij,bjd->bid", self.a_pos.t(), label_states)
            gate_pos = F.softplus(self.raw_gate_pos)
            delta = delta + gate_pos * self.dropout(F.gelu(self.w_pos(agg_pos)))

        if self.graph_mode in {"full", "no_pos", "randomized"}:
            agg_neg = torch.einsum("ij,bjd->bid", self.a_neg, label_states)
            gate_neg = F.softplus(self.raw_gate_neg)
            delta = delta - gate_neg * self.dropout(F.gelu(self.w_neg(agg_neg)))

        return self.norm(label_states + delta)


class HAGEMLModel(nn.Module):
    """Encoder + Label-Query Cross-Attention + Dual-Signed Label Graph + Contrastive Head."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        a_pos: np.ndarray,
        a_neg: np.ndarray,
        *,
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
        self.use_label_attention = bool(use_label_attention)
        self.graph_mode = graph_mode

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

        # Projection head for Affective-Distance Multi-Label Contrastive Loss.
        self.contrastive_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, proj_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **_: Any,
    ) -> HAGEOutput:
        encoded = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        token_states = encoded.last_hidden_state
        pooled_text = masked_mean_pool(token_states, attention_mask)
        contrastive_proj = self.contrastive_head(pooled_text)

        if self.use_label_attention:
            assert self.label_attn is not None and self.label_graph is not None
            assert self.head_dropout is not None and self.class_weight is not None
            label_states = self.label_attn(token_states, attention_mask, pooled_text)
            label_states = self.label_graph(label_states)
            logits = (
                torch.einsum("bkd,kd->bk", self.head_dropout(label_states), self.class_weight)
                + self.class_bias
            )
        else:
            assert self.flat_classifier is not None
            logits = self.flat_classifier(pooled_text)
            label_states = pooled_text.unsqueeze(1).expand(-1, self.num_labels, -1)

        return HAGEOutput(
            logits=logits,
            pooled_text=pooled_text,
            contrastive_proj=contrastive_proj,
            label_states=label_states,
        )


def compute_batch_affective_similarity_torch(
    targets: torch.Tensor,
    similarity_matrix: torch.Tensor,
) -> torch.Tensor:
    """Vectorized O(B K^2 + B^2 K) batch affective similarity omega_{ab} in [0, 1].

    Matches ``src.q2.taxonomy.compute_sample_affective_similarity`` identically.
    """
    y = targets.float()  # (B, K)
    s = similarity_matrix.to(device=y.device, dtype=y.dtype)  # (K, K)
    batch_size = y.size(0)

    # best_match[b, k] = max_{j: y[b, j] > 0.5} S[k, j]
    # Expand y to (B, 1, K) and multiply by S (1, K, K) -> max over last dim j.
    y_bin = (y > 0.5).to(dtype=y.dtype)
    best_match = (y_bin.unsqueeze(1) * s.unsqueeze(0)).max(dim=-1).values  # (B, K)

    card = y_bin.sum(dim=1)  # (B,)
    safe_card = card.clamp_min(1.0)
    sim_ab = (y_bin @ best_match.t()) / safe_card.unsqueeze(1)  # (B, B)
    omega = 0.5 * (sim_ab + sim_ab.t())

    # Handle empty-label rows cleanly: empty vs empty -> 1.0, empty vs non-empty -> 0.0.
    empty = card <= 0.5
    if empty.any():
        both_empty = empty.unsqueeze(1) & empty.unsqueeze(0)
        one_empty = empty.unsqueeze(1) ^ empty.unsqueeze(0)
        omega = torch.where(one_empty, torch.zeros_like(omega), omega)
        omega = torch.where(both_empty, torch.ones_like(omega), omega)

    eye = torch.eye(batch_size, device=y.device, dtype=torch.bool)
    omega = torch.where(eye, torch.ones_like(omega), omega)
    return omega.clamp(0.0, 1.0)


class AffectiveDistanceMultiLabelContrastiveLoss(nn.Module):
    """Multi-label contrastive loss weighted by continuous taxonomy similarity omega_{ab}.

    - Positive pull between (a, b) scales with omega_{ab} (for omega_{ab} > pos_threshold).
    - Negative repulsion in the InfoNCE denominator scales with affective distance
      w_neg(a, c) = 1 - soft_neg_attenuation * omega_{ac}, avoiding false-negative collapse
      between overlapping/near-synonymous emotions (e.g., anger vs. annoyance).
    - Setting ``uniform_mode=True`` replaces S_tax with I_K for clean ablation.
    """

    def __init__(
        self,
        similarity_matrix: np.ndarray,
        *,
        temperature: float = 0.10,
        pos_threshold: float = 0.25,
        soft_neg_attenuation: float = 0.75,
        uniform_mode: bool = False,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        sim = np.eye(similarity_matrix.shape[0], dtype=np.float32) if uniform_mode else similarity_matrix.astype(np.float32)
        self.register_buffer("similarity_matrix", torch.tensor(sim, dtype=torch.float32))
        self.temperature = float(temperature)
        self.pos_threshold = float(pos_threshold)
        self.soft_neg_attenuation = float(np.clip(soft_neg_attenuation, 0.0, 1.0))

    def forward(self, projections: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        batch_size = projections.size(0)
        if batch_size < 2:
            return projections.new_tensor(0.0, dtype=torch.float32)

        with torch.amp.autocast(device_type=projections.device.type, enabled=False):
            z = F.normalize(projections.float(), p=2, dim=-1)
            logits = (z @ z.t()) / self.temperature  # (B, B) in fp32

            # Mask self-contrast diagonal safely in fp32.
            eye = torch.eye(batch_size, device=projections.device, dtype=torch.bool)
            logits_stable = logits - logits.masked_fill(eye, -1e9).max(dim=1, keepdim=True).values.detach()

            omega = compute_batch_affective_similarity_torch(targets.float(), self.similarity_matrix)
            pos_weights = torch.where((~eye) & (omega > self.pos_threshold), omega, torch.zeros_like(omega))

            # Distance-attenuated denominator: true distant negatives receive weight 1.0,
            # while close/overlapping emotions receive attenuated weight (1 - alpha * omega).
            neg_weights = (1.0 - self.soft_neg_attenuation * omega).clamp_min(1e-3)
            neg_weights = neg_weights.masked_fill(eye, 0.0)

            exp_logits = torch.exp(logits_stable.clamp(min=-40.0, max=40.0))
            neg_sum = (exp_logits * neg_weights).sum(dim=1, keepdim=True)
            log_prob = logits_stable - torch.log((exp_logits + neg_sum).clamp_min(1e-8))

            pos_weight_sum = pos_weights.sum(dim=1)
            valid_anchors = pos_weight_sum > 1e-6
            if not valid_anchors.any():
                return projections.new_tensor(0.0, dtype=torch.float32)

            per_anchor_loss = -(pos_weights * log_prob).sum(dim=1)[valid_anchors] / pos_weight_sum[valid_anchors]
            return per_anchor_loss.mean()


def compute_wbce_pos_weight(train_targets: np.ndarray) -> np.ndarray:
    """Canonical (N - n_k) / max(n_k, 1) positive class weights."""
    n_samples = float(train_targets.shape[0])
    counts = np.maximum(train_targets.sum(axis=0).astype(np.float64), 1.0)
    return ((n_samples - counts) / counts).astype(np.float32)


def rdrop_kl_loss(logits_a: torch.Tensor, logits_b: torch.Tensor, *, task_type: str = "multi_label") -> torch.Tensor:
    """Symmetric KL divergence between two stochastic forward passes (R-Drop) in fp32."""
    with torch.amp.autocast(device_type=logits_a.device.type, enabled=False):
        la = logits_a.float()
        lb = logits_b.float()
        if task_type == "single_label":
            p = F.log_softmax(la, dim=-1)
            q = F.log_softmax(lb, dim=-1)
            p_prob = p.exp()
            q_prob = q.exp()
            kl_pq = F.kl_div(q, p_prob, reduction="batchmean")
            kl_qp = F.kl_div(p, q_prob, reduction="batchmean")
            return 0.5 * (kl_pq + kl_qp)

        pa = torch.sigmoid(la).clamp(1e-6, 1.0 - 1e-6)
        pb = torch.sigmoid(lb).clamp(1e-6, 1.0 - 1e-6)
        kl_ab = pa * torch.log(pa / pb) + (1.0 - pa) * torch.log((1.0 - pa) / (1.0 - pb))
        kl_ba = pb * torch.log(pb / pa) + (1.0 - pb) * torch.log((1.0 - pb) / (1.0 - pa))
        return 0.5 * (kl_ab + kl_ba).mean()


@dataclass(frozen=True)
class HAGELossConfig:
    primary_loss: str = "wbce"  # wbce | bce | asl_cb | ce
    task_type: str = "multi_label"
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05
    cb_beta: float = 0.999
    ad_con_weight: float = 0.10
    ad_con_temperature: float = 0.10
    ad_con_uniform_mode: bool = False
    rdrop_alpha: float = 0.0


class HAGEMLLoss(nn.Module):
    """Unified Q2 training loss combining classification, AD-Contrastive, and optional R-Drop."""

    def __init__(
        self,
        train_targets: np.ndarray,
        similarity_matrix: np.ndarray,
        config: HAGELossConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.task_type = config.task_type
        self.ad_con_weight = float(config.ad_con_weight)
        self.rdrop_alpha = float(config.rdrop_alpha)

        if config.task_type == "single_label" or config.primary_loss == "ce":
            self.cls_loss: nn.Module = nn.CrossEntropyLoss()
            self._is_ce = True
        elif config.primary_loss == "wbce":
            pos_w = torch.tensor(compute_wbce_pos_weight(train_targets), dtype=torch.float32)
            self.cls_loss = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            self._is_ce = False
        elif config.primary_loss == "bce":
            self.cls_loss = nn.BCEWithLogitsLoss()
            self._is_ce = False
        elif config.primary_loss == "asl_cb":
            cb_w = torch.tensor(
                effective_number_class_weights(train_targets, beta=config.cb_beta),
                dtype=torch.float32,
            )
            self.cls_loss = AsymmetricLoss(
                gamma_negative=config.asl_gamma_neg,
                gamma_positive=config.asl_gamma_pos,
                probability_clip=config.asl_clip,
                positive_class_weights=cb_w,
            )
            self._is_ce = False
        else:
            raise ValueError(f"Unsupported primary_loss: {config.primary_loss!r}")

        self.ad_con = (
            AffectiveDistanceMultiLabelContrastiveLoss(
                similarity_matrix=similarity_matrix,
                temperature=config.ad_con_temperature,
                uniform_mode=config.ad_con_uniform_mode,
            )
            if self.ad_con_weight > 0.0
            else None
        )

    def _compute_cls(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self._is_ce:
            class_indices = targets.argmax(dim=-1).long()
            return self.cls_loss(logits, class_indices)
        return self.cls_loss(logits, targets.to(dtype=logits.dtype))

    def forward(
        self,
        out_a: HAGEOutput,
        targets: torch.Tensor,
        out_b: HAGEOutput | None = None,
    ) -> dict[str, torch.Tensor]:
        if out_b is not None:
            cls_val = 0.5 * (
                self._compute_cls(out_a.logits, targets) + self._compute_cls(out_b.logits, targets)
            )
            kl_val = rdrop_kl_loss(out_a.logits, out_b.logits, task_type=self.task_type)
            con_val = (
                0.5
                * (
                    self.ad_con(out_a.contrastive_proj, targets)
                    + self.ad_con(out_b.contrastive_proj, targets)
                )
                if self.ad_con is not None
                else out_a.logits.new_tensor(0.0)
            )
        else:
            cls_val = self._compute_cls(out_a.logits, targets)
            kl_val = out_a.logits.new_tensor(0.0)
            con_val = (
                self.ad_con(out_a.contrastive_proj, targets)
                if self.ad_con is not None
                else out_a.logits.new_tensor(0.0)
            )

        total = cls_val + self.ad_con_weight * con_val + self.rdrop_alpha * kl_val
        return {"loss": total, "cls_loss": cls_val, "ad_con_loss": con_val, "rdrop_loss": kl_val}
