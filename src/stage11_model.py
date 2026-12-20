"""Stage 11 Joint MLM + Explicit Directional Causal-Relation Auxiliary Model.

Architecture:
  - Shared DistilRoBERTa-base backbone (``AutoModelForMaskedLM``).
  - Single shared encoder forward pass per microbatch produces token hidden states ``H``.
  - MLM head predicts masked tokens over ``H`` -> ``L_MLM`` (normalized by valid MLM tokens).
  - Lightweight directional event-pair auxiliary head extracts mean-pooled visible trigger spans
    ``h_A, h_B``, forms ``z_AB = concat(h_A, h_B, h_A - h_B, h_A * h_B)``, and passes ``z_AB``
    through ``Linear(3072, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1)`` -> ``L_relation``
    (weight-normalized BCE invariant to sampled pair count).
  - Joint objective: ``L_total = L_MLM + lambda * L_relation``.
  - STRICT SEPARATION: ``save_mlm_only_checkpoint`` exports ONLY ``mlm_model`` (``roberta`` +
    ``lm_head``); the auxiliary relation head is discarded before downstream evaluation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, PreTrainedTokenizerBase


class RelationalAuxHead(nn.Module):
    """Lightweight 2-layer directional event-pair auxiliary head matching relational_h128."""

    def __init__(self, hidden_size: int = 768, mlp_hidden_size: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.mlp_hidden_size = int(mlp_hidden_size)
        self.dropout_p = float(dropout)
        in_dim = 4 * self.hidden_size  # concat(h_A, h_B, h_A - h_B, h_A * h_B)
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.mlp_hidden_size, 1),
        )

    def forward(self, h_src: torch.Tensor, h_tgt: torch.Tensor) -> torch.Tensor:
        """Score ordered pairs (h_src, h_tgt) -> shape (P,) logits."""
        z = torch.cat([h_src, h_tgt, h_src - h_tgt, h_src * h_tgt], dim=-1)
        return self.net(z).squeeze(-1)


def compute_normalized_weighted_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute weight-normalized BCE components ``(weighted_loss_sum, weight_sum)`` in FP32.

    The update-level normalized relation loss is:
        ``L_relation = sum(w_i * BCE(logit_i, y_i)) / sum(w_i)``
    where ``w_i = pos_weight`` if ``y_i == 1`` else ``1.0``.

    Dividing by ``sum(w_i)`` guarantees ``L_relation`` is invariant to the number of sampled pairs
    and evaluates to ``ln(2) ≈ 0.6931`` at zero logits regardless of ``pos_weight`` or pair count.
    """
    if logits.numel() == 0:
        z = logits.float().sum() * 0.0
        return z, logits.new_tensor(0.0, dtype=torch.float32)

    logits_f = logits.float()
    labels_f = labels.float()
    per_elem = F.binary_cross_entropy_with_logits(logits_f, labels_f, reduction="none")
    weights = torch.where(labels_f > 0.5, float(pos_weight), 1.0)
    w_loss_sum = torch.sum(per_elem * weights)
    w_sum = torch.sum(weights)
    return w_loss_sum, w_sum


def pool_trigger_spans_from_hidden(
    hidden_states: torch.Tensor,  # (B, L, H)
    pair_batch_idx: torch.Tensor,  # (P,) long
    src_starts: torch.Tensor,  # (P,) long
    src_ends: torch.Tensor,  # (P,) long (exclusive)
    tgt_starts: torch.Tensor,  # (P,) long
    tgt_ends: torch.Tensor,  # (P,) long (exclusive)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact mean-pooling of variable-length complete trigger spans from ``hidden_states``."""
    device = hidden_states.device
    p = int(pair_batch_idx.numel())
    h_dim = hidden_states.size(-1)
    if p == 0:
        empty = hidden_states.new_empty((0, h_dim))
        return empty, empty

    seq_len = hidden_states.size(1)
    # Vectorized span mean pooling via mask over max span length (triggers are typically 1-4 subwords)
    src_lens = (src_ends - src_starts).clamp(min=1)
    tgt_lens = (tgt_ends - tgt_starts).clamp(min=1)
    max_s = int(src_lens.max().item())
    max_t = int(tgt_lens.max().item())

    offs_s = torch.arange(max_s, device=device).unsqueeze(0)  # (1, max_s)
    pos_s = (src_starts.unsqueeze(1) + offs_s).clamp(max=seq_len - 1)  # (P, max_s)
    mask_s = (offs_s < src_lens.unsqueeze(1)).to(hidden_states.dtype).unsqueeze(-1)  # (P, max_s, 1)
    gather_s = hidden_states[pair_batch_idx.unsqueeze(1), pos_s]  # (P, max_s, H)
    h_src = (gather_s * mask_s).sum(dim=1) / src_lens.to(hidden_states.dtype).unsqueeze(-1)

    offs_t = torch.arange(max_t, device=device).unsqueeze(0)
    pos_t = (tgt_starts.unsqueeze(1) + offs_t).clamp(max=seq_len - 1)
    mask_t = (offs_t < tgt_lens.unsqueeze(1)).to(hidden_states.dtype).unsqueeze(-1)
    gather_t = hidden_states[pair_batch_idx.unsqueeze(1), pos_t]
    h_tgt = (gather_t * mask_t).sum(dim=1) / tgt_lens.to(hidden_states.dtype).unsqueeze(-1)
    return h_src, h_tgt


class JointMLMRelationalModel(nn.Module):
    """Shared DistilRoBERTa-base MLM backbone + discardable directional event-pair auxiliary head."""

    def __init__(
        self,
        mlm_model: AutoModelForMaskedLM,
        aux_hidden_size: int = 128,
        aux_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mlm_model = mlm_model
        enc_hidden = int(mlm_model.config.hidden_size)
        self.aux_head = RelationalAuxHead(
            hidden_size=enc_hidden,
            mlp_hidden_size=aux_hidden_size,
            dropout=aux_dropout,
        )

    @property
    def encoder(self) -> nn.Module:
        return self.mlm_model.roberta

    def forward_shared(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mlm_labels: torch.Tensor,
        pair_batch_idx: Optional[torch.Tensor] = None,
        src_starts: Optional[torch.Tensor] = None,
        src_ends: Optional[torch.Tensor] = None,
        tgt_starts: Optional[torch.Tensor] = None,
        tgt_ends: Optional[torch.Tensor] = None,
        pair_labels: Optional[torch.Tensor] = None,
        aux_pos_weight: float = 4.0,
        compute_aux: bool = True,
    ) -> Dict[str, torch.Tensor | int]:
        """Single shared encoder forward pass returning MLM & auxiliary relational loss terms."""
        enc_out = self.mlm_model.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = enc_out.last_hidden_state  # (B, L, H)

        # MLM branch (exact token-level CE sum in FP32)
        mlm_logits = self.mlm_model.lm_head(hidden)
        vocab = mlm_logits.size(-1)
        flat_labels = mlm_labels.view(-1)
        valid_mlm_mask = flat_labels != -100
        num_mlm_tokens = int(valid_mlm_mask.sum().item())
        if num_mlm_tokens > 0:
            mlm_loss_sum = F.cross_entropy(
                mlm_logits.view(-1, vocab)[valid_mlm_mask].float(),
                flat_labels[valid_mlm_mask],
                reduction="sum",
            )
        else:
            mlm_loss_sum = mlm_logits.float().sum() * 0.0

        # Auxiliary directional relation branch on the exact same hidden states
        if (
            compute_aux
            and pair_batch_idx is not None
            and pair_batch_idx.numel() > 0
            and pair_labels is not None
        ):
            assert src_starts is not None and src_ends is not None
            assert tgt_starts is not None and tgt_ends is not None
            h_src, h_tgt = pool_trigger_spans_from_hidden(
                hidden, pair_batch_idx, src_starts, src_ends, tgt_starts, tgt_ends
            )
            rel_logits = self.aux_head(h_src, h_tgt)
            rel_loss_sum, rel_weight_sum = compute_normalized_weighted_bce(
                rel_logits, pair_labels, pos_weight=aux_pos_weight
            )
            num_rel_pairs = int(pair_batch_idx.numel())
        else:
            rel_logits = hidden.new_empty((0,), dtype=torch.float32)
            rel_loss_sum = hidden.float().sum() * 0.0
            rel_weight_sum = hidden.new_tensor(0.0, dtype=torch.float32)
            num_rel_pairs = 0

        return {
            "mlm_loss_sum": mlm_loss_sum,
            "num_mlm_tokens": num_mlm_tokens,
            "rel_logits": rel_logits,
            "rel_loss_sum": rel_loss_sum,
            "rel_weight_sum": rel_weight_sum,
            "num_rel_pairs": num_rel_pairs,
        }

    def save_mlm_only_checkpoint(
        self,
        out_dir: Path,
        tokenizer: PreTrainedTokenizerBase,
        metadata: Dict[str, object],
    ) -> Path:
        """Save ONLY the MLM backbone + tokenizer (strictly discarding auxiliary relation head)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        self.mlm_model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        meta = dict(metadata)
        meta["aux_head_discarded"] = True
        (out_dir / "mlm_checkpoint_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return out_dir


def measure_objective_gradient_norms(
    joint_model: JointMLMRelationalModel,
    batch: Dict[str, torch.Tensor],
    lambda_rel: float,
    aux_pos_weight: float = 4.0,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Measure exact L2 encoder gradient norms from L_MLM and lambda * L_relation separately.

    Leaves all gradients cleared (``zero_grad(set_to_none=True)``) on exit so calling this
    diagnostic never perturbs training optimizer updates.
    """
    was_training = joint_model.training
    joint_model.eval()  # Deterministic dropout-free gradient comparison across objectives
    enc_params = [p for p in joint_model.encoder.parameters() if p.requires_grad]

    def _l2_norm(grads: Sequence[Optional[torch.Tensor]]) -> float:
        sq = 0.0
        for g in grads:
            if g is not None:
                sq += float(torch.sum(g.float() * g.float()).item())
        return float(math.sqrt(sq))

    joint_model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        out = joint_model.forward_shared(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            mlm_labels=batch["mlm_labels"],
            pair_batch_idx=batch["pair_batch_idx"],
            src_starts=batch["src_starts"],
            src_ends=batch["src_ends"],
            tgt_starts=batch["tgt_starts"],
            tgt_ends=batch["tgt_ends"],
            pair_labels=batch["pair_labels"],
            aux_pos_weight=aux_pos_weight,
            compute_aux=True,
        )
    mlm_loss = out["mlm_loss_sum"] / max(1, int(out["num_mlm_tokens"]))
    rel_w = float(out["rel_weight_sum"].item())
    has_rel = rel_w > 0.0 and int(out["num_rel_pairs"]) > 0
    rel_loss = (out["rel_loss_sum"] / out["rel_weight_sum"]) if has_rel else (mlm_loss * 0.0)

    grads_mlm = torch.autograd.grad(
        mlm_loss, enc_params, retain_graph=has_rel, allow_unused=True
    )
    norm_mlm = _l2_norm(grads_mlm)

    if has_rel:
        grads_rel_raw = torch.autograd.grad(
            rel_loss, enc_params, retain_graph=False, allow_unused=True
        )
        norm_rel_raw = _l2_norm(grads_rel_raw)
        # Cosine similarity between encoder gradients from MLM and Relation
        dot = 0.0
        for gm, gr in zip(grads_mlm, grads_rel_raw):
            if gm is not None and gr is not None:
                dot += float(torch.sum(gm.float() * gr.float()).item())
        grad_cos = dot / max(1e-12, norm_mlm * norm_rel_raw)
    else:
        norm_rel_raw = 0.0
        grad_cos = 0.0

    norm_rel_scaled = float(lambda_rel) * norm_rel_raw
    ratio = norm_rel_scaled / max(1e-12, norm_mlm)

    joint_model.zero_grad(set_to_none=True)
    if was_training:
        joint_model.train()

    return {
        "mlm_loss": round(float(mlm_loss.item()), 6),
        "rel_loss": round(float(rel_loss.item()), 6),
        "total_loss": round(float(mlm_loss.item() + lambda_rel * rel_loss.item()), 6),
        "lambda": float(lambda_rel),
        "enc_grad_norm_mlm": round(norm_mlm, 6),
        "enc_grad_norm_rel_raw": round(norm_rel_raw, 6),
        "enc_grad_norm_rel_scaled": round(norm_rel_scaled, 6),
        "grad_norm_ratio_rel_over_mlm": round(ratio, 6),
        "grad_cosine_mlm_vs_rel": round(grad_cos, 6),
        "num_mlm_tokens": int(out["num_mlm_tokens"]),
        "num_rel_pairs": int(out["num_rel_pairs"]),
    }
