"""Minimal neural directional event-causality classifier over DistilRoBERTa-base.

Architecture (deliberately simple to isolate intermediate MLM pretraining effects):
  1. Encode each unmasked input window ONCE with DistilRoBERTa-base (hidden_size=768).
  2. Mean-pool final contextual hidden states over each complete trigger subword span.
  3. Construct ordered directional pair representations concat(h_A, h_B) (dim=1536) for
     valid pairs ONLY (excluding padded pairs).
  4. Apply a small shared MLP: Linear(1536, 256) -> GELU -> Dropout(0.1) -> Linear(256, 1).

Supports both:
  - Mode A: Frozen encoder probe (encoder params frozen & permanently in eval() mode).
  - Mode B: End-to-end fine-tuning (encoder + MLP updated jointly).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoConfig, AutoModel

from src.relational_readout import (
    build_pair_features,
    compute_pair_feature_dim,
    validate_pair_representation,
)


@dataclass
class DownstreamModelConfig:
    """Serializable architecture configuration for EventCausalityClassifier."""

    encoder_checkpoint: str = "distilroberta-base"
    hidden_size: int = 768
    mlp_hidden_size: int = 256
    mlp_dropout: float = 0.1
    pair_representation: str = "concat"
    freeze_encoder: bool = False
    pair_chunk_size: int = 2048
    pair_head_grad_checkpoint: bool = False
    encoder_gradient_checkpointing: bool = False


class EventCausalityClassifier(nn.Module):
    """Window-level encoder + trigger mean pooling + ordered pair MLP classifier."""

    def __init__(
        self,
        encoder_checkpoint: str = "distilroberta-base",
        mlp_hidden_size: int = 256,
        mlp_dropout: float = 0.1,
        freeze_encoder: bool = False,
        pair_chunk_size: int = 2048,
        pair_head_grad_checkpoint: bool = False,
        encoder_gradient_checkpointing: bool = False,
        pretrained: bool = True,
        pair_representation: str = "concat",
    ) -> None:
        super().__init__()
        pair_representation = validate_pair_representation(pair_representation)
        if pretrained:
            # Preserve global PyTorch RNG across pretrained encoder loading so missing
            # unused weights (e.g. pooler.dense in MLM checkpoints) never perturb
            # pair_head initialization or downstream dropout RNG relative to M0.
            cpu_rng_state = torch.get_rng_state()
            cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            self.encoder = AutoModel.from_pretrained(encoder_checkpoint)
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
        else:
            enc_cfg = AutoConfig.from_pretrained(encoder_checkpoint)
            self.encoder = AutoModel.from_config(enc_cfg)

        hidden_size = int(self.encoder.config.hidden_size)
        self.model_config = DownstreamModelConfig(
            encoder_checkpoint=str(encoder_checkpoint),
            hidden_size=hidden_size,
            mlp_hidden_size=int(mlp_hidden_size),
            mlp_dropout=float(mlp_dropout),
            pair_representation=pair_representation,
            freeze_encoder=bool(freeze_encoder),
            pair_chunk_size=int(pair_chunk_size),
            pair_head_grad_checkpoint=bool(pair_head_grad_checkpoint),
            encoder_gradient_checkpointing=bool(encoder_gradient_checkpointing),
        )

        pair_in_dim = compute_pair_feature_dim(hidden_size, pair_representation)
        self.pair_head = nn.Sequential(
            nn.Linear(pair_in_dim, mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_hidden_size, 1),
        )

        if encoder_gradient_checkpointing and not freeze_encoder:
            self.encoder.gradient_checkpointing_enable()

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True) -> "EventCausalityClassifier":
        """Ensure frozen encoder stays permanently in eval() mode to disable encoder dropout."""
        super().train(mode)
        if self.model_config.freeze_encoder:
            self.encoder.eval()
        return self

    @staticmethod
    def pool_mentions(
        hidden_states: torch.Tensor,
        mention_spans: torch.Tensor,
        mention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized mean pooling over complete trigger subword spans.

        Args:
            hidden_states: ``(B, L, H)`` final contextual hidden states.
            mention_spans: ``(B, M, 2)`` half-open ``[start, end)`` subword spans.
            mention_mask: ``(B, M)`` boolean mask (``True`` for real mentions).

        Returns:
            ``(B, M, H)`` mean-pooled mention representations (exact zeros for padded mentions).
        """
        _, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        pos = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        starts = mention_spans[:, :, 0].unsqueeze(-1)  # (B, M, 1)
        ends = mention_spans[:, :, 1].unsqueeze(-1)    # (B, M, 1)

        in_span = (pos >= starts) & (pos < ends) & mention_mask.unsqueeze(-1)  # (B, M, L)
        weights = in_span.to(dtype=hidden_states.dtype)
        lengths = weights.sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, M, 1)
        pooled = torch.bmm(weights, hidden_states) / lengths
        # Zero out padded mentions cleanly
        pooled = pooled * mention_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
        return pooled

    def _score_pair_chunk(self, h_src: torch.Tensor, h_tgt: torch.Tensor) -> torch.Tensor:
        pair_repr = build_pair_features(
            h_src, h_tgt, pair_representation=self.model_config.pair_representation
        )
        return self.pair_head(pair_repr).squeeze(-1)   # (C,)

    def score_flat_pairs(
        self,
        h_src: torch.Tensor,
        h_tgt: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Score flat valid pair tensors ``h_src, h_tgt`` of shape ``(V, H)`` -> ``(V,)`` logits."""
        num_valid = h_src.shape[0]
        if num_valid == 0:
            return h_src.new_empty((0,), dtype=torch.float32)

        csize = self.model_config.pair_chunk_size if chunk_size is None else int(chunk_size)
        use_ckpt = (
            self.model_config.pair_head_grad_checkpoint
            and self.training
            and torch.is_grad_enabled()
        )

        if csize <= 0 or num_valid <= csize:
            if use_ckpt:
                return grad_checkpoint(self._score_pair_chunk, h_src, h_tgt, use_reentrant=False)
            return self._score_pair_chunk(h_src, h_tgt)

        chunks: List[torch.Tensor] = []
        for s in range(0, num_valid, csize):
            e = min(s + csize, num_valid)
            hs_c = h_src[s:e]
            ht_c = h_tgt[s:e]
            if use_ckpt:
                logits_c = grad_checkpoint(self._score_pair_chunk, hs_c, ht_c, use_reentrant=False)
            else:
                logits_c = self._score_pair_chunk(hs_c, ht_c)
            chunks.append(logits_c)
        return torch.cat(chunks, dim=0)

    def score_valid_pairs(
        self,
        mention_repr: torch.Tensor,
        pair_src_idx: torch.Tensor,
        pair_tgt_idx: torch.Tensor,
        pair_mask: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract valid pairs ONLY from padded batch tensors and score them.

        Returns:
            ``(valid_logits, batch_indices, pair_slot_indices)``.
        """
        b_idx, p_idx = torch.nonzero(pair_mask, as_tuple=True)
        if b_idx.numel() == 0:
            return mention_repr.new_empty((0,), dtype=torch.float32), b_idx, p_idx

        src_m = pair_src_idx[b_idx, p_idx]
        tgt_m = pair_tgt_idx[b_idx, p_idx]
        h_src = mention_repr[b_idx, src_m]
        h_tgt = mention_repr[b_idx, tgt_m]
        logits = self.score_flat_pairs(h_src, h_tgt, chunk_size=chunk_size)
        return logits, b_idx, p_idx

    def encode_and_pool(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mention_spans: torch.Tensor,
        mention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run DistilRoBERTa-base ONCE per window and mean-pool valid trigger spans."""
        if self.model_config.freeze_encoder:
            with torch.no_grad():
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                hidden = outputs.last_hidden_state
            mention_repr = self.pool_mentions(hidden, mention_spans, mention_mask).detach()
        else:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            mention_repr = self.pool_mentions(hidden, mention_spans, mention_mask)
        return mention_repr

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mention_spans: torch.Tensor,
        mention_mask: torch.Tensor,
        pair_src_idx: torch.Tensor,
        pair_tgt_idx: torch.Tensor,
        pair_mask: torch.Tensor,
        pair_labels: Optional[torch.Tensor] = None,
        pos_weight: Optional[float] = None,
        chunk_size: Optional[int] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Forward pass scoring valid pairs only and optionally computing summed & mean BCE loss."""
        mention_repr = self.encode_and_pool(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mention_spans=mention_spans,
            mention_mask=mention_mask,
        )
        valid_logits, b_idx, p_idx = self.score_valid_pairs(
            mention_repr=mention_repr,
            pair_src_idx=pair_src_idx,
            pair_tgt_idx=pair_tgt_idx,
            pair_mask=pair_mask,
            chunk_size=chunk_size,
        )

        valid_labels: Optional[torch.Tensor] = None
        loss_sum: Optional[torch.Tensor] = None
        loss_mean: Optional[torch.Tensor] = None

        if pair_labels is not None:
            if b_idx.numel() > 0:
                valid_labels = pair_labels[b_idx, p_idx]
                assert torch.all((valid_labels == 0) | (valid_labels == 1)), (
                    "Found invalid/padded label (-100) inside pair_mask==True!"
                )
                pw_tensor = (
                    torch.tensor([float(pos_weight)], device=valid_logits.device, dtype=torch.float32)
                    if pos_weight is not None
                    else None
                )
                # Always compute BCE in FP32 for numerical stability under AMP FP16
                loss_sum = F.binary_cross_entropy_with_logits(
                    valid_logits.float(),
                    valid_labels.float(),
                    pos_weight=pw_tensor,
                    reduction="sum",
                )
                loss_mean = loss_sum / float(b_idx.numel())
            else:
                valid_labels = pair_labels.new_empty((0,))
                loss_sum = valid_logits.sum() * 0.0
                loss_mean = loss_sum

        return {
            "valid_logits": valid_logits,
            "valid_labels": valid_labels,
            "batch_indices": b_idx,
            "pair_slot_indices": p_idx,
            "num_valid_pairs": int(b_idx.numel()),
            "loss_sum": loss_sum,
            "loss_mean": loss_mean,
        }

    def save_checkpoint(self, save_dir: Path, extra_metadata: Optional[Dict] = None) -> Path:
        """Save model weights and architecture config to ``save_dir``."""
        save_dir.mkdir(parents=True, exist_ok=True)
        cfg_payload = asdict(self.model_config)
        if extra_metadata:
            cfg_payload["extra_metadata"] = extra_metadata
        (save_dir / "model_config.json").write_text(
            json.dumps(cfg_payload, indent=2), encoding="utf-8"
        )
        if self.model_config.freeze_encoder:
            # In frozen mode, save pair_head weights cleanly (compact!) + encoder_checkpoint ref
            torch.save(
                {"pair_head_state_dict": self.pair_head.state_dict(), "full_state": False},
                save_dir / "model_state.pt",
            )
        else:
            torch.save(
                {"model_state_dict": self.state_dict(), "full_state": True},
                save_dir / "model_state.pt",
            )
        return save_dir

    @classmethod
    def load_checkpoint(
        cls,
        load_dir: Path,
        device: torch.device | str = "cpu",
    ) -> Tuple["EventCausalityClassifier", Dict]:
        """Reload a saved EventCausalityClassifier checkpoint with exact weights & config."""
        cfg_payload = json.loads((load_dir / "model_config.json").read_text(encoding="utf-8"))
        extra = cfg_payload.pop("extra_metadata", {})
        state_bundle = torch.load(load_dir / "model_state.pt", map_location="cpu", weights_only=True)
        full_state = bool(state_bundle.get("full_state", True))

        model = cls(
            encoder_checkpoint=cfg_payload["encoder_checkpoint"],
            mlp_hidden_size=int(cfg_payload["mlp_hidden_size"]),
            mlp_dropout=float(cfg_payload["mlp_dropout"]),
            freeze_encoder=bool(cfg_payload["freeze_encoder"]),
            pair_chunk_size=int(cfg_payload["pair_chunk_size"]),
            pair_head_grad_checkpoint=bool(cfg_payload.get("pair_head_grad_checkpoint", False)),
            encoder_gradient_checkpointing=bool(cfg_payload.get("encoder_gradient_checkpointing", False)),
            pretrained=(not full_state),
            pair_representation=str(cfg_payload.get("pair_representation", "concat")),
        )
        if full_state:
            model.load_state_dict(state_bundle["model_state_dict"], strict=True)
        else:
            model.pair_head.load_state_dict(state_bundle["pair_head_state_dict"], strict=True)
        model.to(device)
        return model, extra
