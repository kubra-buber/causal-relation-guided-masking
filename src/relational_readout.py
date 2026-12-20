"""Optional relational pair feature construction and capacity accounting for Stage 8A.

Isolates the effect of explicit pairwise interaction features while keeping the
original concatenation readout ``concat(h_A, h_B)`` as the exact default:
  - ``concat``:     ``[h_A; h_B]``                       (dim = 2H = 1536)
  - ``relational``: ``[h_A; h_B; h_A - h_B; h_A * h_B]`` (dim = 4H = 3072)

No gold causal flags, relation labels, event types, distance embeddings, or
graph attention mechanisms are ever introduced.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

PAIR_REPRESENTATION_MODES: Tuple[str, str] = ("concat", "relational")


def validate_pair_representation(pair_representation: str) -> str:
    mode = str(pair_representation)
    if mode not in PAIR_REPRESENTATION_MODES:
        raise ValueError(
            f"Unsupported pair_representation={mode!r}; expected one of {PAIR_REPRESENTATION_MODES}."
        )
    return mode


def compute_pair_feature_dim(hidden_size: int, pair_representation: str = "concat") -> int:
    """Return input dimension to the pair MLP for the requested pair representation."""
    mode = validate_pair_representation(pair_representation)
    if mode == "concat":
        return 2 * int(hidden_size)
    return 4 * int(hidden_size)


def build_pair_features(
    h_src: torch.Tensor,
    h_tgt: torch.Tensor,
    pair_representation: str = "concat",
) -> torch.Tensor:
    """Construct directional pair feature tensor from contextual source & target trigger embeddings.

    Args:
        h_src: ``(..., H)`` contextual source event trigger embedding(s).
        h_tgt: ``(..., H)`` contextual target event trigger embedding(s).
        pair_representation: ``"concat"`` or ``"relational"``.

    Returns:
        ``(..., 2H)`` for ``"concat"`` or ``(..., 4H)`` for ``"relational"``
        (``[h_src; h_tgt; h_src - h_tgt; h_src * h_tgt]``).
    """
    mode = validate_pair_representation(pair_representation)
    if h_src.shape != h_tgt.shape:
        raise ValueError(f"h_src and h_tgt shapes must match, got {tuple(h_src.shape)} vs {tuple(h_tgt.shape)}")
    if mode == "concat":
        return torch.cat([h_src, h_tgt], dim=-1)
    diff = h_src - h_tgt
    prod = h_src * h_tgt
    return torch.cat([h_src, h_tgt, diff, prod], dim=-1)


def count_pair_head_parameters(
    hidden_size: int,
    mlp_hidden_size: int,
    pair_representation: str = "concat",
) -> Dict[str, int]:
    """Compute exact trainable parameter counts for Linear(in_dim, H_mlp) -> GELU -> Dropout -> Linear(H_mlp, 1)."""
    in_dim = compute_pair_feature_dim(hidden_size, pair_representation)
    h_mlp = int(mlp_hidden_size)
    layer1_weight = in_dim * h_mlp
    layer1_bias = h_mlp
    layer2_weight = h_mlp * 1
    layer2_bias = 1
    total = layer1_weight + layer1_bias + layer2_weight + layer2_bias
    return {
        "pair_representation": validate_pair_representation(pair_representation),
        "input_dim": in_dim,
        "mlp_hidden_size": h_mlp,
        "layer1_params": layer1_weight + layer1_bias,
        "layer2_params": layer2_weight + layer2_bias,
        "total_pair_head_params": total,
    }
