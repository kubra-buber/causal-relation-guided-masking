"""Focused automated unit and verification tests for Stage 7 audit, representation analysis, and probes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.diagnostic_probes import _exact_auroc, fit_l2_logistic_regression
from src.representation_analysis import linear_cka, paired_representation_metrics
from src.stage7_audit import _compute_param_distance_metrics, compute_encoder_no_pooler_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_linear_cka_matches_naive_gram_formula_and_is_scale_rotation_invariant() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 16))
    y = rng.normal(size=(80, 16))

    # Naive N x N centered Gram matrix formula
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    kx = xc @ xc.T
    ky = yc @ yc.T
    naive = float(np.sum(kx * ky) / math.sqrt(np.sum(kx * kx) * np.sum(ky * ky)))

    fast = linear_cka(x, y, max_samples=0)
    assert abs(fast - naive) < 1e-10
    assert abs(linear_cka(x, x, max_samples=0) - 1.0) < 1e-10

    # Random orthogonal rotation + isotropic scaling preserves Linear CKA == 1.0
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    x_rot = 3.7 * (x @ q) + 12.5
    assert abs(linear_cka(x, x_rot, max_samples=0) - 1.0) < 1e-10


def test_paired_representation_metrics_analytical() -> None:
    x = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    y = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    same = paired_representation_metrics(x, y, cka_max_samples=0)
    assert same["n_samples"] == 2
    assert abs(same["cosine_mean"] - 1.0) < 1e-9
    assert abs(same["rel_l2_mean"] - 0.0) < 1e-9
    assert abs(same["linear_cka"] - 1.0) < 1e-9

    # Orthogonal vector pairs: cosine = 0, rel_l2 = sqrt(2)
    z = np.array([[-4.0, 3.0], [5.0, 0.0]], dtype=np.float32)
    orth = paired_representation_metrics(x, z, cka_max_samples=0)
    assert abs(orth["cosine_mean"] - 0.0) < 1e-9
    assert abs(orth["rel_l2_mean"] - math.sqrt(2.0)) < 1e-9


def test_l2_logistic_regression_convex_deterministic_and_accurate() -> None:
    rng = np.random.default_rng(42)
    n = 300
    d = 12
    x_pos = rng.normal(loc=1.5, scale=0.6, size=(n // 2, d))
    x_neg = rng.normal(loc=-1.5, scale=0.6, size=(n // 2, d))
    x_tr = np.vstack([x_pos, x_neg])
    y_tr = np.array([1] * (n // 2) + [0] * (n // 2), dtype=np.int64)

    x_ev = np.vstack(
        [
            rng.normal(loc=1.5, scale=0.6, size=(50, d)),
            rng.normal(loc=-1.5, scale=0.6, size=(50, d)),
        ]
    )
    y_ev = np.array([1] * 50 + [0] * 50, dtype=np.int64)

    logits1, probs1 = fit_l2_logistic_regression(x_tr, y_tr, x_ev, c_reg=1.0, max_iter=500)
    logits2, probs2 = fit_l2_logistic_regression(x_tr, y_tr, x_ev, c_reg=1.0, max_iter=500)
    assert np.allclose(logits1, logits2, atol=1e-12)
    assert np.allclose(probs1, probs2, atol=1e-12)
    assert _exact_auroc(probs1, y_ev) > 0.99


def test_encoder_no_pooler_sha256_ignores_pooler_only() -> None:
    class DummyEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.pooler = nn.Linear(4, 4)

    m = DummyEnc()
    h0 = compute_encoder_no_pooler_sha256(m)
    with torch.no_grad():
        m.pooler.weight.add_(10.0)
    h1 = compute_encoder_no_pooler_sha256(m)
    assert h0 == h1

    with torch.no_grad():
        m.encoder.weight.add_(1e-3)
    h2 = compute_encoder_no_pooler_sha256(m)
    assert h2 != h0


def test_param_distance_metrics_exact() -> None:
    a = {"w": torch.tensor([3.0, 4.0])}
    b = {"w": torch.tensor([3.0, 0.0])}
    m = _compute_param_distance_metrics(a, b, ["w"])
    assert m["num_params"] == 2
    assert abs(m["abs_l2_diff"] - 4.0) < 1e-9
    assert abs(m["rel_l2_diff"] - (4.0 / 3.0)) < 1e-9
    assert abs(m["cosine_similarity"] - (9.0 / 15.0)) < 1e-9
    assert abs(m["rms_change"] - math.sqrt(8.0)) < 1e-9


def test_stage7_generated_artifacts_and_heldout_isolation() -> None:
    summary_path = REPO_ROOT / "reports/stage7/summary.json"
    if not summary_path.exists():
        pytest.skip("Stage 7 audit has not been executed yet.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["held_out_eval_accessed"] is False
    assert summary["data_and_annotation_audit"]["split_disjointness"]["all_disjoint"] is True
    assert summary["masking_and_exposure_audit"]["all_invariants_zero_violations"] is True
    assert summary["evaluation_and_agreement_audit"]["all_recomputed_exact_match"] is True
    assert summary["checkpoint_and_parameter_audit"]["summary_checks"]["all_transfer_checks_bit_exact"] is True

    for csv_name in [
        "checkpoint_verification.csv",
        "parameter_distances.csv",
        "representation_similarity.csv",
        "masking_exposure_analysis.csv",
        "diagnostic_probe_results.csv",
        "prediction_agreement.csv",
        "recomputed_metrics.csv",
    ]:
        p = REPO_ROOT / "reports/stage7" / csv_name
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty {p}"

    for fig_stem, paths in summary["figures"].items():
        assert Path(paths["png"]).exists(), f"Missing PNG for {fig_stem}"
        assert Path(paths["pdf"]).exists(), f"Missing PDF for {fig_stem}"
