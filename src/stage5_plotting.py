"""Publication-ready matplotlib figures for Stage 5 intermediate MLM pre-training."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "M0": "#264653",
    "M1": "#6c757d",
    "M2": "#1f77b4",
    "M3": "#e76f51",
    "M4": "#2a9d8f",
    "navy": "#1b365d",
    "amber": "#e9c46a",
    "crimson": "#c1121f",
    "light_blue": "#7fb3d5",
    "purple": "#6d597a",
}

METHOD_LABELS = {
    "M0": "M0 (Pretrained, 0 upd)",
    "M1": "M1 (Random MLM)",
    "M2": "M2 (Event MLM)",
    "M3": "M3 (Causal MLM)",
    "M4": "M4 (Shuffled MLM)",
}

MARKERS = {"M1": "o", "M2": "s", "M3": "^", "M4": "D"}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def plot_fig1_mlm_gpu_profiling(
    profiling_rows: Sequence[Dict],
    vram_total_mb: float,
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 1: Peak VRAM and throughput vs. microbatch size for intermediate MLM."""
    lg_rows = [r for r in profiling_rows if r["batching_mode"] == "length_grouped" and not r["oom"]]
    dyn_rows = [r for r in profiling_rows if r["batching_mode"] == "dynamic_shuffle" and not r["oom"]]
    stress_rows = [r for r in profiling_rows if r["batching_mode"] == "long_window_stress" and not r["oom"]]
    oom_rows = [r for r in profiling_rows if r["oom"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel (a): Peak VRAM
    ax = axes[0]
    if lg_rows:
        xs = [r["microbatch_size"] for r in lg_rows]
        ax.plot(xs, [r["peak_allocated_mb"] / 1024 for r in lg_rows], "o-", color=COLORS["M2"], linewidth=2.2, label="Length-Grouped (Allocated)")
        ax.plot(xs, [r["peak_reserved_mb"] / 1024 for r in lg_rows], "s--", color=COLORS["navy"], linewidth=1.8, label="Length-Grouped (Reserved)")
    if stress_rows:
        xs_s = [r["microbatch_size"] for r in stress_rows]
        ax.scatter(xs_s, [r["peak_reserved_mb"] / 1024 for r in stress_rows], marker="X", s=85, color=COLORS["crimson"], zorder=5, label="L=512 Stress (Reserved)")
    for r in oom_rows:
        ax.annotate(
            f"OOM\n(bs={r['microbatch_size']})",
            xy=(r["microbatch_size"], vram_total_mb / 1024),
            xytext=(r["microbatch_size"], vram_total_mb / 1024 - 0.65),
            ha="center",
            fontsize=8,
            color=COLORS["crimson"],
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": COLORS["crimson"]},
        )
    ax.axhline(vram_total_mb / 1024, color=COLORS["crimson"], linestyle=":", linewidth=1.6, label=f"GPU Capacity ({vram_total_mb/1024:.2f} GB)")
    ax.set_xlabel("Microbatch Size (Windows)")
    ax.set_ylabel("Peak CUDA Memory (GB)")
    ax.set_title("(a) Intermediate MLM Peak VRAM (L=512, FP16)")
    all_bs = sorted({r["microbatch_size"] for r in profiling_rows})
    ax.set_xticks(all_bs)
    ax.set_ylim(0, max(6.4, vram_total_mb / 1024 + 0.6))
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Throughput (windows/sec)
    ax2 = axes[1]
    if lg_rows:
        xs = [r["microbatch_size"] for r in lg_rows]
        ys = [r["windows_per_second"] for r in lg_rows]
        ax2.plot(xs, ys, "o-", color=COLORS["M4"], linewidth=2.2, label="Length-Grouped (win/s)")
        for x, y, r in zip(xs, ys, lg_rows):
            ax2.annotate(
                f"{y:.1f}\n({r['padding_overhead_pct']:.1f}% pad)",
                xy=(x, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                color=COLORS["M0"],
            )
    if dyn_rows:
        xs_d = [r["microbatch_size"] for r in dyn_rows]
        ys_d = [r["windows_per_second"] for r in dyn_rows]
        ax2.plot(xs_d, ys_d, "s--", color=COLORS["M1"], linewidth=1.8, label="Dynamic Shuffle (win/s)")
    if stress_rows:
        xs_s = [r["microbatch_size"] for r in stress_rows]
        ys_s = [r["windows_per_second"] for r in stress_rows]
        ax2.scatter(xs_s, ys_s, marker="X", s=85, color=COLORS["M3"], zorder=5, label="L=512 Stress (win/s)")

    ax2.set_xlabel("Microbatch Size (Windows)")
    ax2.set_ylabel("Training Throughput (Windows / sec)")
    ax2.set_title("(b) Intermediate MLM Throughput & Padding")
    ax2.set_xticks(all_bs)
    max_y = max([r["windows_per_second"] for r in profiling_rows if not r["oom"]] + [10.0])
    ax2.set_ylim(0, max_y * 1.25)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    return _save(fig, out_dir, "fig1_mlm_gpu_profiling")


def plot_fig2_mlm_training_loss(
    training_history_by_method: Dict[str, List[Dict]],
    out_dir: Path,
    smooth_window: int = 15,
) -> Dict[str, str]:
    """Fig 2: Training loss trajectories for M1-M4 (clearly noting non-comparability across policies)."""
    fig, ax = plt.subplots(figsize=(9.2, 4.5))

    for method in ("M1", "M2", "M3", "M4"):
        rows = training_history_by_method.get(method, [])
        if not rows:
            continue
        xs = np.array([r["update"] for r in rows], dtype=float)
        ys = np.array([r["train_loss"] for r in rows], dtype=float)
        ax.plot(xs, ys, color=COLORS[method], alpha=0.18, linewidth=1.0)
        # Centered/trailing rolling average
        kernel = np.ones(min(smooth_window, len(ys))) / min(smooth_window, len(ys))
        ys_sm = np.convolve(ys, kernel, mode="valid")
        xs_sm = xs[len(xs) - len(ys_sm) :]
        ax.plot(xs_sm, ys_sm, color=COLORS[method], linewidth=2.2, label=METHOD_LABELS[method])

    ax.set_xlabel("Optimizer Update")
    ax.set_ylabel("Training MLM Cross-Entropy (Per Target)")
    ax.set_title("Intermediate MLM Training Loss (Seed 42; 15-Step Moving Average)\nNote: Policies select different target distributions; training losses are not directly comparable")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    return _save(fig, out_dir, "fig2_mlm_training_loss")


def plot_fig3_mlm_validation_loss(
    validation_rows: Sequence[Dict],
    m0_val: Dict,
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 3: Common fixed internal_dev validation MLM cross-entropy across updates 0..500."""
    fig, ax = plt.subplots(figsize=(8.8, 4.5))

    ax.axhline(
        m0_val["mean_ce"],
        color=COLORS["M0"],
        linestyle="--",
        linewidth=1.6,
        label=f"M0 Baseline (CE={m0_val['mean_ce']:.4f})",
    )
    for method in ("M1", "M2", "M3", "M4"):
        rows = sorted([r for r in validation_rows if r["method"] == method], key=lambda x: x["update"])
        if not rows:
            continue
        xs = [r["update"] for r in rows]
        ys = [r["mean_ce"] for r in rows]
        ax.plot(
            xs,
            ys,
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=2.1,
            markersize=6,
            label=f"{METHOD_LABELS[method]} (500: {ys[-1]:.4f})",
        )

    ax.set_xlabel("Optimizer Update")
    ax.set_ylabel("Common Fixed-Mask Validation CE")
    ax.set_title("Common Internal-Dev Fixed-Mask MLM Validation Loss (N=13,830 Targets)")
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    return _save(fig, out_dir, "fig3_mlm_validation_loss")


def plot_fig4_mlm_validation_accuracy(
    validation_rows: Sequence[Dict],
    m0_val: Dict,
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 4: Common fixed internal_dev masked-token accuracy (%) across updates 0..500."""
    fig, ax = plt.subplots(figsize=(8.8, 4.5))

    ax.axhline(
        m0_val["accuracy"] * 100.0,
        color=COLORS["M0"],
        linestyle="--",
        linewidth=1.6,
        label=f"M0 Baseline ({m0_val['accuracy']*100:.2f}%)",
    )
    for method in ("M1", "M2", "M3", "M4"):
        rows = sorted([r for r in validation_rows if r["method"] == method], key=lambda x: x["update"])
        if not rows:
            continue
        xs = [r["update"] for r in rows]
        ys = [r["accuracy"] * 100.0 for r in rows]
        ax.plot(
            xs,
            ys,
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=2.1,
            markersize=6,
            label=f"{METHOD_LABELS[method]} (500: {ys[-1]:.2f}%)",
        )

    ax.set_xlabel("Optimizer Update")
    ax.set_ylabel("Masked-Token Top-1 Accuracy (%)")
    ax.set_title("Common Internal-Dev Fixed-Mask MLM Accuracy (N=13,830 Targets)")
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    return _save(fig, out_dir, "fig4_mlm_validation_accuracy")


def plot_fig5_training_masking_distributions(
    audit_by_method: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 5: Realized training-time masking target shares across M1-M4 (500 updates)."""
    methods = ["M1", "M2", "M3", "M4"]
    x = np.arange(len(methods))
    width = 0.25

    event_shares = [audit_by_method[m]["event_target_share_pct"] for m in methods]
    true_causal_shares = [audit_by_method[m]["true_causal_target_share_pct"] for m in methods]
    other_event_shares = [audit_by_method[m]["other_event_target_share_pct"] for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel (a): Event vs True Causal vs Other Event shares
    ax = axes[0]
    b1 = ax.bar(x - width, event_shares, width, color=COLORS["M2"], label="Total Event Targets (%)")
    b2 = ax.bar(x, true_causal_shares, width, color=COLORS["M3"], label="True Causal Targets (%)")
    b3 = ax.bar(x + width, other_event_shares, width, color=COLORS["amber"], label="Other Event Targets (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)

    ax.axhline(25.0, color=COLORS["navy"], linestyle=":", linewidth=1.3, label="25% Shared Event Cap")
    ax.set_xticks(x)
    ax.set_xticklabels(["M1\n(Random)", "M2\n(Event)", "M3\n(Causal)", "M4\n(Shuffled)"])
    ax.set_ylabel("Share of Realized MLM Targets (%)")
    ax.set_title("(a) Observed Training-Time Event & Causal Shares")
    ax.set_ylim(0, 36.5)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    # Panel (b): Stacked composition of all MLM targets (True Causal / Other Event / Non-Event)
    ax2 = axes[1]
    non_ev = [audit_by_method[m]["non_event_target_share_pct"] + audit_by_method[m]["total_partial_event_tokens"] * 100.0 / max(1, audit_by_method[m]["total_mlm_targets"]) for m in methods]
    ax2.bar(x, true_causal_shares, 0.52, color=COLORS["M3"], label="True Causal Trigger")
    ax2.bar(x, other_event_shares, 0.52, bottom=true_causal_shares, color=COLORS["M2"], label="Other Event Trigger")
    bottoms = [a + b for a, b in zip(true_causal_shares, other_event_shares)]
    ax2.bar(x, non_ev, 0.52, bottom=bottoms, color="#cfd8dc", label="Non-Event (+Partial)")

    # Annotate M4 shuffled-designated share explicitly
    m4_shuf = audit_by_method["M4"]["shuffled_participant_target_share_pct"]
    ax2.annotate(
        f"M4 Shuffled-Designated\nShare = {m4_shuf:.2f}%",
        xy=(3, 24.86),
        xytext=(1.95, 56.0),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=COLORS["M4"],
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["M4"]},
        arrowprops={"arrowstyle": "->", "color": COLORS["M4"], "lw": 1.4},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["M1\n(Random)", "M2\n(Event)", "M3\n(Causal)", "M4\n(Shuffled)"])
    ax2.set_ylabel("Target Composition (% of Total MLM Targets)")
    ax2.set_title("(b) Full Target Composition Over 500 Matched Updates")
    ax2.set_ylim(0, 118)
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    fig.tight_layout()
    return _save(fig, out_dir, "fig5_training_masking_distributions")


def plot_fig6_runtime_and_resources(
    compute_by_method: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 6: Measured runtime breakdown and peak VRAM/thermals across M1-M4."""
    methods = ["M1", "M2", "M3", "M4"]
    x = np.arange(len(methods))

    train_s = [compute_by_method[m]["train_only_seconds"] for m in methods]
    val_s = [compute_by_method[m]["validation_seconds"] for m in methods]
    ckpt_s = [compute_by_method[m]["checkpoint_save_seconds"] for m in methods]
    alloc_gb = [compute_by_method[m]["peak_allocated_mb"] / 1024.0 for m in methods]
    res_gb = [compute_by_method[m]["peak_reserved_mb"] / 1024.0 for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))

    # Panel (a): Stacked runtime
    ax = axes[0]
    ax.bar(x, train_s, 0.52, color=COLORS["M2"], label="Training (500 updates)")
    ax.bar(x, val_s, 0.52, bottom=train_s, color=COLORS["amber"], label="Common Validation (6×)")
    b_top = [a + b for a, b in zip(train_s, val_s)]
    ax.bar(x, ckpt_s, 0.52, bottom=b_top, color=COLORS["purple"], label="Checkpoint Save")
    for xi, (a, b, c) in enumerate(zip(train_s, val_s, ckpt_s)):
        tot = a + b + c
        ax.annotate(f"{tot:.1f}s\n({tot/60:.2f}m)", xy=(xi, tot), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Wall-Clock Time (Seconds)")
    ax.set_title("(a) Measured Runtime Breakdown (Seed 42, 500 Updates)")
    ax.set_ylim(0, max(a + b + c for a, b, c in zip(train_s, val_s, ckpt_s)) * 1.24)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Peak VRAM
    ax2 = axes[1]
    w = 0.34
    b1 = ax2.bar(x - w / 2, alloc_gb, w, color=COLORS["M4"], label="Peak Allocated (GB)")
    b2 = ax2.bar(x + w / 2, res_gb, w, color=COLORS["navy"], label="Peak Reserved (GB)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0)
    ax2.axhline(5804.3 / 1024.0, color=COLORS["crimson"], linestyle=":", linewidth=1.4, label="RTX 3060 Limit (5.67 GB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods)
    ax2.set_ylabel("Peak CUDA Memory (GB)")
    ax2.set_title("(b) Peak GPU Memory Parity Across Conditions")
    ax2.set_ylim(0, 6.4)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    return _save(fig, out_dir, "fig6_runtime_and_resources")


def plot_fig7_stratified_mlm_validation(
    m0_val: Dict,
    final_val_by_method: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 7: Common fixed-validation MLM CE and Accuracy at update 500 stratified by target category."""
    strata = [
        ("true_causal_trigger", "True Causal\nTriggers"),
        ("other_event_trigger", "Other Event\nTriggers"),
        ("non_event", "Non-Event\nTokens"),
    ]
    models = ["M0", "M1", "M2", "M3", "M4"]
    all_vals = {"M0": m0_val, **final_val_by_method}

    x = np.arange(len(strata))
    w = 0.15

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Panel (a): Cross-Entropy (lower is better)
    ax = axes[0]
    for i, m in enumerate(models):
        offset = (i - 2) * w
        ces = [all_vals[m]["stratified"][s_key]["mean_ce"] for s_key, _ in strata]
        bars = ax.bar(x + offset, ces, w, color=COLORS[m], label=m)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, rotation=90)
    xlabels = [
        f"{lbl}\n(n={m0_val['stratified'][s_key]['num_targets']:,})" for s_key, lbl in strata
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Mean MLM Cross-Entropy (Lower = Better)")
    ax.set_title("(a) Stratified Fixed-Mask Validation CE (Update 500)")
    max_ce = max(all_vals[m]["stratified"][s_key]["mean_ce"] for m in models for s_key, _ in strata)
    ax.set_ylim(0, max_ce * 1.24)
    ax.legend(loc="upper right", ncol=5, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # Panel (b): Masked-token accuracy (higher is better)
    ax2 = axes[1]
    for i, m in enumerate(models):
        offset = (i - 2) * w
        accs = [all_vals[m]["stratified"][s_key]["accuracy"] * 100.0 for s_key, _ in strata]
        bars = ax2.bar(x + offset, accs, w, color=COLORS[m], label=m)
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("Masked-Token Accuracy (%) (Higher = Better)")
    ax2.set_title("(b) Stratified Fixed-Mask Validation Accuracy (Update 500)")
    ax2.set_ylim(0, 92)
    ax2.legend(loc="upper left", ncol=5, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    return _save(fig, out_dir, "fig7_stratified_mlm_validation")
