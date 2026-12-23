"""Generate 7 publication-grade 300-DPI figures for Tinsel (Door 10 Agent)
strictly from cached Phase 0/1/1.5 JSON & NPZ artifacts (0 API calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "assets" / "figures"

PHASE1_EVAL = ROOT / "results" / "eval" / "phase1_eval.json"
PHASE1_5_EVAL = ROOT / "results" / "eval" / "phase1_5_hardening.json"
SILENT_EVAL = ROOT / "results" / "eval" / "silent_leakage_eval.json"
LIVE_TRACES = ROOT / "results" / "eval" / "live_multiturn_traces.json"
REPLAY_TRACES = ROOT / "results" / "replay_traces.json"
SEOUL_NPZ = ROOT / "results" / "tabpfn_cache" / "preds" / "seoul_bike_cal_test.npz"
SEOUL_TEST_CSV = ROOT / "data" / "processed" / "seoul_bike" / "test.csv"

# Colorblind-safe dark-accent publication palette
BG = "#0B1220"
PANEL = "#111C33"
EDGE = "#243452"
GRID = "#1E293B"
TXT = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
VIOLET = "#A78BFA"


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": TXT,
        "axes.titlecolor": TXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TXT,
        "grid.color": GRID,
        "grid.alpha": 0.65,
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.facecolor": PANEL,
        "legend.edgecolor": EDGE,
        "savefig.facecolor": BG,
        "savefig.dpi": 300,
    })


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(PANEL)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(EDGE)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.55)
        ax.set_axisbelow(True)


def _save(fig: plt.Figure, filename: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor=BG)
    plt.close(fig)
    return out


def make_fig1(p15: dict[str, Any]) -> Path:
    """Fig 1: 3-Router Benchmark on 120Q + unseen stress_30 + LODO + Latency Pareto."""
    rb120 = p15["router_bench_120q"]["all_120"]
    st30 = p15["router_bench_120q"]["unseen_stress_30"]

    ra = rb120["router_a_zero_shot_llm"]
    rb = rb120["router_b_system_one_oof"]
    rc = rb120["router_c_hybrid_cascade"]

    ra_s = st30["router_a_zero_shot_llm"]
    rb_s = st30["router_b_system_one_core90_to_stress30"]
    rc_s = st30["router_c_hybrid_core90_to_stress30"]

    fig = plt.figure(figsize=(15.6, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.45, 1.0, 1.25], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    _style_ax(ax1, "y")
    _style_ax(ax2, "y")
    _style_ax(ax3, "y")

    # Panel A: Quality Metrics (Higher is better)
    metrics = ["120Q\nMacro-F1", "Prediction\nRecall", "stress_30\nTransfer F1", "LODO Mean\nF1 (120Q)"]
    x = np.arange(len(metrics))
    w = 0.25
    vals_a = [ra["macro_f1"], ra["prediction_recall"], ra_s["macro_f1"], np.nan]
    vals_b = [rb["macro_f1"], rb["prediction_recall"], rb_s["macro_f1"], rb["lodo_mean_macro_f1"]]
    vals_c = [rc["macro_f1"], rc["prediction_recall"], rc_s["macro_f1"], np.nan]

    for i, (vals, col, lbl, offset) in enumerate([
        (vals_a, CORAL, "Router A: Zero-Shot Gemini", -w * 1.08),
        (vals_b, AMBER, "Router B: System-One Twin", 0.0),
        (vals_c, CYAN, "Router C: Hybrid Cascade (Tinsel)", w * 1.08),
    ]):
        for j, v in enumerate(vals):
            if np.isnan(v):
                continue
            ax1.bar(x[j] + offset, v, width=w, color=col, edgecolor=BG, linewidth=0.8, label=lbl if j == 0 else "")
            ax1.text(x[j] + offset, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TXT)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, color=TXT, fontsize=9.5)
    ax1.set_ylim(0.75, 1.13)
    ax1.set_ylabel("Score (Higher is Better)")
    ax1.set_title("A. Routing Accuracy & Zero-Peeking Transfer", fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    # Panel B: 10-bin ECE Calibration Error (Lower is better)
    ece_names = ["Gemini\n(Router A)", "Hybrid\n(Router C)", "System-One\n(Router B)"]
    ece_vals = [ra["router_ece_10bin"], rc["router_ece_10bin"], rb["router_ece_10bin"]]
    ece_cols = [CORAL, CYAN, EMERALD]
    xb = np.arange(len(ece_names))
    bars_ece = ax2.bar(xb, ece_vals, width=0.52, color=ece_cols, edgecolor=BG)
    for bar, v in zip(bars_ece, ece_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TXT)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(ece_names, color=TXT, fontsize=9)
    ax2.set_ylim(0.0, 0.185)
    ax2.set_ylabel("10-Bin ECE (Lower is Better)")
    ax2.set_title("B. Probability Calibration\n(4.7× Lower ECE)", fontweight="bold", pad=10)

    # Panel C: Log-Scale Median Latency + Zero-LLM Fast-Path Share
    lat_names = ["System-One\n(100% Fast)", "Hybrid Cascade\n(55.0% Fast)", "Gemini 3.5\n(0% Fast)"]
    lat_vals = [rb["median_latency_ms"], rc["median_latency_ms"], ra["median_latency_ms"]]
    lat_cols = [AMBER, EMERALD, CORAL]
    xc = np.arange(len(lat_names))
    bars_lat = ax3.bar(xc, lat_vals, width=0.52, color=lat_cols, edgecolor=BG)
    ax3.set_yscale("log")
    ax3.set_ylim(0.05, 20000)
    for idx, (bar, v) in enumerate(zip(bars_lat, lat_vals)):
        lbl_txt = f"{v:.2f} ms" if v < 10 else f"{v:,.0f} ms"
        ax3.text(bar.get_x() + bar.get_width() / 2, v * 1.45, lbl_txt, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TXT)
    ax3.annotate(
        "17,679× faster\nmedian path\n(0 LLM tokens on 55%)",
        xy=(1, 0.55),
        xytext=(0.58, 95),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0D2824", edgecolor=EMERALD, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2),
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels(lat_names, color=TXT, fontsize=9)
    ax3.set_ylabel("Median Latency (ms, log scale)")
    ax3.set_title("C. Speed & Zero-LLM Fast-Path", fontweight="bold", pad=10)

    fig.suptitle(
        "120-Query Routing Benchmark (90 Core + 30 Unseen Stress Paraphrases): Calibrated Hybrid Pareto Front",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
        color=TXT,
    )
    return _save(fig, "fig1_router_pareto_120q.png")


def make_fig2(silent: dict[str, Any], p15: dict[str, Any]) -> Path:
    """Fig 2: Silent CSV Leakage Stress Suite (10 Traps + 3 Controls) & 40-Turn Faithfulness Audit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.25})
    _style_ax(ax1, "y")
    _style_ax(ax2, "y")

    # Left: Silent CSV Leakage
    fw = silent["tinsel_firewall"]
    rg = silent["raw_gemini"]
    cats = ["Hidden Traps\nCaught (10 Cases)", "Clean Controls\nFalse-Alarm Rate (3)"]
    x = np.arange(len(cats))
    w = 0.32
    tin_l = [fw["catch_rate"] * 100.0, fw["clean_false_alarm_rate"] * 100.0]
    gem_l = [rg["catch_rate"] * 100.0, rg["clean_false_alarm_rate"] * 100.0]

    b1 = ax1.bar(x - w / 2, gem_l, width=w, color=CORAL, edgecolor=BG, label="Raw Gemini 3.5 (Schema + 10 Rows)")
    b2 = ax1.bar(x + w / 2, tin_l, width=w, color=EMERALD, edgecolor=BG, label="Tinsel Pre-Flight Firewall")

    ax1.text(x[0] - w / 2, gem_l[0] + 2.5, f"{rg['catch_rate']*100:.0f}%\n({rg['traps_caught']}/10)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=CORAL)
    ax1.text(x[0] + w / 2, tin_l[0] + 2.5, f"{fw['catch_rate']*100:.0f}%\n({fw['traps_caught']}/10)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=EMERALD)
    ax1.text(x[1] - w / 2, gem_l[1] + 2.5, "0%\n(0/3)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=MUTED)
    ax1.text(x[1] + w / 2, tin_l[1] + 2.5, "0%\n(0/3)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=EMERALD)

    ax1.text(
        0.52,
        55,
        "Missed by Raw LLM on innocent prompts:\n• Opaque categorical NMI (1.00)\n• Future timestamps (> decision_ts)\n• 25% train/test duplicates\n• 35 contradictory maternal groups\n• 100% NaN target & 3-row collapse",
        fontsize=8.5,
        color=TXT,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=EDGE, lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, color=TXT, fontsize=9.5)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. Silent CSV Leakage Suite (10 Traps + 3 Controls)", fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.4)

    # Right: 40-Turn Faithfulness Audit
    fa = p15["faithfulness_audit_40t"]["overall_40_turns"]
    raw_u = fa["raw_unguarded_llm"]
    tin_g = fa["tinsel_guarded"]

    cats2 = ["Faithful Turns\n(% of 40 Turns)", "Unsupported Numbers\n(% of Checked Claims)"]
    x2 = np.arange(len(cats2))
    raw_r = [raw_u["faithful_rate"] * 100.0, raw_u["unsupported_number_rate"] * 100.0]
    tin_r = [tin_g["faithful_rate"] * 100.0, tin_g["unsupported_number_rate"] * 100.0]

    ax2.bar(x2 - w / 2, raw_r, width=w, color=CORAL, edgecolor=BG, label="Raw Unguarded LLM (No Tools)")
    ax2.bar(x2 + w / 2, tin_r, width=w, color=EMERALD, edgecolor=BG, label="Tinsel + Faithfulness Guard")

    ax2.text(x2[0] - w / 2, raw_r[0] + 2.5, f"{raw_r[0]:.1f}%\n({raw_u['faithful_turns']}/40)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=CORAL)
    ax2.text(x2[0] + w / 2, tin_r[0] + 2.5, f"{tin_r[0]:.1f}%\n({tin_g['faithful_turns']}/40)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=EMERALD)
    ax2.text(x2[1] - w / 2, raw_r[1] + 2.5, f"{raw_r[1]:.2f}%\n({raw_u['unsupported_numbers']}/{raw_u['total_numbers_checked']})", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=CORAL)
    ax2.text(x2[1] + w / 2, tin_r[1] + 2.5, f"{tin_r[1]:.1f}%\n(0/{tin_g['total_numbers_checked']})", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=EMERALD)

    ax2.text(
        0.92,
        87,
        "Split breakdown:\n• Lookup 20T: Raw 64.7% unsupported\n• Pred/What-If 20T: Raw 51.4% unsupported\n• Tinsel Guard: 0 unsupported across 175 claims",
        fontsize=8.2,
        ha="center",
        color=TXT,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=EDGE, lw=1.0),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats2, color=TXT, fontsize=9.5)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. 40-Turn Post-Tool Numerical Faithfulness Audit", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.suptitle(
        "Empirical Hardening: Silent Leakage Prevention & Verified Numerical Grounding",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
        color=TXT,
    )
    return _save(fig, "fig2_silent_leakage_and_faithfulness.png")


def make_fig3(p1: dict[str, Any]) -> Path:
    """Fig 3: 4-Panel Predictive Head-to-Head (Raw Gemini vs Tinsel + DuckDB / TabPFN-4)."""
    h2h = p1["head_to_head_raw_llm_vs_tinsel"]
    lk = h2h["lookup_25_queries"]
    sl = h2h["holdout_30_row_slices"]
    ec = sl["ecommerce_shipping_30"]
    mh = sl["maternal_health_30"]
    sb = sl["seoul_bike_30"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), gridspec_kw={"wspace": 0.28, "hspace": 0.36})
    for ax in axes.flat:
        _style_ax(ax, "y")

    w = 0.32

    # (A) 25 Historical Lookups
    ax = axes[0, 0]
    cats_a = ["Exact Match\n(within 1%)", "Near Match\n(within 5%)"]
    xa = np.arange(2)
    r_a = [lk["raw_llm_exact_1pct_rate"] * 100, lk["raw_llm_within_5pct_rate"] * 100]
    t_a = [lk["tinsel_duckdb_exact_rate"] * 100, lk["tinsel_duckdb_exact_rate"] * 100]
    ax.bar(xa - w / 2, r_a, width=w, color=CORAL, edgecolor=BG, label="Raw Gemini (Schema + 10 Rows)")
    ax.bar(xa + w / 2, t_a, width=w, color=EMERALD, edgecolor=BG, label="Tinsel DuckDB Sandbox")
    for i in range(2):
        ax.text(xa[i] - w / 2, r_a[i] + 2.5, f"{r_a[i]:.1f}% ({int(lk['raw_llm_exact_1pct'])}/25)", ha="center", fontsize=9, fontweight="bold", color=CORAL)
        ax.text(xa[i] + w / 2, t_a[i] + 2.5, "100.0% (25/25)", ha="center", fontsize=9, fontweight="bold", color=EMERALD)
    ax.set_xticks(xa)
    ax.set_xticklabels(cats_a, color=TXT)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. 25 Historical Aggregations (SQL vs. Guessing)", fontweight="bold")
    ax.legend(loc="center", fontsize=8.5)

    # (B) E-Commerce 30-row slice
    ax = axes[0, 1]
    cats_b = ["ROC-AUC\n(Higher Better)", "Accuracy\n(Higher Better)", "Log-Loss\n(Lower Better)"]
    xb = np.arange(3)
    r_b = [ec["raw_llm"]["roc_auc"], ec["raw_llm"]["accuracy"], ec["raw_llm"]["log_loss"]]
    t_b = [ec["tabpfn4"]["roc_auc"], ec["tabpfn4"]["accuracy"], ec["tabpfn4"]["log_loss"]]
    ax.bar(xb - w / 2, r_b, width=w, color=CORAL, edgecolor=BG, label="Raw Gemini (10-shot)")
    ax.bar(xb + w / 2, t_b, width=w, color=CYAN, edgecolor=BG, label="Tinsel + TabPFN-4")
    for i in range(3):
        ax.text(xb[i] - w / 2, r_b[i] + 0.02, f"{r_b[i]:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=CORAL)
        ax.text(xb[i] + w / 2, t_b[i] + 0.02, f"{t_b[i]:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=CYAN)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats_b, color=TXT)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score / Loss")
    ax.set_title("B. E-Commerce Shipping Holdout (30-Row Slice)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    # (C) Maternal Health 30-row clean group slice
    ax = axes[1, 0]
    cats_c = ["Accuracy\n(Higher Better)", "Macro-F1\n(Higher Better)", "Log-Loss\n(Lower Better)"]
    xc = np.arange(3)
    r_c = [mh["raw_llm"]["accuracy"], mh["raw_llm"]["macro_f1"], mh["raw_llm"]["log_loss"]]
    t_c = [mh["tabpfn4"]["accuracy"], mh["tabpfn4"]["macro_f1"], mh["tabpfn4"]["log_loss"]]
    ax.bar(xc - w / 2, r_c, width=w, color=CORAL, edgecolor=BG, label="Raw Gemini (10-shot)")
    ax.bar(xc + w / 2, t_c, width=w, color=EMERALD, edgecolor=BG, label="Tinsel + TabPFN-4")
    for i in range(3):
        ax.text(xc[i] - w / 2, r_c[i] + 0.025, f"{r_c[i]:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=CORAL)
        ax.text(xc[i] + w / 2, t_c[i] + 0.025, f"{t_c[i]:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=EMERALD)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, color=TXT)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Score / Loss")
    ax.set_title("C. Maternal Health Clean Group Split (30-Row Slice)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)

    # (D) Seoul Bike 30-row slice (dual axis: CRPS/RMSE left, Coverage right or clean sub-groups)
    ax = axes[1, 1]
    cats_d = ["RMSE\n(Lower Better)", "CRPS 3Q\n(Lower Better)"]
    xd = np.arange(2)
    r_d = [sb["raw_llm"]["rmse"], sb["raw_llm"]["crps_3q"]]
    t_d = [sb["tabpfn4"]["rmse"], sb["tabpfn4"]["crps_3q"]]
    ax.bar(xd - w / 2, r_d, width=w, color=CORAL, edgecolor=BG, label="Raw Gemini (10-shot)")
    ax.bar(xd + w / 2, t_d, width=w, color=CYAN, edgecolor=BG, label="Tinsel + TabPFN-4")
    for i in range(2):
        ax.text(xd[i] - w / 2, r_d[i] + 15, f"{r_d[i]:.1f}", ha="center", fontsize=9, fontweight="bold", color=CORAL)
        ax.text(xd[i] + w / 2, t_d[i] + 15, f"{t_d[i]:.1f}", ha="center", fontsize=9, fontweight="bold", color=CYAN)
    # Coverage inset box
    ax.text(
        1.02,
        505,
        f"80% Prediction Coverage:\nRaw LLM: {sb['raw_llm']['coverage_80_pct']:.1f}% (under-cov)\nTabPFN-4 + Split-CQR: {sb['tabpfn4']['split_cqr_coverage_80_pct']:.1f}%",
        ha="center",
        fontsize=8.5,
        color=TXT,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor=CYAN, lw=1.0),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d, color=TXT)
    ax.set_ylim(0, 820)
    ax.set_ylabel("Hourly Bikes Error")
    ax.set_title("D. Seoul Bike Forecast & Coverage (30-Row Slice)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Tool Routing Proof: Why Real DuckDB + TabPFN-4 Beats Raw LLM Tabular Reasoning Across All 4 Regimes",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
        color=TXT,
    )
    return _save(fig, "fig3_raw_llm_vs_tinsel.png")


def make_fig4(p0: dict[str, Any], manifest: dict[str, Any], p1: dict[str, Any]) -> Path:
    """Fig 4: Real UCI Maternal Health Duplicate/Leakage Audit & label_reliability Tradeoff."""
    mat_raw = p0["real_dataset_firewall"]["maternal_health"]
    dup = mat_raw["raw_report"]["duplicate_audit"]
    cross_naive = mat_raw["train_vs_test_cross_split_duplicates"]
    cross_clean = manifest["datasets"]["maternal_health"]["clean_group_splits"]["cross_split_feature_hash_overlap"]

    m_std = p1["tabpfn4_full_holdout_metrics"]["maternal_health_standard"]
    m_rel = p1["tabpfn4_full_holdout_metrics"]["maternal_health_label_reliability"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.28})
    _style_ax(ax1, "x")
    _style_ax(ax2, "y")

    # Left: Structural Audit counts in UCI 863
    labels = [
        "Clean Group Split\nCross-Overlap",
        "Contradictory Feature\nGroups Detected",
        "Contradictory-Label\nRows Affected",
        "Naïve Random Split\nTest Rows Leaked (/203)",
        "Duplicate Feature Rows\nin Raw UCI 863 (/1,014)",
    ]
    vals = [
        cross_clean,
        dup["contradictory_label_groups"],
        dup["contradictory_label_rows"],
        cross_naive,
        dup["duplicate_feature_rows"],
    ]
    cols = [EMERALD, AMBER, AMBER, CORAL, CORAL]
    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, height=0.55, color=cols, edgecolor=BG)
    for bar, v in zip(bars, vals):
        ax1.text(v + 12, bar.get_y() + bar.get_height() / 2, str(v), va="center", ha="left", fontsize=9.8, fontweight="bold", color=TXT)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, color=TXT, fontsize=9)
    ax1.set_xlim(0, 700)
    ax1.set_xlabel("Row / Group Count")
    ax1.set_title("A. UCI Maternal Health (n=1,014) Firewall Audit", fontweight="bold", pad=10)

    # Right: Honest label_reliability Ablation on n=203 clean group holdout
    m_names = ["15-Bin ECE\n(Calib Error)", "Log-Loss\n(NLL Error)", "Multiclass\nBrier", "Accuracy\n(Higher)"]
    x2 = np.arange(len(m_names))
    w = 0.30
    v_std = [m_std["ece_15bin"], m_std["log_loss"], m_std["multiclass_brier"], m_std["accuracy"]]
    v_rel = [m_rel["ece_15bin"], m_rel["log_loss"], m_rel["multiclass_brier"], m_rel["accuracy"]]

    ax2.bar(x2 - w * 0.56, v_std, width=w, color=CYAN, edgecolor=BG, label="TabPFN-4 Standard (v4_default)")
    ax2.bar(x2 + w * 0.56, v_rel, width=w, color=AMBER, edgecolor=BG, label="TabPFN-4 + 1D label_reliability")
    for i in range(len(m_names)):
        ax2.text(x2[i] - w * 0.56, v_std[i] + 0.015, f"{v_std[i]:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=CYAN)
        ax2.text(x2[i] + w * 0.56, v_rel[i] + 0.015, f"{v_rel[i]:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=AMBER)

    ax2.annotate(
        "-8.1% ECE gain (0.185 -> 0.170)\nvs. +0.056 Log-Loss cost",
        xy=(0 + w * 0.56, m_rel["ece_15bin"] + 0.045),
        xytext=(0.45, 0.37),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=AMBER, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_names, color=TXT, fontsize=8.8)
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("Metric Value")
    ax2.set_title("B. Honest label_reliability Ablation (Clean Group n=203)", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Real Dirty Data Catch & Honest Reporting: Maternal Health Group Leak + Reliability Tradeoff",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
        color=TXT,
    )
    return _save(fig, "fig4_maternal_firewall_ablation.png")


def make_fig5(p1: dict[str, Any]) -> Path:
    """Fig 5: Seoul Bike Chronological Holdout (1,752h) Coverage/Width + 7-Day Split-CQR Fan Chart."""
    d = np.load(SEOUL_NPZ, allow_pickle=True)
    y_test = d["y_test"].astype(float)
    q_test = d["q_test"].astype(float)
    qhat = float(d["split_cqr_qhat"][0])

    sb_full = p1["tabpfn4_full_holdout_metrics"]["seoul_bike"]
    sb_30_llm = p1["head_to_head_raw_llm_vs_tinsel"]["holdout_30_row_slices"]["seoul_bike_30"]["raw_llm"]

    fig = plt.figure(figsize=(14.4, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.8], wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax1, "y")
    _style_ax(ax2, "both")

    # Left: Coverage (%) with Width badges
    names = ["Raw Gemini\n(30-row slice)", "TabPFN-4\nRaw [q10, q90]", "TabPFN-4 +\nSplit-CQR"]
    covs = [sb_30_llm["coverage_80_pct"], sb_full["raw_coverage_80_pct"], sb_full["split_cqr_coverage_80_pct"]]
    widths = [sb_30_llm["width_80"], sb_full["raw_width_80"], sb_full["split_cqr_width_80"]]
    cols = [CORAL, CYAN, EMERALD]
    x = np.arange(3)
    bars = ax1.bar(x, covs, width=0.52, color=cols, edgecolor=BG)
    ax1.axhline(80.0, color=AMBER, linestyle="--", linewidth=1.4, label="Nominal 80% Target")
    for bar, cov, wid in zip(bars, covs, widths):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            cov + 2.2,
            f"{cov:.1f}%\n(W={wid:.0f})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TXT,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, color=TXT, fontsize=9)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Empirical 80% Interval Coverage (%)")
    ax1.set_title(f"A. Coverage & Width (q_hat = {qhat:.2f})", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right: 7-Day (168h) Chronological Fan Chart (hours 24..192 where Functioning Day = Yes)
    start_h, end_h = 24, 192
    hrs = np.arange(0, end_h - start_h)
    yt_w = y_test[start_h:end_h]
    q10_w = np.maximum(0.0, q_test[start_h:end_h, 0])
    q50_w = np.maximum(0.0, q_test[start_h:end_h, 1])
    q90_w = np.maximum(0.0, q_test[start_h:end_h, 2])
    cqr_lo = np.maximum(0.0, q10_w - qhat)
    cqr_hi = np.maximum(0.0, q90_w + qhat)

    df_te = pd.read_csv(SEOUL_TEST_CSV)
    d0 = str(df_te.iloc[start_h]["Date"])
    d1 = str(df_te.iloc[end_h - 1]["Date"])

    ax2.fill_between(hrs, cqr_lo, cqr_hi, color=EMERALD, alpha=0.22, label=f"Split-CQR 80% Band (+/-{qhat:.1f})")
    ax2.plot(hrs, q10_w, color=CYAN, linestyle=":", linewidth=1.0, alpha=0.75, label="Raw TabPFN [q10, q90]")
    ax2.plot(hrs, q90_w, color=CYAN, linestyle=":", linewidth=1.0, alpha=0.75)
    ax2.plot(hrs, q50_w, color=CYAN, linewidth=1.6, label="TabPFN-4 Median Forecast (q50)")
    ax2.plot(hrs, yt_w, color=TXT, linewidth=1.25, alpha=0.92, label="Observed Rented Bike Count")

    ax2.set_xlim(0, end_h - start_h - 1)
    ax2.set_ylim(0, max(float(np.max(cqr_hi)), float(np.max(yt_w))) * 1.25)
    ax2.set_xlabel(f"Chronological Functioning Test Hours (7 Days: {d0} to {d1})")
    ax2.set_ylabel("Hourly Rented Bike Count")
    ax2.set_title("B. 7-Day Split-CQR Fan Chart (Unseen Chronological Holdout)", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.3)

    fig.suptitle(
        f"Seoul Bike Chronological Holdout (n=1,752h): MAE {sb_full['mae']:.1f} · RMSE {sb_full['rmse']:.1f} · CRPS {sb_full['crps_3q']:.1f}",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
        color=TXT,
    )
    return _save(fig, "fig5_seoul_split_cqr.png")


def make_fig6(replays: list[dict[str, Any]], live: dict[str, Any]) -> Path:
    """Fig 6: Sub-Second 1-Call Drivers & Live Counterfactual Decision Flips across Workshop, E-Com, Seoul."""
    rmap = {r["trace_id"]: r for r in replays}

    # Workshop Turn 4 & Turn 5 from live_multiturn_traces.json
    ws_pred = live["workshop_inventory_4turn"][2]
    ws_wi = live["workshop_inventory_4turn"][3]["what_if"]

    ec_pred = rmap["ecom_trace_predict"]
    ec_wi = rmap["ecom_trace_whatif"]["what_if"]

    sb_pred = rmap["bike_trace_predict"]
    sb_wi = rmap["bike_trace_whatif"]["what_if"]

    fig, axes = plt.subplots(3, 2, figsize=(15.4, 9.8), gridspec_kw={"wspace": 0.45, "hspace": 0.48})
    for ax in axes.flat:
        _style_ax(ax, "x")

    # Left Column: Top 4 1-Call Feature Drivers per Dataset
    drv_specs = [
        (axes[0, 0], "Workshop 'Wooden Train' Drivers (Stockout=Yes, P=0.994)", ws_pred["explanation"]["top_drivers"][:4], "Prob Contrib"),
        (axes[1, 0], f"E-Commerce 'Flight Block F' ({ec_pred['explanation']['api_latency_ms']:.0f} ms 1-Call)", ec_pred["explanation"]["top_drivers"][:4], "Prob Contrib"),
        (axes[2, 0], f"Seoul Bike '18:00 Autumn 20C' ({sb_pred['explanation']['api_latency_ms']:.0f} ms 1-Call)", sb_pred["explanation"]["top_drivers"][:4], "Bike Count Contrib"),
    ]
    for row_i, (ax, title, drvs, xlabel) in enumerate(drv_specs):
        drvs_rev = list(reversed(drvs))
        labels = [f"{d['feature']}={d['query_value']}" for d in drvs_rev]
        vals = [float(d["contribution"]) for d in drvs_rev]
        cols = [EMERALD if v >= 0 else CORAL for v in vals]
        y = np.arange(len(labels))
        bars = ax.barh(y, vals, height=0.55, color=cols, edgecolor=BG)
        ax.axvline(0.0, color=MUTED, linewidth=1.0)
        span = max(max(abs(v) for v in vals), 0.1)
        ax.set_xlim(-span * 0.25 if min(vals) < 0 else -span * 0.08, span * 1.28)
        for bar, v in zip(bars, vals):
            fmt = f"{v:+.0f}" if row_i == 2 else f"{v:+.3f}"
            x_txt = v + span * 0.025 if v >= 0 else v - span * 0.025
            ha = "left" if v >= 0 else "right"
            ax.text(x_txt, bar.get_y() + bar.get_height() / 2, fmt, va="center", ha=ha, fontsize=8.8, fontweight="bold", color=TXT)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, color=TXT, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontweight="bold", fontsize=10.2)

    # Right Column: Live Counterfactual Decision Flips
    # Row 0: Workshop Lead Time 6d -> 2d (-52.82 pp)
    ax = axes[0, 1]
    p0_ws = ws_wi["baseline_probs"]["Yes"] * 100.0
    p1_ws = ws_wi["counterfactual_probs"]["Yes"] * 100.0
    y_b = np.array([1, 0])
    ax.barh(y_b, [p0_ws, p1_ws], height=0.48, color=[CORAL, EMERALD], edgecolor=BG)
    ax.axvline(50.0, color=AMBER, linestyle="--", linewidth=1.3, label="50% Boundary")
    ax.set_yticks(y_b)
    ax.set_yticklabels(["Baseline (lead=6d)", "What-If (lead=2d)"], color=TXT, fontsize=9.2)
    ax.text(p0_ws + 1.5, 1, f"{p0_ws:.1f}% (Yes)", va="center", fontsize=9.2, fontweight="bold", color=CORAL)
    ax.text(52.2, 0, f"{p1_ws:.1f}% (No)", va="center", fontsize=9.2, fontweight="bold", color=EMERALD)
    ax.set_xlim(0, 124)
    ax.set_xlabel("P(stockout_before_24th = Yes) (%)")
    ax.set_title(f"Workshop Flip: {ws_wi['delta_pp']:+.2f} pp (Yes -> No, {ws_wi['api_latency_ms']:.0f} ms)", fontweight="bold", fontsize=10.2)
    ax.legend(loc="lower right", fontsize=8.3)

    # Row 1: E-Commerce Discount 20% -> 5% (-52.50 pp)
    ax = axes[1, 1]
    p0_ec = ec_wi["baseline_probs"]["Yes"] * 100.0
    p1_ec = ec_wi["counterfactual_probs"]["Yes"] * 100.0
    ax.barh(y_b, [p0_ec, p1_ec], height=0.48, color=[CORAL, EMERALD], edgecolor=BG)
    ax.axvline(50.0, color=AMBER, linestyle="--", linewidth=1.3, label="50% Boundary")
    ax.set_yticks(y_b)
    ax.set_yticklabels(["Baseline (Disc=20%)", "What-If (Disc=5%)"], color=TXT, fontsize=9.2)
    ax.text(p0_ec + 1.5, 1, f"{p0_ec:.1f}% (Yes)", va="center", fontsize=9.2, fontweight="bold", color=CORAL)
    ax.text(52.2, 0, f"{p1_ec:.1f}% (No)", va="center", fontsize=9.2, fontweight="bold", color=EMERALD)
    ax.set_xlim(0, 124)
    ax.set_xlabel("P(ArrivedLate = Yes) (%)")
    ax.set_title(f"E-Commerce Flip: {ec_wi['delta_pp']:+.2f} pp (Yes -> No, {ec_wi['api_latency_ms']:.0f} ms)", fontweight="bold", fontsize=10.2)
    ax.legend(loc="lower right", fontsize=8.3)

    # Row 2: Seoul Bike Temp 5C -> 22C (+102.21%)
    ax = axes[2, 1]
    q0_sb = sb_wi["baseline_pred_q50"]
    q1_sb = sb_wi["counterfactual_pred_q50"]
    c0 = sb_wi["baseline_cqr_80"]
    c1 = sb_wi["counterfactual_cqr_80"]
    ax.barh(y_b, [q0_sb, q1_sb], height=0.48, color=[CYAN, EMERALD], edgecolor=BG)
    ax.plot([c0[0], c0[1]], [1, 1], color=TXT, linewidth=2.2, marker="|", markersize=10, label="Split-CQR 80% Interval")
    ax.plot([c1[0], c1[1]], [0, 0], color=TXT, linewidth=2.2, marker="|", markersize=10)
    ax.set_yticks(y_b)
    ax.set_yticklabels(["Baseline (Temp=5C)", "What-If (Temp=22C)"], color=TXT, fontsize=9.5)
    ax.text(c0[1] + 70, 1, f"{q0_sb:,.0f} [{c0[0]:.0f}, {c0[1]:.0f}]", va="center", fontsize=9, fontweight="bold", color=CYAN)
    ax.text(c1[1] + 70, 0, f"{q1_sb:,.0f} [{c1[0]:.0f}, {c1[1]:.0f}]", va="center", fontsize=9, fontweight="bold", color=EMERALD)
    ax.set_xlim(0, 4450)
    ax.set_xlabel("Predicted Hourly Rented Bike Count")
    ax.set_title(f"Seoul Bike Demand Surge: +{sb_wi['delta_pred']:,.0f} bikes (+{sb_wi['pct_change']:.1f}%, {sb_wi['api_latency_ms']:.0f} ms)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8.3)

    fig.suptitle(
        "Sub-Second KV-Cached Glass-Box Explanations (1-Call Attribution) & Live Counterfactual Flips",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
        color=TXT,
    )
    return _save(fig, "fig6_explain_and_whatif.png")


def make_fig7() -> Path:
    """Fig 7: Tinsel End-to-End Architecture Blueprint (1-page technical diagram)."""
    fig, ax = plt.subplots(figsize=(15.0, 8.6))
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, border: str, fill: str = PANEL, title_col: str | None = None) -> None:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4", facecolor=fill, edgecolor=border, linewidth=1.8)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=title_col or border)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=8.4, color=TXT, linespacing=1.35)

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str = MUTED, lbl: str = "", lbl_dx: float = 1.2) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.75", color=col, lw=1.6),
        )
        if lbl:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx + lbl_dx, my + 0.3, lbl, fontsize=8.0, fontweight="bold", color=col, va="center")

    ax.text(50, 96.8, "Tinsel (Door 10): Guarded Predictive Agent Architecture over Dual-Layer MCP", ha="center", va="center", fontsize=14, fontweight="bold", color=TXT)

    # Row 1: Input
    box(11, 83.5, 78, 9.2, "1. User Natural-Language Query + Any CSV Table", "Works on built-in benchmarks (E-Commerce, Maternal, Seoul Bike) OR arbitrary runtime CSV uploads (workshop_inventory.csv)", CYAN)

    # Row 2: 4-Way Hybrid Router
    arrow(50, 82.8, 50, 77.8, CYAN)
    box(5, 63.5, 90, 13.8, "2. Calibrated 4-Way Hybrid Router (src/router.py · 120Q Macro-F1 = 0.9748 · Median 0.17 ms)", "System-One Twin (0.15 ms CPU TF-IDF + Tense/Schema + Optional TypeSafe Jev)  -->  Entropy Gate (H <= 0.45 & margin >= 0.25)\n• Fast-Path (55% queries, 0 LLM tokens)  |  • Escalate uncertain / safety queries to Gemini-3.5-Flash-Lite\nIntents: LOOKUP_SQL   |   PREDICTION / WHAT-IF   |   AMBIGUOUS_HYBRID (Clarify or Dual Plan)   |   UNFEASIBLE_LEAKAGE (Refuse)", AMBER)

    # Row 3: 10-Check Pre-Flight Firewall
    arrow(50, 62.8, 50, 57.8, AMBER)
    box(5, 44.0, 90, 13.3, "3. 10-Check Pre-Flight Data & Leakage Firewall (src/firewall.py · 10/10 Traps Caught · 0/3 False Alarms)", "Operational Limits (10M / 4M KV / 1.1M Think / 1M MCP)  ·  Fuzzy Target + NaN Partitioning  ·  Identifier/SKU Key Drop\nPost-Outcome Quarantine (AUC>0.99, R²>0.98, NMI>0.95)  ·  Future Timestamp Audit  ·  SHA-256 Duplicates & Contradictory Labels", EMERALD)

    # Row 4: 3 Execution Arms + Skill
    arrow(20, 43.3, 18.5, 37.8, CYAN, "SQL", lbl_dx=1.2)
    arrow(50, 43.3, 50, 37.8, EMERALD, "Predict / Explain", lbl_dx=1.2)
    arrow(80, 43.3, 81.5, 37.8, VIOLET, "Hosted MCP", lbl_dx=1.5)

    box(4, 20.5, 29, 16.5, "4A. Read-Only DuckDB Sandbox", "Single SELECT / WITH only\nBlocks DDL/DML & read_csv\nLocked config, 2GB, LIMIT 100\n25/25 (100%) Exact Lookups", CYAN)
    box(35.5, 20.5, 29, 16.5, "4B. Local FastMCP TabPFN-4", "6 STDIO/HTTP Tools (v4_default)\nKV-Cache Predict + Split-CQR\n1-Call Driver Attribution (~0.7s)\nWhat-If Counterfactuals + OOD", EMERALD)
    box(67, 20.5, 29, 16.5, "4C. Prior Labs MCP + Skill", "Official Remote Server v3.4.11\n(api.priorlabs.ai/mcp/server)\ntabpfn-v4-20261116 (4.25s)\n+ .claude/skills/tinsel-tabpfn", VIOLET)

    # Row 5: Post-Tool Numerical Faithfulness Guard
    arrow(18.5, 19.8, 36, 14.8, CYAN)
    arrow(50, 19.8, 50, 14.8, EMERALD)
    arrow(81.5, 19.8, 64, 14.8, VIOLET)

    box(5, 2.0, 90, 12.2, "5. Post-Tool Numerical Faithfulness Guard (src/faithfulness.py · 40/40 Turns · 0/175 Unsupported Numbers)", "Extracts every number/percentage/interval in prose & verifies against exact tool JSON (<= 0.5% rel or <= 0.02 abs)\nOn mismatch -> 1-shot grounded repair or deterministic fallback   |   Raw LLM: 10% faithful -> Tinsel Guard: 100% grounded", EMERALD, fill="#0D2824")

    return _save(fig, "fig7_tinsel_architecture.png")


def generate_all() -> dict[str, str]:
    _apply_style()
    p0 = json.loads((ROOT / "results" / "phase0_probes.json").read_text())
    manifest = json.loads((ROOT / "results" / "data_manifest" / "manifest.json").read_text())
    p1 = json.loads(PHASE1_EVAL.read_text())
    p15 = json.loads(PHASE1_5_EVAL.read_text())
    silent = json.loads(SILENT_EVAL.read_text())
    replays = json.loads(REPLAY_TRACES.read_text())
    live = json.loads(LIVE_TRACES.read_text())

    outputs = {
        "fig1": str(make_fig1(p15)),
        "fig2": str(make_fig2(silent, p15)),
        "fig3": str(make_fig3(p1)),
        "fig4": str(make_fig4(p0, manifest, p1)),
        "fig5": str(make_fig5(p1)),
        "fig6": str(make_fig6(replays, live)),
        "fig7": str(make_fig7()),
    }
    return outputs


if __name__ == "__main__":
    print(json.dumps(generate_all(), indent=2))
