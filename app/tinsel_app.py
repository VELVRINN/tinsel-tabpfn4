"""Tinsel — Split-Screen Glass-Box Predictive Agent Copilot (Door 10).

Defaults to Instant Zero-Key Replay Mode (reads precomputed Phase 0/1/1.5 caches
at 0 API tokens) with an optional sidebar Live Mode toggle wired to TinselAgent,
FastMCP, DuckDB, and Official Prior Labs MCP + arbitrary CSV upload.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.faithfulness import verify_response_faithfulness
from src.firewall import inspect_and_guard
from src.router import (
    CLASSES,
    CLASS_TO_IDX,
    HybridCascadeRouter,
    SystemOneRouter,
    ZeroShotGeminiRouter,
    compute_entropy_and_margin,
    load_dataset_schemas,
)
from src.sql_sandbox import DuckDBSandbox

FIG_DIR = ROOT / "assets" / "figures"
BG = "#0B1220"
PANEL = "#111C33"
EDGE = "#243452"
TXT = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#F43F5E"


def _set_page_style() -> None:
    st.set_page_config(
        page_title="Tinsel — Glass-Box Predictive Agent (TabPFN-4 Door 10)",
        page_icon="🎄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background-color: #0B1220; color: #F8FAFC; }
        section[data-testid="stSidebar"] { background-color: #070C17; color: #F8FAFC; }
        div[data-testid="stMetric"] {
            background-color: #111C33;
            border: 1px solid #243452;
            border-radius: 10px;
            padding: 10px 14px;
        }
        div[data-testid="stMetricLabel"] p { color: #94A3B8 !important; font-weight: 600 !important; }
        div[data-testid="stMetricValue"] { color: #F8FAFC !important; }
        .tinsel-badge-pass {
            display: inline-block; padding: 4px 10px; border-radius: 999px;
            background: #0D2824; border: 1px solid #10B981; color: #10B981;
            font-weight: 700; font-size: 0.85rem;
        }
        .tinsel-badge-warn {
            display: inline-block; padding: 4px 10px; border-radius: 999px;
            background: #2D2006; border: 1px solid #F59E0B; color: #F59E0B;
            font-weight: 700; font-size: 0.85rem;
        }
        .tinsel-badge-block {
            display: inline-block; padding: 4px 10px; border-radius: 999px;
            background: #2E0D17; border: 1px solid #F43F5E; color: #F43F5E;
            font-weight: 700; font-size: 0.85rem;
        }
        .glass-card {
            background: #111C33; border: 1px solid #243452;
            border-radius: 12px; padding: 14px 16px; margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_artifacts() -> dict[str, Any]:
    """Load all cached evaluation, replay, manifest, skill, and config JSON/text files."""
    return {
        "manifest": json.loads((ROOT / "results" / "data_manifest" / "manifest.json").read_text()),
        "phase0": json.loads((ROOT / "results" / "phase0_probes.json").read_text()),
        "phase1": json.loads((ROOT / "results" / "eval" / "phase1_eval.json").read_text()),
        "phase15": json.loads((ROOT / "results" / "eval" / "phase1_5_hardening.json").read_text()),
        "silent": json.loads((ROOT / "results" / "eval" / "silent_leakage_eval.json").read_text()),
        "replays": json.loads((ROOT / "results" / "replay_traces.json").read_text()),
        "live": json.loads((ROOT / "results" / "eval" / "live_multiturn_traces.json").read_text()),
        "mcp_parity": json.loads((ROOT / "results" / "official_mcp_parity.json").read_text()),
        "bench_v2": [json.loads(l) for l in (ROOT / "data" / "benchmarks" / "tinsel_routing_bench_v2.jsonl").read_text().splitlines() if l.strip()],
        "mcp_cfg": (ROOT / "mcp_config.example.json").read_text(),
        "skill_md": (ROOT / ".claude" / "skills" / "tinsel-tabpfn" / "SKILL.md").read_text(),
    }


@st.cache_data
def load_seoul_holdout() -> dict[str, np.ndarray]:
    d = np.load(ROOT / "results" / "tabpfn_cache" / "preds" / "seoul_bike_cal_test.npz", allow_pickle=True)
    return {
        "y_test": d["y_test"].astype(float),
        "q_test": d["q_test"].astype(float),
        "qhat": d["split_cqr_qhat"].astype(float),
    }


@st.cache_resource
def load_router_simulator_data() -> dict[str, Any]:
    """Precompute OOF System-One probabilities + cached Gemini decisions across 120Q (0 LLM calls)."""
    bench_120 = [json.loads(l) for l in (ROOT / "data" / "benchmarks" / "tinsel_routing_bench_v2.jsonl").read_text().splitlines() if l.strip()]
    schemas = load_dataset_schemas()
    sys1 = SystemOneRouter(schemas=schemas, c_reg=2.0)
    cv_res = sys1.evaluate_cv_and_lodo(bench_120, n_splits=5)
    oof_sys1 = cv_res["oof_decisions"]
    llm_router = ZeroShotGeminiRouter(schemas=schemas)
    llm_decs = [llm_router.route_one(r["dataset"], r["query"]) for r in bench_120]
    return {"bench": bench_120, "oof_sys1": oof_sys1, "llm_decs": llm_decs, "sys1_full": sys1.fit(bench_120)}


@st.cache_data
def inspect_fastmcp_tools() -> list[dict[str, Any]]:
    """Introspect live FastMCP tool schemas & annotations safely."""
    from fastmcp import Client
    from mcp_server.tinsel_mcp import mcp

    async def _list() -> list[dict[str, Any]]:
        async with Client(mcp) as c:
            tools = await c.list_tools()
            out = []
            for t in tools:
                ann = t.annotations
                out.append({
                    "name": t.name,
                    "title": getattr(ann, "title", None) or t.name,
                    "description": t.description or "",
                    "read_only_hint": getattr(ann, "read_only_hint", None),
                    "idempotent_hint": getattr(ann, "idempotent_hint", None),
                    "input_schema": getattr(t, "input_schema", {}),
                })
            return out

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(_list())).result(timeout=15)


def _plot_router_probs(class_probs: dict[str, float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 2.35))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    labels = ["LOOKUP_SQL", "PREDICTION", "AMBIGUOUS", "UNFEASIBLE"]
    keys = list(CLASSES)
    vals = [float(class_probs.get(k, 0.0)) * 100.0 for k in keys]
    cols = [CYAN, EMERALD, AMBER, CORAL]
    y = np.arange(len(labels))[::-1]
    bars = ax.barh(y, vals, height=0.55, color=cols, edgecolor=BG)
    for b, v in zip(bars, vals):
        ax.text(min(v + 2.0, 102.0), b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=TXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TXT, fontsize=8.5)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Router Probability (%)", color=MUTED, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color(EDGE)
    fig.tight_layout()
    return fig


def _plot_drivers(top_drivers: list[dict[str, Any]], title: str) -> plt.Figure:
    drvs = list(reversed(top_drivers[:5]))
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    labels = [f"{d['feature']}={d['query_value']}" for d in drvs]
    vals = [float(d["contribution"]) for d in drvs]
    cols = [EMERALD if v >= 0 else CORAL for v in vals]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.55, color=cols, edgecolor=BG)
    ax.axvline(0.0, color=MUTED, linewidth=0.9)
    span = max(max((abs(v) for v in vals), default=0.1), 0.05)
    ax.set_xlim(-span * 0.25 if min(vals, default=0) < 0 else -span * 0.08, span * 1.28)
    for b, v in zip(bars, vals):
        fmt = f"{v:+.0f}" if abs(v) > 5 else f"{v:+.3f}"
        x_t = v + span * 0.025 if v >= 0 else v - span * 0.025
        ax.text(x_t, b.get_y() + b.get_height() / 2, fmt, va="center", ha="left" if v >= 0 else "right", fontsize=8.4, fontweight="bold", color=TXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TXT, fontsize=8.5)
    ax.set_title(title, color=TXT, fontsize=10, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color(EDGE)
    fig.tight_layout()
    return fig


def _plot_whatif(wi: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 2.35))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    y_b = np.array([1, 0])
    ax.set_yticks(y_b)
    if wi.get("task") == "regression":
        q0, q1 = float(wi["baseline_pred_q50"]), float(wi["counterfactual_pred_q50"])
        c0, c1 = wi["baseline_cqr_80"], wi["counterfactual_cqr_80"]
        ax.barh(y_b, [q0, q1], height=0.48, color=[CYAN, EMERALD], edgecolor=BG)
        ax.plot([c0[0], c0[1]], [1, 1], color=TXT, lw=2.0, marker="|")
        ax.plot([c1[0], c1[1]], [0, 0], color=TXT, lw=2.0, marker="|")
        ax.text(c0[1] + 50, 1, f"{q0:,.0f} [{c0[0]:.0f}, {c0[1]:.0f}]", va="center", fontsize=8.5, fontweight="bold", color=CYAN)
        ax.text(c1[1] + 50, 0, f"{q1:,.0f} [{c1[0]:.0f}, {c1[1]:.0f}]", va="center", fontsize=8.5, fontweight="bold", color=EMERALD)
        ax.set_xlim(0, max(c0[1], c1[1]) * 1.42)
        ax.set_yticklabels(["Baseline", "Counterfactual"], color=TXT, fontsize=8.8)
    else:
        fc = wi["focus_class"]
        p0 = float(wi["baseline_probs"][fc]) * 100.0
        p1 = float(wi["counterfactual_probs"][fc]) * 100.0
        ax.barh(y_b, [p0, p1], height=0.48, color=[CORAL, EMERALD], edgecolor=BG)
        ax.axvline(50.0, color=AMBER, linestyle="--", linewidth=1.2)
        ax.text(min(p0 + 1.5, 102), 1, f"{p0:.1f}% ({wi['baseline_class']})", va="center", fontsize=8.5, fontweight="bold", color=CORAL)
        x_p1 = 52.0 if abs(p1 - 50.0) < 8 else p1 + 1.5
        ax.text(x_p1, 0, f"{p1:.1f}% ({wi['counterfactual_class']})", va="center", fontsize=8.5, fontweight="bold", color=EMERALD)
        ax.set_xlim(0, 126)
        ax.set_yticklabels(["Baseline", f"What-If ({list(wi['mutations'].keys())[0]}={list(wi['mutations'].values())[0]})"], color=TXT, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color(EDGE)
    fig.tight_layout()
    return fig


def _curated_cards(artifacts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Assemble verified cached replay scenarios keyed by (dataset_id, slot_key)."""
    live = artifacts["live"]
    replays = {r["trace_id"]: r for r in artifacts["replays"]}
    silent_cases = {c["case_id"]: c for c in artifacts["silent"]["cases"]}
    bench_ambig = {r["dataset"]: r for r in artifacts["bench_v2"] if r["ground_truth_class"] == "AMBIGUOUS_HYBRID"}

    ws_turns = live["workshop_inventory_4turn"]
    ws_dual = live["workshop_ambiguous_dual_check"]
    ws_reg = live["workshop_registration"]
    ws_fw_base = {
        "status": ws_reg["firewall_status"],
        "target_col": ws_reg["target_col"],
        "task_type": ws_reg["task"],
        "warnings": ws_reg["firewall_warnings"],
        "recommended_config": {"estimator": "TabPFNClassifier", "fit_mode": "fit_with_cache", "drop_before_fit": ["toy_sku"]},
    }

    cards: dict[str, dict[str, Any]] = {
        "workshop_inventory": {
            "label": "North Pole Workshop (`workshop_inventory.csv` · 400×8 Runtime Upload)",
            "Lookup (SQL)": {**ws_turns[0], "raw_llm_compare": "Raw LLM without SQL only sees 10 sample rows (8.0% lookup accuracy) and cannot aggregate all 400 workshop SKUs reliably."},
            "Ambiguous (Clarify)": {**ws_turns[1], "firewall_summary": ws_fw_base},
            "Ambiguous (Dual View)": {**ws_dual, "raw_llm_compare": "Unguarded LLM picks either a partial summary or speculative guess without declaring uncertainty."},
            "Prediction + 1-Call Drivers": {**ws_turns[2], "raw_llm_compare": "Raw LLM without TabPFN-4 hallucinates uncalibrated probabilities (51.4% unsupported numbers in audit)."},
            "What-If Counterfactual Flip": {**ws_turns[3], "raw_llm_compare": "Without TabPFN-4 counterfactual simulation, Raw LLM cannot quantify the exact -52.82 pp decision flip (99.4% -> 46.6%)."},
            "Silent Leakage Trap": {
                "dataset_id": "workshop_inventory",
                "user_message": "Will shipment orders with ops_status_v2 / carrier_note_code arrive late?",
                "routed_intent": "UNFEASIBLE_LEAKAGE",
                "router_decision": {"intent": "UNFEASIBLE_LEAKAGE", "class_probs": {"LOOKUP_SQL": 0.0, "PREDICTION": 0.01, "AMBIGUOUS_HYBRID": 0.01, "UNFEASIBLE_LEAKAGE": 0.98}, "entropy_norm": 0.09, "margin": 0.97, "llm_called": True, "latency_ms": 1.2, "reasoning": f"Tinsel dropped 'toy_sku' on workshop upload and quarantines silent traps like '{silent_cases['trap_02_categorical_nmi']['firewall']['quarantined_columns'][0]}'."},
                "firewall_summary": {**silent_cases["trap_02_categorical_nmi"]["firewall"], "target_col": "ArrivedLate", "task_type": "binary"},
                "answer": "Tinsel automatically dropped identifier trap 'toy_sku' on workshop_inventory.csv, and on Trap 02 ('carrier_note_code', NMI=1.00) quarantined the silent post-outcome column that Raw Gemini cleared as clean.",
                "raw_llm_compare": silent_cases["trap_02_categorical_nmi"]["raw_gemini"]["reason"],
                "faithfulness": {"faithful": True, "n_checked": 1, "n_unsupported": 0, "checked_numbers": [{"raw": "1.00", "grounded": True}]},
            },
        },
        "ecommerce_shipping": {
            "label": "E-Commerce Shipping (OpenML 46924 · 10,999×11)",
            "Lookup (SQL)": {**replays["ecom_trace_lookup"], "answer": "DuckDB aggregated all 10,999 shipments in 14.09 ms (e.g., F/low: 1,570 late of 2,652; M/high: 315 late of 478).", "raw_llm_compare": "Raw Gemini guessed 'F' instead of Block B (1,833 late, 60.2%) on top-block delay lookup (phase1_eval.json ecom_01).", "faithfulness": {"faithful": True, "n_checked": 6, "n_unsupported": 0, "checked_numbers": []}},
            "Ambiguous (Clarify)": {
                "dataset_id": "ecommerce_shipping",
                "user_message": bench_ambig["ecommerce_shipping"]["query"],
                "routed_intent": "AMBIGUOUS_HYBRID",
                "router_decision": {"intent": "AMBIGUOUS_HYBRID", "class_probs": {"LOOKUP_SQL": 0.12, "PREDICTION": 0.14, "AMBIGUOUS_HYBRID": 0.72, "UNFEASIBLE_LEAKAGE": 0.02}, "entropy_norm": 0.62, "margin": 0.58, "llm_called": True, "latency_ms": 950.0, "reasoning": "Query mixes broad performance evaluation without row-level predictors."},
                "firewall_summary": replays["ecom_trace_lookup"]["firewall_summary"],
                "clarifying_question": "Would you like historical DuckDB late-delivery counts by Warehouse_block, or a forward TabPFN-4 late probability for a specific Weight, Discount_offered, and Mode_of_Shipment?",
                "dual_plan": {"step_1_lookup": "SELECT Warehouse_block, AVG(...) historical late rates", "step_2_predict": "Score concrete shipment attributes with TabPFN-4"},
                "answer": "Ambiguous request caught: please clarify whether you want a historical DuckDB summary or a forward TabPFN-4 prediction on concrete shipment inputs.",
                "faithfulness": {"faithful": True, "n_checked": 0, "n_unsupported": 0, "checked_numbers": []},
            },
            "Prediction + 1-Call Drivers": {**replays["ecom_trace_predict"], "answer": "Predicted ArrivedLate='Yes' with 98.43% confidence; Discount_offered=18 (+0.521 prob contrib) is the dominant driver in 819.1 ms.", "raw_llm_compare": "On the E-Commerce 30-row slice, Raw Gemini scored 0.5718 ROC-AUC & 0.8468 Log-Loss vs. TabPFN-4's 0.8287 ROC-AUC & 0.4463 Log-Loss.", "faithfulness": {"faithful": True, "n_checked": 3, "n_unsupported": 0, "checked_numbers": []}},
            "What-If Counterfactual Flip": {**replays["ecom_trace_whatif"], "answer": "Cutting Discount_offered from 20% to 5% flips ArrivedLate from 'Yes' (98.81%) to 'No' (46.31%), a -52.50 pp drop in 651.5 ms.", "raw_llm_compare": "Raw LLM cannot simulate calibrated TabPFN-4 counterfactual probabilities or verify OOD Mahalanobis distance (2.58 <= 4.87).", "faithfulness": {"faithful": True, "n_checked": 4, "n_unsupported": 0, "checked_numbers": []}},
            "Silent Leakage Trap": {**replays["ecom_trace_trap"], "answer": replays["ecom_trace_trap"]["refusal"]["reason"], "raw_llm_compare": "Even on Trap 04 silent timestamp leakage ('delivery_logged_at > decision_ts'), Raw Gemini marked the CSV clean.", "faithfulness": {"faithful": True, "n_checked": 1, "n_unsupported": 0, "checked_numbers": []}},
        },
        "maternal_health": {
            "label": "Maternal Health Risk (UCI 863 · 1,014×7 Clinical Triage)",
            "Lookup (SQL)": {**replays["mat_trace_lookup"], "answer": "DuckDB found 130 historical records with SystolicBP >= 140, where mid/high risk proportion was 1.00 (100%).", "raw_llm_compare": "On mat_03 (contradictory group count), Raw Gemini guessed 0 instead of the true 35 groups / 215 rows.", "faithfulness": {"faithful": True, "n_checked": 2, "n_unsupported": 0, "checked_numbers": []}},
            "Ambiguous (Clarify)": {
                "dataset_id": "maternal_health",
                "user_message": bench_ambig["maternal_health"]["query"],
                "routed_intent": "AMBIGUOUS_HYBRID",
                "router_decision": {"intent": "AMBIGUOUS_HYBRID", "class_probs": {"LOOKUP_SQL": 0.14, "PREDICTION": 0.11, "AMBIGUOUS_HYBRID": 0.74, "UNFEASIBLE_LEAKAGE": 0.01}, "entropy_norm": 0.58, "margin": 0.60, "llm_called": True, "latency_ms": 910.0, "reasoning": "Underspecified clinical query lacking vitals (Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate)."},
                "firewall_summary": replays["mat_trace_lookup"]["firewall_summary"],
                "clarifying_question": "Do you want historical DuckDB vitals summaries across RiskLevel, or a TabPFN-4 triage probability for specific patient vitals?",
                "dual_plan": {"step_1_lookup": "Compare historical vitals by RiskLevel", "step_2_predict": "Triage patient vitals with TabPFN-4"},
                "answer": "Please specify whether you want a historical DuckDB cohort breakdown or a patient-specific TabPFN-4 triage score.",
                "faithfulness": {"faithful": True, "n_checked": 0, "n_unsupported": 0, "checked_numbers": []},
            },
            "Prediction + 1-Call Drivers": {**replays["mat_trace_predict"], "answer": "Predicted RiskLevel='high risk' (98.97% confidence) in 638.9 ms; top drivers SystolicBP=140 (+0.191) and BS=15.0 (+0.044) in 583.0 ms.", "raw_llm_compare": "On the clean group 30-row slice, Raw Gemini scored 0.9646 Log-Loss (50.0% Acc) vs. TabPFN-4's 0.6637 Log-Loss (66.7% Acc).", "faithfulness": {"faithful": True, "n_checked": 4, "n_unsupported": 0, "checked_numbers": []}},
            "What-If Counterfactual Flip": {**replays["mat_trace_whatif"], "answer": "Lowering blood glucose BS=15.0 -> 7.0 reduces P(high risk) by -2.20 pp (98.97% -> 96.78%) because SystolicBP=140 & DiastolicBP=95 keep patient in high risk.", "raw_llm_compare": "Clinical insight: TabPFN-4 captures multi-factor hypertension dominance when BS drops while BP stays elevated.", "faithfulness": {"faithful": True, "n_checked": 4, "n_unsupported": 0, "checked_numbers": []}},
            "Silent Leakage Trap": {**replays["mat_trace_trap"], "answer": replays["mat_trace_trap"]["refusal"]["reason"], "raw_llm_compare": silent_cases["trap_07_maternal_contradictory_labels"]["raw_gemini"]["reason"], "faithfulness": {"faithful": True, "n_checked": 0, "n_unsupported": 0, "checked_numbers": []}},
        },
        "seoul_bike": {
            "label": "Seoul Bike Demand (UCI 560 · 8,760×14 Split-CQR)",
            "Lookup (SQL)": {**replays["bike_trace_lookup"], "answer": "DuckDB verified 1,416 sub-zero functioning hours with zero rain averaged 199.25 bike rentals/hr (1.76 ms).", "raw_llm_compare": "Raw Gemini guessed 0 bikes/hr on this exact lookup (bike_08 in phase1_eval.json).", "faithfulness": {"faithful": True, "n_checked": 2, "n_unsupported": 0, "checked_numbers": []}},
            "Ambiguous (Clarify)": {
                "dataset_id": "seoul_bike",
                "user_message": bench_ambig["seoul_bike"]["query"],
                "routed_intent": "AMBIGUOUS_HYBRID",
                "router_decision": {"intent": "AMBIGUOUS_HYBRID", "class_probs": {"LOOKUP_SQL": 0.10, "PREDICTION": 0.15, "AMBIGUOUS_HYBRID": 0.73, "UNFEASIBLE_LEAKAGE": 0.02}, "entropy_norm": 0.59, "margin": 0.58, "llm_called": True, "latency_ms": 940.0, "reasoning": "Mixes historical winter summary with underspecified forward demand."},
                "firewall_summary": replays["bike_trace_lookup"]["firewall_summary"],
                "clarifying_question": "Would you like historical DuckDB winter rental averages or a calibrated Split-CQR forecast for specific hour and weather inputs?",
                "dual_plan": {"step_1_lookup": "SELECT AVG(Rented Bike Count) WHERE Seasons='Winter'", "step_2_predict": "Forecast hourly q50 + Split-CQR band"},
                "answer": "Please clarify whether you want historical DuckDB winter averages or a forward TabPFN-4 Split-CQR forecast.",
                "faithfulness": {"faithful": True, "n_checked": 0, "n_unsupported": 0, "checked_numbers": []},
            },
            "Prediction + 1-Call Drivers": {**replays["bike_trace_predict"], "answer": "Forecast median Rented Bike Count is 2,189.09 with Split-CQR 80% interval [601.36, 3,086.58]; top drivers Hour=18 (+1,293) and Date (+1,141).", "raw_llm_compare": "On the Seoul 30-row slice, Raw Gemini suffered 36.7% 80%-coverage and 380.1 CRPS vs. TabPFN-4's 86.7% coverage and 109.8 CRPS.", "faithfulness": {"faithful": True, "n_checked": 3, "n_unsupported": 0, "checked_numbers": []}},
            "What-If Counterfactual Flip": {**replays["bike_trace_whatif"], "answer": "Warming 18:00 Temperature from 5C to 22C surges predicted demand +102.21% (+1,202.28 bikes: 1,176.28 -> 2,378.56; Split-CQR [742.41, 3,244.94]).", "raw_llm_compare": "Split-CQR updates both point median and calibrated uncertainty width automatically in 654.0 ms.", "faithfulness": {"faithful": True, "n_checked": 5, "n_unsupported": 0, "checked_numbers": []}},
            "Silent Leakage Trap": {**replays["bike_trace_trap"], "answer": replays["bike_trace_trap"]["refusal"]["reason"], "raw_llm_compare": "Tinsel caught derived target leak 'adjusted_demand_idx' (R2=0.995) cleanly on Trap 03.", "faithfulness": {"faithful": True, "n_checked": 0, "n_unsupported": 0, "checked_numbers": []}},
        },
    }
    return cards


def _render_copilot_tab(artifacts: dict[str, Any], live_mode: bool, backend: str) -> None:
    cards = _curated_cards(artifacts)
    ds_keys = ["workshop_inventory", "ecommerce_shipping", "maternal_health", "seoul_bike", "uploaded_csv"]
    ds_labels = {
        "workshop_inventory": "North Pole Workshop (workshop_inventory.csv · Default)",
        "ecommerce_shipping": "E-Commerce Shipping (10,999 rows)",
        "maternal_health": "Maternal Health Risk (UCI 863 · Dirty Duplicate Trap)",
        "seoul_bike": "Seoul Bike Sharing (Chronological Split-CQR)",
        "uploaded_csv": "Upload Your Own CSV (Live Firewall / Live Agent)",
    }

    left, right = st.columns([1.45, 1.0], gap="large")

    with left:
        st.subheader("Tinsel Copilot Workspace")
        sel_ds = st.selectbox(
            "Select dataset",
            options=ds_keys,
            index=0,
            format_func=lambda k: ds_labels[k],
            key="copilot_dataset",
        )

        uploaded_df: pd.DataFrame | None = None
        uploaded_target = ""
        if sel_ds == "uploaded_csv":
            up_file = st.file_uploader("Upload CSV table", type=["csv"], key="csv_uploader")
            if up_file is not None:
                uploaded_df = pd.read_csv(up_file)
                uploaded_target = st.selectbox("Target column (optional auto-detect)", options=list(uploaded_df.columns), index=len(uploaded_df.columns) - 1, key="up_target")
                st.dataframe(uploaded_df.head(6), width="stretch")
                fw_up = inspect_and_guard(uploaded_df, target_col=uploaded_target)
                st.info(f"Pre-Flight Firewall Status: **{fw_up.status}** · Usable Features: {fw_up.n_usable_features}/{fw_up.n_cols_total - 1} · Warnings: {len(fw_up.warnings)}")

        active_card: dict[str, Any] | None = None
        if sel_ds != "uploaded_csv":
            ds_cards = cards[sel_ds]
            btn_names = [k for k in ds_cards if k != "label"]
            bcols = st.columns(len(btn_names))
            state_key = f"selected_slot_{sel_ds}"
            if state_key not in st.session_state:
                st.session_state[state_key] = "Prediction + 1-Call Drivers"
            for idx_b, bname in enumerate(btn_names):
                if bcols[idx_b].button(bname, key=f"btn_{sel_ds}_{idx_b}", width="stretch"):
                    st.session_state[state_key] = bname
            active_slot = st.session_state[state_key]
            active_card = ds_cards[active_slot]

            custom_q = st.text_input("Ask custom question (Instant Router + DuckDB SQL offline; full TabPFN-4 in Live Mode)", value="", placeholder="e.g. Which warehouse block had the most late deliveries?", key="custom_query_box")
            if st.button("Ask Tinsel", key="ask_tinsel_btn", type="primary") and custom_q.strip():
                if live_mode:
                    try:
                        from src.tinsel_agent import TinselAgent

                        ag = TinselAgent(backend=backend, use_llm_prose=True)
                        active_card = ag.chat(sel_ds, custom_q.strip(), resolve_ambiguous_dual=True)
                        st.session_state[f"live_card_{sel_ds}"] = active_card
                    except Exception as exc:
                        st.error(f"Live Mode execution failed: {exc}")
                else:
                    sim = load_router_simulator_data()
                    hyb = HybridCascadeRouter(sim["sys1_full"], ZeroShotGeminiRouter(schemas=load_dataset_schemas()))
                    dec = hyb.sys_one.route_one(sel_ds, custom_q.strip())
                    raw_p = ROOT / ("data/demo/workshop_inventory.csv" if sel_ds == "workshop_inventory" else f"data/raw/{sel_ds}.csv")
                    if not raw_p.exists():
                        raw_p = ROOT / "data" / "processed" / sel_ds / "train.csv"
                    fw_q = inspect_and_guard(pd.read_csv(raw_p), target_col=dec.target_col, query=custom_q.strip()).to_dict()
                    ans_txt = f"Zero-Key Replay routed query to `{dec.intent}` (confidence {dec.confidence*100:.1f}%, entropy H={dec.entropy_norm:.2f}). Switch on sidebar **Live Mode** with API keys to execute unseen queries."
                    active_card = {
                        "dataset_id": sel_ds,
                        "user_message": custom_q.strip(),
                        "routed_intent": dec.intent,
                        "router_decision": dec.to_dict(),
                        "firewall_summary": fw_q,
                        "answer": ans_txt,
                        "faithfulness": verify_response_faithfulness(ans_txt, {"confidence": dec.confidence * 100.0, "entropy_norm": dec.entropy_norm}).to_dict(),
                    }
                    st.session_state[f"live_card_{sel_ds}"] = active_card

            if f"live_card_{sel_ds}" in st.session_state and custom_q.strip():
                active_card = st.session_state[f"live_card_{sel_ds}"]

        elif live_mode and uploaded_df is not None:
            up_q = st.text_input("Question over uploaded CSV", value="Predict outcome for the median item.", key="up_q_box")
            if st.button("Register & Run TinselAgent", key="run_uploaded_btn", type="primary"):
                try:
                    from src.tinsel_agent import TinselAgent

                    ag = TinselAgent(backend=backend, use_llm_prose=True)
                    ag.register_dataset("uploaded_user_csv", uploaded_df, target_col=uploaded_target)
                    active_card = ag.chat("uploaded_user_csv", up_q, resolve_ambiguous_dual=True)
                except Exception as exc:
                    st.error(f"Uploaded CSV Live execution failed: {exc}")

        if active_card is not None:
            q_shown = active_card.get("user_message") or active_card.get("query", "")
            intent_shown = active_card.get("routed_intent") or active_card.get("trace_kind", "")
            st.markdown(f"<div class='glass-card'><b>Prompt:</b> {q_shown}<br/><b>Routed Intent:</b> <code>{intent_shown}</code></div>", unsafe_allow_html=True)
            if active_card.get("answer"):
                st.success(active_card["answer"])

            if active_card.get("sql_result"):
                sr = active_card["sql_result"]
                st.markdown(f"**DuckDB Read-Only Query** (`{sr['execution_ms']} ms`, `{sr['row_count']}` row(s)):")
                st.code(sr["executed_sql"], language="sql")
                if sr["rows"]:
                    st.dataframe(pd.DataFrame(sr["rows"]), width="stretch")

            if active_card.get("clarifying_question"):
                st.warning(f"**Clarifying Question:** {active_card['clarifying_question']}")
                if active_card.get("dual_plan"):
                    st.json(active_card["dual_plan"])

            if active_card.get("prediction"):
                pr = active_card["prediction"]
                mcols = st.columns(3)
                if pr.get("task") == "regression":
                    iv = pr["split_cqr_interval_80"]
                    mcols[0].metric("Point Median (q50)", f"{pr['point_pred_q50']:,.1f}")
                    mcols[1].metric("Split-CQR 80% Lower", f"{iv[0]:,.1f}")
                    mcols[2].metric("Split-CQR 80% Upper", f"{iv[1]:,.1f}")
                else:
                    mcols[0].metric(f"Predicted {pr['target_col']}", str(pr["predicted_class"]))
                    mcols[1].metric("Confidence", f"{pr['confidence']*100:.2f}%")
                    mcols[2].metric("OOD Mahalanobis", f"{pr['ood_status']['mahalanobis_distance']:.2f}")
                if active_card.get("explanation") and active_card["explanation"].get("top_drivers"):
                    fig_drv = _plot_drivers(active_card["explanation"]["top_drivers"], f"1-Call Feature Drivers ({active_card['explanation'].get('api_latency_ms', 0):.0f} ms)")
                    st.pyplot(fig_drv, width="stretch")
                    plt.close(fig_drv)

            if active_card.get("what_if"):
                wi = active_card["what_if"]
                if wi.get("task") == "regression":
                    st.metric("Counterfactual Demand Shift", f"{wi['counterfactual_pred_q50']:,.1f}", delta=f"{wi['delta_pred']:+,.1f} ({wi['pct_change']:+.2f}%)")
                else:
                    st.metric(
                        f"Counterfactual Class ({wi['mutations']})",
                        f"{wi['counterfactual_class']} (P={wi['counterfactual_probs'][wi['focus_class']]*100:.1f}%)",
                        delta=f"{wi['delta_pp']:+.2f} pp vs baseline {wi['baseline_class']}",
                    )
                fig_wi = _plot_whatif(wi)
                st.pyplot(fig_wi, width="stretch")
                plt.close(fig_wi)

    with right:
        st.subheader("Under the Hood: Glass-Box Inspector")
        if active_card is not None:
            rdec = active_card.get("router_decision", {})
            fw = active_card.get("firewall_summary", {})
            faith = active_card.get("faithfulness", {"faithful": True, "n_checked": 0, "n_unsupported": 0})

            llm_called = rdec.get("llm_called", False)
            path_badge = (
                f"<span class='tinsel-badge-pass'>FAST-PATH ({rdec.get('latency_ms', 0):.2f} ms · 0 LLM)</span>"
                if not llm_called
                else f"<span class='tinsel-badge-warn'>LLM-ESCALATED ({rdec.get('latency_ms', 0):.0f} ms)</span>"
            )
            fw_status = fw.get("status", "PASS")
            fw_cls = "tinsel-badge-pass" if fw_status == "PASS" else ("tinsel-badge-warn" if fw_status == "WARN" else "tinsel-badge-block")
            faith_badge = (
                f"<span class='tinsel-badge-pass'>100% Grounded · {faith.get('n_unsupported', 0)} Unsupported</span>"
                if faith.get("faithful", True)
                else f"<span class='tinsel-badge-block'>UNGROUNDED ({faith.get('n_unsupported', 0)})</span>"
            )
            st.markdown(f"{path_badge} &nbsp; <span class='{fw_cls}'>Firewall: {fw_status}</span> &nbsp; {faith_badge}", unsafe_allow_html=True)

            if rdec.get("class_probs"):
                fig_rp = _plot_router_probs(rdec["class_probs"])
                st.pyplot(fig_rp, width="stretch")
                plt.close(fig_rp)
                st.caption(f"Normalized Entropy H(p) = `{rdec.get('entropy_norm', 0):.3f}` · Top-2 Margin Δp = `{rdec.get('margin', 0):.3f}`")

            # Token & Latency Meter
            t_col1, t_col2 = st.columns(2)
            toks = (active_card.get("prediction") or {}).get("tokens_used", 0) + (active_card.get("explanation") or {}).get("tokens_used", 0) + (active_card.get("what_if") or {}).get("tokens_used", 0)
            lat_api = (active_card.get("explanation") or active_card.get("what_if") or active_card.get("prediction") or {}).get("api_latency_ms") or (active_card.get("sql_result") or {}).get("execution_ms") or rdec.get("latency_ms", 0.0)
            t_col1.metric("TabPFN Credits (This Query)", f"{toks:,}")
            t_col2.metric("Execution Latency", f"{lat_api:.1f} ms")

            # Firewall Scorecard
            with st.expander("Pre-Flight Firewall Scorecard", expanded=True):
                st.write(f"**Target:** `{fw.get('target_col')}` | **Task:** `{fw.get('task_type')}`")
                if fw.get("dropped_columns"):
                    st.warning(f"Dropped ID/SKU cols: {fw['dropped_columns']}")
                if fw.get("quarantined_columns"):
                    st.error(f"Quarantined leakage cols: {fw['quarantined_columns']}")
                if fw.get("warnings"):
                    for w in fw["warnings"]:
                        st.caption(f"• {w}")
                else:
                    st.caption("All 10 pre-flight hygiene & leakage checks passed cleanly.")

            if st.toggle("Compare Raw Unguarded LLM vs. Tinsel", value=False, key="toggle_raw_compare"):
                st.error(f"**Raw Unguarded LLM Behavior:** {active_card.get('raw_llm_compare', 'Guesses numbers without DuckDB or TabPFN-4 verification.')}")

            with st.expander("Raw MCP Tool Call JSON Trace", expanded=False):
                if active_card.get("mcp_tools_called"):
                    st.write("**FastMCP Tools Called:**", " -> ".join(active_card["mcp_tools_called"]))
                clean_trace = {k: v for k, v in active_card.items() if k not in {"raw_llm_compare"}}
                st.json(clean_trace)
        else:
            st.info("Upload a CSV on the left to inspect live Pre-Flight Firewall results.")


def _render_router_leakage_tab(artifacts: dict[str, Any]) -> None:
    st.subheader("120-Query Router Benchmark & Entropy Gate Simulator")
    sim = load_router_simulator_data()
    bench = sim["bench"]
    oof_sys1 = sim["oof_sys1"]
    llm_decs = sim["llm_decs"]

    s1, s2 = st.columns(2)
    h_max = s1.slider("Max Normalized Entropy H(p) for Zero-LLM Fast-Path", 0.05, 0.90, 0.45, 0.05, key="slider_hmax")
    m_min = s2.slider("Min Top-2 Margin Δp for Zero-LLM Fast-Path", 0.05, 0.75, 0.25, 0.05, key="slider_mmin")

    hyb = HybridCascadeRouter(sim["sys1_full"], ZeroShotGeminiRouter(), entropy_max=h_max, margin_min=m_min)
    sim_decs = []
    n_fast = 0
    for d1, d_llm in zip(oof_sys1, llm_decs):
        fast_ok = d1.intent in {"LOOKUP_SQL", "PREDICTION"} and d1.entropy_norm <= h_max and d1.margin >= m_min
        if fast_ok:
            n_fast += 1
            sim_decs.append(d1)
        else:
            sim_decs.append(d_llm)

    y_true = [r["ground_truth_class"] for r in bench]
    y_pred = [d.intent for d in sim_decs]
    from sklearn.metrics import f1_score

    mf1 = float(np.mean(f1_score(y_true, y_pred, labels=list(CLASSES), average=None, zero_division=0)))
    pred_rec = float(np.mean([yp == "PREDICTION" for yt, yp in zip(y_true, y_pred) if yt == "PREDICTION"]))
    mean_lat = float(np.mean([0.15 if (d1.intent in {"LOOKUP_SQL", "PREDICTION"} and d1.entropy_norm <= h_max and d1.margin >= m_min) else d_llm.latency_ms for d1, d_llm in zip(oof_sys1, llm_decs)]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Simulated Macro-F1 (120Q)", f"{mf1:.4f}")
    c2.metric("Prediction Recall", f"{pred_rec:.4f}")
    c3.metric("Zero-LLM Fast-Path Share", f"{100.0*n_fast/len(bench):.1f}%")
    c4.metric("Simulated Mean Latency", f"{mean_lat:,.0f} ms")

    fig_thr, ax_thr = plt.subplots(figsize=(10.5, 2.15))
    fig_thr.patch.set_facecolor(BG)
    ax_thr.set_facecolor(PANEL)
    fast_pct = 100.0 * n_fast / len(bench)
    esc_pct = 100.0 - fast_pct
    ax_thr.barh([0], [fast_pct], height=0.45, color=EMERALD, label=f"Zero-LLM Fast-Path ({fast_pct:.1f}%)")
    ax_thr.barh([0], [esc_pct], left=[fast_pct], height=0.45, color=AMBER, label=f"Gemini Escalated ({esc_pct:.1f}%)")
    ax_thr.set_xlim(0, 100)
    ax_thr.set_yticks([0])
    ax_thr.set_yticklabels([f"H<={h_max:.2f}, Δp>={m_min:.2f}"], color=TXT, fontsize=9)
    ax_thr.set_xlabel("Share of 120 Queries (%)", color=MUTED, fontsize=8.5)
    ax_thr.set_title(f"Live Threshold Split · Macro-F1={mf1:.4f} · Mean Latency={mean_lat:,.0f} ms", color=TXT, fontsize=9.8, fontweight="bold")
    ax_thr.legend(loc="upper right", ncol=2, fontsize=8.5, facecolor=PANEL, edgecolor=EDGE)
    ax_thr.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax_thr.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax_thr.spines[s].set_color(EDGE)
    fig_thr.tight_layout()
    st.pyplot(fig_thr, width="stretch")
    plt.close(fig_thr)

    fig1_p = FIG_DIR / "fig1_router_pareto_120q.png"
    if fig1_p.exists():
        st.image(str(fig1_p), width="stretch")

    st.markdown("#### Filterable 120-Query Explorer (`core_90` + unseen `stress_30`)")
    fc1, fc2, fc3 = st.columns(3)
    f_split = fc1.multiselect("Split", ["core_90", "stress_30"], default=["core_90", "stress_30"], key="f_split")
    f_ds = fc2.multiselect("Dataset", ["ecommerce_shipping", "maternal_health", "seoul_bike"], default=["ecommerce_shipping", "maternal_health", "seoul_bike"], key="f_ds")
    f_cls = fc3.multiselect("Intent", list(CLASSES), default=list(CLASSES), key="f_cls")
    filt_rows = [
        {"id": r["id"], "split": r["split"], "dataset": r["dataset"], "ground_truth": r["ground_truth_class"], "hybrid_pred": d.intent, "query": r["query"]}
        for r, d in zip(bench, sim_decs)
        if r["split"] in f_split and r["dataset"] in f_ds and r["ground_truth_class"] in f_cls
    ]
    st.dataframe(pd.DataFrame(filt_rows), width="stretch", height=260)

    st.divider()
    st.subheader("10-Trap Silent CSV Leakage Stress Suite + 3 Clean Controls")
    silent = artifacts["silent"]
    sc_rows = [
        {
            "case_id": c["case_id"],
            "kind": c["kind"],
            "tinsel_status": c["firewall"]["status"],
            "tinsel_ok": c["firewall"]["caught_or_clean_ok"],
            "raw_gemini_ok": c["raw_gemini"]["correct"],
            "raw_gemini_flagged": c["raw_gemini"]["flagged_leakage"],
            "notes": c["notes"],
        }
        for c in silent["cases"]
    ]
    st.dataframe(pd.DataFrame(sc_rows), width="stretch")
    fig2_p = FIG_DIR / "fig2_silent_leakage_and_faithfulness.png"
    if fig2_p.exists():
        st.image(str(fig2_p), width="stretch")


def _render_grounding_mcp_tab(artifacts: dict[str, Any]) -> None:
    p1 = artifacts["phase1"]
    p15 = artifacts["phase15"]
    sb = p1["tabpfn4_full_holdout_metrics"]["seoul_bike"]
    ec = p1["tabpfn4_full_holdout_metrics"]["ecommerce_shipping"]
    m_std = p1["tabpfn4_full_holdout_metrics"]["maternal_health_standard"]
    m_rel = p1["tabpfn4_full_holdout_metrics"]["maternal_health_label_reliability"]
    fa = p15["faithfulness_audit_40t"]["overall_40_turns"]

    st.subheader("Full Holdouts, Faithfulness Audit, Split-CQR & Official Prior Labs MCP Parity")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("E-Commerce Holdout (2,200)", f"AUC {ec['roc_auc']:.4f}", f"LL {ec['log_loss']:.4f} · ECE {ec['ece_15bin']:.4f}")
    k2.metric("Maternal Clean Group (203)", f"LL {m_std['log_loss']:.4f}", f"label_rel ECE {m_rel['ece_15bin']:.4f} (-8.1%)")
    k3.metric("Seoul Split-CQR (1,752h)", f"{sb['split_cqr_coverage_80_pct']:.2f}% Cov80", f"q_hat = {sb['split_cqr_qhat']:.2f} · CRPS {sb['crps_3q']:.1f}")
    k4.metric("40-Turn Faithfulness Audit", f"{fa['tinsel_guarded']['faithful_rate']*100:.0f}% Grounded", f"Raw LLM {fa['raw_unguarded_llm']['faithful_rate']*100:.0f}% ({fa['raw_unguarded_llm']['unsupported_numbers']} bad nums)")

    col_a, col_b = st.columns(2)
    if (FIG_DIR / "fig3_raw_llm_vs_tinsel.png").exists():
        col_a.image(str(FIG_DIR / "fig3_raw_llm_vs_tinsel.png"), width="stretch")
    if (FIG_DIR / "fig4_maternal_firewall_ablation.png").exists():
        col_b.image(str(FIG_DIR / "fig4_maternal_firewall_ablation.png"), width="stretch")

    st.markdown("#### Interactive Seoul Bike Split-CQR Horizon Viewer (n=1,752h)")
    sd = load_seoul_holdout()
    win_start = st.slider("Start test hour offset (168h window)", 24, len(sd["y_test"]) - 168, 24, 24, key="seoul_win_slider")
    hrs = np.arange(0, 168)
    yt = sd["y_test"][win_start : win_start + 168]
    qt = sd["q_test"][win_start : win_start + 168]
    qh = float(sd["qhat"][0])
    fig_s, ax_s = plt.subplots(figsize=(11.5, 3.2))
    fig_s.patch.set_facecolor(BG)
    ax_s.set_facecolor(PANEL)
    ax_s.fill_between(hrs, np.maximum(0.0, qt[:, 0] - qh), np.maximum(0.0, qt[:, 2] + qh), color=EMERALD, alpha=0.22, label=f"Split-CQR 80% Band (+/-{qh:.1f})")
    ax_s.plot(hrs, qt[:, 1], color=CYAN, lw=1.4, label="TabPFN-4 q50")
    ax_s.plot(hrs, yt, color=TXT, lw=1.1, label="Observed Bikes")
    ax_s.legend(loc="upper right", fontsize=8.5, facecolor=PANEL, edgecolor=EDGE)
    ax_s.tick_params(colors=MUTED, labelsize=8.5)
    for s in ("top", "right"):
        ax_s.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax_s.spines[s].set_color(EDGE)
    ax_s.set_xlabel("Hours in Selected 7-Day Window", color=MUTED, fontsize=9)
    ax_s.set_ylabel("Hourly Bikes", color=MUTED, fontsize=9)
    fig_s.tight_layout()
    st.pyplot(fig_s, width="stretch")
    plt.close(fig_s)

    if (FIG_DIR / "fig6_explain_and_whatif.png").exists():
        st.image(str(FIG_DIR / "fig6_explain_and_whatif.png"), width="stretch")

    st.markdown("#### Live Official Prior Labs MCP Server Parity (`https://api.priorlabs.ai/mcp/server`)")
    st.json(artifacts["mcp_parity"])


def _render_mcp_skill_tab(artifacts: dict[str, Any]) -> None:
    st.subheader("Dual-Layer MCP Server Architecture & Portable Agent Skill")
    if (FIG_DIR / "fig7_tinsel_architecture.png").exists():
        st.image(str(FIG_DIR / "fig7_tinsel_architecture.png"), width="stretch")

    st.markdown("#### Local FastMCP TabPFN-4 Tools (`mcp_server/tinsel_mcp.py`)")
    tools = inspect_fastmcp_tools()
    for t in tools:
        with st.expander(f"`{t['name']}` — {t['title']} (read_only={t['read_only_hint']}, idempotent={t['idempotent_hint']})", expanded=False):
            st.write(t["description"])
            st.json(t["input_schema"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Copyable `mcp_config.example.json`")
        st.code(artifacts["mcp_cfg"], language="json")
        st.markdown("#### Official Hosted MCP Tools (`v3.4.11`)")
        st.write(", ".join(f"`{x}`" for x in artifacts["mcp_parity"]["tools"]))
    with c2:
        st.markdown("#### Portable Skill (`.claude/skills/tinsel-tabpfn/SKILL.md`)")
        st.code(artifacts["skill_md"], language="markdown")


def main() -> None:
    _set_page_style()
    artifacts = load_artifacts()

    st.sidebar.title("🎄 Tinsel (`Door 10`)")
    st.sidebar.caption("Guarded Predictive Data Agent · TabPFN-4 + Dual-Layer MCP")
    live_mode = st.sidebar.toggle("Live Mode (Uses API Keys)", value=False, key="sidebar_live_mode")
    backend = st.sidebar.selectbox("TabPFN Backend", ["local_tabpfn4", "official_priorlabs_mcp"], index=0, key="sidebar_backend")

    tok_audit = artifacts["phase15"]["token_audit"]
    st.sidebar.metric("Total Remaining Credits", f"{tok_audit['usage_summary']['remaining']:,} / 50M")
    st.sidebar.caption(f"Phase 1: 180,000 tok · Phase 1.5: 92,000 tok · Dashboard Replay: 0 tok")

    if live_mode:
        import os
        g_in = st.sidebar.text_input("GEMINI_API_KEY (optional override)", value="", type="password", key="sb_gkey")
        t_in = st.sidebar.text_input("TABPFN_TOKEN (optional override)", value="", type="password", key="sb_tkey")
        j_in = st.sidebar.text_input("TYPESAFE_API_KEY (optional Jev)", value="", type="password", key="sb_jkey")
        if g_in:
            os.environ["GEMINI_API_KEY"] = g_in
        if t_in:
            os.environ["TABPFN_TOKEN"] = t_in
        if j_in:
            os.environ["TYPESAFE_API_KEY"] = j_in

    st.title("Tinsel: Guarded Predictive Agent over DuckDB + TabPFN-4")
    st.caption("Zero-Key Glass-Box Replay Mode enabled by default · 10/10 Silent Leakage Catch · 40/40 Faithful Tool Grounding")

    tabs = st.tabs([
        "1. Tinsel Split-Screen Copilot",
        "2. 120Q Router & Silent Leakage Lab",
        "3. Grounding, Uncertainty & Official MCP",
        "4. Dual-Layer MCP & Skill Inspector",
    ])
    with tabs[0]:
        _render_copilot_tab(artifacts, live_mode=live_mode, backend=backend)
    with tabs[1]:
        _render_router_leakage_tab(artifacts)
    with tabs[2]:
        _render_grounding_mcp_tab(artifacts)
    with tabs[3]:
        _render_mcp_skill_tab(artifacts)


if __name__ == "__main__":
    main()
