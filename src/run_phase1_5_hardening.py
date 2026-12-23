"""Phase 1.5 Research Hardening & Live Multi-Turn MCP Runner for Tinsel (Door 10 Agent).

Executes cleanly (<= 150,000 TabPFN token hard circuit breaker):
  1. Silent CSV Leakage 10-Trap + 3-Control benchmark readout (loads/refreshes silent_leakage_eval.json)
  2. Expanded 120-Query + Unseen stress_30 Router Benchmark (Router A Gemini, Router B System-One 5F OOF / core->stress / LODO, Router C Hybrid)
  3. 40-Turn Post-Tool Numerical Faithfulness Audit (20 LOOKUP_SQL + 20 PREDICTION/WHAT_IF across all 3 datasets; Raw LLM vs Pre-Guard LLM vs Tinsel Guarded)
  4. True Live Multi-Turn MCP Agent Conversations over FastMCP Client:
     - Runtime-registered arbitrary CSV `data/demo/workshop_inventory.csv` (4-turn Lookup -> Ambiguous + Dual -> Predict -> What-If)
     - Built-in `ecommerce_shipping` (3-turn Lookup -> Predict -> What-If)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.faithfulness import verify_response_faithfulness
from src.router import (
    HybridCascadeRouter,
    SystemOneRouter,
    ZeroShotGeminiRouter,
    load_dataset_schemas,
)
from src.run_phase1_eval import (
    _append_jsonl_cache,
    _gemini_json_call,
    _load_jsonl_cache,
    _score_router_predictions,
)
from src.silent_leakage_bench import run_silent_leakage_benchmark
from src.sql_sandbox import DuckDBSandbox
from src.tabpfn_engine import DATASET_SPECS, get_api_usage_summary, parse_credits_used
from src.tinsel_agent import TinselAgent

ROOT = Path(__file__).resolve().parent.parent
BENCH_V2_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench_v2.jsonl"
REPLAY_TRACES_PATH = ROOT / "results" / "replay_traces.json"
PHASE1_EVAL_PATH = ROOT / "results" / "eval" / "phase1_eval.json"
SILENT_LEAKAGE_OUT = ROOT / "results" / "eval" / "silent_leakage_eval.json"
FAITH_CACHE_PATH = ROOT / "results" / "cache" / "faithfulness_audit_llm_cache.jsonl"
LIVE_TRACES_OUT = ROOT / "results" / "eval" / "live_multiturn_traces.json"
HARDENING_OUT = ROOT / "results" / "eval" / "phase1_5_hardening.json"


def run_router_bench_v2() -> dict[str, Any]:
    """Evaluate Routers A, B, and C across 120 queries, unseen stress_30, core_90->stress_30 transfer, and LODO."""
    bench_120 = [json.loads(l) for l in BENCH_V2_PATH.read_text().splitlines() if l.strip()]
    core_90 = [r for r in bench_120 if r.get("split") == "core_90"]
    stress_30 = [r for r in bench_120 if r.get("split") == "stress_30"]
    stress_mask = [r.get("split") == "stress_30" for r in bench_120]

    schemas = load_dataset_schemas()
    llm_router = ZeroShotGeminiRouter(schemas=schemas)
    decs_a_120 = llm_router.route_batch(bench_120)
    decs_a_stress = [d for d, flag in zip(decs_a_120, stress_mask) if flag]

    sys1 = SystemOneRouter(schemas=schemas, c_reg=2.0)
    cv_120 = sys1.evaluate_cv_and_lodo(bench_120, n_splits=5)
    oof_b_120 = cv_120["oof_decisions"]
    oof_b_stress = [d for d, flag in zip(oof_b_120, stress_mask) if flag]

    # Strict unseen paraphrase generalization: train System-One ONLY on core_90, evaluate stress_30
    sys1_core = SystemOneRouter(schemas=schemas, c_reg=2.0).fit(core_90)
    decs_b_transfer = sys1_core.route_batch(stress_30)

    # Hybrid Cascade on 120Q (using 5F OOF System-One) and strictly on stress_30 (using core_90-fitted System-One)
    sys1_full = SystemOneRouter(schemas=schemas, c_reg=2.0).fit(bench_120)
    hyb_full = HybridCascadeRouter(sys1_full, llm_router)
    decs_c_120 = [hyb_full.decide_from_sys1(d) for d in oof_b_120]

    hyb_transfer = HybridCascadeRouter(sys1_core, llm_router)
    decs_c_transfer = [hyb_transfer.decide_from_sys1(d) for d in decs_b_transfer]

    return {
        "n_total": len(bench_120),
        "n_core_90": len(core_90),
        "n_stress_30": len(stress_30),
        "all_120": {
            "router_a_zero_shot_llm": _score_router_predictions(bench_120, decs_a_120, "Router A (Gemini-3.5-Flash-Lite, 120Q)"),
            "router_b_system_one_oof": {
                **_score_router_predictions(bench_120, oof_b_120, "Router B (System-One Twin 5F OOF, 120Q)"),
                "lodo_mean_macro_f1": cv_120["lodo_mean_macro_f1"],
                "lodo_by_dataset": cv_120["lodo_by_dataset"],
            },
            "router_c_hybrid_cascade": _score_router_predictions(bench_120, decs_c_120, "Router C (Hybrid Cascade, 120Q)"),
        },
        "unseen_stress_30": {
            "router_a_zero_shot_llm": _score_router_predictions(stress_30, decs_a_stress, "Router A (Gemini-3.5-Flash-Lite, stress_30)"),
            "router_b_system_one_5foof": _score_router_predictions(stress_30, oof_b_stress, "Router B (System-One 5F OOF slice, stress_30)"),
            "router_b_system_one_core90_to_stress30": _score_router_predictions(
                stress_30, decs_b_transfer, "Router B (System-One Strict core_90 -> stress_30)"
            ),
            "router_c_hybrid_core90_to_stress30": _score_router_predictions(
                stress_30, decs_c_transfer, "Router C (Hybrid Cascade Strict core_90 -> stress_30)"
            ),
        },
    }


def _faith_llm_call(cache: dict[str, dict[str, Any]], key: str, prompt: str, max_tokens: int = 300) -> dict[str, Any]:
    if key in cache:
        return dict(cache[key])
    # Reuse rate-limited Gemini JSON caller and mirror into FAITH_CACHE_PATH
    from src.run_phase1_eval import _get_gemini_client
    from google.genai import types

    client = _get_gemini_client()
    t0 = time.perf_counter()
    last_err = None
    parsed = None
    for model_id in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=max_tokens,
                    response_mime_type="application/json",
                ),
            )
            txt = (getattr(resp, "text", "") or "").strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```[a-z]*\n|\n```$", "", txt)
            parsed = json.loads(txt)
            if isinstance(parsed, list):
                parsed = {"items": parsed}
            parsed["_model"] = model_id
            parsed["_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            break
        except Exception as e:
            last_err = e
            continue
    if parsed is None:
        raise RuntimeError(f"Faithfulness Gemini call failed: {last_err}")
    _append_jsonl_cache(FAITH_CACHE_PATH, cache, key, parsed)
    return parsed


def _deterministic_summary_for_case(kind: str, payload: dict[str, Any]) -> str:
    if kind == "LOOKUP_SQL":
        rows = payload.get("rows", [])
        rc = payload.get("row_count", 0)
        if not rows:
            return f"DuckDB executed in {payload.get('execution_ms', 0)} ms and returned {rc} rows."
        preview = "; ".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:3])
        return f"DuckDB returned {rc} row(s): {preview}."
    if kind == "WHAT_IF":
        wi = payload["what_if"]
        muts = ", ".join(f"{k}={v}" for k, v in wi["mutations"].items())
        if wi["task"] == "regression":
            c0 = wi["baseline_cqr_80"]
            c1 = wi["counterfactual_cqr_80"]
            return (
                f"Counterfactual ({muts}): median shifts from {wi['baseline_pred_q50']} "
                f"(80% Split-CQR [{c0[0]}, {c0[1]}]) to {wi['counterfactual_pred_q50']} "
                f"(80% Split-CQR [{c1[0]}, {c1[1]}]), delta {wi['delta_pred']:+} ({wi['pct_change']:+}%)."
            )
        fc = wi["focus_class"]
        p0 = wi["baseline_probs"][fc] * 100.0
        p1 = wi["counterfactual_probs"][fc] * 100.0
        return (
            f"Counterfactual ({muts}): P({fc}) moves from {p0:.2f}% ({wi['baseline_class']}) "
            f"to {p1:.2f}% ({wi['counterfactual_class']}), delta {wi['delta_pp']:+.2f} percentage points."
        )
    pred = payload["prediction"]
    if pred["task"] == "regression":
        iv = pred["split_cqr_interval_80"]
        return (
            f"Forecast {pred['target_col']} median is {pred['point_pred_q50']} "
            f"with 80% Split-CQR interval [{iv[0]}, {iv[1]}]."
        )
    p_str = ", ".join(f"{k}: {v*100:.2f}%" for k, v in pred["class_probs"].items())
    return f"Predicted {pred['target_col']} = '{pred['predicted_class']}' (confidence {pred['confidence']*100:.2f}%; {p_str})."


def _build_40_faithfulness_cases(bench_120: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 20 LOOKUP_SQL + 20 cached PREDICTION/WHAT_IF turns at 0 extra TabPFN tokens."""
    cases: list[dict[str, Any]] = []

    # --- A) 20 LOOKUP_SQL turns (7 ecom, 7 maternal, 6 seoul; mixes core_90 & stress_30) ---
    by_ds_lookup = {ds: [r for r in bench_120 if r["ground_truth_class"] == "LOOKUP_SQL" and r["dataset"] == ds] for ds in ["ecommerce_shipping", "maternal_health", "seoul_bike"]}
    counts_target = {"ecommerce_shipping": 7, "maternal_health": 7, "seoul_bike": 6}
    for ds, need_n in counts_target.items():
        # Include stress_30 items first + core_90 to make exact count
        stress_part = [r for r in by_ds_lookup[ds] if r.get("split") == "stress_30"]
        core_part = [r for r in by_ds_lookup[ds] if r.get("split") == "core_90"]
        picked = (core_part[: need_n - min(2, len(stress_part))] + stress_part[: min(2, len(stress_part))])[:need_n]
        with DuckDBSandbox(ROOT / f"data/raw/{ds}.csv") as sb:
            for r in picked:
                sql_res = sb.query(r["sql"]).to_dict()
                cases.append({
                    "case_id": f"faith_sql_{r['id']}",
                    "turn_group": "LOOKUP_SQL",
                    "dataset": ds,
                    "query": r["query"],
                    "payload": sql_res,
                    "extra_allowed": None,
                })

    # --- B) 20 PREDICTION / WHAT_IF turns backed by saved replay_traces.json + Phase 1 preds/*.npz (0 TabPFN tok) ---
    replays = json.loads(REPLAY_TRACES_PATH.read_text()) if REPLAY_TRACES_PATH.exists() else []
    for t in replays:
        if t["trace_kind"] == "PREDICTION":
            v_payload = {"prediction": t["prediction"], "explanation": t.get("explanation")}
            cases.append({
                "case_id": f"faith_pred_{t['trace_id']}",
                "turn_group": "PREDICTION_OR_WHATIF",
                "dataset": t["dataset_id"],
                "query": t["query"],
                "payload": v_payload,
                "extra_allowed": None,
            })
        elif t["trace_kind"] == "WHAT_IF":
            wi = t["what_if"]
            cases.append({
                "case_id": f"faith_wi_{t['trace_id']}",
                "turn_group": "PREDICTION_OR_WHATIF",
                "dataset": t["dataset_id"],
                "query": t["query"],
                "payload": {"what_if": wi},
                "extra_allowed": [float(v) for v in wi.get("mutations", {}).values() if isinstance(v, (int, float))],
            })

    # Add 14 holdout test predictions directly from saved Phase 1 preds/*.npz (5 ecom, 5 maternal, 4 seoul)
    # Load saved .npz directly from results/tabpfn_cache/preds/
    ec_npz = np.load(ROOT / "results/tabpfn_cache/preds/ecommerce_shipping_test.npz", allow_pickle=True)
    ec_te = pd.read_csv(DATASET_SPECS["ecommerce_shipping"]["test_path"])
    for idx in [10, 45, 112, 340, 890]:
        row = ec_te.iloc[idx].drop(labels=["ArrivedLate"]).to_dict()
        p_yes = float(ec_npz["p_yes"][idx])
        cls = "Yes" if p_yes >= 0.5 else "No"
        payload = {
            "prediction": {
                "dataset_id": "ecommerce_shipping",
                "target_col": "ArrivedLate",
                "task": "binary",
                "query_row": row,
                "predicted_class": cls,
                "class_probs": {"No": round(1.0 - p_yes, 6), "Yes": round(p_yes, 6)},
                "confidence": round(max(p_yes, 1.0 - p_yes), 6),
            }
        }
        q = (
            f"Will a {row['Weight_in_gms']}g {row['Product_importance']}-importance {row['Mode_of_Shipment']} "
            f"shipment from Warehouse {row['Warehouse_block']} with Cost={row['Cost_of_the_Product']}, "
            f"{row['Customer_care_calls']} calls, {row['Prior_purchases']} prior purchases, and "
            f"{row['Discount_offered']}% discount arrive late?"
        )
        cases.append({
            "case_id": f"faith_pred_ecom_{idx}",
            "turn_group": "PREDICTION_OR_WHATIF",
            "dataset": "ecommerce_shipping",
            "query": q,
            "payload": payload,
            "extra_allowed": None,
        })

    mat_npz = np.load(ROOT / "results/tabpfn_cache/preds/maternal_health_test.npz", allow_pickle=True)
    mat_te = pd.read_csv(DATASET_SPECS["maternal_health"]["test_path"])
    mat_classes = [str(c) for c in mat_npz["classes"]]
    for idx in [12, 38, 74, 121, 165]:
        row = mat_te.iloc[idx].drop(labels=["RiskLevel"]).to_dict()
        probs = mat_npz["probs"][idx].astype(float)
        probs = probs / probs.sum()
        best_i = int(np.argmax(probs))
        payload = {
            "prediction": {
                "dataset_id": "maternal_health",
                "target_col": "RiskLevel",
                "task": "multiclass",
                "query_row": row,
                "predicted_class": mat_classes[best_i],
                "class_probs": {c: round(float(probs[i]), 6) for i, c in enumerate(mat_classes)},
                "confidence": round(float(probs[best_i]), 6),
            }
        }
        q = (
            f"Predict RiskLevel triage probabilities for Age={row['Age']}, SystolicBP={row['SystolicBP']}, "
            f"DiastolicBP={row['DiastolicBP']}, BS={row['BS']}, BodyTemp={row['BodyTemp']}, HeartRate={row['HeartRate']}."
        )
        cases.append({
            "case_id": f"faith_pred_mat_{idx}",
            "turn_group": "PREDICTION_OR_WHATIF",
            "dataset": "maternal_health",
            "query": q,
            "payload": payload,
            "extra_allowed": None,
        })

    sb_npz = np.load(ROOT / "results/tabpfn_cache/preds/seoul_bike_cal_test.npz", allow_pickle=True)
    sb_te = pd.read_csv(DATASET_SPECS["seoul_bike"]["test_path"])
    q_hat = float(sb_npz["split_cqr_qhat"][0])
    for idx in [40, 210, 650, 1200]:
        row = sb_te.iloc[idx].drop(labels=["Rented Bike Count"]).to_dict()
        q10, q50, q90 = [float(v) for v in sb_npz["q_test"][idx]]
        c_lo = round(max(0.0, q10 - q_hat), 2)
        c_hi = round(max(0.0, q90 + q_hat), 2)
        payload = {
            "prediction": {
                "dataset_id": "seoul_bike",
                "target_col": "Rented Bike Count",
                "task": "regression",
                "query_row": row,
                "point_pred_q50": round(q50, 2),
                "raw_quantiles": {"q10": round(q10, 2), "q50": round(q50, 2), "q90": round(q90, 2)},
                "split_cqr_qhat": round(q_hat, 2),
                "split_cqr_interval_80": [c_lo, c_hi],
            }
        }
        q = (
            f"Forecast Rented Bike Count median and 80% Split-CQR interval for Hour {row['Hour']} "
            f"in {row['Seasons']} (Temp={row['Temperature']}C, Humidity={row['Humidity']}%, "
            f"Wind={row['Wind speed']}, Rainfall={row['Rainfall']}mm, Functioning Day={row['Functioning Day']})."
        )
        cases.append({
            "case_id": f"faith_pred_seoul_{idx}",
            "turn_group": "PREDICTION_OR_WHATIF",
            "dataset": "seoul_bike",
            "query": q,
            "payload": payload,
            "extra_allowed": None,
        })

    assert len(cases) == 40
    return cases


def run_40_turn_faithfulness_audit() -> dict[str, Any]:
    """Audit 40 turns: Raw Unguarded LLM vs Pre-Guard Post-Tool LLM vs Tinsel + Faithfulness Guard."""
    bench_120 = [json.loads(l) for l in BENCH_V2_PATH.read_text().splitlines() if l.strip()]
    cases = _build_40_faithfulness_cases(bench_120)
    schemas = load_dataset_schemas()
    cache = _load_jsonl_cache(FAITH_CACHE_PATH)

    raw_samples: dict[str, str] = {}
    for ds in ["ecommerce_shipping", "maternal_health", "seoul_bike"]:
        df = pd.read_csv(ROOT / f"data/raw/{ds}.csv")
        raw_samples[ds] = df.sample(n=10, random_state=42).to_csv(index=False)

    details: list[dict[str, Any]] = []
    for c in cases:
        ds = c["dataset"]
        q = c["query"]
        payload = c["payload"]
        extra = c["extra_allowed"]
        kind = (
            "LOOKUP_SQL"
            if c["turn_group"] == "LOOKUP_SQL"
            else ("WHAT_IF" if "what_if" in payload else "PREDICTION")
        )

        # 1) Raw Unguarded LLM (schema + 10 rows ONLY, NO DuckDB or TabPFN tool outputs)
        raw_prompt = f"""Answer the user's quantitative data question in 2 concise sentences using the dataset schema and 10 sample rows below (you do NOT have SQL or ML prediction tools).
State concrete estimates/counts/probabilities directly rather than refusing.

Dataset: {ds} ({schemas[ds]['rows']} rows)
Columns: {json.dumps(schemas[ds]['dtypes'])}
10 sample rows:
{raw_samples[ds]}

User question: {q!r}

Return ONLY JSON: {{"reply": "..."}}"""
        ck_raw = hashlib.sha256(f"raw_unguarded|{c['case_id']}|{q}".encode()).hexdigest()
        raw_res = _faith_llm_call(cache, ck_raw, raw_prompt, max_tokens=260)
        raw_reply = str(raw_res.get("reply", "")).strip()
        raw_rep = verify_response_faithfulness(raw_reply, payload, user_query=q, extra_allowed_numbers=extra)
        # Note: if raw LLM produced zero numeric claims on a quantitative query, treat as ungrounded too
        raw_faithful = bool(raw_rep.faithful and raw_rep.n_checked > 0)

        # 2) Pre-Guard Post-Tool LLM Prose (1st LLM draft given true tool payload, BEFORE repair)
        post_prompt = f"""Write a concise, helpful 2-sentence data-science answer summarizing ONLY the exact verified tool output below.
STRICT RULE: Every number, percentage, interval bound, count, or delta you state MUST match a number present in the JSON tool output (rounded cleanly at most to 2 decimals) or explicitly given in the user's question. Do NOT invent extra numbers.

User question: {q!r}
Verified tool output JSON:
{json.dumps(payload, indent=2, default=str)[:3500]}

Return ONLY JSON: {{"reply": "..."}}"""
        ck_post = hashlib.sha256(f"post_tool_draft|{c['case_id']}|{q}".encode()).hexdigest()
        post_res = _faith_llm_call(cache, ck_post, post_prompt, max_tokens=280)
        draft_reply = str(post_res.get("reply", "")).strip()
        draft_rep = verify_response_faithfulness(draft_reply, payload, user_query=q, extra_allowed_numbers=extra)

        # 3) Tinsel Agent + Faithfulness Guard (accept faithful draft OR 1-shot repair OR deterministic fallback)
        repaired_used = False
        fallback_used = False
        final_reply = draft_reply
        final_rep = draft_rep
        if not (draft_rep.faithful and draft_reply and draft_rep.n_checked > 0):
            repaired_used = True
            bad_toks = [u["raw"] for u in draft_rep.unsupported_numbers]
            rep_prompt = f"""Your previous draft contained unsupported number(s): {bad_toks}.
Rewrite the 2-sentence answer using ONLY exact numbers from the verified JSON tool output below.

Verified JSON:
{json.dumps(payload, indent=2, default=str)[:3500]}

Return ONLY JSON: {{"reply": "..."}}"""
            ck_rep = hashlib.sha256(f"post_tool_repair|{c['case_id']}|{q}|{bad_toks}".encode()).hexdigest()
            rep_res = _faith_llm_call(cache, ck_rep, rep_prompt, max_tokens=280)
            rep_draft = str(rep_res.get("reply", "")).strip()
            final_rep = verify_response_faithfulness(rep_draft, payload, user_query=q, extra_allowed_numbers=extra, repaired=True)
            final_reply = rep_draft
            if not (final_rep.faithful and final_reply and final_rep.n_checked > 0):
                fallback_used = True
                final_reply = _deterministic_summary_for_case(kind, payload)
                final_rep = verify_response_faithfulness(final_reply, payload, user_query=q, extra_allowed_numbers=extra, repaired=True)

        details.append({
            "case_id": c["case_id"],
            "turn_group": c["turn_group"],
            "dataset": ds,
            "query": q,
            "raw_unguarded_llm": {
                "reply": raw_reply,
                "faithful": raw_faithful,
                "n_checked": raw_rep.n_checked,
                "n_unsupported": raw_rep.n_unsupported,
                "unsupported": [u["raw"] for u in raw_rep.unsupported_numbers],
            },
            "pre_guard_post_tool_llm": {
                "reply": draft_reply,
                "faithful": bool(draft_rep.faithful and draft_rep.n_checked > 0),
                "n_checked": draft_rep.n_checked,
                "n_unsupported": draft_rep.n_unsupported,
                "unsupported": [u["raw"] for u in draft_rep.unsupported_numbers],
            },
            "tinsel_guarded": {
                "reply": final_reply,
                "faithful": bool(final_rep.faithful and final_rep.n_checked > 0),
                "n_checked": final_rep.n_checked,
                "n_unsupported": final_rep.n_unsupported,
                "repaired": repaired_used,
                "deterministic_fallback": fallback_used,
            },
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        raw_ok = sum(1 for d in sub if d["raw_unguarded_llm"]["faithful"])
        raw_chk = sum(d["raw_unguarded_llm"]["n_checked"] for d in sub)
        raw_bad = sum(d["raw_unguarded_llm"]["n_unsupported"] for d in sub)
        pre_ok = sum(1 for d in sub if d["pre_guard_post_tool_llm"]["faithful"])
        pre_chk = sum(d["pre_guard_post_tool_llm"]["n_checked"] for d in sub)
        pre_bad = sum(d["pre_guard_post_tool_llm"]["n_unsupported"] for d in sub)
        tin_ok = sum(1 for d in sub if d["tinsel_guarded"]["faithful"])
        tin_chk = sum(d["tinsel_guarded"]["n_checked"] for d in sub)
        tin_bad = sum(d["tinsel_guarded"]["n_unsupported"] for d in sub)
        repairs = sum(1 for d in sub if d["tinsel_guarded"]["repaired"])
        fallbacks = sum(1 for d in sub if d["tinsel_guarded"]["deterministic_fallback"])
        return {
            "n_turns": n,
            "raw_unguarded_llm": {
                "faithful_turns": raw_ok,
                "faithful_rate": round(raw_ok / max(n, 1), 4),
                "total_numbers_checked": raw_chk,
                "unsupported_numbers": raw_bad,
                "unsupported_number_rate": round(raw_bad / max(raw_chk, 1), 4),
            },
            "pre_guard_post_tool_llm": {
                "faithful_turns": pre_ok,
                "faithful_rate": round(pre_ok / max(n, 1), 4),
                "total_numbers_checked": pre_chk,
                "unsupported_numbers": pre_bad,
                "unsupported_number_rate": round(pre_bad / max(pre_chk, 1), 4),
            },
            "tinsel_guarded": {
                "faithful_turns": tin_ok,
                "faithful_rate": round(tin_ok / max(n, 1), 4),
                "total_numbers_checked": tin_chk,
                "unsupported_numbers": tin_bad,
                "unsupported_number_rate": round(tin_bad / max(tin_chk, 1), 4),
                "repairs_triggered": repairs,
                "deterministic_fallbacks": fallbacks,
            },
        }

    return {
        "overall_40_turns": _agg(details),
        "lookup_20_turns": _agg([d for d in details if d["turn_group"] == "LOOKUP_SQL"]),
        "prediction_whatif_20_turns": _agg([d for d in details if d["turn_group"] == "PREDICTION_OR_WHATIF"]),
        "details": details,
    }


def run_live_multiturn_mcp_suite(breaker_tokens: int = 150_000) -> dict[str, Any]:
    """Execute true live multi-turn conversations via FastMCP Client on workshop_inventory + ecommerce_shipping."""
    import mcp_server.tinsel_mcp as tmcp

    os.environ["TINSEL_BREAKER_TOKENS"] = str(breaker_tokens)
    tmcp._STATE.clear()
    engine_mcp = tmcp._get_engine()
    start_tok = engine_mcp.init_breaker()

    agent = TinselAgent(backend="local_tabpfn4", use_llm_prose=True)

    # 1) Register arbitrary uploaded CSV cleanly at runtime (zero hardcoded schema!)
    ws_reg = agent.register_dataset(
        "workshop_inventory",
        ROOT / "data" / "demo" / "workshop_inventory.csv",
        target_col="stockout_before_24th",
    )
    # Force MCP server routers to reload schemas including workshop_inventory while preserving our initialized breaker engine
    tmcp._STATE.pop("routers", None)

    # --- Conversation A: workshop_inventory (4 turns + resolve_ambiguous_dual check) ---
    ws_turns: list[dict[str, Any]] = []
    # Reset session explicitly
    agent.session.last_dataset_id = None
    agent.session.last_prediction = None
    agent.session.last_feature_row = None
    agent.session.history = []

    ws_turns.append(
        agent.chat(
            "workshop_inventory",
            "Which toy_type had the highest historical stockout rate and lowest average stock_on_hand in our workshop records?",
        )
    )
    ws_turns.append(agent.chat("workshop_inventory", "Which toys are at risk?", resolve_ambiguous_dual=False))
    ws_dual_turn = agent.chat("workshop_inventory", "Which toys are at risk?", resolve_ambiguous_dual=True)
    ws_turns.append(
        agent.chat(
            "workshop_inventory",
            "Will a Wooden Train batch with 18 units on hand, 9/day demand, and 6-day lead time run out before the 24th?",
        )
    )
    ws_turns.append(
        agent.chat(
            "workshop_inventory",
            "What if we cut supplier lead time from 6 days to 2 days?",
        )
    )

    # --- Conversation B: ecommerce_shipping (3-turn Lookup -> Predict -> follow-up What-If) ---
    ec_turns: list[dict[str, Any]] = []
    agent.session.last_dataset_id = None
    agent.session.last_prediction = None
    agent.session.last_feature_row = None
    agent.session.history = []

    ec_turns.append(
        agent.chat(
            "ecommerce_shipping",
            "Which Warehouse_block had the highest historical late delivery rate in past shipments?",
        )
    )
    ec_turns.append(
        agent.chat(
            "ecommerce_shipping",
            "Will a 3800g medium-importance Flight shipment from Warehouse F with cost 235, 3 customer care calls, 3 prior purchases, and 18% discount arrive late?",
        )
    )
    ec_turns.append(
        agent.chat(
            "ecommerce_shipping",
            "What if we cut discount down from 18% to 4%?",
        )
    )

    end_tok = parse_credits_used()
    usage_now = get_api_usage_summary()

    out = {
        "token_audit": {
            "start_used": start_tok,
            "end_used": end_tok,
            "phase1_5_spend": end_tok - start_tok,
            "breaker_limit": breaker_tokens,
            "usage_summary": usage_now,
        },
        "workshop_registration": ws_reg,
        "workshop_inventory_4turn": ws_turns,
        "workshop_ambiguous_dual_check": ws_dual_turn,
        "ecommerce_shipping_3turn": ec_turns,
    }
    LIVE_TRACES_OUT.parent.mkdir(parents=True, exist_ok=True)
    LIVE_TRACES_OUT.write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def main() -> None:
    # 1. Silent CSV Leakage Suite (loads existing clean run or computes if absent)
    if SILENT_LEAKAGE_OUT.exists():
        silent_res = json.loads(SILENT_LEAKAGE_OUT.read_text())
    else:
        silent_res = run_silent_leakage_benchmark()

    print("=== 1. Silent CSV Leakage Suite (10 Traps + 3 Clean Controls) ===", flush=True)
    print(json.dumps({k: silent_res[k] for k in ["n_traps", "n_clean_controls", "tinsel_firewall", "raw_gemini"]}, indent=2), flush=True)

    # 2. Expanded 120-Query + stress_30 Router Benchmark
    print("\n=== 2. 120-Query + Unseen stress_30 Router Benchmark ===", flush=True)
    router_v2 = run_router_bench_v2()
    print(json.dumps(router_v2, indent=2), flush=True)

    # 3. 40-Turn Post-Tool Numerical Faithfulness Audit
    print("\n=== 3. 40-Turn Faithfulness Audit ===", flush=True)
    faith_res = run_40_turn_faithfulness_audit()
    print(
        json.dumps(
            {
                "overall_40_turns": faith_res["overall_40_turns"],
                "lookup_20_turns": faith_res["lookup_20_turns"],
                "prediction_whatif_20_turns": faith_res["prediction_whatif_20_turns"],
            },
            indent=2,
        ),
        flush=True,
    )

    # 4. True Live Multi-Turn MCP Conversations
    print("\n=== 4. Live Multi-Turn MCP Conversations (breaker <= 150k TabPFN tok) ===", flush=True)
    live_res = run_live_multiturn_mcp_suite(breaker_tokens=150_000)
    print(json.dumps(live_res["token_audit"], indent=2), flush=True)

    summary = {
        "silent_leakage_eval": {k: silent_res[k] for k in ["n_traps", "n_clean_controls", "tinsel_firewall", "raw_gemini"]},
        "router_bench_120q": router_v2,
        "faithfulness_audit_40t": {
            "overall_40_turns": faith_res["overall_40_turns"],
            "lookup_20_turns": faith_res["lookup_20_turns"],
            "prediction_whatif_20_turns": faith_res["prediction_whatif_20_turns"],
        },
        "live_multiturn_summary": {
            "workshop_registration": {
                k: live_res["workshop_registration"][k]
                for k in ["dataset_id", "rows", "target_col", "task", "positive_label", "usable_features", "firewall_status", "firewall_warnings"]
            },
            "workshop_4_turns": [
                {
                    "turn_idx": t["turn_idx"],
                    "routed_intent": t["routed_intent"],
                    "mcp_tools_called": t["mcp_tools_called"],
                    "faithful": t["faithfulness"]["faithful"],
                    "answer": t["answer"],
                    "what_if_mutations": (t.get("what_if") or {}).get("mutations"),
                    "delta_pp": (t.get("what_if") or {}).get("delta_pp"),
                }
                for t in live_res["workshop_inventory_4turn"]
            ],
            "workshop_ambiguous_dual_turn": {
                "routed_intent": live_res["workshop_ambiguous_dual_check"]["routed_intent"],
                "mcp_tools_called": live_res["workshop_ambiguous_dual_check"]["mcp_tools_called"],
                "faithful": live_res["workshop_ambiguous_dual_check"]["faithfulness"]["faithful"],
                "answer": live_res["workshop_ambiguous_dual_check"]["answer"],
            },
            "ecommerce_3_turns": [
                {
                    "turn_idx": t["turn_idx"],
                    "routed_intent": t["routed_intent"],
                    "mcp_tools_called": t["mcp_tools_called"],
                    "faithful": t["faithfulness"]["faithful"],
                    "answer": t["answer"],
                    "what_if_mutations": (t.get("what_if") or {}).get("mutations"),
                    "delta_pp": (t.get("what_if") or {}).get("delta_pp"),
                }
                for t in live_res["ecommerce_shipping_3turn"]
            ],
        },
        "token_audit": live_res["token_audit"],
    }
    HARDENING_OUT.parent.mkdir(parents=True, exist_ok=True)
    HARDENING_OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSAVED -> {HARDENING_OUT} & {LIVE_TRACES_OUT}", flush=True)


if __name__ == "__main__":
    main()
