"""Phase 1 verification tests for clean Maternal Health splits, 4-way routers,
KV-cached TabPFN-4 engine (replay-safe at 0 extra tokens), FastMCP server, and
Prior Labs official MCP parity.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastmcp import Client

from mcp_server.tinsel_mcp import mcp
from src.firewall import inspect_and_guard
from src.router import CLASSES, HybridCascadeRouter, SystemOneRouter, ZeroShotGeminiRouter, load_dataset_schemas
from src.tabpfn_engine import TabPFNEngine

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "results" / "data_manifest" / "manifest.json"
BENCH_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench.jsonl"
EVAL_PATH = ROOT / "results" / "eval" / "phase1_eval.json"
MCP_PARITY_PATH = ROOT / "results" / "official_mcp_parity.json"
REPLAY_PATH = ROOT / "results" / "replay_traces.json"


def test_maternal_clean_group_splits_zero_leakage() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    cg = manifest["datasets"]["maternal_health"]["clean_group_splits"]
    assert cg["cross_split_feature_hash_overlap"] == 0

    tr = pd.read_csv(ROOT / cg["train"]["path"])
    cal = pd.read_csv(ROOT / cg["calib"]["path"])
    te = pd.read_csv(ROOT / cg["test"]["path"])
    assert len(tr) == cg["train"]["rows"]
    assert len(cal) == cg["calib"]["rows"]
    assert len(te) == cg["test"]["rows"]

    rep_te = inspect_and_guard(tr, target_col="RiskLevel", eval_df=te)
    rep_cal = inspect_and_guard(tr, target_col="RiskLevel", eval_df=cal)
    assert rep_te.duplicate_audit["cross_split_duplicates"] == 0
    assert rep_cal.duplicate_audit["cross_split_duplicates"] == 0

    # Ensure fuzzy target resolution catches 'RiskLevel' cleanly rather than 'Age' on 'Triage RiskLevel'
    from src.data_utils import load_dataset_df

    raw_mat = load_dataset_df("maternal_health")
    rep_q = inspect_and_guard(raw_mat, query="Triage RiskLevel for incoming patient")
    assert rep_q.target_col == "RiskLevel"
    assert rep_q.task_type == "multiclass"


def test_router_stack_and_phase1_eval_artifact() -> None:
    assert EVAL_PATH.exists(), "Run python -m src.run_phase1_eval first."
    ev = json.loads(EVAL_PATH.read_text())
    rb = ev["router_benchmark_90q"]
    for key in ["router_a_zero_shot_llm", "router_b_system_one_oof", "router_c_hybrid_cascade"]:
        assert key in rb
        assert rb[key]["macro_f1"] > 0.70
        assert 0.0 <= rb[key]["hpr_no_false_prediction"] <= 1.0
        assert 0.0 <= rb[key]["router_ece_10bin"] <= 1.0
    assert rb["router_b_system_one_oof"]["lodo_mean_macro_f1"] > 0.70

    # Cached replay of SystemOne + Hybrid on existing queries spends 0 LLM/TabPFN tokens
    bench = [json.loads(l) for l in BENCH_PATH.read_text().splitlines() if l.strip()]
    schemas = load_dataset_schemas()
    sys1 = SystemOneRouter(schemas=schemas).fit(bench)
    llm_r = ZeroShotGeminiRouter(schemas=schemas)
    hyb = HybridCascadeRouter(sys1, llm_r)

    dec_lookup = hyb.route_one("ecommerce_shipping", bench[0]["query"])
    assert dec_lookup.intent == "LOOKUP_SQL"
    dec_pred = hyb.route_one("seoul_bike", "Forecast Rented Bike Count at 18:00 tomorrow when temperature is 20C.")
    assert dec_pred.intent == "PREDICTION"


def test_ood_guard_and_cached_tabpfn_replay_zero_tokens() -> None:
    engine = TabPFNEngine()
    preds = engine.ensure_benchmark_predictions()
    assert set(preds.keys()) == {"ecommerce_shipping", "maternal_health", "maternal_health_reliable", "seoul_bike"}

    # OOD Guard checks (pure CPU, 0 API tokens)
    in_dist_row = {
        "Warehouse_block": "F",
        "Mode_of_Shipment": "Ship",
        "Customer_care_calls": 4,
        "Customer_rating": 3,
        "Cost_of_the_Product": 210,
        "Prior_purchases": 3,
        "Product_importance": "medium",
        "Gender": "F",
        "Discount_offered": 8,
        "Weight_in_gms": 3200,
    }
    ood_in = engine.score_ood_row("ecommerce_shipping", in_dist_row)
    assert ood_in["is_ood"] is False

    out_dist_row = {**in_dist_row, "Warehouse_block": "Z", "Weight_in_gms": 99999}
    ood_out = engine.score_ood_row("ecommerce_shipping", out_dist_row)
    assert ood_out["is_ood"] is True
    assert len(ood_out["ood_reasons"]) >= 2

    # Replay traces must exist and replay from ops_cache.jsonl at 0 tokens
    traces = json.loads(REPLAY_PATH.read_text())
    assert len(traces) == 12
    by_ds = {}
    for t in traces:
        by_ds.setdefault(t["dataset_id"], []).append(t)
        if t["trace_kind"] == "PREDICTION":
            p_res = engine.predict_uncertainty(t["dataset_id"], t["prediction"]["query_row"])
            assert p_res["cache_hit"] is True
            e_res = engine.explain_instance(t["dataset_id"], t["explanation"]["query_row"])
            assert e_res["cache_hit"] is True
            assert len(e_res["contributions"]) >= 6
        elif t["trace_kind"] == "WHAT_IF":
            wi = t["what_if"]
            assert "mutations" in wi
            assert "delta_pred" in wi or "delta_focus_prob" in wi
    assert all(len(v) == 4 for v in by_ds.values())


def test_fastmcp_server_and_official_mcp_parity() -> None:
    assert MCP_PARITY_PATH.exists()
    parity = json.loads(MCP_PARITY_PATH.read_text())
    assert parity["server_info"]["name"] == "Prior Labs MCP Server"
    assert set(["prepare_train_set_upload", "fit", "get_fit_status", "prepare_test_set_upload", "predict", "get_predict_result"]).issubset(
        set(parity["tools"])
    )
    assert parity["predictions_count"] == 10
    assert parity["latency_s"] > 0

    traces = json.loads(REPLAY_PATH.read_text())
    pred_trace = next(t for t in traces if t["trace_id"] == "ecom_trace_predict")
    wi_trace = next(t for t in traces if t["trace_id"] == "bike_trace_whatif")

    # Verify HTTP ASGI app builds cleanly
    http_app = mcp.http_app(path="/mcp")
    assert http_app is not None

    async def run_mcp_checks() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            names = [t.name for t in tools]
            assert names == [
                "route_query",
                "inspect_and_guard",
                "run_sql_lookup",
                "tabpfn_predict_uncertainty",
                "tabpfn_explain_prediction",
                "tabpfn_what_if_counterfactual",
            ]
            for t in tools:
                ro = getattr(t.annotations, "read_only_hint", None)
                assert ro is True

            r_fw = await client.call_tool("inspect_and_guard", {"dataset_id": "maternal_health", "target_col": "RiskLevel"})
            assert r_fw.data["status"] == "WARN"
            assert r_fw.data["duplicate_audit"]["contradictory_label_groups"] == 35

            r_rt = await client.call_tool("route_query", {"dataset_id": "seoul_bike", "question": "What was peak summer demand?"})
            assert r_rt.data["intent"] == "LOOKUP_SQL"

            r_sql = await client.call_tool("run_sql_lookup", {"dataset_id": "seoul_bike", "sql_query": "SELECT COUNT(*) AS n FROM data"})
            assert r_sql.data["rows"][0]["n"] == 8760

            r_pred = await client.call_tool(
                "tabpfn_predict_uncertainty",
                {"dataset_id": "ecommerce_shipping", "query_row_json": json.dumps(pred_trace["prediction"]["query_row"])},
            )
            assert r_pred.data["cache_hit"] is True
            assert "class_probs" in r_pred.data

            r_exp = await client.call_tool(
                "tabpfn_explain_prediction",
                {"dataset_id": "ecommerce_shipping", "query_row_json": json.dumps(pred_trace["explanation"]["query_row"])},
            )
            assert r_exp.data["cache_hit"] is True
            assert len(r_exp.data["top_drivers"]) == 5

            sb_row = pd.read_csv(ROOT / "data/processed/seoul_bike/test.csv").drop(columns=["Rented Bike Count"]).iloc[18].to_dict()
            base_row = {**sb_row, "Hour": 18, "Temperature": 5.0, "Rainfall": 0.0, "Functioning Day": "Yes"}
            r_wi = await client.call_tool(
                "tabpfn_what_if_counterfactual",
                {"dataset_id": "seoul_bike", "base_row_json": json.dumps(base_row), "mutations_json": json.dumps(wi_trace["what_if"]["mutations"])},
            )
            assert r_wi.data["cache_hit"] is True
            assert "delta_pred" in r_wi.data

    asyncio.run(run_mcp_checks())
