"""Spec-compliant FastMCP TabPFN-4 Server for Tinsel (Door 10 Agent).

Supports both STDIO and Streamable HTTP (`transport="http"`, path `/mcp`)
exposing 6 read-only tools with explicit ToolAnnotations and structured JSON outputs:
  1. route_query(dataset_id, question, mode="hybrid")
  2. inspect_and_guard(dataset_id, target_col=None, question=None)
  3. run_sql_lookup(dataset_id, sql_query)
  4. tabpfn_predict_uncertainty(dataset_id, query_row_json, target_col=None)
  5. tabpfn_explain_prediction(dataset_id, query_row_json, target_col=None)
  6. tabpfn_what_if_counterfactual(dataset_id, base_row_json, mutations_json, target_col=None)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastmcp import FastMCP
from mcp.types import ToolAnnotations

ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench.jsonl"

DATASET_CSV: dict[str, Path] = {
    "ecommerce_shipping": ROOT / "data/raw/ecommerce_shipping.csv",
    "maternal_health": ROOT / "data/raw/maternal_health.csv",
    "seoul_bike": ROOT / "data/raw/seoul_bike.csv",
}

mcp = FastMCP(
    name="tinsel-tabpfn-mcp",
    instructions=(
        "Tinsel Predictive Agent MCP Server. Always call inspect_and_guard before modeling, "
        "route_query to disambiguate historical DuckDB lookups vs forward TabPFN-4 predictions, "
        "and run_sql_lookup strictly for historical aggregations."
    ),
)

_STATE: dict[str, Any] = {}


def _get_engine():
    if "engine" not in _STATE:
        import os
        from src.tabpfn_engine import TabPFNEngine

        breaker = int(os.environ.get("TINSEL_BREAKER_TOKENS", "1000000"))
        _STATE["engine"] = TabPFNEngine(phase1_breaker_tokens=breaker)
    return _STATE["engine"]


def _get_routers():
    from src.router import HybridCascadeRouter, SystemOneRouter, ZeroShotGeminiRouter, load_dataset_schemas

    schemas = load_dataset_schemas()
    if "routers" not in _STATE:
        bench_file = ROOT / "data" / "benchmarks" / "tinsel_routing_bench_v2.jsonl"
        src_bench = bench_file if bench_file.exists() else BENCH_PATH
        bench = [json.loads(l) for l in src_bench.read_text().splitlines() if l.strip()]
        sys1 = SystemOneRouter(schemas=schemas).fit(bench)
        llm_r = ZeroShotGeminiRouter(schemas=schemas)
        hyb = HybridCascadeRouter(sys1, llm_r)
        _STATE["routers"] = {"system_one": sys1, "llm": llm_r, "hybrid": hyb}
    else:
        # Refresh schemas cleanly whenever arbitrary runtime datasets are registered
        for key in ("system_one", "llm"):
            _STATE["routers"][key].schemas = schemas
        _STATE["routers"]["system_one"].twin.schemas = schemas
    return _STATE["routers"]


def _get_dataset_csv(dataset_id: str) -> Path:
    if dataset_id in DATASET_CSV:
        from src.data_utils import resolve_dataset_csv

        return resolve_dataset_csv(dataset_id)
    reg_path = ROOT / "results" / "registered_datasets.json"
    if reg_path.exists():
        reg = json.loads(reg_path.read_text())
        if dataset_id in reg:
            raw_p = Path(reg[dataset_id]["raw_path"])
            if not raw_p.is_absolute():
                raw_p = ROOT / raw_p
            if raw_p.exists():
                return raw_p
            if dataset_id == "workshop_inventory":
                demo_p = ROOT / "data" / "demo" / "workshop_inventory.csv"
                if demo_p.exists():
                    return demo_p
    raise ValueError(f"Unknown dataset_id '{dataset_id}'. Available: {sorted(DATASET_CSV.keys())}")


def _resolve_df(dataset_id: str) -> pd.DataFrame:
    return pd.read_csv(_get_dataset_csv(dataset_id))


def _parse_json_obj(raw: str | dict[str, Any], arg_name: str) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"{arg_name} must be a valid JSON object: {exc}") from exc
    if not isinstance(val, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object.")
    return val


@mcp.tool(
    title="Route Query (4-Way Guarded Router)",
    annotations=ToolAnnotations(title="Route Query (4-Way Guarded Router)", read_only_hint=True, idempotent_hint=True),
)
def route_query(dataset_id: str, question: str, mode: str = "hybrid") -> dict[str, Any]:
    """Classify query into LOOKUP_SQL | PREDICTION | AMBIGUOUS_HYBRID | UNFEASIBLE_LEAKAGE."""
    _ = _get_dataset_csv(dataset_id)
    routers = _get_routers()
    m = mode.lower()
    if m == "system_one":
        dec = routers["system_one"].route_one(dataset_id, question)
    elif m == "llm":
        dec = routers["llm"].route_one(dataset_id, question)
    elif m == "hybrid":
        dec = routers["hybrid"].route_one(dataset_id, question)
    else:
        raise ValueError("mode must be one of: hybrid, system_one, llm")
    return dec.to_dict()


@mcp.tool(
    title="Inspect Schema & 4-Point Leakage Firewall",
    annotations=ToolAnnotations(title="Inspect Schema & 4-Point Leakage Firewall", read_only_hint=True, idempotent_hint=True),
)
def inspect_and_guard(dataset_id: str, target_col: str | None = None, question: str | None = None) -> dict[str, Any]:
    """Run operational limits check, target partitioning, ID trap, post-outcome, temporal & SHA-256 duplicate audits."""
    from src.firewall import inspect_and_guard as _firewall_check

    df = _resolve_df(dataset_id)
    rep = _firewall_check(df, target_col=target_col, query=question)
    return rep.to_dict()


@mcp.tool(
    title="Run Read-Only DuckDB SQL Lookup",
    annotations=ToolAnnotations(title="Run Read-Only DuckDB SQL Lookup", read_only_hint=True, idempotent_hint=True),
)
def run_sql_lookup(dataset_id: str, sql_query: str) -> dict[str, Any]:
    """Execute a validated read-only SELECT/WITH SQL query against table `data` (max 100 rows)."""
    from src.sql_sandbox import DuckDBSandbox

    csv_p = _get_dataset_csv(dataset_id)
    with DuckDBSandbox(csv_p) as sb:
        res = sb.query(sql_query)
    return res.to_dict()


@mcp.tool(
    title="TabPFN-4 Predict with Uncertainty & OOD Check",
    annotations=ToolAnnotations(title="TabPFN-4 Predict with Uncertainty & OOD Check", read_only_hint=True),
)
def tabpfn_predict_uncertainty(dataset_id: str, query_row_json: str, target_col: str | None = None) -> dict[str, Any]:
    """Score a single query row using KV-cached TabPFN-4 with uncertainty/Split-CQR bounds and OOD guard."""
    _ = target_col
    row = _parse_json_obj(query_row_json, "query_row_json")
    return _get_engine().predict_uncertainty(dataset_id, row)


@mcp.tool(
    title="TabPFN-4 1-Call Feature Attribution",
    annotations=ToolAnnotations(title="TabPFN-4 1-Call Feature Attribution", read_only_hint=True),
)
def tabpfn_explain_prediction(dataset_id: str, query_row_json: str, target_col: str | None = None) -> dict[str, Any]:
    """Compute exact leave-one-out feature drivers in ONE batched (p+1)x p KV-cached TabPFN-4 call."""
    _ = target_col
    row = _parse_json_obj(query_row_json, "query_row_json")
    return _get_engine().explain_instance(dataset_id, row)


@mcp.tool(
    title="TabPFN-4 What-If Counterfactual Simulator",
    annotations=ToolAnnotations(title="TabPFN-4 What-If Counterfactual Simulator", read_only_hint=True),
)
def tabpfn_what_if_counterfactual(
    dataset_id: str,
    base_row_json: str,
    mutations_json: str,
    target_col: str | None = None,
) -> dict[str, Any]:
    """Evaluate baseline vs mutated feature row in ONE cached TabPFN-4 call with shifted CQR intervals & OOD guard."""
    _ = target_col
    base_row = _parse_json_obj(base_row_json, "base_row_json")
    mutations = _parse_json_obj(mutations_json, "mutations_json")
    return _get_engine().what_if_counterfactual(dataset_id, base_row, mutations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tinsel FastMCP TabPFN-4 server (STDIO or Streamable HTTP).")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--path", default="/mcp")
    args = parser.parse_args()

    if args.transport == "http":
        mcp.run(transport="http", host=args.host, port=args.port, path=args.path)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
