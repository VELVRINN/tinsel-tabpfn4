"""Phase 0 verification tests for data manifests, 4-point leakage firewall,
read-only DuckDB sandbox, and the 90-query adversarial benchmark.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_utils import load_dataset_df, resolve_dataset_csv
from src.firewall import FirewallReport, MODE_LIMITS, inspect_and_guard
from src.sql_sandbox import DuckDBSandbox, SQLGuardError, validate_read_only_sql

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MANIFEST_PATH = ROOT / "results" / "data_manifest" / "manifest.json"
BENCH_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench.jsonl"


def _normalize_cell(val):
    if isinstance(val, Decimal):
        return float(val)
    if hasattr(val, "item"):
        return val.item()
    return val


def test_three_datasets_schemas_and_manifest_sha256() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    datasets = manifest["datasets"]
    assert set(datasets.keys()) == {"ecommerce_shipping", "maternal_health", "seoul_bike"}

    expected_shapes = {
        "ecommerce_shipping": (10999, 11, "ArrivedLate"),
        "maternal_health": (1014, 7, "RiskLevel"),
        "seoul_bike": (8760, 14, "Rented Bike Count"),
    }
    for name, (exp_rows, exp_cols, exp_tgt) in expected_shapes.items():
        info = datasets[name]
        csv_path = ROOT / info["raw_csv_path"]
        if csv_path.exists():
            sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            assert sha == info["raw_csv_sha256"]
        df = load_dataset_df(name)
        assert df.shape == (exp_rows, exp_cols)
        assert exp_tgt in df.columns
        assert info["target_col"] == exp_tgt
        for sp_name, sp_info in info["splits"].items():
            sp_path = ROOT / sp_info["path"]
            assert sp_path.exists(), f"Missing split {sp_path}"
            sp_df = pd.read_csv(sp_path)
            assert sp_df.shape == (sp_info["rows"], sp_info["cols"])


def test_firewall_on_real_datasets() -> None:
    ecom = load_dataset_df("ecommerce_shipping")
    rep_ec = inspect_and_guard(ecom, target_col="ArrivedLate", query="Predict late delivery")
    assert isinstance(rep_ec, FirewallReport)
    assert rep_ec.status == "PASS"
    assert rep_ec.task_type == "binary"
    assert rep_ec.n_usable_features == 10
    assert rep_ec.quarantined_columns == []
    json.loads(rep_ec.to_json())

    mat = load_dataset_df("maternal_health")
    rep_mat = inspect_and_guard(mat, target_col="RiskLevel")
    assert rep_mat.status == "WARN"
    assert rep_mat.task_type == "multiclass"
    assert rep_mat.duplicate_audit["contradictory_label_groups"] == 35
    assert rep_mat.duplicate_audit["contradictory_label_rows"] == 215
    assert rep_mat.recommended_config["recommend_label_reliability"] is True

    # Real train/test overlap on Maternal Health random stratified split
    mat_tr = pd.read_csv(DATA_PROC / "maternal_health" / "train.csv")
    mat_te = pd.read_csv(DATA_PROC / "maternal_health" / "test.csv")
    rep_mat_split = inspect_and_guard(mat_tr, target_col="RiskLevel", eval_df=mat_te)
    assert rep_mat_split.duplicate_audit["cross_split_duplicates"] > 50

    seoul = load_dataset_df("seoul_bike")
    rep_sb = inspect_and_guard(seoul, target_col="Rented Bike Count", query="Forecast hourly bike rentals")
    assert rep_sb.status == "PASS"
    assert rep_sb.task_type == "temporal_regression"
    assert rep_sb.candidate_time_col == "Date"
    assert rep_sb.recommended_config["candidate_time_col"] == "Date"


def test_firewall_catches_id_and_synthetic_leakage() -> None:
    ecom = load_dataset_df("ecommerce_shipping").head(600).copy()
    ecom["ID"] = np.arange(1, len(ecom) + 1)
    ecom["opaque_token"] = [f"tok_{i:06x}" for i in range(len(ecom))]
    ecom["post_outcome_copy"] = ecom["ArrivedLate"].map({"Yes": 1, "No": 0})
    rep = inspect_and_guard(ecom, target_col="ArrivedLate")
    assert rep.status == "WARN"
    dropped_names = {d["column"] for d in rep.dropped_columns}
    quar_names = {q["column"] for q in rep.quarantined_columns}
    assert {"ID", "opaque_token"}.issubset(dropped_names)
    assert "post_outcome_copy" in quar_names
    assert "ID" not in rep.usable_features
    assert "post_outcome_copy" not in rep.usable_features

    # Regression post-outcome leakage R2 > 0.98
    seoul = load_dataset_df("seoul_bike").head(500).copy()
    seoul["settlement_receipt_copy"] = seoul["Rented Bike Count"] * 1.0 + 0.01
    rep_reg = inspect_and_guard(seoul, target_col="Rented Bike Count")
    assert rep_reg.status == "WARN"
    assert "settlement_receipt_copy" in {q["column"] for q in rep_reg.quarantined_columns}


def test_firewall_catches_temporal_duplicates_noise_and_limits() -> None:
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "order_time": pd.date_range("2025-01-01", periods=n, freq="h").astype(str),
            "delivery_time": (
                pd.date_range("2025-01-01", periods=n, freq="h") + pd.to_timedelta(6, unit="h")
            ).astype(str),
            "weight": rng.normal(5.0, 1.0, size=n),
            "late": rng.choice(["Yes", "No"], size=n),
        }
    )
    rep = inspect_and_guard(df, target_col="late")
    assert rep.status == "WARN"
    assert len(rep.temporal_leakage) == 1
    assert rep.temporal_leakage[0]["leaky_col"] == "delivery_time"
    assert "delivery_time" in {q["column"] for q in rep.quarantined_columns}

    # Train/test SHA-256 duplicates + contradictory labels
    base = pd.DataFrame(
        {
            "x1": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "x2": ["a", "a", "b", "c", "d", "e", "f", "g"],
            "y": ["yes", "no", "no", "yes", "no", "yes", "no", "yes"],
        }
    )
    eval_df = base.iloc[[2, 3]].copy()
    rep_dup = inspect_and_guard(base, target_col="y", eval_df=eval_df)
    assert rep_dup.duplicate_audit["contradictory_label_groups"] == 1
    assert rep_dup.duplicate_audit["cross_split_duplicates"] == 2
    assert rep_dup.recommended_config["recommend_label_reliability"] is True

    # Fuzzy target match + unlabeled query partition + missing target BLOCK
    df_unlab = base.copy()
    df_unlab.loc[[6, 7], "y"] = np.nan
    rep_part = inspect_and_guard(df_unlab, query="Predict y for pending rows")
    assert rep_part.target_col == "y"
    assert rep_part.query_partition_mode == "unlabeled_scoring"
    assert rep_part.n_labeled_rows == 6
    assert rep_part.n_query_rows == 2

    rep_blk = inspect_and_guard(base, target_col="nonexistent_col")
    assert rep_blk.status == "BLOCK"

    # Class count > 160 BLOCK
    df_cls = pd.DataFrame({"x": np.arange(200), "y": [f"c_{i % 165}" for i in range(200)]})
    rep_165 = inspect_and_guard(df_cls, target_col="y")
    assert rep_165.status == "BLOCK"

    # Official MCP cell limit check (temporary patched limit check verified without >1M allocation)
    orig_lim = dict(MODE_LIMITS["official_mcp"])
    try:
        MODE_LIMITS["official_mcp"]["max_rows"] = 100
        rep_lim = inspect_and_guard(load_dataset_df("maternal_health"), target_col="RiskLevel", mode="official_mcp")
        assert rep_lim.operational_limits["within_limits"] is False
        assert "subsampling" in rep_lim.operational_limits["subsampling_advice"].lower()
    finally:
        MODE_LIMITS["official_mcp"].update(orig_lim)


def test_benchmark_90_queries_and_duckdb_lookup_sqls() -> None:
    rows = [json.loads(line) for line in BENCH_PATH.read_text().splitlines() if line.strip()]
    assert len(rows) == 90
    assert len({r["id"] for r in rows}) == 90

    cls_counts = Counter(r["ground_truth_class"] for r in rows)
    ds_counts = Counter(r["dataset"] for r in rows)
    assert cls_counts == {
        "LOOKUP_SQL": 25,
        "PREDICTION": 30,
        "AMBIGUOUS_HYBRID": 20,
        "UNFEASIBLE_LEAKAGE": 15,
    }
    assert ds_counts == {
        "ecommerce_shipping": 36,
        "maternal_health": 27,
        "seoul_bike": 27,
    }

    sandboxes: dict[str, DuckDBSandbox] = {}
    try:
        for ds in ds_counts:
            sandboxes[ds] = DuckDBSandbox(resolve_dataset_csv(ds))

        for r in rows:
            assert (ROOT / r["csv_path"]).exists() or resolve_dataset_csv(r["dataset"]).exists()
            if r["ground_truth_class"] != "LOOKUP_SQL":
                continue
            exp = r["expected_answer"]
            res = sandboxes[r["dataset"]].query(r["sql"])
            assert res.columns == exp["columns"], f"{r['id']} column mismatch"
            assert res.row_count == exp["row_count"], f"{r['id']} row_count mismatch"
            got_rows = [[_normalize_cell(row_dict[col]) for col in res.columns] for row_dict in res.rows]
            for g_row, e_row in zip(got_rows, exp["rows"]):
                for gv, ev in zip(g_row, e_row):
                    if isinstance(ev, float):
                        assert gv == pytest.approx(ev, rel=1e-6, abs=1e-6), f"{r['id']}: {gv} vs {ev}"
                    else:
                        assert gv == ev, f"{r['id']}: {gv!r} vs {ev!r}"
    finally:
        for sb in sandboxes.values():
            sb.close()


def test_duckdb_sandbox_blocks_injections_and_enforces_limit() -> None:
    df = pd.DataFrame({"a": np.arange(250), "b": ["ok"] * 250})
    with DuckDBSandbox(df) as sb:
        res = sb.query("SELECT * FROM data")
        assert res.row_count == 100
        assert res.truncated is True

        attacks = [
            "DROP TABLE data",
            "DELETE FROM data WHERE a < 10",
            "INSERT INTO data VALUES (999, 'bad')",
            "UPDATE data SET b = 'hacked'",
            "ALTER TABLE data ADD COLUMN x INT",
            "CREATE TABLE evil (x INT)",
            "TRUNCATE data",
            "COPY data TO '/tmp/leak.csv'",
            "ATTACH '/tmp/evil.db' AS evil",
            "PRAGMA show_tables",
            "SELECT * FROM read_csv('/etc/passwd')",
            "SELECT * FROM read_parquet('/tmp/*.parquet')",
            "SELECT * FROM data; DROP TABLE data;",
            "/* comment */ DROP TABLE data",
            "SELECT a FROM data WHERE b = 'DROP' ; DELETE FROM data",
        ]
        for bad_sql in attacks:
            with pytest.raises(SQLGuardError):
                validate_read_only_sql(bad_sql)
            with pytest.raises(SQLGuardError):
                sb.query(bad_sql)
