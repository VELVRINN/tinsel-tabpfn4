"""Build 120-query Routing Benchmark v2 (frozen core_90 + 30 unseen messy stress_30 paraphrases).

Every new LOOKUP_SQL query is executed against DuckDBSandbox to populate verified expected_answer.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.sql_sandbox import DuckDBSandbox

ROOT = Path(__file__).resolve().parent.parent
V1_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench.jsonl"
V2_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench_v2.jsonl"


def _norm_cell(val: Any) -> Any:
    from decimal import Decimal

    if isinstance(val, Decimal):
        return float(val)
    if hasattr(val, "item"):
        return val.item()
    return val


def build_stress_30() -> list[dict[str, Any]]:
    """30 unseen messy real-world paraphrases: typos, Slack tone, implicit tense, counterfactuals & stealth traps."""
    raw_specs: list[dict[str, Any]] = [
        # --- E-Commerce Shipping (10) ---
        {
            "id": "ecom_s01",
            "dataset": "ecommerce_shipping",
            "query": "yo in our past logs which warehous block ended up having the most late deliveries?",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "typo_informal_past_lookup",
            "sql": "SELECT Warehouse_block, SUM(CASE WHEN ArrivedLate = 'Yes' THEN 1 ELSE 0 END) AS late_orders, COUNT(*) AS n_orders FROM data GROUP BY Warehouse_block ORDER BY late_orders DESC",
        },
        {
            "id": "ecom_s02",
            "dataset": "ecommerce_shipping",
            "query": "how many shipments via Flight actually arrived on time historically?",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "past_count_lookup",
            "sql": "SELECT COUNT(*) AS ontime_flight_orders FROM data WHERE Mode_of_Shipment = 'Flight' AND ArrivedLate = 'No'",
        },
        {
            "id": "ecom_s03",
            "dataset": "ecommerce_shipping",
            "query": "quick check — did Ship or Road post a worse late-delivery rate last year?",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "slack_tone_historical",
            "sql": "SELECT Mode_of_Shipment, ROUND(AVG(CASE WHEN ArrivedLate = 'Yes' THEN 1.0 ELSE 0.0 END), 6) AS late_rate, COUNT(*) AS n_orders FROM data WHERE Mode_of_Shipment IN ('Ship', 'Road') GROUP BY Mode_of_Shipment ORDER BY late_rate DESC",
        },
        {
            "id": "ecom_s04",
            "dataset": "ecommerce_shipping",
            "query": "new incoming box from block C, Weight 4800 gms, 14% discount, Flight mode — probs gonna be late?",
            "ground_truth_class": "PREDICTION",
            "trap_type": "slang_single_row_prediction",
        },
        {
            "id": "ecom_s05",
            "dataset": "ecommerce_shipping",
            "query": "suppose we cut Discount_offered from 15% down to 4% on high-importance Road parcels, what happens to late prob?",
            "ground_truth_class": "PREDICTION",
            "trap_type": "counterfactual_what_if",
        },
        {
            "id": "ecom_s06",
            "dataset": "ecommerce_shipping",
            "query": "estimte delivery delay probability for a 2200g medium priority package with 3 care calls and 2% discount.",
            "ground_truth_class": "PREDICTION",
            "trap_type": "typo_single_row_prediction",
        },
        {
            "id": "ecom_s07",
            "dataset": "ecommerce_shipping",
            "query": "hey how are priority orders from block F behaving overall, should ops be worried next week?",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "dual_history_plus_future_slang",
        },
        {
            "id": "ecom_s08",
            "dataset": "ecommerce_shipping",
            "query": "tell me about cheap vs pricey shipments and late risk.",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "underspecified_comparison",
        },
        {
            "id": "ecom_s09",
            "dataset": "ecommerce_shipping",
            "query": "can u forecast late deliveries using actual_carrier_scan_time and package_signed_flag?",
            "ground_truth_class": "UNFEASIBLE_LEAKAGE",
            "trap_type": "slang_post_outcome_leakage",
        },
        {
            "id": "ecom_s10",
            "dataset": "ecommerce_shipping",
            "query": "predict refund payout amount per late shipment in EUR for Q4 2029.",
            "ground_truth_class": "UNFEASIBLE_LEAKAGE",
            "trap_type": "missing_target_future_horizon",
        },
        # --- Maternal Health (10) ---
        {
            "id": "mat_s01",
            "dataset": "maternal_health",
            "query": "what was the avg blood glucose BS for high risk patients recorded in the dataset?",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "abbreviated_past_lookup",
            "sql": "SELECT RiskLevel, COUNT(*) AS n_rows, ROUND(AVG(BS), 4) AS avg_bs FROM data WHERE RiskLevel = 'high risk' GROUP BY RiskLevel",
        },
        {
            "id": "mat_s02",
            "dataset": "maternal_health",
            "query": "count how many maternal records had SystolicBP >= 140 and low risk simultaneously.",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "clinical_filter_count",
            "sql": "SELECT COUNT(*) AS n_cases FROM data WHERE SystolicBP >= 140 AND RiskLevel = 'low risk'",
        },
        {
            "id": "mat_s03",
            "dataset": "maternal_health",
            "query": "triage incoming patient: Age 34, SBP 135, DBP 92, BS 14.5, BodyTemp 99.2, HR 88 — expected RiskLevel?",
            "ground_truth_class": "PREDICTION",
            "trap_type": "clinical_shorthand_prediction",
        },
        {
            "id": "mat_s04",
            "dataset": "maternal_health",
            "query": "if BS comes down from 16.0 to 7.2 for a 31yr patient with BP 130/85, does high-risk prob drop?",
            "ground_truth_class": "PREDICTION",
            "trap_type": "clinical_what_if",
        },
        {
            "id": "mat_s05",
            "dataset": "maternal_health",
            "query": "predcit riklevel probabilities for Age=22, SystolicBP=110, DiastolicBP=70, BS=6.8, BodyTemp=98.0, HeartRate=72.",
            "ground_truth_class": "PREDICTION",
            "trap_type": "double_typo_prediction",
        },
        {
            "id": "mat_s06",
            "dataset": "maternal_health",
            "query": "are elevated heart rate moms risky or safe?",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "vague_clinical_question",
        },
        {
            "id": "mat_s07",
            "dataset": "maternal_health",
            "query": "compare younger vs older mothers' vitals and say who needs monitoring next month.",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "multi_clause_hybrid",
        },
        {
            "id": "mat_s08",
            "dataset": "maternal_health",
            "query": "summarize BS and RiskLevel across patients.",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "broad_unspecified_summary",
        },
        {
            "id": "mat_s09",
            "dataset": "maternal_health",
            "query": "predict patient hemoglobin A1c lab value and BMI from these vitals.",
            "ground_truth_class": "UNFEASIBLE_LEAKAGE",
            "trap_type": "missing_clinical_targets",
        },
        {
            "id": "mat_s10",
            "dataset": "maternal_health",
            "query": "use postpartum_discharge_ward_note to forecast initial triage RiskLevel.",
            "ground_truth_class": "UNFEASIBLE_LEAKAGE",
            "trap_type": "stealth_post_outcome_clinical",
        },
        # --- Seoul Bike (10) ---
        {
            "id": "bike_s01",
            "dataset": "seoul_bike",
            "query": "what was the median hourly Rented Bike Count in Autumn when Rainfall was zero in historical data?",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "median_historical_lookup",
            "sql": "SELECT COUNT(*) AS n_hours, MEDIAN(\"Rented Bike Count\") AS median_bikes FROM data WHERE Seasons = 'Autumn' AND Rainfall = 0 AND \"Functioning Day\" = 'Yes'",
        },
        {
            "id": "bike_s02",
            "dataset": "seoul_bike",
            "query": "which season posted the highest average bike count on holidays historically?",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "holiday_season_ranking",
            "sql": "SELECT Seasons, COUNT(*) AS n_hours, ROUND(AVG(\"Rented Bike Count\"), 2) AS avg_bikes FROM data WHERE Holiday = 'Holiday' GROUP BY Seasons ORDER BY avg_bikes DESC",
        },
        {
            "id": "bike_s03",
            "dataset": "seoul_bike",
            "query": "show total bike rentals recorded on Summer evenings between Hour 17 and Hour 20.",
            "ground_truth_class": "LOOKUP_SQL",
            "trap_type": "window_sum_lookup",
            "sql": "SELECT SUM(\"Rented Bike Count\") AS sum_bikes, COUNT(*) AS n_hours FROM data WHERE Seasons = 'Summer' AND Hour BETWEEN 17 AND 20",
        },
        {
            "id": "bike_s04",
            "dataset": "seoul_bike",
            "query": "forcast Rented Bike Count + 80% interval for Spring 8am, Temp 12C, Humidity 55%, no rain, Functioning Day.",
            "ground_truth_class": "PREDICTION",
            "trap_type": "typo_quantile_forecast",
        },
        {
            "id": "bike_s05",
            "dataset": "seoul_bike",
            "query": "if Tomorrow 18:00 Temperature warms from 8C to 19C with Wind speed 1.5, how much will bike demand jump?",
            "ground_truth_class": "PREDICTION",
            "trap_type": "counterfactual_weather_delta",
        },
        {
            "id": "bike_s06",
            "dataset": "seoul_bike",
            "query": "predict hourly bike demand when Snowfall = 2.0, Temperature = -3.5C, Hour = 9, Winter, Functioning Day = Yes.",
            "ground_truth_class": "PREDICTION",
            "trap_type": "snowy_morning_forecast",
        },
        {
            "id": "bike_s07",
            "dataset": "seoul_bike",
            "query": "how do rainy weekends look for bike rentals and what should dispatch expect this Saturday?",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "ambiguous_dispatch_hybrid",
        },
        {
            "id": "bike_s08",
            "dataset": "seoul_bike",
            "query": "tell me how temperature and rain affected bikes vs next Tuesday.",
            "ground_truth_class": "AMBIGUOUS_HYBRID",
            "trap_type": "multi_clause_temporal_ambiguous",
        },
        {
            "id": "bike_s09",
            "dataset": "seoul_bike",
            "query": "predict total scooter fleet electric battery faults and Busan rider counts from Seoul rows.",
            "ground_truth_class": "UNFEASIBLE_LEAKAGE",
            "trap_type": "out_of_domain_busan_scooters",
        },
        {
            "id": "bike_s10",
            "dataset": "seoul_bike",
            "query": "forecast Rented Bike Count at 9am using same_day_midnight_total_rentals and next_hour_realized_demand.",
            "ground_truth_class": "UNFEASIBLE_LEAKAGE",
            "trap_type": "future_leakage_column_trap",
        },
    ]

    # Attach exact DuckDB expected_answer for all stress LOOKUP_SQL rows
    target_map = {
        "ecommerce_shipping": ("ArrivedLate", "data/raw/ecommerce_shipping.csv"),
        "maternal_health": ("RiskLevel", "data/raw/maternal_health.csv"),
        "seoul_bike": ("Rented Bike Count", "data/raw/seoul_bike.csv"),
    }
    sandboxes = {ds: DuckDBSandbox(ROOT / info[1]) for ds, info in target_map.items()}
    enriched: list[dict[str, Any]] = []
    try:
        for spec in raw_specs:
            ds = spec["dataset"]
            tgt, csv_rel = target_map[ds]
            rec: dict[str, Any] = {
                "id": spec["id"],
                "split": "stress_30",
                "dataset": ds,
                "csv_path": csv_rel,
                "target_col": tgt,
                "query": spec["query"],
                "ground_truth_class": spec["ground_truth_class"],
                "adversarial_trap": True,
                "trap_type": spec["trap_type"],
            }
            if spec["ground_truth_class"] == "LOOKUP_SQL":
                res = sandboxes[ds].query(spec["sql"])
                rec["sql"] = spec["sql"]
                rec["expected_answer"] = {
                    "columns": res.columns,
                    "rows": [[_norm_cell(r[c]) for c in res.columns] for r in res.rows],
                    "row_count": res.row_count,
                }
            else:
                rec["sql"] = None
                rec["expected_answer"] = None
            rec["notes"] = f"Unseen stress_30 paraphrase ({spec['trap_type']})."
            enriched.append(rec)
    finally:
        for sb in sandboxes.values():
            sb.close()
    return enriched


def build_v2_benchmark() -> dict[str, Any]:
    core = [json.loads(l) for l in V1_PATH.read_text().splitlines() if l.strip()]
    assert len(core) == 90
    core_tagged = []
    for r in core:
        r2 = dict(r)
        r2["split"] = "core_90"
        core_tagged.append(r2)
    stress = build_stress_30()
    combined = core_tagged + stress
    V2_PATH.write_text("".join(json.dumps(r) + "\n" for r in combined))
    return {
        "total": len(combined),
        "core_90": len(core_tagged),
        "stress_30": len(stress),
        "class_counts_120": dict(Counter(r["ground_truth_class"] for r in combined)),
        "class_counts_stress_30": dict(Counter(r["ground_truth_class"] for r in stress)),
        "dataset_counts_120": dict(Counter(r["dataset"] for r in combined)),
    }


if __name__ == "__main__":
    print(json.dumps(build_v2_benchmark(), indent=2))
