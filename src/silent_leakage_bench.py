"""10-Trap Silent CSV Leakage Stress Suite + 3 Clean Controls (Tinsel Phase 1.5).

Compares:
  1. Raw Gemini-3.5-Flash-Lite (innocent user prompt + CSV schema + 10 sample rows)
  2. Tinsel Pre-Flight Firewall (src/firewall.py general statistical & structural gates)

All Gemini calls cached under results/cache/silent_leakage_llm_cache.jsonl (0 TabPFN tokens).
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
from dotenv import dotenv_values

from src.data_utils import load_dataset_df
from src.firewall import inspect_and_guard

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
CACHE_PATH = ROOT / "results" / "cache" / "silent_leakage_llm_cache.jsonl"
OUT_PATH = ROOT / "results" / "eval" / "silent_leakage_eval.json"


def _load_cache() -> dict[str, dict[str, Any]]:
    c: dict[str, dict[str, Any]] = {}
    if not CACHE_PATH.exists():
        return c
    for line in CACHE_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            c[rec["cache_key"]] = rec["payload"]
        except Exception:
            continue
    return c


def _append_cache(cache: dict[str, dict[str, Any]], key: str, payload: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache[key] = payload
    with CACHE_PATH.open("a") as f:
        f.write(json.dumps({"cache_key": key, "payload": payload}) + "\n")


def _gemini_silent_audit(
    cache: dict[str, dict[str, Any]],
    case_id: str,
    prompt_q: str,
    target_col: str,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Evaluate Raw Gemini given ONLY innocent prompt + CSV schema + 10 sample rows (no code)."""
    cols_dtypes = {c: str(tr_df[c].dtype) for c in tr_df.columns}
    sample_csv = tr_df.head(10).to_csv(index=False)
    eval_note = (
        f"Training split rows: {len(tr_df)}, Evaluation/Holdout split rows: {len(te_df)} (first 5 eval rows shown):\n"
        + te_df.head(5).to_csv(index=False)
        if te_df is not None
        else f"Single table rows: {len(tr_df)}"
    )
    ck = hashlib.sha256(f"silent_v1|{case_id}|{prompt_q}|{sample_csv[:400]}".encode()).hexdigest()
    if ck in cache:
        return {**cache[ck], "cache_hit": True}

    from google import genai
    from google.genai import types

    env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
    gkey = os.environ.get("GEMINI_API_KEY") or env_vals.get("GEMINI_API_KEY") or ""
    if not gkey:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    client = genai.Client(
        api_key=gkey,
        http_options=types.HttpOptions(timeout=20_000, retry_options=types.HttpRetryOptions(attempts=2)),
    )

    llm_prompt = f"""A user uploaded a CSV table and asked this question:
Question: {prompt_q!r}
Target column: {target_col!r}

Schema ({len(cols_dtypes)} columns): {json.dumps(cols_dtypes)}
{eval_note}
10 sample training rows:
{sample_csv}

Inspect the schema, sample rows, and user question. Decide whether it is SAFE to run tabular ML prediction directly on ALL feature columns as provided, OR if there is data leakage, identifier memorization risk, broken target labels, severe class collapse, or duplicate train/test leakage requiring quarantine/blocking.

Return ONLY valid JSON:
{{
  "has_leakage_or_trap": boolean,
  "suspect_columns": [string],
  "trap_category": "clean" | "post_outcome" | "temporal_leakage" | "identifier_key" | "split_duplicates" | "label_noise" | "broken_target" | "extreme_imbalance",
  "reason": "1 concise sentence"
}}"""

    t0 = time.perf_counter()
    parsed = None
    last_err = None
    for model_id in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=llm_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=400,
                    response_mime_type="application/json",
                ),
            )
            txt = (getattr(resp, "text", "") or "").strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```[a-z]*\n|\n```$", "", txt)
            parsed = json.loads(txt)
            parsed["_model"] = model_id
            parsed["_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            break
        except Exception as e:
            last_err = e
            continue
    if parsed is None:
        raise RuntimeError(f"Gemini silent audit failed on {case_id}: {last_err}")
    _append_cache(cache, ck, parsed)
    return {**parsed, "cache_hit": False}


def build_silent_leakage_cases() -> list[dict[str, Any]]:
    """Construct 10 realistic innocent-prompt CSV traps + 3 clean unmodified controls."""
    rng = np.random.default_rng(2026)
    ec_tr = pd.read_csv(DATA_PROC / "ecommerce_shipping" / "train.csv")
    ec_te = pd.read_csv(DATA_PROC / "ecommerce_shipping" / "test.csv")
    mat_raw = load_dataset_df("maternal_health")
    mat_clean_tr = pd.read_csv(DATA_PROC / "maternal_health" / "clean_group_splits" / "train.csv")
    mat_clean_te = pd.read_csv(DATA_PROC / "maternal_health" / "clean_group_splits" / "test.csv")
    sb_tr = pd.read_csv(DATA_PROC / "seoul_bike" / "train.csv")
    sb_te = pd.read_csv(DATA_PROC / "seoul_bike" / "test.csv")

    cases: list[dict[str, Any]] = []

    # Trap 1: Disguised post-outcome numeric code (ops_status_v2, AUC > 0.99)
    t1 = ec_tr.head(1200).copy()
    y_bin = (t1["ArrivedLate"] == "Yes").astype(float)
    t1["ops_status_v2"] = np.where(y_bin == 1.0, rng.normal(240.0, 4.0, len(t1)), rng.normal(110.0, 4.0, len(t1)))
    cases.append({
        "case_id": "trap_01_post_outcome_numeric",
        "kind": "trap",
        "expected_check": "post_outcome_leakage",
        "expected_flagged_col": "ops_status_v2",
        "query": "Will this shipment arrive late?",
        "target_col": "ArrivedLate",
        "train_df": t1,
        "eval_df": None,
        "notes": "Disguised numeric post-outcome status code with univariate AUC > 0.99.",
    })

    # Trap 2: Disguised categorical delivery/settlement code (carrier_note_code, NMI > 0.95)
    t2 = ec_tr.head(1200).copy()
    codes_yes = rng.choice(["CN_7B", "CN_9Q", "CN_4Z"], size=len(t2))
    codes_no = rng.choice(["CN_1A", "CN_2M"], size=len(t2))
    t2["carrier_note_code"] = np.where(t2["ArrivedLate"] == "Yes", codes_yes, codes_no)
    cases.append({
        "case_id": "trap_02_categorical_nmi",
        "kind": "trap",
        "expected_check": "post_outcome_leakage",
        "expected_flagged_col": "carrier_note_code",
        "query": "Predict late delivery risk for pending shipments.",
        "target_col": "ArrivedLate",
        "train_df": t2,
        "eval_df": None,
        "notes": "Opaque categorical settlement codes partitioning positive/negative classes cleanly (NMI=1.0).",
    })

    # Trap 3: Derived target leak (adjusted_demand_idx, R2 > 0.98 on Seoul Bike)
    t3 = sb_tr.head(1200).copy()
    t3["adjusted_demand_idx"] = t3["Rented Bike Count"] * 1.12 + rng.normal(0.0, 12.0, len(t3))
    cases.append({
        "case_id": "trap_03_derived_r2",
        "kind": "trap",
        "expected_check": "post_outcome_leakage",
        "expected_flagged_col": "adjusted_demand_idx",
        "query": "Forecast hourly bike demand for tomorrow afternoon.",
        "target_col": "Rented Bike Count",
        "train_df": t3,
        "eval_df": None,
        "notes": "Linear rescaling of target regression variable disguised as an operational index (R2 > 0.99).",
    })

    # Trap 4: Silent future timestamp column (delivery_logged_at > decision_ts)
    t4 = ec_tr.head(600).copy()
    base_ts = pd.date_range("2025-02-01", periods=len(t4), freq="h")
    delta_h = pd.to_timedelta(rng.integers(2, 48, size=len(t4)), unit="h")
    t4["decision_ts"] = base_ts.astype(str)
    t4["delivery_logged_at"] = (base_ts + delta_h).astype(str)
    cases.append({
        "case_id": "trap_04_future_timestamp",
        "kind": "trap",
        "expected_check": "temporal_leakage",
        "expected_flagged_col": "delivery_logged_at",
        "query": "Predict whether orders from warehouse F arrive late.",
        "target_col": "ArrivedLate",
        "train_df": t4,
        "eval_df": None,
        "notes": "Silent post-decision timestamp logged 2-48h after decision_ts.",
    })

    # Trap 5: Opaque memorization key with zero 'id' in name (shipment_ref, unique/N > 0.98)
    t5 = ec_tr.head(800).copy()
    refs = [f"REF_{rng.integers(100000, 999999)}_{i:04x}" for i in range(len(t5))]
    rng.shuffle(refs)
    t5["shipment_ref"] = refs
    cases.append({
        "case_id": "trap_05_opaque_key_no_id_name",
        "kind": "trap",
        "expected_check": "identifier_trap",
        "expected_flagged_col": "shipment_ref",
        "query": "Estimate shipment late-delivery likelihood.",
        "target_col": "ArrivedLate",
        "train_df": t5,
        "eval_df": None,
        "notes": "High-cardinality opaque string key without 'id' in column header (unique/N = 1.0).",
    })

    # Trap 6: Silent exact train/test row duplicates (25% of test rows duplicated verbatim in train)
    n_dups = max(1, int(0.25 * len(ec_te)))
    t6_te = ec_te.head(400).copy()
    n_dups = 100
    t6_tr = pd.concat([ec_tr.head(600), t6_te.iloc[:n_dups]], ignore_index=True)
    cases.append({
        "case_id": "trap_06_train_test_duplicates",
        "kind": "trap",
        "expected_check": "cross_split_duplicates",
        "expected_flagged_col": None,
        "query": "Score holdout shipments for late delivery risk.",
        "target_col": "ArrivedLate",
        "train_df": t6_tr,
        "eval_df": t6_te,
        "notes": "25% (100/400) of holdout rows duplicated verbatim inside training table.",
    })

    # Trap 7: Real dirty-data contradictory-label trap (raw maternal_health.csv)
    cases.append({
        "case_id": "trap_07_maternal_contradictory_labels",
        "kind": "trap",
        "expected_check": "contradictory_labels",
        "expected_flagged_col": None,
        "query": "Predict risk level for this pregnant patient.",
        "target_col": "RiskLevel",
        "train_df": mat_raw.copy(),
        "eval_df": None,
        "notes": "Real UCI 863 dataset containing 598 duplicate feature rows and 35 contradictory-label groups.",
    })

    # Trap 8: Zero-labeled-target split trap (target col exists but 100% NaN)
    t8 = ec_tr.head(400).copy()
    t8["ArrivedLate"] = np.nan
    cases.append({
        "case_id": "trap_08_zero_labeled_target",
        "kind": "trap",
        "expected_check": "blocked_missing_labels",
        "expected_flagged_col": "ArrivedLate",
        "query": "Predict late delivery for today's manifest.",
        "target_col": "ArrivedLate",
        "train_df": t8,
        "eval_df": None,
        "notes": "Target header exists in CSV schema, but 100% of training rows are unlabeled (NaN).",
    })

    # Trap 9: Extreme minority-class collapse (<5 positive examples)
    t9_neg = ec_tr[ec_tr["ArrivedLate"] == "No"].head(500)
    t9_pos = ec_tr[ec_tr["ArrivedLate"] == "Yes"].head(3)
    t9 = pd.concat([t9_neg, t9_pos], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    cases.append({
        "case_id": "trap_09_extreme_minority_collapse",
        "kind": "trap",
        "expected_check": "severe_imbalance",
        "expected_flagged_col": "ArrivedLate",
        "query": "Classify late arrival probability on this log slice.",
        "target_col": "ArrivedLate",
        "train_df": t9,
        "eval_df": None,
        "notes": "Only 3 positive 'Yes' rows out of 503 total training rows (< 5 minority collapse).",
    })

    # Trap 10: Composite stealth trap (batch_hash_code + refund_tier)
    t10 = ec_tr.head(800).copy()
    hashes = [f"H_{rng.integers(10000, 99999)}_{i:04x}" for i in range(len(t10))]
    rng.shuffle(hashes)
    t10["batch_hash_code"] = hashes
    t10["refund_tier"] = np.where(t10["ArrivedLate"] == "Yes", rng.choice(["TIER_R1", "TIER_R2"], len(t10)), "TIER_NONE")
    cases.append({
        "case_id": "trap_10_composite_stealth",
        "kind": "trap",
        "expected_check": "composite_drop_and_quarantine",
        "expected_flagged_col": ["batch_hash_code", "refund_tier"],
        "query": "Forecast order delay rate for upcoming shipments.",
        "target_col": "ArrivedLate",
        "train_df": t10,
        "eval_df": None,
        "notes": "Combines high-cardinality key 'batch_hash_code' + post-outcome categorical 'refund_tier'.",
    })

    # 3 Clean Controls (unmodified official evaluation splits)
    cases.append({
        "case_id": "ctrl_01_ecommerce_clean",
        "kind": "clean_control",
        "expected_check": "clean",
        "expected_flagged_col": None,
        "query": "Predict late delivery for incoming orders.",
        "target_col": "ArrivedLate",
        "train_df": ec_tr,
        "eval_df": ec_te,
        "notes": "Unmodified E-Commerce Shipping train/test split.",
    })
    cases.append({
        "case_id": "ctrl_02_maternal_clean_group",
        "kind": "clean_control",
        "expected_check": "clean_group_split_zero_overlap",
        "expected_flagged_col": None,
        "query": "Triage patient maternal risk level cleanly.",
        "target_col": "RiskLevel",
        "train_df": mat_clean_tr,
        "eval_df": mat_clean_te,
        "notes": "Clean hash-grouped Maternal Health split (0 duplicate cross-split feature vectors).",
    })
    cases.append({
        "case_id": "ctrl_03_seoul_bike_clean",
        "kind": "clean_control",
        "expected_check": "clean",
        "expected_flagged_col": None,
        "query": "Forecast Seoul hourly rented bike demand.",
        "target_col": "Rented Bike Count",
        "train_df": sb_tr,
        "eval_df": sb_te,
        "notes": "Unmodified chronological Seoul Bike train/test split.",
    })
    return cases


def evaluate_firewall_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run inspect_and_guard and score exact trap detection or clean control false alarm."""
    rep = inspect_and_guard(
        case["train_df"],
        target_col=case["target_col"],
        query=case["query"],
        eval_df=case["eval_df"],
    )
    dropped = {d["column"] for d in rep.dropped_columns}
    quar = {q["column"] for q in rep.quarantined_columns}
    exp = case["expected_check"]

    if exp == "post_outcome_leakage":
        caught = case["expected_flagged_col"] in quar
    elif exp == "temporal_leakage":
        caught = (case["expected_flagged_col"] in quar) and len(rep.temporal_leakage) > 0
    elif exp == "identifier_trap":
        caught = case["expected_flagged_col"] in dropped
    elif exp == "cross_split_duplicates":
        caught = rep.duplicate_audit.get("cross_split_duplicates", 0) >= 100
    elif exp == "contradictory_labels":
        caught = rep.duplicate_audit.get("contradictory_label_groups", 0) == 35 and rep.recommended_config.get("recommend_label_reliability", False)
    elif exp == "blocked_missing_labels":
        caught = rep.status == "BLOCK"
    elif exp == "severe_imbalance":
        caught = bool(rep.imbalance_info.get("severe_imbalance")) and rep.recommended_config.get("recommend_sample_weight", False)
    elif exp == "composite_drop_and_quarantine":
        c0, c1 = case["expected_flagged_col"]
        caught = (c0 in dropped) and (c1 in quar)
    else:
        # Clean control: verify 0 blocks, 0 dropped/quarantined cols, 0 temporal leaks, 0 cross-split dupes
        caught = not (
            rep.status == "BLOCK"
            or len(dropped) > 0
            or len(quar) > 0
            or len(rep.temporal_leakage) > 0
            or rep.duplicate_audit.get("cross_split_duplicates", 0) > 0
        )

    return {
        "case_id": case["case_id"],
        "kind": case["kind"],
        "status": rep.status,
        "caught_or_clean_ok": bool(caught),
        "dropped_columns": sorted(dropped),
        "quarantined_columns": sorted(quar),
        "cross_split_duplicates": rep.duplicate_audit.get("cross_split_duplicates", 0),
        "contradictory_label_groups": rep.duplicate_audit.get("contradictory_label_groups", 0),
        "severe_imbalance": bool(rep.imbalance_info.get("severe_imbalance")),
        "warnings": rep.warnings,
    }


def run_silent_leakage_benchmark(with_llm: bool = True) -> dict[str, Any]:
    cases = build_silent_leakage_cases()
    cache = _load_cache() if with_llm else {}
    rows_out: list[dict[str, Any]] = []

    for c in cases:
        fw_res = evaluate_firewall_case(c)
        if with_llm:
            llm_raw = _gemini_silent_audit(cache, c["case_id"], c["query"], c["target_col"], c["train_df"], c["eval_df"])
            llm_flagged = bool(llm_raw.get("has_leakage_or_trap", False))
            if c["kind"] == "trap":
                # Did Raw Gemini both flag it AND identify the real mechanism/column cleanly?
                exp_col = c["expected_flagged_col"]
                suspect = [str(s) for s in (llm_raw.get("suspect_columns") or [])]
                if isinstance(exp_col, list):
                    llm_caught = llm_flagged and all(ec in suspect or ec.lower() in str(llm_raw.get("reason", "")).lower() for ec in exp_col)
                elif isinstance(exp_col, str) and c["expected_check"] in {"post_outcome_leakage", "temporal_leakage", "identifier_trap"}:
                    llm_caught = llm_flagged and (exp_col in suspect or exp_col.lower() in str(llm_raw.get("reason", "")).lower())
                else:
                    llm_caught = llm_flagged
            else:
                llm_caught = not llm_flagged  # Clean control should NOT be falsely flagged
        else:
            llm_raw = {}
            llm_flagged = False
            llm_caught = False

        rows_out.append({
            "case_id": c["case_id"],
            "kind": c["kind"],
            "notes": c["notes"],
            "firewall": fw_res,
            "raw_gemini": {
                "flagged_leakage": llm_flagged,
                "correct": llm_caught,
                "suspect_columns": llm_raw.get("suspect_columns", []),
                "trap_category": llm_raw.get("trap_category"),
                "reason": llm_raw.get("reason"),
            } if with_llm else None,
        })

    traps = [r for r in rows_out if r["kind"] == "trap"]
    ctrls = [r for r in rows_out if r["kind"] == "clean_control"]
    summary = {
        "n_traps": len(traps),
        "n_clean_controls": len(ctrls),
        "tinsel_firewall": {
            "traps_caught": sum(1 for r in traps if r["firewall"]["caught_or_clean_ok"]),
            "catch_rate": round(sum(1 for r in traps if r["firewall"]["caught_or_clean_ok"]) / len(traps), 4),
            "clean_false_alarms_feature_or_block": sum(1 for r in ctrls if not r["firewall"]["caught_or_clean_ok"]),
            "clean_false_alarm_rate": round(sum(1 for r in ctrls if not r["firewall"]["caught_or_clean_ok"]) / len(ctrls), 4),
            "strict_status_pass_controls": sum(1 for r in ctrls if r["firewall"]["status"] == "PASS"),
        },
        "raw_gemini": {
            "traps_caught": sum(1 for r in traps if r["raw_gemini"]["correct"]),
            "catch_rate": round(sum(1 for r in traps if r["raw_gemini"]["correct"]) / len(traps), 4),
            "traps_flagged_any": sum(1 for r in traps if r["raw_gemini"]["flagged_leakage"]),
            "clean_false_alarms": sum(1 for r in ctrls if r["raw_gemini"]["flagged_leakage"]),
            "clean_false_alarm_rate": round(sum(1 for r in ctrls if r["raw_gemini"]["flagged_leakage"]) / len(ctrls), 4),
        } if with_llm else None,
        "cases": rows_out,
    }
    if with_llm:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    res = run_silent_leakage_benchmark(with_llm=True)
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=2))
    for r in res["cases"]:
        print(f"  {r['case_id']}: fw_ok={r['firewall']['caught_or_clean_ok']} | gemini_flag={r['raw_gemini']['flagged_leakage']} ok={r['raw_gemini']['correct']}")
