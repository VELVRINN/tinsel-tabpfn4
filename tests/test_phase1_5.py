"""Phase 1.5 verification tests:
  - 10-trap Silent CSV Leakage Suite + 3 Clean Controls (0 hardcoded trap names)
  - Expanded 120-Query + stress_30 benchmark & Phase 1.5 evaluation metrics
  - True multi-turn FastMCP agent replay at 0 extra TabPFN tokens (arbitrary workshop_inventory + WHAT_IF state mutation)
  - Post-tool Numerical Faithfulness Guard catching fabricated/out-of-range claims while passing exact rounded numbers
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.faithfulness import verify_response_faithfulness
from src.silent_leakage_bench import build_silent_leakage_cases, evaluate_firewall_case
from src.tinsel_agent import TinselAgent

ROOT = Path(__file__).resolve().parent.parent
BENCH_V2_PATH = ROOT / "data" / "benchmarks" / "tinsel_routing_bench_v2.jsonl"
SILENT_EVAL_PATH = ROOT / "results" / "eval" / "silent_leakage_eval.json"
HARDENING_PATH = ROOT / "results" / "eval" / "phase1_5_hardening.json"
LIVE_TRACES_PATH = ROOT / "results" / "eval" / "live_multiturn_traces.json"


def test_silent_leakage_10_traps_and_3_clean_controls() -> None:
    cases = build_silent_leakage_cases()
    assert len(cases) == 13
    traps = [c for c in cases if c["kind"] == "trap"]
    ctrls = [c for c in cases if c["kind"] == "clean_control"]
    assert len(traps) == 10
    assert len(ctrls) == 3

    for c in cases:
        res = evaluate_firewall_case(c)
        assert res["caught_or_clean_ok"] is True, f"Failed silent leakage case {c['case_id']}: {res}"

    assert SILENT_EVAL_PATH.exists()
    ev = json.loads(SILENT_EVAL_PATH.read_text())
    assert ev["tinsel_firewall"]["traps_caught"] == 10
    assert ev["tinsel_firewall"]["catch_rate"] == 1.0
    assert ev["tinsel_firewall"]["clean_false_alarm_rate"] == 0.0
    assert ev["raw_gemini"]["traps_caught"] <= 4  # Proves Raw LLM misses silent CSV traps


def test_bench_v2_120_and_hardening_metrics() -> None:
    rows = [json.loads(l) for l in BENCH_V2_PATH.read_text().splitlines() if l.strip()]
    assert len(rows) == 120
    splits = Counter(r["split"] for r in rows)
    assert splits == {"core_90": 90, "stress_30": 30}
    for r in rows:
        if r["ground_truth_class"] == "LOOKUP_SQL":
            assert r.get("sql")
            assert r.get("expected_answer") is not None

    assert HARDENING_PATH.exists()
    h = json.loads(HARDENING_PATH.read_text())
    rb120 = h["router_bench_120q"]["all_120"]
    assert rb120["router_a_zero_shot_llm"]["macro_f1"] > 0.90
    assert rb120["router_b_system_one_oof"]["macro_f1"] > 0.90
    assert rb120["router_b_system_one_oof"]["lodo_mean_macro_f1"] > 0.90
    assert rb120["router_c_hybrid_cascade"]["macro_f1"] > 0.95

    stress = h["router_bench_120q"]["unseen_stress_30"]
    assert stress["router_b_system_one_core90_to_stress30"]["macro_f1"] > 0.90
    assert stress["router_c_hybrid_core90_to_stress30"]["macro_f1"] > 0.90

    fa = h["faithfulness_audit_40t"]["overall_40_turns"]
    assert fa["n_turns"] == 40
    assert fa["tinsel_guarded"]["faithful_rate"] == 1.0
    assert fa["tinsel_guarded"]["unsupported_numbers"] == 0
    assert fa["raw_unguarded_llm"]["faithful_rate"] < 0.25

    assert h["token_audit"]["phase1_5_spend"] <= 150_000


def test_tinsel_agent_live_multiturn_replay_zero_tokens() -> None:
    assert LIVE_TRACES_PATH.exists()

    import mcp_server.tinsel_mcp as tmcp

    agent = TinselAgent(backend="local_tabpfn4", use_llm_prose=True)
    reg = agent.register_dataset(
        "workshop_inventory",
        ROOT / "data" / "demo" / "workshop_inventory.csv",
        target_col="stockout_before_24th",
    )
    assert reg["task"] == "binary"
    assert reg["positive_label"] == "Yes"
    assert "toy_sku" not in reg["usable_features"]
    assert len(reg["usable_features"]) == 6
    tmcp._STATE.pop("routers", None)

    # Turn 1: Lookup SQL
    t1 = agent.chat(
        "workshop_inventory",
        "Which toy_type had the highest historical stockout rate and lowest average stock_on_hand in our workshop records?",
    )
    assert t1["routed_intent"] == "LOOKUP_SQL"
    assert "run_sql_lookup" in t1["mcp_tools_called"]
    assert "Clockwork Robot" in t1["answer"]
    assert t1["faithfulness"]["faithful"] is True

    # Turn 2: Ambiguous clarify + dual execution path
    t2 = agent.chat("workshop_inventory", "Which toys are at risk?", resolve_ambiguous_dual=False)
    assert t2["routed_intent"] == "AMBIGUOUS_HYBRID"
    assert t2["clarifying_question"]

    t2_dual = agent.chat("workshop_inventory", "Which toys are at risk?", resolve_ambiguous_dual=True)
    assert "run_sql_lookup" in t2_dual["mcp_tools_called"]
    assert "tabpfn_predict_uncertainty" in t2_dual["mcp_tools_called"]
    assert t2_dual["prediction"]["cache_hit"] is True
    assert t2_dual["explanation"]["cache_hit"] is True
    assert t2_dual["faithfulness"]["faithful"] is True

    # Turn 3: Single-row Prediction + 1-call Attribution
    t3 = agent.chat(
        "workshop_inventory",
        "Will a Wooden Train batch with 18 units on hand, 9/day demand, and 6-day lead time run out before the 24th?",
    )
    assert t3["routed_intent"] == "PREDICTION"
    assert t3["prediction"]["predicted_class"] == "Yes"
    assert t3["prediction"]["cache_hit"] is True
    assert t3["explanation"]["cache_hit"] is True
    assert t3["faithfulness"]["faithful"] is True

    # Turn 4: Follow-up What-If mutating prior Turn 3 session row
    t4 = agent.chat("workshop_inventory", "What if we cut supplier lead time from 6 days to 2 days?")
    assert t4["routed_intent"] == "WHAT_IF"
    assert "tabpfn_what_if_counterfactual" in t4["mcp_tools_called"]
    assert t4["what_if"]["cache_hit"] is True
    assert t4["what_if"]["mutations"] == {"supplier_lead_days": 2}
    assert t4["what_if"]["counterfactual_class"] == "No"
    assert t4["what_if"]["delta_pp"] < -30.0
    assert agent.session.last_feature_row is not None
    assert agent.session.last_feature_row["supplier_lead_days"] == 2
    assert t4["faithfulness"]["faithful"] is True


def test_post_tool_faithfulness_guard() -> None:
    payload = {
        "prediction": {
            "target_col": "ArrivedLate",
            "predicted_class": "Yes",
            "class_probs": {"No": 0.2158, "Yes": 0.7842},
            "confidence": 0.7842,
            "point_pred_q50": 684.4,
            "split_cqr_interval_80": [412.5, 987.3],
        }
    }
    # Cleanly rounded claims + product/ordinal tags must pass cleanly
    ok_rep = verify_response_faithfulness(
        "TabPFN-4 predicts ArrivedLate='Yes' with 78.42% confidence before the 24th; 80% Split-CQR interval is [412.5, 987.3].",
        payload,
        user_query="Predict delivery before the 24th.",
    )
    assert ok_rep.faithful is True
    assert ok_rep.n_unsupported == 0

    # Fabricated probability must be caught
    bad_prob = verify_response_faithfulness(
        "TabPFN-4 predicts ArrivedLate='Yes' with 92.5% probability.",
        payload,
    )
    assert bad_prob.faithful is False
    assert any("92.5" in u["raw"] for u in bad_prob.unsupported_numbers)

    # Flipped wrong interval bound / fabricated mean must be caught
    bad_iv = verify_response_faithfulness(
        "Expected demand is 684.4 with an 80% interval of [412.5, 1250.0].",
        payload,
    )
    assert bad_iv.faithful is False
    assert any("1250.0" in u["raw"] for u in bad_iv.unsupported_numbers)
