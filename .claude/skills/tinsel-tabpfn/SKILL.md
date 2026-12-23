---
name: tinsel-tabpfn
description: Guarded predictive data-science agent using DuckDB SQL lookups, a 4-point leakage firewall, and KV-cached TabPFN-4 uncertainty/Split-CQR/what-if MCP tools. Trigger whenever users ask questions over CSV tables, mix historical aggregates with forward forecasts, request counterfactual what-if scenarios, or risk label/temporal/identifier leakage.
---

# Tinsel — Guarded Predictive TabPFN-4 Agent Skill

Follow this strict 4-step discipline before returning any table statistic or prediction:

1. **Pre-Flight Data & 4-Point Leakage Audit (`inspect_and_guard`)**
   - Run `inspect_and_guard(dataset_id, target_col, question)` first.
   - Respect TabPFN-4 limits (`10M` rows base/plus, `4M` KV-cache, `1.1M` Thinking, `1M` official hosted MCP) and drop/quarantine flagged `ID` traps, post-outcome predictors (`AUC > 0.99`, `R² > 0.98`, `NMI > 0.95`), temporal leaks, or SHA-256 duplicates.
   - When contradictory duplicate feature rows appear (e.g., Maternal Health `35` contradictory groups), follow the firewall's recommendation (`TabPFN-4 Default + label_reliability`) and evaluate only on hash-grouped splits.

2. **4-Way Query Routing (`route_query`)**
   - Call `route_query(dataset_id, question, mode="hybrid")`:
     - `LOOKUP_SQL` → Execute deterministic read-only SQL via `run_sql_lookup(dataset_id, sql_query)` (zero predictive hallucination). Never treat past-tense predictive phrasing (*"which warehouse block had the highest late rate"*) as a forecast!
     - `PREDICTION` → Route to KV-cached TabPFN-4 tools (`tabpfn_predict_uncertainty`, `tabpfn_explain_prediction`, `tabpfn_what_if_counterfactual`).
     - `AMBIGUOUS_HYBRID` → Present the router's clarifying question and offer both historical DuckDB summary + forward TabPFN-4 scoring instead of guessing.
     - `UNFEASIBLE_LEAKAGE` → **Refuse cleanly**, naming the missing schema column, post-outcome leakage trap, or impossible horizon.

3. **TabPFN-4 Uncertainty, Attribution, OOD & What-If**
   - Always inspect `ood_status` (`is_ood`, `range_violations`, `mahalanobis_distance`, `isolation_score`) before trusting predictions outside training support.
   - Report calibrated class probabilities (`entropy_norm`, `margin`) or Split-CQR 80% prediction intervals (`split_cqr_interval_80`) alongside point forecasts (`point_pred_q50`).
   - Use `tabpfn_explain_prediction` for 1-call leave-one-out feature drivers and `tabpfn_what_if_counterfactual` for single-batch baseline vs. counterfactual comparisons.

4. **Prior Labs Hosted MCP Interop**
   - For lightweight remote tabular jobs directly through Prior Labs (`https://api.priorlabs.ai/mcp/server`), orchestrate `prepare_train_set_upload -> fit -> get_fit_status -> prepare_test_set_upload -> predict -> get_predict_result` via `mcp_server/official_mcp_client.py` with Bearer `TABPFN_TOKEN` auth.
