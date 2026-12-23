# Tinsel — Guarded Predictive Agent over DuckDB + TabPFN-4 (`Door 10`)

[![Watch the 3-Minute Walkthrough Video on YouTube](assets/thumbnail_door10.png)](https://youtu.be/LOze4MNxRVg)

> **🎬 3-Minute Walkthrough Video:** https://youtu.be/LOze4MNxRVg
> **📦 Public Repository:** https://github.com/VELVRINN/tinsel-tabpfn4
> **🚀 Launch Locally in 1 Command:** `make dashboard` (defaults to **Instant Zero-Key Replay Mode** — zero API keys needed) · **Author:** Nishant bhati

---

## What Does Tinsel Do, and How Does It Decide When to Call TabPFN?

**Tinsel** is an end-to-end **glass-box predictive data-science agent** exposed as both a **6-tool local FastMCP server (`v4.2.10`)** and a **Prior Labs Official Hosted MCP (`v3.4.11`) client + portable `.claude/skills/tinsel-tabpfn/SKILL.md`**.

Most LLM data agents fail silently in four ways: they try to eyeball SQL aggregations from 10 sample rows (**8.0% accuracy**), overlook silent CSV traps (**70% miss rate**), blindly invoke ML models on impossible/underspecified prompts, and hallucinate unsupported numbers (**57.97% unsupported numeric claims**).

Tinsel prevents every one of those failure modes with a strict **3-Gate Architecture**:
1. **Gate 1 — Calibrated 4-Way Hybrid Router (`src/router.py`):** A sub-millisecond calibrated **System-One Twin** (`0.15 ms` TF-IDF + tense/lexical + schema-match + optional `TypeSafeJevAdapter`) handles confident `LOOKUP_SQL` and `PREDICTION` requests at **0 LLM tokens** when normalized entropy $H(p) \le 0.45$ and top-two margin $\Delta p \ge 0.25$ (**55.0% of queries** fast-pathed). Borderline, `AMBIGUOUS_HYBRID`, and `UNFEASIBLE_LEAKAGE` queries escalate to `gemini-3.5-flash-lite` for schema-grounded clarification, dual execution, or clean refusal.
2. **Gate 2 — 10-Check Pre-Flight Leakage & Operational Firewall (`src/firewall.py`):** Before touching TabPFN-4, every table passes operational cap checks (`10M` base / `4M` KV-cache / `1.1M` Thinking / `1M` Official MCP), fuzzy target matching, unlabeled-row partitioning, `ID`/`SKU` key removal (`toy_sku`, `shipment_ref`, `batch_hash_code`), univariate post-outcome leakage quarantine (`AUC > 0.99`, `R² > 0.98`, `NMI > 0.95`), future timestamp detection, and SHA-256 train/test duplicate & contradictory-label auditing.
3. **Gate 3 — Dual-Layer Execution + Post-Tool Numerical Faithfulness Guard (`src/sql_sandbox.py`, `src/tabpfn_engine.py`, `src/faithfulness.py`):**
   - `LOOKUP_SQL` -> **Read-Only DuckDB Sandbox** (single `SELECT`/`WITH`, locked external access, hard `LIMIT 100`).
   - `PREDICTION` / `WHAT_IF` -> **KV-Cached TabPFN-4 (`v4_default`, `fit_with_cache`)** returning calibrated probabilities, **Split-CQR 80% prediction intervals**, Mahalanobis + Isolation Forest OOD checks, and **1-call batched Leave-One-Out drivers (`583–819 ms`)**.
   - **Numerical Faithfulness Verifier** extracts every number, percentage, interval bound, and delta from agent prose and verifies each against exact JSON tool payloads ($\le 0.5\%$ relative or $\le 0.02$ absolute tolerance), triggering grounded repair or deterministic fallback on mismatch.

![Tinsel End-to-End Architecture](assets/figures/fig7_tinsel_architecture.png)

---

## Headline Empirical Results

### 1. 120-Query + Unseen `stress_30` + LODO Router Benchmark (`phase1_5_hardening.json`)
Evaluated across `90` frozen core queries (`core_90`) plus `30` unseen slang/typo/counterfactual paraphrases (`stress_30`), **Leave-One-Dataset-Out (`LODO`)**, and strict zero-peeking transfer (`train core_90 -> test stress_30`):

| Evaluation Split | Router | Macro-F1 | Accuracy | Pred Recall | HPR (No False Pred) | 10-Bin ECE | Median Latency | Zero-LLM Fast-Path |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 120 Queries** | Router A (`Gemini-3.5-Flash-Lite`) | `0.9752` | `0.9750` | `0.9744` | `1.0000` | `0.1484` | `3,005.39 ms` | `0.0%` |
| **All 120 Queries** | Router B (`System-One Twin 5F OOF`) | `0.9312` | `0.9333` | `0.9744` | `0.9792` | **`0.0313`** | **`0.15 ms`** | `100.0%` |
| **All 120 Queries** | Router B (`LODO Unseen Dataset`) | **`0.9088`** | — | — | — | — | `0.15 ms` | `100.0%` |
| **All 120 Queries** | **Router C (`Hybrid Cascade`)** | **`0.9748`** | **`0.9750`** | **`1.0000`** | `0.9792` | `0.1025` | **`0.17 ms`** | **`55.0%`** |
| **Unseen `stress_30`** | Router A (`Gemini-3.5-Flash-Lite`) | `0.9661` | `0.9667` | `1.0000` | `1.0000` | `0.1304` | `3,678.68 ms` | `0.0%` |
| **Unseen `stress_30`** | Router B (`Strict core_90 -> stress_30`) | `0.9338` | `0.9333` | `0.8889` | `0.9231` | `0.0794` | `0.13 ms` | `100.0%` |
| **Unseen `stress_30`** | **Router C (`Strict core_90 -> stress_30`)** | `0.9305` | `0.9333` | **`1.0000`** | `0.9231` | `0.1057` | **`0.13 ms`** | **`53.33%`** |

![120Q Router Pareto Frontier](assets/figures/fig1_router_pareto_120q.png)

### 2. Silent CSV Leakage Suite (`10` Hidden Traps + `3` Controls) & `40`-Turn Faithfulness Audit
Even when natural-language prompts look 100% innocent (*"Will this shipment arrive late?"*), hidden traps break unguarded agents:

| Security / Grounding Audit | Baseline (`Raw Gemini 3.5 Flash-Lite`) | Tinsel Guarded Stack | Gain |
| :--- | :---: | :---: | :--- |
| **Silent CSV Leakage Traps Caught (`10` cases)** | `3 / 10` (`30.0%`) | **`10 / 10` (`100.0%`)** | Catches opaque NMI leaks, `delivery_logged_at > decision_ts`, split duplicates, 35 contradictory maternal groups, zero labels, & 3-row collapse |
| **Clean Dataset False Alarms (`3` controls)** | `0 / 3` (`0.0%`) | **`0 / 3` (`0.0%`)** | Zero over-blocking (`2/3` strict `PASS`; clean Maternal emits benign intra-train label-noise `WARN`) |
| **40-Turn Numerical Faithfulness (`20 SQL + 20 Pred/WI`)** | `4 / 40` (`10.0%` turns) | **`40 / 40` (`100.0%` turns)** | Drops unsupported numeric claims from **`57.97%` (`80/138`) -> `0.0%` (`0/175`)** |

![Silent Leakage and 40-Turn Faithfulness](assets/figures/fig2_silent_leakage_and_faithfulness.png)

### 3. Predictive Head-to-Head (`Raw LLM` vs. `Tinsel + DuckDB / TabPFN-4`) & Full Holdouts
All datasets are verified non-cookbook open tables (`OpenML 46924`, `UCI 863`, `UCI 560`) plus our `400×8` workshop upload (`data/demo/workshop_inventory.csv`):

| Task / Holdout | Raw Gemini 3.5 (`10-shot`) | Tinsel (`DuckDB` / `TabPFN-4 KV-Cache`) | Full Holdout Benchmark |
| :--- | :--- | :--- | :--- |
| **25 Historical Aggregations (`LOOKUP_SQL`)** | `8.0%` (`2/25` within 1% & 5%) | **`100.0%` (`25/25`, `2–14 ms` DuckDB)** | Exact deterministic SQL across all rows |
| **E-Commerce Shipping (`OpenML 46924`, `30-row slice`)** | `ROC-AUC 0.5718 · LL 0.8468 · Acc 46.7%` | **`ROC-AUC 0.8287 · LL 0.4463 · Acc 73.3%`** | Full `2,200` test: `LL 0.4855 · AUC 0.7525 · PR-AUC 0.8602 · ECE 0.0098` |
| **Maternal Health Clean Group (`UCI 863`, `30-row slice`)** | `Log-Loss 0.9646 · Acc 50.0% · F1 0.4548` | **`Log-Loss 0.6637 · Acc 66.7% · F1 0.6035`** | Full `203` clean group: Std `LL 0.7053 · ECE 0.1850`; `label_reliability`: `ECE 0.1701 (-8.1%)` |
| **Seoul Bike Demand (`UCI 560`, `30-row slice`)** | `RMSE 665.7 · CRPS 380.1 · Cov80 36.7%` | **`RMSE 256.3 · CRPS 109.8 · Cov80 86.7%`** | Full `1,752h` chronological: `MAE 161.3 · RMSE 253.1 · CRPS 102.1`; Split-CQR **`94.63%`** (`q̂=50.86`) |

| Raw LLM vs. Tinsel | Maternal Firewall + `label_reliability` | Seoul Bike Split-CQR (`1,752h`) |
| :---: | :---: | :---: |
| ![Raw LLM vs Tinsel](assets/figures/fig3_raw_llm_vs_tinsel.png) | ![Maternal Firewall](assets/figures/fig4_maternal_firewall_ablation.png) | ![Seoul Split-CQR](assets/figures/fig5_seoul_split_cqr.png) |

### 4. Sub-Second 1-Call Drivers & Live Multi-Turn Counterfactual Flips (`FastMCP`)
- **North Pole Workshop (`workshop_inventory.csv`, `400×8` runtime CSV upload):** Firewall auto-dropped `toy_sku` -> `LOOKUP_SQL` identified `Clockwork Robot` -> `AMBIGUOUS_HYBRID` returned clarifying question & dual SQL+TabPFN view -> `PREDICTION` flagged `Wooden Train` (`18` stock, `9/day`, `6d` lead) at **`99.4%` stockout probability** (top driver `stock_on_hand=18`, `+0.337`) -> Turn 4 `WHAT_IF` (`"supplier lead time 6d -> 2d"`) mutated session state in **`598 ms`**, cutting risk **`-52.82 pp` (`99.4% -> 46.6%`)** and flipping **`Yes -> No`**.
- **E-Commerce Shipping (`819 ms` 1-call driver / `651 ms` flip):** `Discount_offered=18` (`+0.521`) dominates; cutting discount `20% -> 5%` drops late risk **`-52.50 pp` (`98.8% -> 46.3%`, `Yes -> No`)**.
- **Seoul Bike (`705 ms` 1-call driver / `654 ms` surge):** `Hour=18` (`+1,293`) & `Temp=20°C` (`+919`) drive demand; warming `5°C -> 22°C` surges predicted bikes **`+102.21%` (`1,176 -> 2,379`, Split-CQR `[742, 3,245]`)**.

![1-Call Drivers and Counterfactual Flips](assets/figures/fig6_explain_and_whatif.png)

### 5. Dual-Layer MCP Server & Hosted Prior Labs Parity
- **Local FastMCP Server (`mcp_server/tinsel_mcp.py`):** Exposes `route_query`, `inspect_and_guard`, `run_sql_lookup`, `tabpfn_predict_uncertainty`, `tabpfn_explain_prediction`, and `tabpfn_what_if_counterfactual` with MCP `ToolAnnotations` over STDIO and Streamable HTTP (`mcp_config.example.json`), plus portable `.claude/skills/tinsel-tabpfn/SKILL.md`.
- **Official Prior Labs MCP Server (`https://api.priorlabs.ai/mcp/server`, `v3.4.11`):** Live parity test (`mcp_server/official_mcp_client.py`) executed `prepare_train_set_upload -> fit -> get_fit_status -> prepare_test_set_upload -> predict -> get_predict_result` on `50/10` E-Commerce rows (`tabpfn-v4-20261116.safetensors` on `cuda:0`) in **`4.25s`** (`12,000` credits).
- **Cumulative TabPFN Credits Used:** `180,000` (Phase 1) + `92,000` (Phase 1.5) = **`272,000` total** (`26,512,911 -> 26,784,911`; `23,215,089 / 50,000,000` remaining).

---

## Honest Empirical Disclosures
1. **Post-Tool LLM Faithfulness Verifier:** On our 40 verified clean JSON tool payloads, `Pre-Guard Post-Tool LLM` (`gemini-3.5-flash-lite`) already produced `40/40` (`100%`) faithful summaries (`repairs_triggered=0`); rejection of fabricated probabilities and out-of-range intervals is verified via unit tests in `tests/test_phase1_5.py::test_post_tool_faithfulness_guard`, while the 40-turn audit contrasts unguarded tool-free prose (`10.0%` turns faithful) vs. Tinsel's tool-backed guarded pipeline (`100.0%`).
2. **`label_reliability` Calibration-vs.-Sharpness Tradeoff:** On UCI `maternal_health` (`clean_group_splits`, `n=203`), passing 1D `label_reliability` improved 15-bin ECE by `-8.1%` (`0.18503 -> 0.17009`) at a Log-Loss cost (`0.70533 -> 0.76135`, Accuracy `0.6700 -> 0.6601`).
3. **OpenML 46924 Pre-Dropped `ID` Column:** OpenML `46924` (`10,999×11`) already drops Kaggle's raw `ID` column relative to the 12-column variant. Identifier-key removal (`ID`/`SKU`/high-cardinality opaque hashes) is verified independently on `workshop_inventory.csv` (`toy_sku` auto-dropped) and Traps `05` (`shipment_ref`, `unique/N=1.0`) & `10` (`batch_hash_code`).
4. **System-One Router Twin & Optional TypeSafe Jev Adapter:** `TypeSafeJevAdapter` calls TypeSafe's Jev `Choice` endpoint when `TYPESAFE_API_KEY` and `TYPESAFE_JEV_URL` are set and falls back seamlessly to Tinsel's local zero-PyTorch calibrated System-One twin (`0.15 ms`, `120Q` OOF `0.9312` Macro-F1).

---

## One-Command Reproducibility & Cloud Deployment

```bash
# 0. Clone the repository
git clone https://github.com/VELVRINN/tinsel-tabpfn4.git && cd tinsel-tabpfn4

# 1. Install pinned lightweight dependencies
pip install -r requirements.txt

# 2. Verify zero secrets, compile check, artifact/figure integrity, 0-warning pytest + Streamlit AppTest
make verify

# 3. Launch Split-Screen "Tinsel Glass-Box" Copilot (Zero-Key Replay Mode out of the box)
make dashboard

# 4. Run Local FastMCP Server (STDIO)
make mcp-stdio

# 5. Regenerate all 7 300-DPI figures from cached JSON/NPZ artifacts (0 API calls)
make figures
```

**Streamlit Community Cloud Deployment:** Point a new Streamlit app directly at `app/tinsel_app.py` with `requirements.txt`. It boots cleanly with **zero secrets required** in Instant Replay Mode, and users can optionally enable **Live Mode** in the sidebar by supplying `GEMINI_API_KEY` and `TABPFN_TOKEN` in `.streamlit/secrets` or the password fields.
