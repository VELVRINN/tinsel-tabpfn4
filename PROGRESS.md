# PROGRESS.md — Advent of TabPFN-4 Door 10 ("Tinsel" Predictive Agent)

## Goal
Build a disciplined, leak-free predictive data agent **Tinsel** at `~/Desktop/advent_door10_tinsel/` pairing a Pre-Flight Data & Leakage Firewall (`src/firewall.py`), Read-Only DuckDB Analytics Sandbox (`src/sql_sandbox.py`), Gemini routing + FastMCP TabPFN-4 server, and 90-query adversarial benchmark (`data/benchmarks/tinsel_routing_bench.jsonl`).

## Constraints
- Keep `~/Desktop/advent_door08_thinking/` and `~/Desktop/prior labs/` untouched.
- Zero heavy neural/PyTorch compute on local MacBook (Apple M2, 8 GB RAM).
- Zero TabPFN API token spend in Phase 0 (only read-only `get_api_usage()` and MCP HEAD/handshake probe).
- Never print, log, echo, or commit `GEMINI_API_KEY`, `TABPFN_TOKEN`, or any `.env` secret.
- **STOP after Phase 0 Step 6** (`pytest` + `make audit-secrets` + report) before building the 3-router benchmark & FastMCP server in Phase 1.

## Done
- **Workspace Scaffold, Secrets & Environment Check (0 TabPFN tokens):**
  - Created `.gitignore`, gitignored `.env` (`GEMINI_API_KEY`), `Makefile` (`audit-secrets`, `verify`, `dashboard`), `src/__init__.py`, and `PROGRESS.md`.
  - Gemini (`google-genai 3.12.0`): `models.list()` OK (`569.9 ms`, 34 models). Verified working models: `gemini-3.5-flash-lite` (`860.2 ms`), `gemini-3.1-flash-lite` (`1,077.1 ms`), `gemini-2.5-flash` (`3,199.4 ms`); `gemini-4-hydrogen` returned HTTP `503 UNAVAILABLE` transient load spike during probe; `gemini-2.5-flash-lite` returned `404 NOT_FOUND` (retired).
  - TabPFN (`tabpfn-client 0.11.6`, auth via active workspace token check): `get_api_usage()` = `26,512,911 / 50,000,000` credits (0 tokens spent; resets `2027-01-01 00:00:00 UTC`). Official MCP (`https://api.priorlabs.ai/mcp/server`) reachable: `HEAD -> 405`, unauth `POST initialize -> 401`, Bearer-auth `POST initialize -> 200 OK` (`Prior Labs MCP Server v3.4.11`, protocol `2024-11-05`).
- **3 Frozen Non-Cookbook Datasets (`results/data_manifest/manifest.json`):**
  - `ecommerce_shipping` (OpenML 46924, `10,999 × 11`, target `ArrivedLate`, `Warehouse_block` `{A, B, C, D, F}`; note OpenML 46924 already omits the Kaggle `ID` column and renames `Reached.on.Time_Y.N` to `ArrivedLate`).
  - `maternal_health` (UCI 863, `1,014 × 7`, 3-class `RiskLevel`).
  - `seoul_bike` (UCI 560 / OpenML 46297, `8,760 × 14`, regression `Rented Bike Count`, chronological splits).
- **Pre-Flight Data & 4-Point Leakage Firewall (`src/firewall.py`):**
  - Enforces TabPFN-4 operational caps, target matching & unlabeled/counterfactual partitioning, task/imbalance/structural flag inference, identifier trap (`unique/N > 0.98` or ID name), post-outcome quarantine (`AUC > 0.99`, `R² > 0.98`, `NMI > 0.95`), temporal leakage check, and SHA-256 duplicate/contradictory-label audit.
  - Real dataset findings (`results/phase0_probes.json`): E-Commerce (`PASS`, `binary`, `10` usable features, candidate group `Warehouse_block`); Maternal Health (`WARN`, `multiclass`, `598` duplicate feature rows across **`35` contradictory groups / `215` rows** -> recommends `label_reliability`, plus `104` train/test split feature overlaps on random stratified split); Seoul Bike (`PASS`, `temporal_regression`, `candidate_time_col="Date"`).
- **Read-Only DuckDB Analytics Sandbox (`src/sql_sandbox.py`) & 90-Query Benchmark (`data/benchmarks/tinsel_routing_bench.jsonl`):**
  - Enforces single `SELECT`/`WITH` validation, blocks DDL/DML/`COPY`/`ATTACH`/`PRAGMA`/`read_*`, hard `LIMIT 100`, `memory_limit='2GB'`, `threads=2`, `enable_external_access=false`, and `lock_configuration=true`.
  - Audited 90 queries (`25` `LOOKUP_SQL` with verified DuckDB SQL + `expected_answer`, `30` `PREDICTION`, `20` `AMBIGUOUS_HYBRID`, `15` `UNFEASIBLE_LEAKAGE`; `36` E-Commerce, `27` Maternal Health, `27` Seoul Bike).
- **Unit Tests (`tests/test_phase0.py`):** Verified all 6 test suites (6/6 passed, `make audit-secrets` clean).

- Fixed `maternal_health` evaluation split leakage: kept `data/raw/maternal_health.csv` intact for live firewall detection and added hash-grouped `data/processed/maternal_health/clean_group_splits/{train,calib,test}.csv` (`608 / 203 / 203` rows, `251 / 88 / 77` unique groups, `0` cross-split feature hash overlap; recorded in `results/data_manifest/manifest.json`).
- **Phase 1 Complete (`results/eval/phase1_eval.json`, `results/replay_traces.json`, `results/official_mcp_parity.json`):**
  - **TabPFN Token Audit:** `26,512,911 -> 26,692,911` (**`180,000` credits spent** strictly under `1,000,000` breaker; **`23,307,089 / 50,000,000`** remaining).
  - **3-Router Benchmark (90 queries):**
    - Router A (`Gemini-3.5-Flash-Lite`): Macro-F1 `0.9784`, HPR `1.0000`, ECE `0.1544`, Median `2,820.72 ms`, `0.0%` fast-path.
    - Router B (`System-One Twin 5F OOF`): Macro-F1 `0.9148` (`LODO = 0.9040`), HPR `0.9714`, ECE `0.0391`, Median `0.15 ms`, `100.0%` fast-path.
    - Router C (`Hybrid Cascade`): Macro-F1 **`0.9887`**, HPR **`1.0000`**, ECE `0.1133`, Median **`0.16 ms`**, **`56.67%`** fast-pathed at 0 LLM tokens.
  - **KV-Cached TabPFN-4 Full Holdouts:** E-Commerce (`2,200` rows, `LL=0.48548, Acc=0.6982, AUC=0.7525, ECE=0.00978`); Maternal Clean (`203` rows, Standard `LL=0.70533, Acc=0.6700, ECE=0.18503` vs `label_reliability` `LL=0.76135, Acc=0.6601, ECE=0.17009`); Seoul Bike (`1,752` cal + `1,752` test, `MAE=161.33, RMSE=253.13, CRPS=102.12`, Raw Cov80 `90.18%` / `636.13` -> Split-CQR `94.63%` / `729.47`, `q_hat=50.86`).
  - **Head-to-Head Raw LLM vs Tinsel + TabPFN-4:** Lookup 25Q (`8.0%` / `2/25` vs DuckDB `100%`), E-Commerce 30 (`LL 0.8468 -> 0.4463`), Maternal 30 (`LL 0.9646 -> 0.6637`), Seoul Bike 30 (`RMSE 665.74 -> 256.27, CRPS 380.09 -> 109.75, Cov80 36.67% -> 86.67%`), Traps 15 (`100%` / `15/15` on both).
  - **Dual-Layer MCP & Skill:** Local FastMCP (`mcp_server/tinsel_mcp.py`, 6 tools STDIO+HTTP), Official Prior Labs MCP client (`mcp_server/official_mcp_client.py`, `v3.4.11`, 50/10 parity `4.25s`, 10 prob rows), `.claude/skills/tinsel-tabpfn/SKILL.md`, `mcp_config.example.json`, and 12 cached traces (`results/replay_traces.json`, `583–819 ms` 1-call attribution & `615–654 ms` What-If).
- **Phase 1.5 Research Hardening & Live Multi-Turn MCP Agent Complete (`results/eval/silent_leakage_eval.json`, `results/eval/phase1_5_hardening.json`, `results/eval/live_multiturn_traces.json`):**
  - **0-Warning `FastMCPDeprecationWarning` Fix:** Updated `ToolAnnotations` kwargs (`read_only_hint`, `idempotent_hint`) in `mcp_server/tinsel_mcp.py` & `tests/test_phase1.py`; added `TINSEL_BREAKER_TOKENS` support and `sku` matching in `src/firewall.py:ID_NAME_RE`.
  - **10-Trap Silent CSV Leakage Suite (`3` clean controls):** Tinsel Firewall caught **`10/10` (`100%`)** traps with **`0/3` (`0.0%`)** feature/block false alarms (`2/3` strict `PASS`, clean Maternal group emits benign intra-train label-noise `WARN` with `0` dropped/quarantined/cross-split dupes); Raw `gemini-3.5-flash-lite` (innocent prompt + schema + 10 sample rows) caught only **`3/10` (`30%`)** (`4/10` flagged any) with `0/3` false alarms.
  - **Expanded 120-Query (`90 core_90 + 30 stress_30`) Router Benchmark (`data/benchmarks/tinsel_routing_bench_v2.jsonl`):**
    - All `120`: Router A (`Macro-F1=0.9752, Acc=0.9750, HPR=1.0000, ECE=0.1484, Median=3005.39 ms`); Router B 5F OOF (`Macro-F1=0.9312, Acc=0.9333, LODO=0.9088, ECE=0.0313, Median=0.15 ms, 100% zero-LLM`); Router C Hybrid (`Macro-F1=0.9748, Acc=0.9750, PredRec=1.0000, HPR=0.9792, ECE=0.1025, Median=0.17 ms, 55.0% zero-LLM`).
    - Unseen `stress_30`: Router A (`Macro-F1=0.9661`), Router B strict `core_90 -> stress_30` (`Macro-F1=0.9338, Acc=0.9333, 0.13 ms`), Router C strict `core_90 -> stress_30` (`Macro-F1=0.9305, Acc=0.9333, 53.33% zero-LLM`).
  - **40-Turn Post-Tool Numerical Faithfulness Audit (`src/faithfulness.py`):** Raw Unguarded LLM **`4/40` (`10.0%`)** faithful turns (`80/138` = `57.97%` unsupported numbers) vs. Pre-Guard Post-Tool LLM **`40/40` (`100.0%`)** and Tinsel Guarded **`40/40` (`100.0%`, `0/175` unsupported numbers)**.
  - **Live Multi-Turn FastMCP Conversations (`src/tinsel_agent.py`):** Registered arbitrary 400-row `data/demo/workshop_inventory.csv` (firewall auto-dropped `toy_sku`), verified 4-turn `workshop_inventory` (`LOOKUP_SQL` -> `AMBIGUOUS_HYBRID` clarify & dual -> `PREDICTION` `Yes` at `0.99` -> `WHAT_IF` `-52.82 pp` flipping to `No`) + 3-turn `ecommerce_shipping` over `fastmcp.Client(mcp)`.
  - **TabPFN Token Audit:** `26,692,911 -> 26,784,911` (**`92,000` credits spent** cleanly inside `150,000` breaker; **`23,215,089 / 50,000,000`** remaining).
- **Phase 2 Zero-Token Packaging Sprint Complete:**
  - Installed lightweight `matplotlib==3.10.9` in `.venv` (`requirements.txt` pinned cleanly across all 12 runtime packages).
  - Created `src/make_figures.py` and generated + visually inspected all **7 300-DPI dark-mode figures** (`assets/figures/fig1_router_pareto_120q.png` .. `fig7_tinsel_architecture.png`).
  - Built 4-tab split-screen Glass-Box Streamlit Copilot `app/tinsel_app.py` (`Zero-Key Replay Mode` default + optional sidebar `Live Mode`, North Pole Workshop default + E-Commerce + Maternal Health + Seoul Bike + Upload CSV, 120Q threshold simulator, Split-CQR fan viewer, 6-tool FastMCP & skill inspector; zero deprecation warnings).
  - Added `tests/test_phase2_app.py` (figure/artifact presence + headless `AppTest` transitions), updated `Makefile` (`audit-secrets`, `figures`, `verify`, `dashboard`, `mcp-stdio`), and wrote judge-ready `README.md` with honest empirical disclosures.

## In progress
- Paused at Phase 2 completion gate awaiting approval before rendering walkthrough video and initializing/pushing GitHub.

## Decisions
- Synced `TABPFN_TOKEN` cleanly into gitignored `.env`; zero secrets printed or committed.
- `OfficialPriorLabsMCPClient` parses `prepare_train_set_upload`/`uploads` signed headers + `prediction_uri` JSON probability arrays cleanly.
- Verified `TinselAgent` live multi-turn traces and `tests/test_phase1_5.py` replay strictly from cache at `0` extra TabPFN tokens.
- Added processed-train fallback in `app/tinsel_app.py` so custom queries work seamlessly even when `data/raw/` is omitted (e.g., Streamlit Community Cloud).

## Known bugs
- `gemini-4-hydrogen` had transient `503 UNAVAILABLE` in Phase 0; `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` handled all Phase 1 & Phase 1.5 Gemini calls cleanly.
- On Maternal Health clean group split (`203` test), `label_reliability` improved 15-bin ECE (`0.18503 -> 0.17009`) while increasing Log-Loss (`0.70533 -> 0.76135`); reported honestly.

## Next step
- Rendered Phase 3 Deliverables (`0` TabPFN API tokens spent; `colab sessions` confirmed empty):
  - `src/video_script.py` + `docs/video_script.md`: 8-beat, 22-chunk (`382` words) documentary narration script synthesized via `Qwen3-TTS-12Hz-1.7B-CustomVoice` (`Ryan`, `24 kHz`, gitignored under `exports/audio_ryan/`) on Colab T4, then Colab runtime terminated cleanly.
  - `.streamlit/config.toml` + `app/tinsel_app.py`: Enforced native dark theme (`#0B1220` / `#111C33` / `#F8FAFC`) across sidebar, metric cards, and expanders.
  - `src/render_walkthrough_video.py` -> `exports/tinsel_agent_door10.mp4` (`44.16 MB`, `187.73s` / `3:08`, `1920x1080`, `30 fps`, H.264 High + `48 kHz` AAC stereo, `av_sync_delta_s = 0.0000s`, EBU R128 `-14.4 LUFS` / `-1.0 dBFS` peak, `0.5s` xfade, live Playwright interactive recordings of Tabs 1/2/3+4).
  - `src/make_thumbnail.py` -> `assets/thumbnail_door10.png` (`1280x720`, `532.8 KB`, bottom-right `160x60` safe zone clear).
  - `src/data_utils.py`, `src/tabpfn_engine.py`, `src/tinsel_agent.py`, `src/router.py`, `mcp_server/tinsel_mcp.py`, `results/registered_datasets.json`: Added portable processed-split fallback, relative registered dataset paths, and zero-key replay fallbacks (`8ad4c2a`) so fresh clones pass `make verify` (`16/16`) and `make dashboard` cleanly without `data/raw/` or `.env`.
- Git & Submission Status: Added clickable YouTube walkthrough link (`https://youtu.be/LOze4MNxRVg`) and public repo URLs (`https://github.com/VELVRINN/tinsel-tabpfn4`) in `README.md` and `docs/video_script.md`, verified `make verify` + `< 15 MB` tracked repo size, and pushed `main` to `origin`.
- Next step: Door 10 ("Tinsel" Best Predictive Agent) submission ready for Advent of TabPFN-4 (`0` extra TabPFN tokens spent in Phase 2/3/release).
