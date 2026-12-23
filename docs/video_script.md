# Door 10 Walkthrough Video Script — Tinsel Predictive Agent (`Qwen3-TTS Ryan`)

- **Target Pacing:** ~130–135 WPM | **Spoken Words:** 382 | **Explicit Pauses:** 13.65s | **Estimated Runtime:** 183–190s (~3:05)
- **Voice Direction (`instruct`):** `Calm, warm, confident male tech explainer speaking at a steady unhurried pace with natural pauses, clear articulation, and friendly energy.`
- **Audience:** Fellow elves at the North Pole workshop (warm, unhurried, friendly storytelling with dense metrics pushed to kinetic KPI badges).
- **Repository:** https://github.com/VELVRINN/tinsel-tabpfn4 | **Walkthrough Video:** https://youtu.be/LOze4MNxRVg

---

## Beat 1: Hook for the Elves

### `b1_c1` — `html_card:hook_card`
- **Spoken:** Hey fellow elves! Tinsel loves workshop lookups, yet fails fast when it guesses which toys run out before Christmas Eve. `[PAUSE 0.45s]`
- **Subtitle:** `Tinsel loves workshop lookups — yet fails fast when guessing predictions.`
- **KPI Badge:** `Door 10 · Best Predictive Agent ('Tinsel')`

### `b1_c2` — `html_card:leakage_hook_card`
- **Spoken:** Raw language models miss ninety-two percent of S-Q-L aggregations and hallucinate fifty-eight percent of numeric claims. `[PAUSE 0.45s]`
- **Subtitle:** `Raw Gemini: only 8% exact SQL lookups (2/25) & 58% unsupported numbers.`
- **KPI Badge:** `Raw LLM: 2/25 Lookups | 4/40 Faithful Turns`

### `b1_c3` — `html_card:hook_card`
- **Spoken:** So we taught Tinsel to run Duck D-B, block silent leakage, and delegate predictions to Tab P-F-N four. `[BEAT 0.9s]`
- **Subtitle:** `3-Gate Agent: Hybrid Router -> Pre-Flight Firewall -> DuckDB / TabPFN-4.`
- **KPI Badge:** `10/10 Silent Traps Caught · 40/40 Faithful`

## Beat 2: Live 4-Turn Workshop Demo

### `b2_c1` — `app_clip:tab1_workshop`
- **Spoken:** Watch Tinsel query a fresh four-hundred-row workshop upload live over Fast-M-C-P. `[PAUSE 0.40s]`
- **Subtitle:** `Live FastMCP Demo on 400x8 runtime upload (workshop_inventory.csv).`
- **KPI Badge:** `Zero-Key Glass-Box Replay + Live FastMCP`

### `b2_c2` — `app_clip:tab1_workshop`
- **Spoken:** Lookups execute safely in Duck D-B within two milliseconds, while vague asks clarify or show a dual view. `[PAUSE 0.45s]`
- **Subtitle:** `Lookup -> 2.1 ms DuckDB | Ambiguous -> clarifying question or Dual SQL+TabPFN.`
- **KPI Badge:** `Clockwork Robot Lookup | Dual View`

### `b2_c3` — `app_clip:tab1_workshop`
- **Spoken:** On Wooden Train, our firewall auto-drops the toy S-K-U trap, and Tab P-F-N four flags ninety-nine point four percent risk. `[PAUSE 0.45s]`
- **Subtitle:** `Firewall auto-drops 'toy_sku'; TabPFN-4 flags 99.4% stockout (stock_on_hand=18).`
- **KPI Badge:** `toy_sku Dropped | P(Yes) = 99.4%`

### `b2_c4` — `app_clip:tab1_workshop`
- **Spoken:** One What-If turn cutting lead time from six days to two drops risk fifty-two point eight points, flipping yes to no. `[BEAT 0.9s]`
- **Subtitle:** `Live What-If (lead 6d -> 2d): -52.82 pp -> 46.6% (flips Yes -> No).`
- **KPI Badge:** `-52.82 pp Decision Flip (598 ms)`

## Beat 3: 4-Way Hybrid Router

### `b3_c1` — `figure:assets/figures/fig1_router_pareto_120q.png`
- **Spoken:** We benchmarked routing on a hundred twenty adversarial queries, including thirty unseen slang paraphrases. `[PAUSE 0.40s]`
- **Subtitle:** `120-Query Benchmark: 90 frozen core + 30 unseen messy stress paraphrases.`
- **KPI Badge:** `120Q + stress_30 + Leave-One-Dataset-Out`

### `b3_c2` — `figure:assets/figures/fig1_router_pareto_120q.png`
- **Spoken:** Our calibrated System-One twin decides in zero point one five milliseconds, nearly five times better calibrated than Gemini. `[PAUSE 0.45s]`
- **Subtitle:** `System-One: 0.15 ms · 0.0313 ECE (4.7x lower) · 0.9088 LODO F1.`
- **KPI Badge:** `System-One: 0.031 ECE vs 0.148 Gemini`

### `b3_c3` — `app_clip:tab2_router_leakage`
- **Spoken:** By fast-pathing fifty-five percent of clear queries with zero L-L-M tokens, Hybrid Cascade hits zero point nine seven five F-one. `[BEAT 0.9s]`
- **Subtitle:** `Hybrid Cascade: 0.9748 Macro-F1 · 1.000 Pred Recall · 0.17 ms median (55% zero-LLM).`
- **KPI Badge:** `17,679x Faster Median Path (0.17 ms)`

## Beat 4: Silent CSV Leakage Firewall

### `b4_c1` — `figure:assets/figures/fig2_silent_leakage_and_faithfulness.png`
- **Spoken:** Obvious traps in prompts are easy; real data leakage hides silently inside innocent spreadsheets. `[PAUSE 0.40s]`
- **Subtitle:** `Hidden traps pass innocent prompts — statistical CSV checks catch them.`
- **KPI Badge:** `10 Hidden Traps + 3 Clean Controls`

### `b4_c2` — `figure:assets/figures/fig2_silent_leakage_and_faithfulness.png`
- **Spoken:** Across ten silent traps, raw Gemini catches just three, missing future timestamps, split duplicates, and categorical leaks. `[PAUSE 0.45s]`
- **Subtitle:** `Raw Gemini catches 3/10 silent traps; Tinsel catches 10/10 (0/3 false alarms).`
- **KPI Badge:** `Tinsel 10/10 (100%) vs Raw Gemini 3/10 (30%)`

### `b4_c3` — `figure:assets/figures/fig4_maternal_firewall_ablation.png`
- **Spoken:** On real Maternal Health data, Tinsel catches five hundred ninety-eight duplicate rows and thirty-five contradictory groups automatically. `[BEAT 0.9s]`
- **Subtitle:** `UCI Maternal Health: 598 duplicates, 35 contradictory groups; label_reliability -8.1% ECE.`
- **KPI Badge:** `104 Split Leaks Blocked -> 0 Group Overlap`

## Beat 5: TabPFN-4 + Uncertainty + Faithfulness

### `b5_c1` — `figure:assets/figures/fig3_raw_llm_vs_tinsel.png`
- **Spoken:** Handing tables to Tab P-F-N four boosts E-Commerce A-U-C to zero point eight three and cuts Maternal Health loss. `[PAUSE 0.45s]`
- **Subtitle:** `Raw LLM vs TabPFN-4: E-Com AUC 0.572 -> 0.829 | Maternal LL 0.965 -> 0.664.`
- **KPI Badge:** `25/25 SQL (100%) vs Raw LLM 2/25 (8%)`

### `b5_c2` — `figure:assets/figures/fig5_seoul_split_cqr.png`
- **Spoken:** On Seoul bikes, conformal Split C-Q-R fixes raw L-L-M under-coverage from thirty-seven percent to ninety-four point six percent. `[PAUSE 0.45s]`
- **Subtitle:** `Seoul 1,752h Chronological: Raw LLM 36.7% Cov80 -> Split-CQR 94.63% (q_hat=50.86).`
- **KPI Badge:** `CRPS 380.1 -> 109.8 (30-row) | 102.1 Full`

### `b5_c3` — `figure:assets/figures/fig2_silent_leakage_and_faithfulness.png`
- **Spoken:** Our post-tool verifier checks every scalar in prose, lifting grounding from ten percent to one hundred percent across forty turns. `[BEAT 0.9s]`
- **Subtitle:** `40-Turn Faithfulness Audit: Raw LLM 10.0% (58% bad nums) -> Tinsel 100.0% (0/175).`
- **KPI Badge:** `0 / 175 Unsupported Numbers`

## Beat 6: 1-Call Explanations & What-Ifs

### `b6_c1` — `figure:assets/figures/fig6_explain_and_whatif.png`
- **Spoken:** Once the training cache is warm, one batched leave-one-out call extracts full feature drivers under eight hundred milliseconds. `[PAUSE 0.45s]`
- **Subtitle:** `1 batched KV-cached call ((p+1) x p rows): 583-819 ms full attribution.`
- **KPI Badge:** `Discount_offered=18 (+0.521) · Hour=18 (+1,293)`

### `b6_c2` — `figure:assets/figures/fig6_explain_and_whatif.png`
- **Spoken:** Live What-Ifs flip shipping delay decisions by fifty-two point five points, and warmer evenings double Seoul bike demand. `[BEAT 0.9s]`
- **Subtitle:** `E-Commerce Discount 20%->5%: -52.50 pp (Yes->No) | Seoul 5C->22C: +102.2%.`
- **KPI Badge:** `651 ms Flip | 654 ms CQR Surge`

## Beat 7: Dual-Layer MCP & Skill

### `b7_c1` — `figure:assets/figures/fig7_tinsel_architecture.png`
- **Spoken:** Everything runs as a dual-layer M-C-P stack combining six local Fast-M-C-P tools with Prior Labs' official server. `[PAUSE 0.45s]`
- **Subtitle:** `Local 6-tool FastMCP v4.2.10 + Official Prior Labs MCP v3.4.11 (4.25s parity).`
- **KPI Badge:** `tabpfn-v4-20261116 Verified Live`

### `b7_c2` — `app_clip:tab3_tab4_mcp`
- **Spoken:** It even ships with a portable agent skill and drop-in M-C-P config any team can plug in immediately. `[BEAT 0.9s]`
- **Subtitle:** `.claude/skills/tinsel-tabpfn/SKILL.md + mcp_config.example.json.`
- **KPI Badge:** `6 Read-Only Annotated Tools · Tab 3 & 4`

## Beat 8: Reproduce Offline

### `b8_c1` — `html_card:outro_card`
- **Spoken:** Launch the Glass-Box Copilot offline with zero API keys via make dashboard, or run make verify for sixteen zero-warning tests. `[PAUSE 0.45s]`
- **Subtitle:** `Zero-Key Replay Mode: make dashboard & make verify (16/16 tests, 0 warnings).`
- **KPI Badge:** `272,000 Total TabPFN Credits Audited`

### `b8_c2` — `html_card:outro_card`
- **Spoken:** Workshop predictions are finally grounded — thanks for watching Tinsel! `[PAUSE 0.80s]`
- **Subtitle:** `Tinsel (`Door 10`) · Advent of TabPFN-4 · Author: Nishant bhati`
- **KPI Badge:** `Zero-Key Replay · Complete Provenance`
