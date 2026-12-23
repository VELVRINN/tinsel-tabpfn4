"""Canonical 8-beat studio walkthrough script manifest for Tinsel (Door 10)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ScriptChunk:
    """Single spoken sentence/chunk with matched caption, pause, and visual metadata."""

    chunk_id: str
    beat: int
    beat_title: str
    spoken: str
    caption: str
    pause_after_s: float
    kpi_badge: str
    visual_kind: str
    visual_target: str


DOCUMENTARY_INSTRUCT = (
    "Calm, warm, confident male tech explainer speaking at a steady "
    "unhurried pace with natural pauses, clear articulation, and friendly energy."
)

INTRO_SILENCE_S = 0.45

BEATS_META: dict[int, str] = {
    1: "01 · Elf Hook",
    2: "02 · Workshop Demo",
    3: "03 · Hybrid Router",
    4: "04 · Silent Leaks",
    5: "05 · TabPFN-4 + CQR",
    6: "06 · 1-Call Drivers",
    7: "07 · Dual MCP",
    8: "08 · Reproduce",
}

SCRIPT_CHUNKS: list[ScriptChunk] = [
    # Beat 1 (0:00–0:20): Hook for the Elves
    ScriptChunk(
        chunk_id="b1_c1",
        beat=1,
        beat_title="Hook for the Elves",
        spoken="Hey fellow elves! Tinsel loves workshop lookups, yet fails fast when it guesses which toys run out before Christmas Eve.",
        caption="Tinsel loves workshop lookups — yet fails fast when guessing predictions.",
        pause_after_s=0.45,
        kpi_badge="Door 10 · Best Predictive Agent ('Tinsel')",
        visual_kind="html_card",
        visual_target="hook_card",
    ),
    ScriptChunk(
        chunk_id="b1_c2",
        beat=1,
        beat_title="Hook for the Elves",
        spoken="Raw language models miss ninety-two percent of S-Q-L aggregations and hallucinate fifty-eight percent of numeric claims.",
        caption="Raw Gemini: only 8% exact SQL lookups (2/25) & 58% unsupported numbers.",
        pause_after_s=0.45,
        kpi_badge="Raw LLM: 2/25 Lookups | 4/40 Faithful Turns",
        visual_kind="html_card",
        visual_target="leakage_hook_card",
    ),
    ScriptChunk(
        chunk_id="b1_c3",
        beat=1,
        beat_title="Hook for the Elves",
        spoken="So we taught Tinsel to run Duck D-B, block silent leakage, and delegate predictions to Tab P-F-N four.",
        caption="3-Gate Agent: Hybrid Router -> Pre-Flight Firewall -> DuckDB / TabPFN-4.",
        pause_after_s=0.90,
        kpi_badge="10/10 Silent Traps Caught · 40/40 Faithful",
        visual_kind="html_card",
        visual_target="hook_card",
    ),
    # Beat 2 (0:20–0:45): Live 4-Turn Workshop Demo (App Tab 1)
    ScriptChunk(
        chunk_id="b2_c1",
        beat=2,
        beat_title="Live 4-Turn Workshop Demo",
        spoken="Watch Tinsel query a fresh four-hundred-row workshop upload live over Fast-M-C-P.",
        caption="Live FastMCP Demo on 400x8 runtime upload (workshop_inventory.csv).",
        pause_after_s=0.40,
        kpi_badge="Zero-Key Glass-Box Replay + Live FastMCP",
        visual_kind="app_clip",
        visual_target="tab1_workshop",
    ),
    ScriptChunk(
        chunk_id="b2_c2",
        beat=2,
        beat_title="Live 4-Turn Workshop Demo",
        spoken="Lookups execute safely in Duck D-B within two milliseconds, while vague asks clarify or show a dual view.",
        caption="Lookup -> 2.1 ms DuckDB | Ambiguous -> clarifying question or Dual SQL+TabPFN.",
        pause_after_s=0.45,
        kpi_badge="Clockwork Robot Lookup | Dual View",
        visual_kind="app_clip",
        visual_target="tab1_workshop",
    ),
    ScriptChunk(
        chunk_id="b2_c3",
        beat=2,
        beat_title="Live 4-Turn Workshop Demo",
        spoken="On Wooden Train, our firewall auto-drops the toy S-K-U trap, and Tab P-F-N four flags ninety-nine point four percent risk.",
        caption="Firewall auto-drops 'toy_sku'; TabPFN-4 flags 99.4% stockout (stock_on_hand=18).",
        pause_after_s=0.45,
        kpi_badge="toy_sku Dropped | P(Yes) = 99.4%",
        visual_kind="app_clip",
        visual_target="tab1_workshop",
    ),
    ScriptChunk(
        chunk_id="b2_c4",
        beat=2,
        beat_title="Live 4-Turn Workshop Demo",
        spoken="One What-If turn cutting lead time from six days to two drops risk fifty-two point eight points, flipping yes to no.",
        caption="Live What-If (lead 6d -> 2d): -52.82 pp -> 46.6% (flips Yes -> No).",
        pause_after_s=0.90,
        kpi_badge="-52.82 pp Decision Flip (598 ms)",
        visual_kind="app_clip",
        visual_target="tab1_workshop",
    ),
    # Beat 3 (0:45–1:10): 4-Way Hybrid Router (fig1 + App Tab 2)
    ScriptChunk(
        chunk_id="b3_c1",
        beat=3,
        beat_title="4-Way Hybrid Router",
        spoken="We benchmarked routing on a hundred twenty adversarial queries, including thirty unseen slang paraphrases.",
        caption="120-Query Benchmark: 90 frozen core + 30 unseen messy stress paraphrases.",
        pause_after_s=0.40,
        kpi_badge="120Q + stress_30 + Leave-One-Dataset-Out",
        visual_kind="figure",
        visual_target="assets/figures/fig1_router_pareto_120q.png",
    ),
    ScriptChunk(
        chunk_id="b3_c2",
        beat=3,
        beat_title="4-Way Hybrid Router",
        spoken="Our calibrated System-One twin decides in zero point one five milliseconds, nearly five times better calibrated than Gemini.",
        caption="System-One: 0.15 ms · 0.0313 ECE (4.7x lower) · 0.9088 LODO F1.",
        pause_after_s=0.45,
        kpi_badge="System-One: 0.031 ECE vs 0.148 Gemini",
        visual_kind="figure",
        visual_target="assets/figures/fig1_router_pareto_120q.png",
    ),
    ScriptChunk(
        chunk_id="b3_c3",
        beat=3,
        beat_title="4-Way Hybrid Router",
        spoken="By fast-pathing fifty-five percent of clear queries with zero L-L-M tokens, Hybrid Cascade hits zero point nine seven five F-one.",
        caption="Hybrid Cascade: 0.9748 Macro-F1 · 1.000 Pred Recall · 0.17 ms median (55% zero-LLM).",
        pause_after_s=0.90,
        kpi_badge="17,679x Faster Median Path (0.17 ms)",
        visual_kind="app_clip",
        visual_target="tab2_router_leakage",
    ),
    # Beat 4 (1:10–1:38): Silent CSV Leakage Firewall (fig2, fig4)
    ScriptChunk(
        chunk_id="b4_c1",
        beat=4,
        beat_title="Silent CSV Leakage Firewall",
        spoken="Obvious traps in prompts are easy; real data leakage hides silently inside innocent spreadsheets.",
        caption="Hidden traps pass innocent prompts — statistical CSV checks catch them.",
        pause_after_s=0.40,
        kpi_badge="10 Hidden Traps + 3 Clean Controls",
        visual_kind="figure",
        visual_target="assets/figures/fig2_silent_leakage_and_faithfulness.png",
    ),
    ScriptChunk(
        chunk_id="b4_c2",
        beat=4,
        beat_title="Silent CSV Leakage Firewall",
        spoken="Across ten silent traps, raw Gemini catches just three, missing future timestamps, split duplicates, and categorical leaks.",
        caption="Raw Gemini catches 3/10 silent traps; Tinsel catches 10/10 (0/3 false alarms).",
        pause_after_s=0.45,
        kpi_badge="Tinsel 10/10 (100%) vs Raw Gemini 3/10 (30%)",
        visual_kind="figure",
        visual_target="assets/figures/fig2_silent_leakage_and_faithfulness.png",
    ),
    ScriptChunk(
        chunk_id="b4_c3",
        beat=4,
        beat_title="Silent CSV Leakage Firewall",
        spoken="On real Maternal Health data, Tinsel catches five hundred ninety-eight duplicate rows and thirty-five contradictory groups automatically.",
        caption="UCI Maternal Health: 598 duplicates, 35 contradictory groups; label_reliability -8.1% ECE.",
        pause_after_s=0.90,
        kpi_badge="104 Split Leaks Blocked -> 0 Group Overlap",
        visual_kind="figure",
        visual_target="assets/figures/fig4_maternal_firewall_ablation.png",
    ),
    # Beat 5 (1:38–2:05): Raw LLM vs TabPFN-4 + Uncertainty & Faithfulness (fig3, fig5)
    ScriptChunk(
        chunk_id="b5_c1",
        beat=5,
        beat_title="TabPFN-4 + Uncertainty + Faithfulness",
        spoken="Handing tables to Tab P-F-N four boosts E-Commerce A-U-C to zero point eight three and cuts Maternal Health loss.",
        caption="Raw LLM vs TabPFN-4: E-Com AUC 0.572 -> 0.829 | Maternal LL 0.965 -> 0.664.",
        pause_after_s=0.45,
        kpi_badge="25/25 SQL (100%) vs Raw LLM 2/25 (8%)",
        visual_kind="figure",
        visual_target="assets/figures/fig3_raw_llm_vs_tinsel.png",
    ),
    ScriptChunk(
        chunk_id="b5_c2",
        beat=5,
        beat_title="TabPFN-4 + Uncertainty + Faithfulness",
        spoken="On Seoul bikes, conformal Split C-Q-R fixes raw L-L-M under-coverage from thirty-seven percent to ninety-four point six percent.",
        caption="Seoul 1,752h Chronological: Raw LLM 36.7% Cov80 -> Split-CQR 94.63% (q_hat=50.86).",
        pause_after_s=0.45,
        kpi_badge="CRPS 380.1 -> 109.8 (30-row) | 102.1 Full",
        visual_kind="figure",
        visual_target="assets/figures/fig5_seoul_split_cqr.png",
    ),
    ScriptChunk(
        chunk_id="b5_c3",
        beat=5,
        beat_title="TabPFN-4 + Uncertainty + Faithfulness",
        spoken="Our post-tool verifier checks every scalar in prose, lifting grounding from ten percent to one hundred percent across forty turns.",
        caption="40-Turn Faithfulness Audit: Raw LLM 10.0% (58% bad nums) -> Tinsel 100.0% (0/175).",
        pause_after_s=0.90,
        kpi_badge="0 / 175 Unsupported Numbers",
        visual_kind="figure",
        visual_target="assets/figures/fig2_silent_leakage_and_faithfulness.png",
    ),
    # Beat 6 (2:05–2:30): Sub-Second 1-Call Explanations & What-Ifs (fig6)
    ScriptChunk(
        chunk_id="b6_c1",
        beat=6,
        beat_title="1-Call Explanations & What-Ifs",
        spoken="Once the training cache is warm, one batched leave-one-out call extracts full feature drivers under eight hundred milliseconds.",
        caption="1 batched KV-cached call ((p+1) x p rows): 583-819 ms full attribution.",
        pause_after_s=0.45,
        kpi_badge="Discount_offered=18 (+0.521) · Hour=18 (+1,293)",
        visual_kind="figure",
        visual_target="assets/figures/fig6_explain_and_whatif.png",
    ),
    ScriptChunk(
        chunk_id="b6_c2",
        beat=6,
        beat_title="1-Call Explanations & What-Ifs",
        spoken="Live What-Ifs flip shipping delay decisions by fifty-two point five points, and warmer evenings double Seoul bike demand.",
        caption="E-Commerce Discount 20%->5%: -52.50 pp (Yes->No) | Seoul 5C->22C: +102.2%.",
        pause_after_s=0.90,
        kpi_badge="651 ms Flip | 654 ms CQR Surge",
        visual_kind="figure",
        visual_target="assets/figures/fig6_explain_and_whatif.png",
    ),
    # Beat 7 (2:30–2:52): Dual-Layer MCP + Drop-In Skill (fig7 + App Tab 4)
    ScriptChunk(
        chunk_id="b7_c1",
        beat=7,
        beat_title="Dual-Layer MCP & Skill",
        spoken="Everything runs as a dual-layer M-C-P stack combining six local Fast-M-C-P tools with Prior Labs' official server.",
        caption="Local 6-tool FastMCP v4.2.10 + Official Prior Labs MCP v3.4.11 (4.25s parity).",
        pause_after_s=0.45,
        kpi_badge="tabpfn-v4-20261116 Verified Live",
        visual_kind="figure",
        visual_target="assets/figures/fig7_tinsel_architecture.png",
    ),
    ScriptChunk(
        chunk_id="b7_c2",
        beat=7,
        beat_title="Dual-Layer MCP & Skill",
        spoken="It even ships with a portable agent skill and drop-in M-C-P config any team can plug in immediately.",
        caption=".claude/skills/tinsel-tabpfn/SKILL.md + mcp_config.example.json.",
        pause_after_s=0.85,
        kpi_badge="6 Read-Only Annotated Tools · Tab 3 & 4",
        visual_kind="app_clip",
        visual_target="tab3_tab4_mcp",
    ),
    # Beat 8 (2:52–3:10): Outro & One-Command Repro
    ScriptChunk(
        chunk_id="b8_c1",
        beat=8,
        beat_title="Reproduce Offline",
        spoken="Launch the Glass-Box Copilot offline with zero API keys via make dashboard, or run make verify for sixteen zero-warning tests.",
        caption="Zero-Key Replay Mode: make dashboard & make verify (16/16 tests, 0 warnings).",
        pause_after_s=0.45,
        kpi_badge="272,000 Total TabPFN Credits Audited",
        visual_kind="html_card",
        visual_target="outro_card",
    ),
    ScriptChunk(
        chunk_id="b8_c2",
        beat=8,
        beat_title="Reproduce Offline",
        spoken="Workshop predictions are finally grounded — thanks for watching Tinsel!",
        caption="Tinsel (`Door 10`) · Advent of TabPFN-4 · Author: Nishant bhati",
        pause_after_s=0.80,
        kpi_badge="Zero-Key Replay · Complete Provenance",
        visual_kind="html_card",
        visual_target="outro_card",
    ),
]


def export_manifest() -> dict:
    """Return a JSON-serializable manifest plus word-count summary."""
    chunks = [asdict(c) for c in SCRIPT_CHUNKS]
    total_words = sum(len(c.spoken.split()) for c in SCRIPT_CHUNKS)
    total_pauses = INTRO_SILENCE_S + sum(c.pause_after_s for c in SCRIPT_CHUNKS)
    return {
        "instruct": DOCUMENTARY_INSTRUCT,
        "intro_silence_s": INTRO_SILENCE_S,
        "total_chunks": len(chunks),
        "total_words": total_words,
        "total_pause_s": round(total_pauses, 2),
        "estimated_duration_130wpm_s": round(total_words / (130.0 / 60.0) + total_pauses, 1),
        "estimated_duration_135wpm_s": round(total_words / (135.0 / 60.0) + total_pauses, 1),
        "beats_meta": BEATS_META,
        "chunks": chunks,
    }


def render_markdown() -> str:
    """Render docs/video_script.md directly from SCRIPT_CHUNKS."""
    m = export_manifest()
    lines = [
        "# Door 10 Walkthrough Video Script — Tinsel Predictive Agent (`Qwen3-TTS Ryan`)",
        "",
        f"- **Target Pacing:** ~130–135 WPM | **Spoken Words:** {m['total_words']} | "
        f"**Explicit Pauses:** {m['total_pause_s']:.2f}s | "
        f"**Estimated Runtime:** {m['estimated_duration_135wpm_s']:.0f}–{m['estimated_duration_130wpm_s']:.0f}s "
        f"(~3:05)",
        f"- **Voice Direction (`instruct`):** `{DOCUMENTARY_INSTRUCT}`",
        "- **Audience:** Fellow elves at the North Pole workshop (warm, unhurried, friendly storytelling with dense metrics pushed to kinetic KPI badges).",
        "",
        "---",
        "",
    ]
    current_beat = None
    for c in SCRIPT_CHUNKS:
        if c.beat != current_beat:
            current_beat = c.beat
            lines.append(f"## Beat {c.beat}: {c.beat_title}")
            lines.append("")
        pause_tag = "[BEAT 0.9s]" if c.pause_after_s >= 0.85 else f"[PAUSE {c.pause_after_s:.2f}s]"
        lines.append(f"### `{c.chunk_id}` — `{c.visual_kind}:{c.visual_target}`")
        lines.append(f"- **Spoken:** {c.spoken} `{pause_tag}`")
        lines.append(f"- **Subtitle:** `{c.caption}`")
        lines.append(f"- **KPI Badge:** `{c.kpi_badge}`")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    md_path = root / "docs" / "video_script.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown())
    print(json.dumps({k: v for k, v in export_manifest().items() if k != "chunks"}, indent=2))
