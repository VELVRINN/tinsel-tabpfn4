"""Phase 2 verification tests:
  - All 7 publication 300-DPI figures exist & are valid non-empty PNGs
  - Required Phase 1 + Phase 1.5 JSON/NPZ/skill/config artifacts exist
  - Headless Streamlit AppTest runs cleanly across tabs, buttons, sliders, and toggles with 0 exceptions
"""

from __future__ import annotations

import warnings
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "assets" / "figures"

EXPECTED_FIGS = [
    "fig1_router_pareto_120q.png",
    "fig2_silent_leakage_and_faithfulness.png",
    "fig3_raw_llm_vs_tinsel.png",
    "fig4_maternal_firewall_ablation.png",
    "fig5_seoul_split_cqr.png",
    "fig6_explain_and_whatif.png",
    "fig7_tinsel_architecture.png",
]


def test_seven_figures_and_artifacts_exist() -> None:
    for name in EXPECTED_FIGS:
        p = FIG_DIR / name
        assert p.exists(), f"Missing figure: {p}"
        data = p.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG header: {p}"
        assert len(data) > 50_000, f"Figure unexpectedly small: {p}"

    for rel in [
        "README.md",
        "requirements.txt",
        "Makefile",
        "app/tinsel_app.py",
        "src/make_figures.py",
        "results/eval/phase1_eval.json",
        "results/eval/phase1_5_hardening.json",
        "results/eval/silent_leakage_eval.json",
        "results/eval/live_multiturn_traces.json",
        "results/official_mcp_parity.json",
        "results/replay_traces.json",
        "mcp_config.example.json",
        ".claude/skills/tinsel-tabpfn/SKILL.md",
    ]:
        assert (ROOT / rel).exists(), f"Missing required deliverable: {rel}"


def test_streamlit_copilot_apptest_zero_exceptions() -> None:
    warnings.filterwarnings("ignore", message=".*missing ScriptRunContext.*")
    at = AppTest.from_file(str(ROOT / "app" / "tinsel_app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Boot exception: {at.exception}"

    # Verify Workshop curated intent switches & Raw LLM comparison toggle
    at.button(key="btn_workshop_inventory_4").click().run()
    assert not at.exception
    at.button(key="btn_workshop_inventory_2").click().run()
    assert not at.exception
    at.button(key="btn_workshop_inventory_5").click().run()
    assert not at.exception
    at.toggle(key="toggle_raw_compare").set_value(True).run()
    assert not at.exception

    # Switch datasets cleanly across all 3 real benchmark datasets
    for ds in ["ecommerce_shipping", "maternal_health", "seoul_bike"]:
        at.selectbox(key="copilot_dataset").set_value(ds).run()
        assert not at.exception

    # Verify Tab 2 threshold sliders & Tab 3 Seoul Split-CQR slider
    at.slider(key="slider_hmax").set_value(0.35).run()
    assert not at.exception
    at.slider(key="slider_mmin").set_value(0.35).run()
    assert not at.exception
    at.slider(key="seoul_win_slider").set_value(120).run()
    assert not at.exception
