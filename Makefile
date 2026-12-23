PYTHON := .venv/bin/python3

.PHONY: audit-secrets verify dashboard mcp-stdio figures

audit-secrets:
	@echo "Checking .gitignore patterns..."
	@grep -E "^\.env|data/raw|exports/\*\.mp4|exports/\*\.wav|\*token\*|\*secret\*|\*api_key\*" .gitignore >/dev/null
	@echo "Scanning tracked/source files for literal key patterns..."
	@! grep -rnE --exclude-dir=__pycache__ --exclude-dir=.pytest_cache "AIza[0-9A-Za-z_-]{20,}|AQ\.[A-Za-z0-9_-]{20,}|KGAT_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|TABPFN_TOKEN\s*=\s*['\"]?[A-Za-z0-9._-]{16,}|GEMINI_API_KEY\s*=\s*['\"]?[A-Za-z0-9._-]{16,}" src/ mcp_server/ app/ docs/ tests/ data/benchmarks/ results/ .claude/ .streamlit/ Makefile PROGRESS.md README.md requirements.txt 2>/dev/null
	@echo "OK: zero literal secrets detected."

figures:
	$(PYTHON) -m src.make_figures

verify: audit-secrets
	@echo "=== Checking required figures & JSON artifacts ==="
	@for f in fig1_router_pareto_120q.png fig2_silent_leakage_and_faithfulness.png fig3_raw_llm_vs_tinsel.png fig4_maternal_firewall_ablation.png fig5_seoul_split_cqr.png fig6_explain_and_whatif.png fig7_tinsel_architecture.png; do test -s "assets/figures/$$f" || (echo "Missing figure $$f" && exit 1); done
	@test -s results/eval/phase1_eval.json && test -s results/eval/phase1_5_hardening.json && test -s results/eval/silent_leakage_eval.json && test -s results/eval/live_multiturn_traces.json
	@echo "=== Running py_compile & zero-warning pytest + Streamlit AppTest ==="
	$(PYTHON) -m py_compile src/*.py mcp_server/*.py app/*.py tests/*.py
	$(PYTHON) -m pytest -W error::DeprecationWarning -q tests/

dashboard:
	.venv/bin/streamlit run app/tinsel_app.py

mcp-stdio:
	$(PYTHON) mcp_server/tinsel_mcp.py --transport stdio
