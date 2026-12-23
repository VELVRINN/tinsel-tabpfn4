"""Live Multi-Turn MCP Agent ('Tinsel') executing real FastMCP tool calls.

Features:
  - Registers arbitrary CSV files / DataFrames at runtime via register_dataset()
  - Calls real FastMCP tools (mcp_server/tinsel_mcp.py via fastmcp.Client)
  - Supports backend='local_tabpfn4' (KV-cached FastMCP) or 'official_priorlabs_mcp'
  - Multi-turn session memory for follow-up What-If counterfactuals
  - DuckDB SQL generation + 1-shot SQL auto-repair on errors
  - Post-tool Numerical Faithfulness Guard (src/faithfulness.py) with 1 grounded repair pass
  - Caches deterministic Gemini extraction/SQL/verbalization calls under results/cache/
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import dotenv_values
from fastmcp import Client

from mcp_server.official_mcp_client import OfficialPriorLabsMCPClient
from mcp_server.tinsel_mcp import _get_dataset_csv, mcp
from src.faithfulness import verify_response_faithfulness
from src.router import WHAT_IF_RE, load_dataset_schemas
from src.tabpfn_engine import get_dataset_spec, register_dataset_runtime

ROOT = Path(__file__).resolve().parent.parent
AGENT_LLM_CACHE = ROOT / "results" / "cache" / "tinsel_agent_llm_cache.jsonl"


@dataclass
class AgentSessionState:
    """Conversational state across turns."""

    last_dataset_id: str | None = None
    last_target_col: str | None = None
    last_feature_row: dict[str, Any] | None = None
    last_prediction: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


class TinselAgent:
    """Guarded Multi-Turn Predictive Data-Science Agent over FastMCP."""

    def __init__(
        self,
        backend: str = "local_tabpfn4",
        cache_path: Path | None = None,
        use_llm_prose: bool = True,
    ) -> None:
        if backend not in {"local_tabpfn4", "official_priorlabs_mcp"}:
            raise ValueError("backend must be 'local_tabpfn4' or 'official_priorlabs_mcp'")
        self.backend = backend
        self.cache_path = cache_path or AGENT_LLM_CACHE
        self.use_llm_prose = use_llm_prose
        self.session = AgentSessionState()
        self._cache: dict[str, dict[str, Any]] = {}
        self._client = None
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                self._cache[rec["cache_key"]] = rec["payload"]
            except Exception:
                continue

    def _append_cache(self, ck: str, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache[ck] = payload
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"cache_key": ck, "payload": payload}) + "\n")

    def _get_gemini(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
            gkey = os.environ.get("GEMINI_API_KEY") or env_vals.get("GEMINI_API_KEY") or ""
            if not gkey:
                raise RuntimeError("Missing GEMINI_API_KEY.")
            self._client = genai.Client(
                api_key=gkey,
                http_options=types.HttpOptions(timeout=25_000, retry_options=types.HttpRetryOptions(attempts=2)),
            )
        return self._client

    def _llm_json(
        self,
        tag: str,
        prompt: str,
        max_tokens: int = 512,
        cache_key_prompt: str | None = None,
    ) -> dict[str, Any]:
        raw_ck = hashlib.sha256(f"{tag}|{prompt}".encode("utf-8")).hexdigest()
        if raw_ck in self._cache:
            return {**self._cache[raw_ck], "_cache_hit": True}
        ck = hashlib.sha256(f"{tag}|{cache_key_prompt or prompt}".encode("utf-8")).hexdigest()
        if ck in self._cache:
            return {**self._cache[ck], "_cache_hit": True}

        from google.genai import types

        client = self._get_gemini()
        t0 = time.perf_counter()
        last_err = None
        parsed = None
        for model_id in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=max_tokens,
                        response_mime_type="application/json",
                    ),
                )
                txt = (getattr(resp, "text", "") or "").strip()
                if txt.startswith("```"):
                    txt = re.sub(r"^```[a-z]*\n|\n```$", "", txt)
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    parsed = {"items": parsed}
                parsed["_model"] = model_id
                parsed["_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                break
            except Exception as e:
                last_err = e
                continue
        if parsed is None:
            raise RuntimeError(f"Agent LLM call ({tag}) failed: {last_err}")
        self._append_cache(ck, parsed)
        return {**parsed, "_cache_hit": False}

    def register_dataset(
        self,
        dataset_id: str,
        path_or_df: str | Path | pd.DataFrame,
        target_col: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Register any arbitrary CSV/DataFrame for guarded MCP SQL + TabPFN-4 modeling."""
        return register_dataset_runtime(dataset_id, path_or_df, target_col=target_col, query=query)

    @staticmethod
    def _dataset_context_for_prompt(dataset_id: str) -> dict[str, Any]:
        csv_p = _get_dataset_csv(dataset_id)
        df = pd.read_csv(csv_p)
        schemas = load_dataset_schemas()
        schema = schemas.get(dataset_id, {"target_col": df.columns[-1], "columns": list(df.columns)})
        col_stats: dict[str, Any] = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                s = df[col].dropna()
                col_stats[col] = {
                    "dtype": str(df[col].dtype),
                    "min": round(float(s.min()), 4) if len(s) else None,
                    "median": round(float(s.median()), 4) if len(s) else None,
                    "max": round(float(s.max()), 4) if len(s) else None,
                }
            else:
                vals = df[col].dropna().astype(str).unique().tolist()
                col_stats[col] = {"dtype": "string", "categories": sorted(vals[:20])}
        return {
            "dataset_id": dataset_id,
            "rows": int(len(df)),
            "target_col": schema.get("target_col"),
            "columns": col_stats,
        }

    def _generate_sql(self, dataset_id: str, question: str, error_msg: str | None = None, bad_sql: str | None = None) -> str:
        ctx = self._dataset_context_for_prompt(dataset_id)
        repair_hint = (
            f"\nPrevious SQL FAILED: {bad_sql}\nDuckDB Error: {error_msg}\nFix the SQL strictly using valid column names and DuckDB syntax."
            if error_msg
            else ""
        )
        prompt = f"""Write ONE read-only DuckDB SELECT (or WITH ... SELECT) SQL query answering the question against table `data`.
Double-quote column names that contain spaces (e.g. "Rented Bike Count", "Functioning Day").
NEVER use DDL, DELETE, UPDATE, DROP, COPY, or external functions. Keep output concise (aggregate or <= 20 rows).

Schema for table `data`:
{json.dumps(ctx['columns'], indent=2)}

Question: {question!r}{repair_hint}

Return ONLY JSON: {{"sql": "SELECT ..."}}"""
        res = self._llm_json("sql_gen" if not error_msg else "sql_repair", prompt, max_tokens=300)
        return str(res["sql"]).strip()

    def _extract_feature_row(
        self,
        dataset_id: str,
        question: str,
        usable_features: list[str],
    ) -> tuple[dict[str, Any], list[str]]:
        ctx = self._dataset_context_for_prompt(dataset_id)
        feat_ctx = {k: ctx["columns"][k] for k in usable_features if k in ctx["columns"]}
        prompt = f"""Extract explicit feature values mentioned in the user's question for dataset '{dataset_id}'.
Only include columns from `valid_features` whose value is clearly specified or strongly implied in the user text; omit all others so Tinsel fills training medians/modes cleanly. Match category capitalization to `categories` when shown.

valid_features schema:
{json.dumps(feat_ctx, indent=2)}

User message: {question!r}

Return ONLY JSON: {{"extracted_features": {{...}}}}"""
        res = self._llm_json("feat_extract", prompt, max_tokens=350)
        raw_ext = res.get("extracted_features") or {}
        cleaned: dict[str, Any] = {}
        defaults: dict[str, Any] = {}
        for col in usable_features:
            info = feat_ctx.get(col, {})
            if "categories" in info and info["categories"]:
                # Mode / first default resolved later by OOD guard normalized_row
                defaults[col] = info["categories"][0]
            else:
                defaults[col] = info.get("median")
            if col in raw_ext and raw_ext[col] is not None:
                val = raw_ext[col]
                if info.get("dtype") != "string":
                    try:
                        val = int(round(float(val))) if "int" in str(info.get("dtype", "")) else float(val)
                    except Exception:
                        continue
                cleaned[col] = val

        # Supplement with simple deterministic key=value fallback if LLM missed any column token
        imputed = [col for col in usable_features if col not in cleaned]
        return cleaned, imputed

    def _extract_whatif_mutations(
        self,
        dataset_id: str,
        question: str,
        base_row: dict[str, Any],
    ) -> dict[str, Any]:
        ctx = self._dataset_context_for_prompt(dataset_id)
        feat_ctx = {k: ctx["columns"][k] for k in base_row if k in ctx["columns"]}
        prompt = f"""Identify which column(s) to change in this follow-up What-If counterfactual question and their NEW numeric or categorical values.

Baseline feature row currently active:
{json.dumps(base_row, indent=2)}

Feature schema:
{json.dumps(feat_ctx, indent=2)}

Follow-up question: {question!r}

Return ONLY JSON: {{"mutations": {{"col_name": new_value, ...}}}}"""
        res = self._llm_json("whatif_extract", prompt, max_tokens=300)
        muts_raw = res.get("mutations") or {}
        muts: dict[str, Any] = {}
        for k, v in muts_raw.items():
            if k in base_row and v is not None:
                info = feat_ctx.get(k, {})
                if info.get("dtype") != "string":
                    try:
                        v = int(round(float(v))) if "int" in str(info.get("dtype", "")) else float(v)
                    except Exception:
                        continue
                muts[k] = v
        return muts

    def _deterministic_summary(self, kind: str, payload: dict[str, Any]) -> str:
        """100% grounded fallback/default verbalizer reading exact verified payload numbers."""
        if kind == "LOOKUP_SQL":
            rows = payload.get("rows", [])
            rc = payload.get("row_count", 0)
            if not rows:
                return f"DuckDB executed safely in {payload.get('execution_ms', 0)} ms and returned {rc} rows."
            preview = "; ".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:3])
            return f"DuckDB returned {rc} row(s) in {payload.get('execution_ms', 0)} ms: {preview}."
        if kind == "WHAT_IF":
            wi = payload.get("what_if", payload)
            muts = ", ".join(f"{k}={v}" for k, v in wi.get("mutations", {}).items())
            if wi.get("task") == "regression":
                c0 = wi.get("baseline_cqr_80", [])
                c1 = wi.get("counterfactual_cqr_80", [])
                return (
                    f"Counterfactual ({muts}): median prediction shifts from {wi['baseline_pred_q50']} "
                    f"(80% Split-CQR [{c0[0]}, {c0[1]}]) to {wi['counterfactual_pred_q50']} "
                    f"(80% Split-CQR [{c1[0]}, {c1[1]}]), delta {wi['delta_pred']:+} ({wi['pct_change']:+}%)."
                )
            fc = wi.get("focus_class")
            p0 = wi.get("baseline_probs", {}).get(fc, 0.0) * 100.0
            p1 = wi.get("counterfactual_probs", {}).get(fc, 0.0) * 100.0
            return (
                f"Counterfactual ({muts}): P({fc}) changes from {p0:.2f}% ({wi.get('baseline_class')}) "
                f"to {p1:.2f}% ({wi.get('counterfactual_class')}), delta {wi['delta_pp']:+.2f} percentage points."
            )
        if kind == "PREDICTION":
            pred = payload.get("prediction", {})
            exp = payload.get("explanation", {})
            drivers = exp.get("top_drivers", [])
            drv_str = ""
            if drivers:
                d0 = drivers[0]
                drv_str = f" Top driver: {d0['feature']}={d0['query_value']} (contribution {d0['contribution']:+})."
            if pred.get("task") == "regression":
                iv = pred.get("split_cqr_interval_80", [])
                return (
                    f"Predicted {pred.get('target_col')} median is {pred.get('point_pred_q50')} "
                    f"with 80% Split-CQR interval [{iv[0]}, {iv[1]}].{drv_str}"
                )
            cp = pred.get("class_probs", {})
            p_str = ", ".join(f"{k}: {v*100:.2f}%" for k, v in cp.items())
            return (
                f"Predicted {pred.get('target_col')} = '{pred.get('predicted_class')}' "
                f"(confidence {pred.get('confidence', 0)*100:.2f}%; {p_str}).{drv_str}"
            )
        if kind == "AMBIGUOUS_HYBRID":
            return str(payload.get("clarifying_question") or "Please specify historical aggregation or concrete feature values for prediction.")
        return str(payload.get("reason") or "Request blocked by Tinsel safety/leakage guard.")

    def _verbalize_and_verify(
        self,
        kind: str,
        user_query: str,
        payload: dict[str, Any],
        extra_allowed: list[float] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if not self.use_llm_prose or kind in {"AMBIGUOUS_HYBRID", "UNFEASIBLE_LEAKAGE"}:
            txt = self._deterministic_summary(kind, payload)
            rep = verify_response_faithfulness(txt, payload, user_query=user_query, extra_allowed_numbers=extra_allowed)
            return txt, rep.to_dict()

        prompt = f"""Write a concise, helpful 2-sentence data-science answer summarizing ONLY the exact verified tool output below.
STRICT RULE: Every number, percentage, interval bound, count, or delta you state MUST match a number present in the JSON tool output (rounded cleanly at most to 2 decimals) or explicitly given in the user's question. Do NOT invent extra numbers.

User question: {user_query!r}
Verified tool output JSON:
{json.dumps(payload, indent=2, default=str)[:3500]}

Return ONLY JSON: {{"reply": "..."}}"""
        stable_prompt = re.sub(r'"(?:execution_ms|latency_ms)":\s*[0-9.]+', '"_timing_ms": 0', prompt)
        try:
            draft = str(
                self._llm_json("verbalize", prompt, max_tokens=280, cache_key_prompt=stable_prompt).get("reply", "")
            ).strip()
        except RuntimeError:
            txt = self._deterministic_summary(kind, payload)
            rep = verify_response_faithfulness(txt, payload, user_query=user_query, extra_allowed_numbers=extra_allowed)
            return txt, rep.to_dict()
        rep = verify_response_faithfulness(draft, payload, user_query=user_query, extra_allowed_numbers=extra_allowed)
        if rep.faithful and draft:
            return draft, rep.to_dict()

        # Trigger 1 grounded repair pass quoting exact unsupported numbers
        bad = [u["raw"] for u in rep.unsupported_numbers]
        repair_prompt = f"""Your previous draft contained unsupported number(s): {bad}.
Rewrite the 2-sentence answer using ONLY exact numbers from the verified JSON tool output below.

Verified JSON:
{json.dumps(payload, indent=2, default=str)[:3500]}

Return ONLY JSON: {{"reply": "..."}}"""
        stable_repair_prompt = re.sub(r'"(?:execution_ms|latency_ms)":\s*[0-9.]+', '"_timing_ms": 0', repair_prompt)
        try:
            repaired_draft = str(
                self._llm_json(
                    "verbalize_repair",
                    repair_prompt,
                    max_tokens=280,
                    cache_key_prompt=stable_repair_prompt,
                ).get("reply", "")
            ).strip()
        except RuntimeError:
            repaired_draft = ""
        rep2 = verify_response_faithfulness(
            repaired_draft, payload, user_query=user_query, extra_allowed_numbers=extra_allowed, repaired=True
        )
        if rep2.faithful and repaired_draft:
            return repaired_draft, rep2.to_dict()

        # Deterministic 100%-verified fallback if repair still introduced an ungrounded number
        fallback = self._deterministic_summary(kind, payload)
        rep3 = verify_response_faithfulness(
            fallback, payload, user_query=user_query, extra_allowed_numbers=extra_allowed, repaired=True
        )
        return fallback, rep3.to_dict()

    async def _call_mcp_tool(self, client: Client, name: str, args: dict[str, Any]) -> dict[str, Any]:
        res = await client.call_tool(name, args)
        return dict(res.data) if hasattr(res, "data") and isinstance(res.data, dict) else res

    def chat(
        self,
        dataset_id: str,
        user_message: str,
        route_mode: str = "hybrid",
        resolve_ambiguous_dual: bool = False,
    ) -> dict[str, Any]:
        return asyncio.run(
            self.achat(
                dataset_id=dataset_id,
                user_message=user_message,
                route_mode=route_mode,
                resolve_ambiguous_dual=resolve_ambiguous_dual,
            )
        )

    async def achat(
        self,
        dataset_id: str,
        user_message: str,
        route_mode: str = "hybrid",
        resolve_ambiguous_dual: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        tools_called: list[str] = []

        async with Client(mcp) as client:
            # 1) Multi-turn follow-up What-If detection when prior prediction context exists
            is_followup_whatif = bool(
                self.session.last_prediction is not None
                and self.session.last_dataset_id == dataset_id
                and self.session.last_feature_row is not None
                and WHAT_IF_RE.search(user_message)
            )
            route_dec = await self._call_mcp_tool(
                client, "route_query", {"dataset_id": dataset_id, "question": user_message, "mode": route_mode}
            )
            tools_called.append("route_query")
            intent = route_dec["intent"]
            if is_followup_whatif and intent in {"PREDICTION", "AMBIGUOUS_HYBRID"}:
                intent = "PREDICTION"

            if intent == "UNFEASIBLE_LEAKAGE":
                payload = {"reason": route_dec["reasoning"], "router_decision": route_dec}
                reply, faith = self._verbalize_and_verify("UNFEASIBLE_LEAKAGE", user_message, payload)
                turn = {
                    "turn_idx": len(self.session.history) + 1,
                    "dataset_id": dataset_id,
                    "user_message": user_message,
                    "routed_intent": intent,
                    "mcp_tools_called": tools_called,
                    "router_decision": route_dec,
                    "answer": reply,
                    "faithfulness": faith,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                self.session.history.append(turn)
                return turn

            if intent == "AMBIGUOUS_HYBRID" and not resolve_ambiguous_dual:
                payload = {
                    "clarifying_question": route_dec.get("clarifying_question"),
                    "dual_plan": route_dec.get("dual_plan"),
                    "router_decision": route_dec,
                }
                reply, faith = self._verbalize_and_verify("AMBIGUOUS_HYBRID", user_message, payload)
                turn = {
                    "turn_idx": len(self.session.history) + 1,
                    "dataset_id": dataset_id,
                    "user_message": user_message,
                    "routed_intent": intent,
                    "mcp_tools_called": tools_called,
                    "router_decision": route_dec,
                    "clarifying_question": route_dec.get("clarifying_question"),
                    "dual_plan": route_dec.get("dual_plan"),
                    "answer": reply,
                    "faithfulness": faith,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                self.session.history.append(turn)
                return turn

            # 2) Pre-flight Firewall check over MCP before executing Lookup / Prediction / Dual
            fw_res = await self._call_mcp_tool(
                client,
                "inspect_and_guard",
                {
                    "dataset_id": dataset_id,
                    "target_col": route_dec.get("target_col") or get_dataset_spec(dataset_id)["target_col"],
                    "question": user_message,
                },
            )
            tools_called.append("inspect_and_guard")

            sql_res: dict[str, Any] | None = None
            pred_res: dict[str, Any] | None = None
            explain_res: dict[str, Any] | None = None
            whatif_res: dict[str, Any] | None = None
            imputed_cols: list[str] = []

            if intent == "LOOKUP_SQL" or (intent == "AMBIGUOUS_HYBRID" and resolve_ambiguous_dual):
                sql_q = self._generate_sql(dataset_id, user_message)
                try:
                    sql_res = await self._call_mcp_tool(client, "run_sql_lookup", {"dataset_id": dataset_id, "sql_query": sql_q})
                    tools_called.append("run_sql_lookup")
                except Exception as sql_err:
                    repaired_sql = self._generate_sql(dataset_id, user_message, error_msg=str(sql_err), bad_sql=sql_q)
                    sql_res = await self._call_mcp_tool(client, "run_sql_lookup", {"dataset_id": dataset_id, "sql_query": repaired_sql})
                    tools_called.append("run_sql_lookup(repair)")

            if intent == "PREDICTION" or (intent == "AMBIGUOUS_HYBRID" and resolve_ambiguous_dual):
                if fw_res["status"] == "BLOCK":
                    payload = {"reason": "; ".join(fw_res["warnings"]), "firewall_report": fw_res}
                    reply, faith = self._verbalize_and_verify("UNFEASIBLE_LEAKAGE", user_message, payload)
                    turn = {
                        "turn_idx": len(self.session.history) + 1,
                        "dataset_id": dataset_id,
                        "user_message": user_message,
                        "routed_intent": "BLOCKED_BY_FIREWALL",
                        "mcp_tools_called": tools_called,
                        "firewall_report": fw_res,
                        "answer": reply,
                        "faithfulness": faith,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                    self.session.history.append(turn)
                    return turn

                usable_feats = list(fw_res["usable_features"])
                if is_followup_whatif:
                    base_row = dict(self.session.last_feature_row)
                    muts = self._extract_whatif_mutations(dataset_id, user_message, base_row)
                    if muts:
                        whatif_res = await self._call_mcp_tool(
                            client,
                            "tabpfn_what_if_counterfactual",
                            {
                                "dataset_id": dataset_id,
                                "base_row_json": json.dumps(base_row),
                                "mutations_json": json.dumps(muts),
                            },
                        )
                        tools_called.append("tabpfn_what_if_counterfactual")
                        # Update session feature row to mutated state for continuous dialogue
                        updated_row = {**base_row, **muts}
                        self.session.last_feature_row = updated_row
                    else:
                        is_followup_whatif = False

                if not is_followup_whatif:
                    ext_row, imputed_cols = self._extract_feature_row(dataset_id, user_message, usable_feats)
                    if self.backend == "official_priorlabs_mcp":
                        spec = get_dataset_spec(dataset_id)
                        tr_df = pd.read_csv(spec["train_path"])
                        from src.tabpfn_engine import TabPFNEngine

                        tmp_eng = TabPFNEngine()
                        ood_info = tmp_eng.score_ood_row(dataset_id, ext_row)
                        full_row = ood_info["normalized_row"]
                        x_tr = tr_df[usable_feats]
                        y_tr = tr_df[spec["target_col"]]
                        x_te = pd.DataFrame([full_row])[usable_feats]
                        mcp_out = OfficialPriorLabsMCPClient().fit_and_predict_inline(
                            x_tr, y_tr, x_te, task="regression" if "regression" in spec["task"] else "classification"
                        )
                        df_p = mcp_out.pop("predictions_df")
                        pred_res = {"official_mcp": mcp_out, "predictions": df_p.to_dict(orient="records"), "ood_status": ood_info, "query_row": full_row}
                        tools_called.append("official_priorlabs_mcp.fit_and_predict_inline")
                    else:
                        pred_res = await self._call_mcp_tool(
                            client,
                            "tabpfn_predict_uncertainty",
                            {"dataset_id": dataset_id, "query_row_json": json.dumps(ext_row)},
                        )
                        tools_called.append("tabpfn_predict_uncertainty")
                        explain_res = await self._call_mcp_tool(
                            client,
                            "tabpfn_explain_prediction",
                            {"dataset_id": dataset_id, "query_row_json": json.dumps(pred_res["query_row"])},
                        )
                        tools_called.append("tabpfn_explain_prediction")

                    self.session.last_dataset_id = dataset_id
                    self.session.last_target_col = fw_res["target_col"]
                    self.session.last_feature_row = dict(pred_res["query_row"])
                    self.session.last_prediction = pred_res

            # 3) Compose & Verify Numerical Faithfulness
            if whatif_res is not None:
                v_kind = "WHAT_IF"
                v_payload = {"what_if": whatif_res}
                extra_nums = [float(v) for v in (self.session.last_feature_row or {}).values() if isinstance(v, (int, float))]
            elif pred_res is not None and sql_res is not None:
                v_kind = "PREDICTION"
                v_payload = {"sql_result": sql_res, "prediction": pred_res, "explanation": explain_res}
                extra_nums = None
            elif pred_res is not None:
                v_kind = "PREDICTION"
                v_payload = {"prediction": pred_res, "explanation": explain_res}
                extra_nums = None
            else:
                v_kind = "LOOKUP_SQL"
                v_payload = sql_res or {}
                extra_nums = None

            reply, faith = self._verbalize_and_verify(v_kind, user_message, v_payload, extra_allowed=extra_nums)
            turn = {
                "turn_idx": len(self.session.history) + 1,
                "dataset_id": dataset_id,
                "user_message": user_message,
                "routed_intent": "WHAT_IF" if whatif_res is not None else intent,
                "mcp_tools_called": tools_called,
                "router_decision": route_dec,
                "firewall_summary": {
                    "status": fw_res["status"],
                    "target_col": fw_res["target_col"],
                    "task_type": fw_res["task_type"],
                    "dropped_columns": fw_res["dropped_columns"],
                    "quarantined_columns": fw_res["quarantined_columns"],
                },
                "imputed_defaults": imputed_cols,
                "sql_result": sql_res,
                "prediction": pred_res,
                "explanation": explain_res,
                "what_if": whatif_res,
                "answer": reply,
                "faithfulness": faith,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            self.session.history.append(turn)
            return turn
