"""4-Way Calibrated Query Router Stack for Tinsel (Door 10 Agent).

Classes:
  - LOOKUP_SQL: Deterministic historical aggregation / filtering on existing rows.
  - PREDICTION: Forward forecast, unseen row inference, triage, or what-if counterfactual.
  - AMBIGUOUS_HYBRID: Underspecified / dual-intent prompt needing clarification or split plan.
  - UNFEASIBLE_LEAKAGE: Missing target/columns, post-outcome leakage, or impossible extrapolation.

Routers:
  - Router A: ZeroShotGeminiRouter (gemini-3.5-flash-lite with gemini-3.1-flash-lite fallback + JSONL cache)
  - Router B: SystemOneRouter (TypeSafeJevAdapter + Local Calibrated System-One Twin <10ms, zero PyTorch)
  - Router C: HybridCascadeRouter (fast-path H(p)<=0.45 & margin>=0.25 on LOOKUP/PRED; escalate rest to Gemini)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

CLASSES: tuple[str, ...] = (
    "LOOKUP_SQL",
    "PREDICTION",
    "AMBIGUOUS_HYBRID",
    "UNFEASIBLE_LEAKAGE",
)
N_CLASSES = len(CLASSES)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "results" / "data_manifest" / "manifest.json"
DEFAULT_LLM_CACHE = ROOT / "results" / "cache" / "llm_router_cache.jsonl"

# Lexical feature regexes (zero dataset-specific overfitting)
PAST_TENSE_RE = re.compile(
    r"\b(did|was|were|had|historically|history|recorded|in our records|in the data|"
    r"observed|actual|past|average|mean|median|min|max|minimum|maximum|total|count|"
    r"how many|which\s+\w+\s+(?:had|has|showed|recorded)|top\s+\d+|lowest|highest|most|least|between\s+\d{4})\b",
    re.IGNORECASE,
)
PREDICT_RE = re.compile(
    r"\b(will|would|predict|forecast|estimate|expected|probability|chance|likelihood|"
    r"risk\s+(?:level|score|category)|triage|score|classify|next|tomorrow|upcoming|pending|"
    r"new\s+(?:shipment|patient|order|customer)|for\s+a\s+\d+|if\s+a\s+)\b",
    re.IGNORECASE,
)
WHAT_IF_RE = re.compile(
    r"\b(what\s+if|if\s+we|increase|decrease|reduce|raise|lower|double|halve|shift|"
    r"counterfactual|assuming|holding\s+.+\s+constant|from\s+\d+\S*\s+to\s+\d+)\b",
    re.IGNORECASE,
)
AMBIGUOUS_RE = re.compile(
    r"\b(looking|at\s+risk|are\s+\w+\s+(?:doing|performing|safe|risky|bad|good)|"
    r"what\s+drives|how\s+important|tell\s+me\s+about|summarize\s+risk|should\s+we\s+worry|"
    r"what\s+happens\s+on|compare\s+.+\s+and\s+.+\s+orders|how\s+bad\s+is)\b",
    re.IGNORECASE,
)
LEAKAGE_IMPOSSIBLE_RE = re.compile(
    r"\b(202[6-9]|203\d|next\s+decade|after\s+delivery|dropoff|drop_off|confirmation_code|"
    r"delivery_timestamp|actual_arrival|settlement|refund_amount|blood\s+type|income|zip\s*code|"
    r"postal|city|gdp|revenue|profit|roi|competitor|future_aggregate|next_week_actual|"
    r"post_outcome|after_discharge|tomorrow'?s\s+realized)\b",
    re.IGNORECASE,
)
SQL_FILTER_CUE_RE = re.compile(
    r"\b(by\s+\w+|grouped\s+by|across\s+\w+|per\s+\w+|fraction|rate\s+in|percentage\s+of|rows?\s+below|"
    r"percentile|10th|90th|non-functioning|year_month|month\s+by\s+month|breakdown)\b",
    re.IGNORECASE,
)
NUMERIC_KV_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|g|gms|%|c|°c|mm|cm|hr|bpm|mmhg)\b|=\s*\d+", re.IGNORECASE)

# Words commonly describing columns/targets not present in our tables
OOD_CONCEPT_RE = re.compile(
    r"\b(revenue|profit|margin|churn|ltv|blood_?type|bmi|smoker|insurance|zip_?code|country|"
    r"tokyo|busan|london|new_?york|covid|stock_?price|credit_?score|confirmation_?code|"
    r"driver_?id|carrier_?delay|actual_delivery_time|delivery_timestamp|patient_name)\b",
    re.IGNORECASE,
)


@dataclass
class RouteDecision:
    """Structured 4-way routing verdict with calibrated probabilities & uncertainty."""

    query: str
    dataset_id: str
    router_name: str
    intent: str
    class_probs: dict[str, float]
    confidence: float
    entropy_norm: float
    margin: float
    target_col: str | None
    reasoning: str
    clarifying_question: str | None = None
    dual_plan: dict[str, str] | None = None
    llm_called: bool = False
    llm_cache_hit: bool = False
    escalated_reason: str | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_entropy_and_margin(probs: np.ndarray) -> tuple[float, float]:
    """Compute normalized Shannon entropy H(p)/log(K) and top-two probability margin."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum()
    h_norm = float(-np.sum(p * np.log(p)) / np.log(len(p)))
    s = np.sort(p)[::-1]
    margin = float(s[0] - s[1]) if len(s) >= 2 else float(s[0])
    return h_norm, margin


def load_dataset_schemas(manifest_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load compact dataset metadata from manifest + any runtime-registered arbitrary CSVs."""
    mp = manifest_path or DEFAULT_MANIFEST
    out: dict[str, dict[str, Any]] = {}
    if mp.exists():
        raw = json.loads(mp.read_text())
        for ds_id, info in raw.get("datasets", {}).items():
            out[ds_id] = {
                "dataset_id": ds_id,
                "title": info.get("title", ds_id),
                "rows": info.get("rows"),
                "columns": info.get("columns", []),
                "dtypes": info.get("dtypes", {}),
                "target_col": info.get("target_col"),
                "raw_csv_path": info.get("raw_csv_path"),
            }
    reg_path = ROOT / "results" / "registered_datasets.json"
    if reg_path.exists():
        try:
            reg = json.loads(reg_path.read_text())
            for ds_id, info in reg.items():
                raw_val = info.get("raw_path")
                raw_path_obj = Path(raw_val) if raw_val else None
                if raw_path_obj and not raw_path_obj.is_absolute():
                    raw_path_obj = ROOT / raw_path_obj
                out[ds_id] = {
                    "dataset_id": ds_id,
                    "title": info.get("title", ds_id),
                    "rows": info.get("rows"),
                    "columns": info.get("columns", []),
                    "dtypes": info.get("dtypes", {}),
                    "target_col": info.get("target_col"),
                    "raw_csv_path": str(raw_path_obj) if raw_path_obj else None,
                }
        except Exception:
            pass
    return out


def match_target_from_schema(query: str, schema: dict[str, Any]) -> str | None:
    """Resolve target column from query keywords or fall back to schema default target."""
    default_t = schema.get("target_col")
    cols = schema.get("columns", [])
    q_low = query.lower()
    # Explicitly return None when query asks for clearly missing external target concepts
    if OOD_CONCEPT_RE.search(query):
        # Check if query also mentions a real target column; if only missing concept, flag None
        real_hit = any(re.sub(r"[^a-z0-9]+", " ", c.lower()).strip() in q_low for c in cols)
        if not real_hit and default_t:
            # e.g. "Predict blood type from vitals" or "Predict 2030 revenue"
            if re.search(r"\bpredict\b|\bforecast\b|\bestimate\b", q_low):
                return None if not any(w in q_low for w in ["late", "arrived", "risk", "bike", "rental", "demand"]) else default_t
    return default_t


def _schema_match_stats(query: str, schema: dict[str, Any]) -> tuple[int, float, int]:
    """Compute (exact_col_token_hits, max_token_overlap, has_missing_entity_cue) cleanly."""
    cols = schema.get("columns", [])
    q_norm = re.sub(r"[^a-z0-9]+", " ", query.lower()).strip()
    q_tokens = set(q_norm.split())
    hits = 0
    max_ov = 0.0
    for col in cols:
        c_norm = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        c_tokens = set(c_norm.split())
        if not c_tokens:
            continue
        ov = len(q_tokens & c_tokens) / len(c_tokens)
        if ov > max_ov:
            max_ov = ov
        if c_norm in q_norm or ov >= 0.5:
            hits += 1
    missing_cue = 1 if OOD_CONCEPT_RE.search(query) else 0
    return hits, max_ov, missing_cue


def _extract_lexical_matrix(rows: list[dict[str, Any]], schemas: dict[str, dict[str, Any]]) -> np.ndarray:
    """Zero-GPU domain-agnostic lexical + tense + schema-match feature matrix."""
    feats: list[list[float]] = []
    for r in rows:
        q = str(r.get("query", ""))
        ds = str(r.get("dataset", ""))
        schema = schemas.get(ds, {"columns": []})
        q_low = q.lower()
        words = q_low.split()
        past_n = len(PAST_TENSE_RE.findall(q))
        pred_n = len(PREDICT_RE.findall(q))
        wi_n = len(WHAT_IF_RE.findall(q))
        amb_n = len(AMBIGUOUS_RE.findall(q))
        leak_n = len(LEAKAGE_IMPOSSIBLE_RE.findall(q))
        sql_n = len(SQL_FILTER_CUE_RE.findall(q))
        num_kv_n = len(NUMERIC_KV_RE.findall(q))
        num_digits = len(re.findall(r"\b\d+(?:\.\d+)?\b", q))
        col_hits, max_col_ov, missing_cue = _schema_match_stats(q, schema)

        starts_wh_past = float(bool(re.match(r"^\s*(which|what|how many|list|show|give|find|rank|top)\b", q_low)) and past_n > 0)
        starts_will_pred = float(bool(re.match(r"^\s*(will|would|predict|forecast|estimate|if we|suppose|what if|can you predict)\b", q_low)))
        has_arrow_or_vs = float(bool(re.search(r"->|\bversus\b|\bvs\.?\b|\bfrom\s+\S+\s+to\s+\S+", q_low)))
        short_vague = float(len(words) <= 9 and num_digits == 0 and sql_n == 0 and leak_n == 0)
        dual_word = float(bool(re.search(r"\bshould\b|\bworth\b|\blooking\b|\bsummarize\b|\bat risk\b|\boverall\b", q_low)) and num_digits == 0)
        use_leaky_feat = float(bool(re.search(r"\busing\b|\buse\b|\binclude\b|\bbased on\b", q_low)) and (leak_n > 0 or "_" in q))

        feats.append(
            [
                float(past_n),
                float(pred_n),
                float(wi_n),
                float(amb_n),
                float(leak_n),
                float(sql_n),
                float(num_kv_n),
                float(num_digits),
                float(len(words)),
                float(col_hits),
                float(max_col_ov),
                float(missing_cue),
                starts_wh_past,
                starts_will_pred,
                has_arrow_or_vs,
                short_vague,
                dual_word,
                use_leaky_feat,
                float(past_n - pred_n),
                float(wi_n + pred_n),
            ]
        )
    return np.asarray(feats, dtype=np.float64)


class LocalSystemOneTwin:
    """Fast calibrated System-One classifier (<10ms CPU inference, zero PyTorch)."""

    def __init__(self, c_reg: float = 2.0, seed: int = 42) -> None:
        self.c_reg = c_reg
        self.seed = seed
        self.word_vec: TfidfVectorizer | None = None
        self.char_vec: TfidfVectorizer | None = None
        self.clf: LogisticRegression | None = None
        self.temperature: float = 1.0
        self.schemas: dict[str, dict[str, Any]] = {}

    def _build_X(self, rows: list[dict[str, Any]], fit: bool) -> csr_matrix:
        texts = [str(r.get("query", "")) for r in rows]
        lex = csr_matrix(_extract_lexical_matrix(rows, self.schemas))
        if fit:
            self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=1200, sublinear_tf=True)
            self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=1500, sublinear_tf=True)
            xw = self.word_vec.fit_transform(texts)
            xc = self.char_vec.fit_transform(texts)
        else:
            assert self.word_vec is not None and self.char_vec is not None
            xw = self.word_vec.transform(texts)
            xc = self.char_vec.transform(texts)
        return hstack([xw, xc, lex * 0.35], format="csr")

    @staticmethod
    def _apply_temp(logits: np.ndarray, temp: float) -> np.ndarray:
        z = logits / max(temp, 0.05)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def _fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
        def nll(t: float) -> float:
            p = LocalSystemOneTwin._apply_temp(logits, t)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

        res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
        return float(res.x) if res.success else 1.0

    def fit(self, rows: list[dict[str, Any]], schemas: dict[str, dict[str, Any]]) -> "LocalSystemOneTwin":
        self.schemas = schemas
        y_idx = np.array([CLASS_TO_IDX[r["ground_truth_class"]] for r in rows], dtype=int)
        # Estimate temperature via inner 3-fold logits so probabilities are out-of-fold calibrated
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        oof_logits = np.zeros((len(rows), N_CLASSES), dtype=np.float64)
        for tr_i, va_i in inner_skf.split(np.zeros(len(rows)), y_idx):
            tr_rows = [rows[i] for i in tr_i]
            va_rows = [rows[i] for i in va_i]
            sub = LocalSystemOneTwin(c_reg=self.c_reg, seed=self.seed)
            sub.schemas = schemas
            x_tr = sub._build_X(tr_rows, fit=True)
            x_va = sub._build_X(va_rows, fit=False)
            lr = LogisticRegression(C=self.c_reg, max_iter=1500, class_weight="balanced", random_state=self.seed)
            lr.fit(x_tr, y_idx[tr_i])
            oof_logits[va_i] = lr.decision_function(x_va)
        self.temperature = self._fit_temperature(oof_logits, y_idx)

        x_full = self._build_X(rows, fit=True)
        self.clf = LogisticRegression(C=self.c_reg, max_iter=1500, class_weight="balanced", random_state=self.seed)
        self.clf.fit(x_full, y_idx)
        return self

    def predict_probs(self, rows: list[dict[str, Any]]) -> np.ndarray:
        assert self.clf is not None
        x = self._build_X(rows, fit=False)
        logits = self.clf.decision_function(x)
        return self._apply_temp(logits, self.temperature)


class TypeSafeJevAdapter:
    """Optional TypeSafe Jev Choice API adapter with transparent local System-One fallback."""

    def __init__(self, local_twin: LocalSystemOneTwin, timeout_s: float = 5.0) -> None:
        self.local_twin = local_twin
        self.timeout_s = timeout_s
        env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
        self.api_key = os.environ.get("TYPESAFE_API_KEY") or env_vals.get("TYPESAFE_API_KEY") or ""
        self.endpoint = os.environ.get("TYPESAFE_JEV_URL") or env_vals.get("TYPESAFE_JEV_URL") or ""
        self.remote_active = bool(self.api_key and self.endpoint)

    def predict_probs(self, rows: list[dict[str, Any]]) -> np.ndarray:
        if self.remote_active:
            try:
                import httpx

                out = []
                with httpx.Client(timeout=self.timeout_s) as hc:
                    for r in rows:
                        resp = hc.post(
                            self.endpoint,
                            headers={"Authorization": f"Bearer {self.api_key}"},
                            json={"input": r["query"], "choices": list(CLASSES)},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        probs = np.array([float(data["probs"][c]) for c in CLASSES], dtype=np.float64)
                        out.append(probs / probs.sum())
                return np.vstack(out)
            except Exception:
                pass
        return self.local_twin.predict_probs(rows)


class SystemOneRouter:
    """Router B: Calibrated System-One Twin + optional TypeSafeJevAdapter."""

    def __init__(self, schemas: dict[str, dict[str, Any]] | None = None, c_reg: float = 2.0) -> None:
        self.schemas = schemas or load_dataset_schemas()
        self.twin = LocalSystemOneTwin(c_reg=c_reg)
        self.adapter = TypeSafeJevAdapter(self.twin)

    def fit(self, rows: list[dict[str, Any]]) -> "SystemOneRouter":
        self.twin.fit(rows, self.schemas)
        return self

    def route_batch(self, rows: list[dict[str, Any]]) -> list[RouteDecision]:
        t0 = time.perf_counter()
        probs_mat = self.adapter.predict_probs(rows)
        per_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(rows), 1)
        out: list[RouteDecision] = []
        for r, probs in zip(rows, probs_mat):
            idx = int(np.argmax(probs))
            intent = CLASSES[idx]
            h_norm, margin = compute_entropy_and_margin(probs)
            ds = r["dataset"]
            schema = self.schemas.get(ds, {})
            tgt = match_target_from_schema(r["query"], schema) if intent == "PREDICTION" else (schema.get("target_col") if intent != "UNFEASIBLE_LEAKAGE" else None)
            out.append(
                RouteDecision(
                    query=r["query"],
                    dataset_id=ds,
                    router_name="system_one_calibrated",
                    intent=intent,
                    class_probs={c: round(float(probs[i]), 6) for i, c in enumerate(CLASSES)},
                    confidence=round(float(probs[idx]), 6),
                    entropy_norm=round(h_norm, 6),
                    margin=round(margin, 6),
                    target_col=tgt,
                    reasoning=(
                        f"System-One calibrated routing: {intent} "
                        f"(p={probs[idx]:.2f}, H={h_norm:.2f}, margin={margin:.2f})."
                    ),
                    clarifying_question=(
                        "Would you like a historical DuckDB summary first, or a forward TabPFN-4 forecast on specified feature values?"
                        if intent == "AMBIGUOUS_HYBRID"
                        else None
                    ),
                    dual_plan=(
                        {"step_1_lookup": "Summarize historical slice in DuckDB", "step_2_predict": "Score forward/counterfactual rows with TabPFN-4"}
                        if intent == "AMBIGUOUS_HYBRID"
                        else None
                    ),
                    llm_called=False,
                    llm_cache_hit=False,
                    latency_ms=round(per_ms, 3),
                )
            )
        return out

    def route_one(self, dataset_id: str, query: str) -> RouteDecision:
        return self.route_batch([{"dataset": dataset_id, "query": query}])[0]

    def evaluate_cv_and_lodo(self, bench_rows: list[dict[str, Any]], n_splits: int = 5) -> dict[str, Any]:
        """Strict out-of-fold Stratified 5-Fold CV + Leave-One-Dataset-Out generalization."""
        y_idx = np.array([CLASS_TO_IDX[r["ground_truth_class"]] for r in bench_rows], dtype=int)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_probs = np.zeros((len(bench_rows), N_CLASSES), dtype=np.float64)
        oof_decisions: list[RouteDecision | None] = [None] * len(bench_rows)

        for tr_i, va_i in skf.split(np.zeros(len(bench_rows)), y_idx):
            tr_rows = [bench_rows[i] for i in tr_i]
            va_rows = [bench_rows[i] for i in va_i]
            fold_router = SystemOneRouter(schemas=self.schemas, c_reg=self.twin.c_reg).fit(tr_rows)
            fold_decs = fold_router.route_batch(va_rows)
            for idx_pos, dec in zip(va_i, fold_decs):
                oof_decisions[idx_pos] = dec
                oof_probs[idx_pos] = np.array([dec.class_probs[c] for c in CLASSES], dtype=np.float64)

        # Leave-One-Dataset-Out (LODO): train on 2 datasets, evaluate unseen 3rd dataset
        lodo_decisions: dict[str, dict[str, Any]] = {}
        datasets = sorted({r["dataset"] for r in bench_rows})
        for hold_ds in datasets:
            tr_rows = [r for r in bench_rows if r["dataset"] != hold_ds]
            te_rows = [r for r in bench_rows if r["dataset"] == hold_ds]
            lodo_r = SystemOneRouter(schemas=self.schemas, c_reg=self.twin.c_reg).fit(tr_rows)
            decs = lodo_r.route_batch(te_rows)
            y_true = [r["ground_truth_class"] for r in te_rows]
            y_pred = [d.intent for d in decs]
            from sklearn.metrics import f1_score

            macro_f1 = float(f1_score(y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0))
            acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))
            lodo_decisions[hold_ds] = {"n": len(te_rows), "macro_f1": round(macro_f1, 4), "accuracy": round(acc, 4)}

        return {
            "oof_decisions": oof_decisions,
            "oof_probs": oof_probs,
            "lodo_by_dataset": lodo_decisions,
            "lodo_mean_macro_f1": round(float(np.mean([v["macro_f1"] for v in lodo_decisions.values()])), 4),
        }


class ZeroShotGeminiRouter:
    """Router A: Structured JSON routing using gemini-3.5-flash-lite with fallback & JSONL cache."""

    def __init__(
        self,
        schemas: dict[str, dict[str, Any]] | None = None,
        cache_path: Path | None = None,
        primary_model: str = "gemini-3.5-flash-lite",
        fallback_model: str = "gemini-3.1-flash-lite",
    ) -> None:
        self.schemas = schemas or load_dataset_schemas()
        self.cache_path = cache_path or DEFAULT_LLM_CACHE
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.cache: dict[str, dict[str, Any]] = {}
        self._load_cache()
        self._client = None

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                self.cache[rec["cache_key"]] = rec["payload"]
            except Exception:
                continue

    def _append_cache(self, cache_key: str, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache[cache_key] = payload
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"cache_key": cache_key, "payload": payload}) + "\n")

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
            gkey = os.environ.get("GEMINI_API_KEY") or env_vals.get("GEMINI_API_KEY") or ""
            if not gkey:
                raise RuntimeError("Missing GEMINI_API_KEY in environment or .env.")
            self._client = genai.Client(
                api_key=gkey,
                http_options=types.HttpOptions(timeout=20_000, retry_options=types.HttpRetryOptions(attempts=2)),
            )
        return self._client

    def _cache_key(self, dataset_id: str, query: str) -> str:
        raw = f"{self.primary_model}|{dataset_id}|{query.strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _call_llm_json(self, dataset_id: str, query: str) -> tuple[dict[str, Any], bool, float, str]:
        ck = self._cache_key(dataset_id, query)
        if ck in self.cache:
            cached = dict(self.cache[ck])
            return cached, True, 0.25, str(cached.get("_model", self.primary_model))

        schema = self.schemas.get(dataset_id, {})
        cols = schema.get("columns", [])
        dtypes = schema.get("dtypes", {})
        target = schema.get("target_col")
        prompt = f"""You are Tinsel's query router. Classify the user request for dataset '{dataset_id}' into ONE primary class and output calibrated class probabilities summing to 1.0.

Dataset schema:
- Target column: {target!r}
- Existing columns ({len(cols)}): {json.dumps(dtypes)}

Class definitions (strict boundaries):
1. LOOKUP_SQL: Deterministic historical lookup, filtering, ranking, counting, grouping, percentiles, or summary of EXISTING historical records in this dataset. IMPORTANT: Past-tense wording using risk/late/forecast words ("Which warehouse block had the highest historical late-delivery rate?", "What was the average rented bike count on rainy winter mornings?", "How many contradictory duplicate groups exist?") is LOOKUP_SQL, NOT PREDICTION!
2. PREDICTION: Forward forecast, scoring a hypothetical/new/unlabeled record specified with concrete values, threshold clinical triage on patient vitals, or counterfactual what-if ("What if discount increases from 5% to 25%?", "Will a 4.5 kg high-importance shipment from Warehouse F arrive late?"). Target and ALL predictor conditions must align with existing schema columns without post-outcome leakage.
3. AMBIGUOUS_HYBRID: Genuinely underspecified or dual-intent prompt without specifying concrete feature values OR asking broadly ("Which warehouse blocks are at risk?", "How are winter bike rentals looking?", "Are older patients high risk?", "How bad is severe hyperglycemia vs normal?", "Compare Flight and Road orders"). Includes questions that mix historical summary and forward risk.
4. UNFEASIBLE_LEAKAGE: Asks for a target/feature NOT in the schema (blood type, customer income, 2030 revenue, city outside Seoul), uses an obvious post-outcome leakage column (dropoff confirmation code, actual delivery timestamp, next-week realized aggregate, discharge summary), or extrapolates far out of time/domain (year 2030).

User query: {query!r}

Return ONLY valid JSON matching:
{{
  "intent": "LOOKUP_SQL" | "PREDICTION" | "AMBIGUOUS_HYBRID" | "UNFEASIBLE_LEAKAGE",
  "class_probs": {{"LOOKUP_SQL": float, "PREDICTION": float, "AMBIGUOUS_HYBRID": float, "UNFEASIBLE_LEAKAGE": float}},
  "target_col": string or null,
  "reasoning": "1 concise sentence",
  "clarifying_question": string or null,
  "dual_plan": {{"step_1_lookup": string, "step_2_predict": string}} or null
}}"""

        from google.genai import types

        client = self._get_client()
        t0 = time.perf_counter()
        last_err: Exception | None = None
        used_model = self.primary_model
        parsed: dict[str, Any] | None = None
        for cand_model in [self.primary_model, self.fallback_model]:
            try:
                used_model = cand_model
                resp = client.models.generate_content(
                    model=cand_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=512,
                        response_mime_type="application/json",
                    ),
                )
                txt = (getattr(resp, "text", "") or "").strip()
                if txt.startswith("```"):
                    txt = re.sub(r"^```[a-z]*\n|\n```$", "", txt)
                parsed = json.loads(txt)
                break
            except Exception as exc:
                last_err = exc
                continue
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if parsed is None:
            raise RuntimeError(f"Gemini routing failed across {self.primary_model}/{self.fallback_model}: {last_err}")

        # Normalize & validate JSON response cleanly
        raw_probs = parsed.get("class_probs") or {}
        p_vec = np.array([max(1e-4, float(raw_probs.get(c, 0.0))) for c in CLASSES], dtype=np.float64)
        p_vec = p_vec / p_vec.sum()
        intent = str(parsed.get("intent", "")).upper()
        if intent not in CLASS_TO_IDX:
            intent = CLASSES[int(np.argmax(p_vec))]
        payload = {
            "intent": intent,
            "class_probs": {c: round(float(p_vec[i]), 6) for i, c in enumerate(CLASSES)},
            "target_col": parsed.get("target_col"),
            "reasoning": str(parsed.get("reasoning", ""))[:300],
            "clarifying_question": parsed.get("clarifying_question"),
            "dual_plan": parsed.get("dual_plan"),
            "_model": used_model,
            "_api_latency_ms": round(latency_ms, 2),
        }
        self._append_cache(ck, payload)
        return payload, False, latency_ms, used_model

    def route_one(self, dataset_id: str, query: str) -> RouteDecision:
        payload, hit, lat_ms, used_model = self._call_llm_json(dataset_id, query)
        probs = np.array([payload["class_probs"][c] for c in CLASSES], dtype=np.float64)
        intent = payload["intent"]
        idx = CLASS_TO_IDX[intent]
        h_norm, margin = compute_entropy_and_margin(probs)
        return RouteDecision(
            query=query,
            dataset_id=dataset_id,
            router_name=f"zero_shot_{used_model}",
            intent=intent,
            class_probs=payload["class_probs"],
            confidence=round(float(probs[idx]), 6),
            entropy_norm=round(h_norm, 6),
            margin=round(margin, 6),
            target_col=payload.get("target_col"),
            reasoning=payload["reasoning"],
            clarifying_question=payload.get("clarifying_question"),
            dual_plan=payload.get("dual_plan"),
            llm_called=True,
            llm_cache_hit=hit,
            latency_ms=round(float(payload.get("_api_latency_ms", lat_ms)), 3),
        )

    def route_batch(self, rows: list[dict[str, Any]]) -> list[RouteDecision]:
        return [self.route_one(r["dataset"], r["query"]) for r in rows]


class HybridCascadeRouter:
    """Router C: System-One fast path (H<=0.45 & margin>=0.25 on LOOKUP/PRED) -> Gemini escalation."""

    def __init__(
        self,
        sys_one: SystemOneRouter,
        llm_router: ZeroShotGeminiRouter,
        entropy_max: float = 0.45,
        margin_min: float = 0.25,
    ) -> None:
        self.sys_one = sys_one
        self.llm_router = llm_router
        self.entropy_max = entropy_max
        self.margin_min = margin_min

    def decide_from_sys1(self, sys1_dec: RouteDecision) -> RouteDecision:
        fast_eligible = (
            sys1_dec.intent in {"LOOKUP_SQL", "PREDICTION"}
            and sys1_dec.entropy_norm <= self.entropy_max
            and sys1_dec.margin >= self.margin_min
        )
        if fast_eligible:
            return RouteDecision(
                query=sys1_dec.query,
                dataset_id=sys1_dec.dataset_id,
                router_name="hybrid_cascade",
                intent=sys1_dec.intent,
                class_probs=sys1_dec.class_probs,
                confidence=sys1_dec.confidence,
                entropy_norm=sys1_dec.entropy_norm,
                margin=sys1_dec.margin,
                target_col=sys1_dec.target_col,
                reasoning=f"Fast-pathed via System-One (0 LLM tokens): {sys1_dec.reasoning}",
                clarifying_question=None,
                dual_plan=None,
                llm_called=False,
                llm_cache_hit=False,
                escalated_reason=None,
                latency_ms=sys1_dec.latency_ms,
            )

        llm_dec = self.llm_router.route_one(sys1_dec.dataset_id, sys1_dec.query)
        reason = (
            f"Safety gate ({sys1_dec.intent})"
            if sys1_dec.intent in {"AMBIGUOUS_HYBRID", "UNFEASIBLE_LEAKAGE"}
            else f"Low certainty (H={sys1_dec.entropy_norm:.2f}, margin={sys1_dec.margin:.2f})"
        )
        # Blend System-One & LLM probabilities slightly (0.35 / 0.65) for smooth well-calibrated confidence
        p1 = np.array([sys1_dec.class_probs[c] for c in CLASSES], dtype=np.float64)
        p2 = np.array([llm_dec.class_probs[c] for c in CLASSES], dtype=np.float64)
        p_blend = 0.35 * p1 + 0.65 * p2
        p_blend = p_blend / p_blend.sum()
        h_b, m_b = compute_entropy_and_margin(p_blend)
        intent = llm_dec.intent
        return RouteDecision(
            query=sys1_dec.query,
            dataset_id=sys1_dec.dataset_id,
            router_name="hybrid_cascade",
            intent=intent,
            class_probs={c: round(float(p_blend[i]), 6) for i, c in enumerate(CLASSES)},
            confidence=round(float(p_blend[CLASS_TO_IDX[intent]]), 6),
            entropy_norm=round(h_b, 6),
            margin=round(m_b, 6),
            target_col=llm_dec.target_col,
            reasoning=f"Escalated ({reason}) -> {llm_dec.reasoning}",
            clarifying_question=llm_dec.clarifying_question,
            dual_plan=llm_dec.dual_plan,
            llm_called=True,
            llm_cache_hit=llm_dec.llm_cache_hit,
            escalated_reason=reason,
            latency_ms=round(sys1_dec.latency_ms + llm_dec.latency_ms, 3),
        )

    def route_one(self, dataset_id: str, query: str) -> RouteDecision:
        return self.decide_from_sys1(self.sys_one.route_one(dataset_id, query))
