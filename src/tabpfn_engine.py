"""KV-Cached TabPFN-4 Engine for Tinsel (Door 10 Agent).

Provides:
  - Token-metered fitting & persistence (v4_default, fit_with_cache where supported)
  - Hard 1,000,000-token Phase 1 circuit breaker
  - Maternal Health label_reliability-weighted comparison on clean hash-grouped splits
  - Seoul Bike causal Split-CQR (q10, q50, q90) 80% prediction intervals
  - Zero-GPU OOD / extrapolation guard (support bounds, LedoitWolf Mahalanobis, IsolationForest)
  - 1-Call batched leave-one-out feature attribution & cached What-If counterfactuals
  - Persistent disk cache (results/tabpfn_cache/) so replay UI & tests spend 0 extra tokens
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "results" / "tabpfn_cache"
PREDS_DIR = CACHE_DIR / "preds"
OPS_CACHE_PATH = CACHE_DIR / "ops_cache.jsonl"
OOD_STATS_PATH = CACHE_DIR / "ood_stats.json"
TOKEN_LEDGER_PATH = CACHE_DIR / "token_ledger.jsonl"
REGISTERED_DATASETS_PATH = ROOT / "results" / "registered_datasets.json"

DEFAULT_PHASE1_BREAKER = 1_000_000

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "ecommerce_shipping": {
        "task": "binary",
        "target_col": "ArrivedLate",
        "positive_label": "Yes",
        "train_path": ROOT / "data/processed/ecommerce_shipping/train.csv",
        "calib_path": ROOT / "data/processed/ecommerce_shipping/calib.csv",
        "test_path": ROOT / "data/processed/ecommerce_shipping/test.csv",
        "categorical_cols": ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"],
    },
    "maternal_health": {
        "task": "multiclass",
        "target_col": "RiskLevel",
        "positive_label": "high risk",
        "train_path": ROOT / "data/processed/maternal_health/clean_group_splits/train.csv",
        "calib_path": ROOT / "data/processed/maternal_health/clean_group_splits/calib.csv",
        "test_path": ROOT / "data/processed/maternal_health/clean_group_splits/test.csv",
        "categorical_cols": [],
    },
    "seoul_bike": {
        "task": "regression",
        "target_col": "Rented Bike Count",
        "train_path": ROOT / "data/processed/seoul_bike/train.csv",
        "calib_path": ROOT / "data/processed/seoul_bike/calib.csv",
        "test_path": ROOT / "data/processed/seoul_bike/test.csv",
        "categorical_cols": ["Seasons", "Holiday", "Functioning Day"],
    },
}


def _rel_to_root(path: Path) -> str:
    """Return a repo-relative path string when path lives inside ROOT for portable JSON manifests."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _resolve_from_root(path_str: str) -> Path:
    """Resolve either an absolute path or a repo-relative path against ROOT."""
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT / p)


def load_registered_datasets() -> dict[str, dict[str, Any]]:
    """Sync any runtime-registered arbitrary CSVs from results/registered_datasets.json into DATASET_SPECS."""
    if not REGISTERED_DATASETS_PATH.exists():
        return {}
    try:
        reg = json.loads(REGISTERED_DATASETS_PATH.read_text())
    except Exception:
        return {}
    for ds_id, entry in reg.items():
        raw_p = _resolve_from_root(entry["raw_path"])
        if not raw_p.exists() and ds_id == "workshop_inventory":
            raw_p = ROOT / "data" / "demo" / "workshop_inventory.csv"
        DATASET_SPECS[ds_id] = {
            "task": entry["task"],
            "target_col": entry["target_col"],
            "positive_label": entry.get("positive_label"),
            "raw_path": raw_p,
            "train_path": _resolve_from_root(entry["train_path"]),
            "calib_path": _resolve_from_root(entry["calib_path"]),
            "test_path": _resolve_from_root(entry["test_path"]),
            "categorical_cols": entry.get("categorical_cols", []),
        }
    return reg


def get_dataset_spec(dataset_id: str) -> dict[str, Any]:
    if dataset_id not in DATASET_SPECS:
        load_registered_datasets()
    if dataset_id not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset_id '{dataset_id}'. Available: {sorted(DATASET_SPECS.keys())}")
    return DATASET_SPECS[dataset_id]


def register_dataset_runtime(
    dataset_id: str,
    source: str | Path | pd.DataFrame,
    target_col: str | None = None,
    query: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Register any arbitrary CSV/DataFrame for guarded DuckDB + TabPFN-4 MCP inference."""
    from sklearn.model_selection import train_test_split
    from src.firewall import inspect_and_guard

    if isinstance(source, pd.DataFrame):
        df = source.copy()
        raw_path = ROOT / "data" / "demo" / f"uploaded_{dataset_id}.csv"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw_path, index=False)
    else:
        src_p = Path(source).expanduser().resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"CSV file not found: {src_p}")
        df = pd.read_csv(src_p)
        raw_path = src_p

    # If target_col not supplied, infer cleanly via firewall query match or last column fallback
    fw = inspect_and_guard(df, target_col=target_col, query=query)
    if fw.target_col is None and target_col is None and len(df.columns) >= 2:
        fw = inspect_and_guard(df, target_col=str(df.columns[-1]), query=query)
    if fw.status == "BLOCK" or fw.target_col is None or not fw.usable_features:
        raise ValueError(f"Firewall blocked dataset '{dataset_id}': {fw.warnings}")

    tcol = fw.target_col
    usable_feats = list(fw.usable_features)
    y_ser = df[tcol]
    labeled = df.loc[y_ser.notna(), usable_feats + [tcol]].reset_index(drop=True)

    task = fw.task_type or "regression"
    strat = labeled[tcol] if task in {"binary", "multiclass"} and int(labeled[tcol].value_counts().min()) >= 3 else None
    if task == "temporal_regression":
        n = len(labeled)
        i1, i2 = int(0.6 * n), int(0.8 * n)
        tr_df, cal_df, te_df = labeled.iloc[:i1].copy(), labeled.iloc[i1:i2].copy(), labeled.iloc[i2:].copy()
    else:
        tr_df, rest_df = train_test_split(labeled, test_size=0.40, random_state=seed, stratify=strat)
        strat_r = rest_df[tcol] if task in {"binary", "multiclass"} and int(rest_df[tcol].value_counts().min()) >= 2 else None
        cal_df, te_df = train_test_split(rest_df, test_size=0.50, random_state=seed, stratify=strat_r)

    split_dir = ROOT / "data" / "processed" / "registered" / dataset_id
    split_dir.mkdir(parents=True, exist_ok=True)
    tr_p, cal_p, te_p = split_dir / "train.csv", split_dir / "calib.csv", split_dir / "test.csv"
    tr_df.to_csv(tr_p, index=False)
    cal_df.to_csv(cal_p, index=False)
    te_df.to_csv(te_p, index=False)

    cat_cols = [
        c
        for c in usable_feats
        if (pd.api.types.is_object_dtype(labeled[c]) or pd.api.types.is_string_dtype(labeled[c]))
        and c != fw.candidate_time_col
    ]
    pos_label = None
    if task == "binary":
        vals = [str(v) for v in labeled[tcol].unique()]
        for cand in ["Yes", "yes", "True", "true", "1"]:
            if cand in vals:
                pos_label = cand
                break
        if pos_label is None:
            pos_label = str(labeled[tcol].value_counts().index[-1])
    elif task == "multiclass":
        pos_label = str(labeled[tcol].value_counts().index[-1])

    entry = {
        "dataset_id": dataset_id,
        "title": dataset_id.replace("_", " ").title(),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "target_col": tcol,
        "task": task,
        "positive_label": pos_label,
        "usable_features": usable_feats,
        "categorical_cols": cat_cols,
        "raw_path": _rel_to_root(raw_path),
        "train_path": _rel_to_root(tr_p),
        "calib_path": _rel_to_root(cal_p),
        "test_path": _rel_to_root(te_p),
        "firewall_status": fw.status,
        "firewall_warnings": fw.warnings,
    }
    reg = load_registered_datasets()
    reg[dataset_id] = entry
    REGISTERED_DATASETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTERED_DATASETS_PATH.write_text(json.dumps(reg, indent=2) + "\n")
    load_registered_datasets()
    return entry


def ensure_tabpfn_auth() -> str:
    """Load TABPFN_TOKEN from env or .env and initialize tabpfn_client (never prints token)."""
    import tabpfn_client

    env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
    tok = os.environ.get("TABPFN_TOKEN") or env_vals.get("TABPFN_TOKEN") or ""
    if not tok:
        raise RuntimeError("Missing TABPFN_TOKEN in environment or .env.")
    tabpfn_client.set_access_token(tok)
    return tok


def parse_credits_used(usage_obj: Any = None) -> int:
    """Parse exact integer used credits from tabpfn_client.get_api_usage() output."""
    if usage_obj is None:
        import tabpfn_client

        usage_obj = tabpfn_client.get_api_usage()
    s = str(usage_obj)
    m = re.search(r"used\s+(\d+)\s+of\s+the\s+allowed\s+limit\s+of\s+(\d+)", s, re.IGNORECASE)
    if not m:
        raise ValueError(f"Could not parse usage credits from: {s}")
    return int(m.group(1))


def get_api_usage_summary() -> dict[str, Any]:
    """Return structured TabPFN quota telemetry cleanly."""
    import tabpfn_client

    ensure_tabpfn_auth()
    s = str(tabpfn_client.get_api_usage())
    m = re.search(r"used\s+(\d+)\s+of\s+the\s+allowed\s+limit\s+of\s+(\d+).*?reset\s+at\s+(.+?)\.?$", s, re.IGNORECASE)
    if m:
        used, limit, reset_at = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        return {"used": used, "limit": limit, "remaining": limit - used, "reset_at": reset_at, "raw": s}
    return {"raw": s}


def _featurize_for_model(dataset_id: str, df_feats: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Convert raw DataFrame features cleanly for TabPFN (deterministic row-level Date encoding)."""
    spec = get_dataset_spec(dataset_id)
    out = df_feats.copy()
    if dataset_id == "seoul_bike" and "Date" in out.columns:
        dt = pd.to_datetime(out["Date"], format="mixed", dayfirst=True, errors="coerce")
        epoch_day = (dt - pd.Timestamp("2017-12-01")).dt.total_seconds() / 86400.0
        doy = dt.dt.dayofyear.fillna(0).astype(float)
        dow = dt.dt.dayofweek.fillna(0).astype(float)
        out = out.drop(columns=["Date"])
        out.insert(0, "Date_epoch_day", epoch_day.fillna(0.0).astype(float))
        out.insert(1, "Date_day_of_year", doy)
        out.insert(2, "Date_day_of_week", dow)
    cat_cols = set(spec.get("categorical_cols", []))
    cat_idx = [i for i, col in enumerate(out.columns) if col in cat_cols]
    return out, cat_idx


class TabPFNEngine:
    """Metered, cached KV-cache TabPFN-4 inference, attribution, OOD, & What-If engine."""

    def __init__(self, phase1_breaker_tokens: int = DEFAULT_PHASE1_BREAKER) -> None:
        self.breaker = int(phase1_breaker_tokens)
        self.baseline_used_tokens: int | None = None
        self._models: dict[str, Any] = {}
        self._ood_cache: dict[str, dict[str, Any]] = {}
        self._runtime_ood: dict[str, dict[str, Any]] = {}
        self._ops_cache: dict[str, dict[str, Any]] = {}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        PREDS_DIR.mkdir(parents=True, exist_ok=True)
        load_registered_datasets()
        self._load_caches()

    def _load_caches(self) -> None:
        if OOD_STATS_PATH.exists():
            try:
                self._ood_cache = json.loads(OOD_STATS_PATH.read_text())
            except Exception:
                self._ood_cache = {}
        if OPS_CACHE_PATH.exists():
            for line in OPS_CACHE_PATH.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._ops_cache[rec["cache_key"]] = rec["payload"]
                except Exception:
                    continue

    def _save_ood_cache(self) -> None:
        OOD_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        OOD_STATS_PATH.write_text(json.dumps(self._ood_cache, indent=2) + "\n")

    def _append_ops_cache(self, cache_key: str, payload: dict[str, Any]) -> None:
        self._ops_cache[cache_key] = payload
        with OPS_CACHE_PATH.open("a") as f:
            f.write(json.dumps({"cache_key": cache_key, "payload": payload}) + "\n")

    def _log_ledger(self, event: str, dataset_id: str, before_tok: int, after_tok: int, latency_s: float, meta: dict[str, Any] | None = None) -> None:
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event": event,
            "dataset_id": dataset_id,
            "credits_before": before_tok,
            "credits_after": after_tok,
            "credits_delta": after_tok - before_tok,
            "latency_s": round(latency_s, 3),
            "meta": meta or {},
        }
        with TOKEN_LEDGER_PATH.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def init_breaker(self) -> int:
        ensure_tabpfn_auth()
        if self.baseline_used_tokens is None:
            self.baseline_used_tokens = parse_credits_used()
        return self.baseline_used_tokens

    def check_breaker(self, next_est_tokens: int = 0) -> None:
        if self.baseline_used_tokens is None:
            self.init_breaker()
        assert self.baseline_used_tokens is not None
        now_used = parse_credits_used()
        spent = now_used - self.baseline_used_tokens
        if spent + next_est_tokens > self.breaker:
            raise RuntimeError(
                f"TabPFN Phase 1 circuit breaker tripped: spent={spent:,} + next_est={next_est_tokens:,} > {self.breaker:,}."
            )

    def _ensure_ood_model(self, dataset_id: str) -> dict[str, Any]:
        """Fit lightweight CPU OOD guard (LedoitWolf + IsolationForest + percentiles) on train.csv."""
        if dataset_id in self._runtime_ood:
            return self._runtime_ood[dataset_id]

        spec = get_dataset_spec(dataset_id)
        tr_df = pd.read_csv(spec["train_path"])
        raw_feats = [c for c in tr_df.columns if c != spec["target_col"]]
        X_tr_raw = tr_df[raw_feats]
        X_enc, _ = _featurize_for_model(dataset_id, X_tr_raw)
        num_cols = [c for c in X_enc.columns if pd.api.types.is_numeric_dtype(X_enc[c])]
        cat_cols = [c for c in raw_feats if c not in num_cols and c != "Date"]

        baseline_row: dict[str, Any] = {}
        num_bounds: dict[str, dict[str, float]] = {}
        cat_domains: dict[str, dict[str, Any]] = {}
        for col in raw_feats:
            if pd.api.types.is_numeric_dtype(X_tr_raw[col]):
                vals = X_tr_raw[col].dropna().to_numpy(dtype=float)
                med = float(np.median(vals))
                baseline_row[col] = int(round(med)) if pd.api.types.is_integer_dtype(X_tr_raw[col]) else round(med, 6)
                num_bounds[col] = {
                    "min": float(np.min(vals)),
                    "p01": float(np.quantile(vals, 0.01)),
                    "p50": float(med),
                    "p99": float(np.quantile(vals, 0.99)),
                    "max": float(np.max(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(max(np.std(vals), 1e-6)),
                }
            else:
                mode_val = str(X_tr_raw[col].mode().iloc[0])
                baseline_row[col] = mode_val
                vc = X_tr_raw[col].astype(str).value_counts()
                cat_domains[col] = {"allowed": sorted(vc.index.tolist()), "mode": mode_val}

        Z_raw = X_enc[num_cols].to_numpy(dtype=np.float64)
        scaler = StandardScaler().fit(Z_raw)
        Z = scaler.transform(Z_raw)
        lw = LedoitWolf().fit(Z)
        prec = lw.precision_
        # Quadratic Mahalanobis distance on standardized numeric features
        mahal_tr = np.sqrt(np.einsum("ij,jk,ik->i", Z, prec, Z))
        mahal_p99 = float(np.quantile(mahal_tr, 0.99))

        iso = IsolationForest(n_estimators=100, contamination=0.02, random_state=42).fit(Z)
        iso_tr = iso.decision_function(Z)
        iso_p01 = float(np.quantile(iso_tr, 0.01))

        # Preserve already-calibrated Split-CQR q_hat if stored on disk
        prior_disk = self._ood_cache.get(dataset_id, {})
        cqr_qhat = prior_disk.get("split_cqr_qhat")

        summary = {
            "raw_features": raw_feats,
            "num_cols_model": num_cols,
            "cat_cols": cat_cols,
            "baseline_row": baseline_row,
            "num_bounds": num_bounds,
            "cat_domains": cat_domains,
            "mahal_p99": round(mahal_p99, 4),
            "iso_p01": round(iso_p01, 5),
            "split_cqr_qhat": cqr_qhat,
        }
        self._ood_cache[dataset_id] = summary
        self._save_ood_cache()

        runtime = {
            "summary": summary,
            "scaler": scaler,
            "precision": prec,
            "iso": iso,
        }
        self._runtime_ood[dataset_id] = runtime
        return runtime

    def score_ood_row(self, dataset_id: str, row_dict: dict[str, Any]) -> dict[str, Any]:
        """Score a query row for range extrapolation, unseen categories, Mahalanobis & IsolationForest OOD."""
        rt = self._ensure_ood_model(dataset_id)
        s = rt["summary"]
        raw_feats = s["raw_features"]
        full_row = dict(s["baseline_row"])
        for k, v in row_dict.items():
            if k in full_row and v is not None:
                full_row[k] = v

        range_violations: list[dict[str, Any]] = []
        ood_reasons: list[str] = []
        for col, b in s["num_bounds"].items():
            val = float(full_row[col])
            if val < b["min"] or val > b["max"]:
                range_violations.append({"feature": col, "value": val, "train_min": b["min"], "train_max": b["max"], "severity": "out_of_support"})
                ood_reasons.append(f"{col}={val} outside training support [{b['min']:.4g}, {b['max']:.4g}]")
            elif val < b["p01"] or val > b["p99"]:
                range_violations.append({"feature": col, "value": val, "p01": b["p01"], "p99": b["p99"], "severity": "tail_1pct"})
                ood_reasons.append(f"{col}={val} lies in extreme 1% tail [{b['p01']:.4g}, {b['p99']:.4g}]")

        for col, dom in s["cat_domains"].items():
            val_s = str(full_row[col])
            if val_s not in dom["allowed"]:
                range_violations.append({"feature": col, "value": val_s, "allowed": dom["allowed"], "severity": "unseen_category"})
                ood_reasons.append(f"{col}='{val_s}' unseen in training categories {dom['allowed']}")

        row_df = pd.DataFrame([full_row])[raw_feats]
        X_enc, _ = _featurize_for_model(dataset_id, row_df)
        z = rt["scaler"].transform(X_enc[s["num_cols_model"]].to_numpy(dtype=np.float64))
        d_mahal = float(np.sqrt((z @ rt["precision"] @ z.T)[0, 0]))
        iso_score = float(rt["iso"].decision_function(z)[0])

        if d_mahal > s["mahal_p99"]:
            ood_reasons.append(f"Mahalanobis distance {d_mahal:.2f} > p99 threshold {s['mahal_p99']:.2f}")
        if iso_score < s["iso_p01"]:
            ood_reasons.append(f"IsolationForest score {iso_score:.4f} < p01 threshold {s['iso_p01']:.4f}")

        return {
            "is_ood": len(ood_reasons) > 0,
            "ood_reasons": ood_reasons,
            "range_violations": range_violations,
            "mahalanobis_distance": round(d_mahal, 4),
            "mahal_p99": s["mahal_p99"],
            "isolation_score": round(iso_score, 5),
            "iso_p01": s["iso_p01"],
            "normalized_row": full_row,
        }

    def _get_or_fit_model(self, model_key: str) -> Any:
        """Load cached fitted TabPFN model pointer from disk or fit & persist once."""
        if model_key in self._models:
            return self._models[model_key]

        ensure_tabpfn_auth()
        import tabpfn_client

        model_json = CACHE_DIR / f"{model_key}_model.json"
        use_reliable = model_key == "maternal_health_reliable"
        dataset_id = "maternal_health" if use_reliable else model_key
        spec = get_dataset_spec(dataset_id)
        cls_type = tabpfn_client.TabPFNRegressor if "regression" in spec["task"] else tabpfn_client.TabPFNClassifier

        if model_json.exists():
            try:
                loaded = cls_type.load_model(model_json)
                self._models[model_key] = loaded
                return loaded
            except Exception:
                pass

        tr_df = pd.read_csv(spec["train_path"])
        raw_feats = [c for c in tr_df.columns if c != spec["target_col"]]
        X_tr_enc, cat_idx = _featurize_for_model(dataset_id, tr_df[raw_feats])
        y_tr = tr_df[spec["target_col"]]

        fit_mode = "fit_preprocessors" if use_reliable else "fit_with_cache"
        est_c = tabpfn_client.estimate_cost(X_tr_enc, X_tr_enc.head(1), model_version="v4", operation="predict").estimated_cost
        self.check_breaker(int(est_c * 2))

        model = cls_type(
            model_path="v4_default",
            n_estimators=4,
            fit_mode=fit_mode,
            categorical_features_indices=cat_idx or None,
            random_state=42,
        )
        t0 = time.perf_counter()
        b_tok = parse_credits_used()
        if use_reliable:
            joined = tr_df[raw_feats].astype(str).agg("|".join, axis=1)
            tr_hashes = [hashlib.sha256(v.encode()).hexdigest() for v in joined]
            rel_df = pd.DataFrame({"h": tr_hashes, "y": y_tr})
            grp_sz = rel_df.groupby("h")["y"].transform("count")
            pair_cnt = rel_df.groupby(["h", "y"])["y"].transform("count")
            rel = (pair_cnt / grp_sz).clip(0.1, 1.0).to_numpy(dtype=float)
            model.fit(X_tr_enc, y_tr, label_reliability=rel)
        else:
            model.fit(X_tr_enc, y_tr)
        a_tok = parse_credits_used()
        dt = time.perf_counter() - t0
        self._log_ledger(f"fit_{fit_mode}", model_key, b_tok, a_tok, dt)
        try:
            model.save_model(model_json)
        except Exception:
            pass
        self._models[model_key] = model
        return model

    def ensure_benchmark_predictions(self) -> dict[str, dict[str, Any]]:
        """Fit/evaluate & persist holdout predictions for all 3 datasets (+ Maternal reliability & Seoul Split-CQR)."""
        results: dict[str, dict[str, Any]] = {}
        self.init_breaker()

        # 1) E-Commerce Shipping binary
        ec_npz = PREDS_DIR / "ecommerce_shipping_test.npz"
        ec_spec = DATASET_SPECS["ecommerce_shipping"]
        ec_te = pd.read_csv(ec_spec["test_path"])
        raw_feats_ec = [c for c in ec_te.columns if c != ec_spec["target_col"]]
        if not ec_npz.exists():
            m_ec = self._get_or_fit_model("ecommerce_shipping")
            X_te_enc, _ = _featurize_for_model("ecommerce_shipping", ec_te[raw_feats_ec])
            self.check_breaker(25_000)
            b_tok = parse_credits_used()
            t0 = time.perf_counter()
            probs = m_ec.predict_proba(X_te_enc)
            a_tok = parse_credits_used()
            self._log_ledger("predict_test", "ecommerce_shipping", b_tok, a_tok, time.perf_counter() - t0)
            classes = np.array([str(c) for c in m_ec.classes_])
            pos_idx = int(np.where(classes == "Yes")[0][0])
            np.savez(
                ec_npz,
                y_true=ec_te[ec_spec["target_col"]].to_numpy(dtype=str),
                probs=probs,
                p_yes=probs[:, pos_idx],
                classes=classes,
            )
            # Re-save model pointer after first predict (cached KV handle populated cleanly)
            try:
                m_ec.save_model(CACHE_DIR / "ecommerce_shipping_model.json")
            except Exception:
                pass
        d_ec = np.load(ec_npz, allow_pickle=True)
        results["ecommerce_shipping"] = {
            "n_test": int(len(d_ec["y_true"])),
            "classes": d_ec["classes"].tolist(),
            "npz_path": str(ec_npz.relative_to(ROOT)),
        }

        # 2A) Maternal Health clean group split (Standard v4_default)
        # 2B) Maternal Health clean group split (label_reliability v4_default)
        mat_spec = DATASET_SPECS["maternal_health"]
        mat_te = pd.read_csv(mat_spec["test_path"])
        raw_feats_mat = [c for c in mat_te.columns if c != mat_spec["target_col"]]
        for key in ["maternal_health", "maternal_health_reliable"]:
            npz_p = PREDS_DIR / f"{key}_test.npz"
            if not npz_p.exists():
                m_mat = self._get_or_fit_model(key)
                X_te_enc, _ = _featurize_for_model("maternal_health", mat_te[raw_feats_mat])
                self.check_breaker(25_000)
                b_tok = parse_credits_used()
                t0 = time.perf_counter()
                probs = m_mat.predict_proba(X_te_enc)
                a_tok = parse_credits_used()
                self._log_ledger("predict_test", key, b_tok, a_tok, time.perf_counter() - t0)
                classes = np.array([str(c) for c in m_mat.classes_])
                np.savez(
                    npz_p,
                    y_true=mat_te[mat_spec["target_col"]].to_numpy(dtype=str),
                    probs=probs,
                    classes=classes,
                )
                try:
                    m_mat.save_model(CACHE_DIR / f"{key}_model.json")
                except Exception:
                    pass
            dm = np.load(npz_p, allow_pickle=True)
            results[key] = {
                "n_test": int(len(dm["y_true"])),
                "classes": dm["classes"].tolist(),
                "npz_path": str(npz_p.relative_to(ROOT)),
            }

        # 3) Seoul Bike chronological calib + test quantiles + Split-CQR
        sb_npz = PREDS_DIR / "seoul_bike_cal_test.npz"
        sb_spec = DATASET_SPECS["seoul_bike"]
        sb_cal = pd.read_csv(sb_spec["calib_path"])
        sb_te = pd.read_csv(sb_spec["test_path"])
        raw_feats_sb = [c for c in sb_te.columns if c != sb_spec["target_col"]]
        if not sb_npz.exists():
            m_sb = self._get_or_fit_model("seoul_bike")
            X_both = pd.concat([sb_cal[raw_feats_sb], sb_te[raw_feats_sb]], ignore_index=True)
            X_both_enc, _ = _featurize_for_model("seoul_bike", X_both)
            self.check_breaker(25_000)
            b_tok = parse_credits_used()
            t0 = time.perf_counter()
            q_out = m_sb.predict(X_both_enc, output_type="quantiles", quantiles=[0.10, 0.50, 0.90])
            a_tok = parse_credits_used()
            self._log_ledger("predict_cal_test_quantiles", "seoul_bike", b_tok, a_tok, time.perf_counter() - t0)

            q_mat = np.column_stack(q_out) if isinstance(q_out, (list, tuple)) else np.asarray(q_out)
            q_mat = np.sort(q_mat, axis=1)
            n_cal = len(sb_cal)
            q_cal = q_mat[:n_cal]
            q_te = q_mat[n_cal:]
            y_cal = sb_cal[sb_spec["target_col"]].to_numpy(dtype=float)
            y_te = sb_te[sb_spec["target_col"]].to_numpy(dtype=float)

            # Causal Split-CQR conformal calibration on calib slice ONLY (alpha = 0.20 -> 80% target)
            scores_cal = np.maximum(q_cal[:, 0] - y_cal, y_cal - q_cal[:, 2])
            lvl = float(np.ceil((n_cal + 1) * (1.0 - 0.20)) / n_cal)
            q_hat = float(np.quantile(scores_cal, min(lvl, 1.0), method="higher"))

            np.savez(
                sb_npz,
                y_cal=y_cal,
                q_cal=q_cal,
                y_test=y_te,
                q_test=q_te,
                split_cqr_qhat=np.array([q_hat], dtype=float),
            )
            try:
                m_sb.save_model(CACHE_DIR / "seoul_bike_model.json")
            except Exception:
                pass

        dsb = np.load(sb_npz, allow_pickle=True)
        q_hat_val = float(dsb["split_cqr_qhat"][0])
        self._ensure_ood_model("seoul_bike")
        self._ood_cache["seoul_bike"]["split_cqr_qhat"] = round(q_hat_val, 4)
        self._save_ood_cache()
        self._ensure_ood_model("ecommerce_shipping")
        self._ensure_ood_model("maternal_health")
        results["seoul_bike"] = {
            "n_calib": int(len(dsb["y_cal"])),
            "n_test": int(len(dsb["y_test"])),
            "split_cqr_qhat": round(q_hat_val, 4),
            "npz_path": str(sb_npz.relative_to(ROOT)),
        }
        return results

    def _score_rows_uncached(self, dataset_id: str, raw_df: pd.DataFrame) -> dict[str, Any]:
        """Score 1 or more rows via KV-cached TabPFN-4 model with fallback cleanly logged."""
        spec = get_dataset_spec(dataset_id)
        model = self._get_or_fit_model(dataset_id)
        X_enc, _ = _featurize_for_model(dataset_id, raw_df)
        self.check_breaker(20_000)
        b_tok = parse_credits_used()
        t0 = time.perf_counter()
        if "regression" in spec["task"]:
            q_out = model.predict(X_enc, output_type="quantiles", quantiles=[0.10, 0.50, 0.90])
            q_mat = np.column_stack(q_out) if isinstance(q_out, (list, tuple)) else np.asarray(q_out)
            q_mat = np.sort(q_mat, axis=1)
            dt = time.perf_counter() - t0
            a_tok = parse_credits_used()
            self._log_ledger("cached_predict_quantiles", dataset_id, b_tok, a_tok, dt, {"n_rows": len(raw_df)})
            return {"q_mat": q_mat, "latency_ms": round(dt * 1000.0, 2), "tokens_used": a_tok - b_tok}
        else:
            probs = model.predict_proba(X_enc)
            dt = time.perf_counter() - t0
            a_tok = parse_credits_used()
            self._log_ledger("cached_predict_proba", dataset_id, b_tok, a_tok, dt, {"n_rows": len(raw_df)})
            classes = [str(c) for c in model.classes_]
            return {"probs": probs, "classes": classes, "latency_ms": round(dt * 1000.0, 2), "tokens_used": a_tok - b_tok}

    def predict_uncertainty(self, dataset_id: str, query_row: dict[str, Any]) -> dict[str, Any]:
        """Predict a single row with calibrated uncertainty, Split-CQR interval, and OOD status."""
        ood = self.score_ood_row(dataset_id, query_row)
        norm_row = ood["normalized_row"]
        rt = self._ensure_ood_model(dataset_id)
        raw_feats = rt["summary"]["raw_features"]

        ck = hashlib.sha256(f"pred|{dataset_id}|{json.dumps(norm_row, sort_keys=True)}".encode()).hexdigest()
        if ck in self._ops_cache:
            res = dict(self._ops_cache[ck])
            res["cache_hit"] = True
            res["ood_status"] = ood
            return res

        row_df = pd.DataFrame([norm_row])[raw_feats]
        scored = self._score_rows_uncached(dataset_id, row_df)
        spec = get_dataset_spec(dataset_id)
        if "regression" in spec["task"]:
            q10, q50, q90 = [float(x) for x in scored["q_mat"][0]]
            q_hat = float(rt["summary"].get("split_cqr_qhat") or 0.0)
            cqr_lo, cqr_hi = max(0.0, q10 - q_hat), max(0.0, q90 + q_hat)
            payload = {
                "dataset_id": dataset_id,
                "task": "regression",
                "target_col": spec["target_col"],
                "point_pred_q50": round(q50, 2),
                "raw_interval_80": [round(q10, 2), round(q90, 2)],
                "split_cqr_interval_80": [round(cqr_lo, 2), round(cqr_hi, 2)],
                "split_cqr_qhat": round(q_hat, 2),
                "interval_width": round(cqr_hi - cqr_lo, 2),
                "api_latency_ms": scored["latency_ms"],
                "tokens_used": scored["tokens_used"],
                "query_row": norm_row,
            }
        else:
            p = np.asarray(scored["probs"][0], dtype=float)
            classes = scored["classes"]
            p = np.clip(p, 1e-12, 1.0)
            p /= p.sum()
            pred_idx = int(np.argmax(p))
            p_sorted = np.sort(p)[::-1]
            h_norm = float(-np.sum(p * np.log(p)) / np.log(max(len(p), 2)))
            margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) > 1 else float(p_sorted[0])
            payload = {
                "dataset_id": dataset_id,
                "task": spec["task"],
                "target_col": spec["target_col"],
                "predicted_class": classes[pred_idx],
                "class_probs": {c: round(float(p[i]), 6) for i, c in enumerate(classes)},
                "confidence": round(float(p[pred_idx]), 6),
                "entropy_norm": round(h_norm, 6),
                "margin": round(margin, 6),
                "api_latency_ms": scored["latency_ms"],
                "tokens_used": scored["tokens_used"],
                "query_row": norm_row,
            }
        self._append_ops_cache(ck, payload)
        out = dict(payload)
        out["cache_hit"] = False
        out["ood_status"] = ood
        return out

    def explain_instance(self, dataset_id: str, query_row: dict[str, Any]) -> dict[str, Any]:
        """Compute 1-call batched (p+1) x p leave-one-out feature attribution vs training baseline."""
        ood = self.score_ood_row(dataset_id, query_row)
        norm_row = ood["normalized_row"]
        rt = self._ensure_ood_model(dataset_id)
        raw_feats = rt["summary"]["raw_features"]
        baseline = rt["summary"]["baseline_row"]

        ck = hashlib.sha256(f"explain|{dataset_id}|{json.dumps(norm_row, sort_keys=True)}".encode()).hexdigest()
        if ck in self._ops_cache:
            res = dict(self._ops_cache[ck])
            res["cache_hit"] = True
            res["ood_status"] = ood
            return res

        # Build (p+1) rows: row 0 = query row, rows 1..p = replace feature j with training baseline
        batch_rows = [dict(norm_row)]
        for col in raw_feats:
            r_mod = dict(norm_row)
            r_mod[col] = baseline[col]
            batch_rows.append(r_mod)
        batch_df = pd.DataFrame(batch_rows)[raw_feats]
        scored = self._score_rows_uncached(dataset_id, batch_df)
        spec = get_dataset_spec(dataset_id)

        contributions: list[dict[str, Any]] = []
        if "regression" in spec["task"]:
            q_mat = scored["q_mat"]
            base_pred = float(q_mat[0, 1])
            q_hat = float(rt["summary"].get("split_cqr_qhat") or 0.0)
            pred_summary = {
                "point_pred_q50": round(base_pred, 2),
                "split_cqr_interval_80": [round(max(0.0, float(q_mat[0, 0]) - q_hat), 2), round(max(0.0, float(q_mat[0, 2]) + q_hat), 2)],
            }
            for j, col in enumerate(raw_feats):
                ablated_val = float(q_mat[j + 1, 1])
                delta = base_pred - ablated_val
                contributions.append({
                    "feature": col,
                    "query_value": norm_row[col],
                    "baseline_value": baseline[col],
                    "contribution": round(delta, 4),
                    "abs_contribution": round(abs(delta), 4),
                    "direction": "increases_target" if delta >= 0 else "decreases_target",
                })
        else:
            probs = scored["probs"]
            classes = scored["classes"]
            p0 = np.asarray(probs[0], dtype=float)
            focus_lbl = spec.get("positive_label") if spec.get("positive_label") in classes else classes[int(np.argmax(p0))]
            focus_idx = classes.index(focus_lbl)
            base_prob = float(p0[focus_idx])
            pred_idx = int(np.argmax(p0))
            pred_summary = {
                "predicted_class": classes[pred_idx],
                "focus_class": focus_lbl,
                "focus_prob": round(base_prob, 6),
                "class_probs": {c: round(float(p0[i]), 6) for i, c in enumerate(classes)},
            }
            for j, col in enumerate(raw_feats):
                ablated_p = float(probs[j + 1, focus_idx])
                delta = base_prob - ablated_p
                contributions.append({
                    "feature": col,
                    "query_value": norm_row[col],
                    "baseline_value": baseline[col],
                    "contribution": round(delta, 6),
                    "abs_contribution": round(abs(delta), 6),
                    "direction": f"increases_P({focus_lbl})" if delta >= 0 else f"decreases_P({focus_lbl})",
                })

        contributions.sort(key=lambda d: d["abs_contribution"], reverse=True)
        payload = {
            "dataset_id": dataset_id,
            "target_col": spec["target_col"],
            "n_rows_in_single_call": len(batch_rows),
            "prediction": pred_summary,
            "contributions": contributions,
            "top_drivers": contributions[:5],
            "api_latency_ms": scored["latency_ms"],
            "tokens_used": scored["tokens_used"],
            "query_row": norm_row,
        }
        self._append_ops_cache(ck, payload)
        out = dict(payload)
        out["cache_hit"] = False
        out["ood_status"] = ood
        return out

    def what_if_counterfactual(
        self,
        dataset_id: str,
        base_row: dict[str, Any],
        mutations: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate original + mutated counterfactual in ONE cached TabPFN call."""
        ood_base = self.score_ood_row(dataset_id, base_row)
        rt = self._ensure_ood_model(dataset_id)
        raw_feats = rt["summary"]["raw_features"]

        unknown_mut = [k for k in mutations if k not in raw_feats]
        if unknown_mut:
            raise ValueError(f"Unknown mutation columns for '{dataset_id}': {unknown_mut}. Valid: {raw_feats}")

        norm_base = dict(ood_base["normalized_row"])
        norm_mut = dict(norm_base)
        for k, v in mutations.items():
            norm_mut[k] = v
        ood_mut = self.score_ood_row(dataset_id, norm_mut)

        ck = hashlib.sha256(
            f"whatif|{dataset_id}|{json.dumps(norm_base, sort_keys=True)}|{json.dumps(norm_mut, sort_keys=True)}".encode()
        ).hexdigest()
        if ck in self._ops_cache:
            res = dict(self._ops_cache[ck])
            res["cache_hit"] = True
            res["ood_base"] = ood_base
            res["ood_mutated"] = ood_mut
            return res

        pair_df = pd.DataFrame([norm_base, norm_mut])[raw_feats]
        scored = self._score_rows_uncached(dataset_id, pair_df)
        spec = get_dataset_spec(dataset_id)

        if "regression" in spec["task"]:
            q0, q1 = scored["q_mat"][0], scored["q_mat"][1]
            q_hat = float(rt["summary"].get("split_cqr_qhat") or 0.0)
            y0, y1 = float(q0[1]), float(q1[1])
            cqr0 = [round(max(0.0, float(q0[0]) - q_hat), 2), round(max(0.0, float(q0[2]) + q_hat), 2)]
            cqr1 = [round(max(0.0, float(q1[0]) - q_hat), 2), round(max(0.0, float(q1[2]) + q_hat), 2)]
            payload = {
                "dataset_id": dataset_id,
                "task": "regression",
                "target_col": spec["target_col"],
                "mutations": mutations,
                "baseline_pred_q50": round(y0, 2),
                "counterfactual_pred_q50": round(y1, 2),
                "delta_pred": round(y1 - y0, 2),
                "pct_change": round((y1 - y0) / max(abs(y0), 1e-6) * 100.0, 2),
                "baseline_cqr_80": cqr0,
                "counterfactual_cqr_80": cqr1,
                "api_latency_ms": scored["latency_ms"],
                "tokens_used": scored["tokens_used"],
            }
        else:
            probs = scored["probs"]
            classes = scored["classes"]
            p0, p1 = np.asarray(probs[0], dtype=float), np.asarray(probs[1], dtype=float)
            focus_lbl = spec.get("positive_label") if spec.get("positive_label") in classes else classes[int(np.argmax(p0))]
            f_idx = classes.index(focus_lbl)
            delta_p = float(p1[f_idx] - p0[f_idx])
            payload = {
                "dataset_id": dataset_id,
                "task": spec["task"],
                "target_col": spec["target_col"],
                "mutations": mutations,
                "focus_class": focus_lbl,
                "baseline_class": classes[int(np.argmax(p0))],
                "counterfactual_class": classes[int(np.argmax(p1))],
                "baseline_probs": {c: round(float(p0[i]), 6) for i, c in enumerate(classes)},
                "counterfactual_probs": {c: round(float(p1[i]), 6) for i, c in enumerate(classes)},
                "delta_focus_prob": round(delta_p, 6),
                "delta_pp": round(delta_p * 100.0, 2),
                "api_latency_ms": scored["latency_ms"],
                "tokens_used": scored["tokens_used"],
            }

        self._append_ops_cache(ck, payload)
        out = dict(payload)
        out["cache_hit"] = False
        out["ood_base"] = ood_base
        out["ood_mutated"] = ood_mut
        return out
