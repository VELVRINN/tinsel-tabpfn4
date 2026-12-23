"""Pre-flight Data & 4-Point Leakage Firewall for Tinsel (TabPFN-4 Agent).

Inspects any CSV / DataFrame BEFORE calling TabPFN-4 to verify operational limits,
match targets, partition labeled vs unlabeled query rows, infer task & structural
flags, and quarantine identifier traps, post-outcome leakage, temporal leakage,
and duplicate / contradictory-label rows.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import mutual_info_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Verified Prior Labs TabPFN-4 mode operational caps
MODE_LIMITS: dict[str, dict[str, int]] = {
    "tabpfn4_default": {"max_rows": 10_000_000, "max_cols": 23_000, "max_cells": 20_480_000_000, "max_classes": 160},
    "tabpfn4_base": {"max_rows": 10_000_000, "max_cols": 23_000, "max_cells": 20_480_000_000, "max_classes": 160},
    "tabpfn4_plus": {"max_rows": 10_000_000, "max_cols": 23_000, "max_cells": 20_480_000_000, "max_classes": 160},
    "tabpfn4_kv_cache": {"max_rows": 4_000_000, "max_cols": 23_000, "max_cells": 20_480_000_000, "max_classes": 160},
    "fit_with_cache": {"max_rows": 4_000_000, "max_cols": 23_000, "max_cells": 20_480_000_000, "max_classes": 160},
    "tabpfn4_thinking": {"max_rows": 1_100_000, "max_cols": 23_000, "max_cells": 1_000_000_000, "max_classes": 160},
    "official_mcp": {"max_rows": 1_000_000, "max_cols": 20_000, "max_cells": 200_000_000, "max_classes": 160},
}

ID_NAME_RE = re.compile(
    r"(?:^(?:id|uuid|guid|index|idx|hash|pk|sku|row_?num|record_?id|order_?id)$|"
    r"(?:^|[_\-\s])(?:id|uuid|guid|hash|pk|sku|row_?num)(?:$|[_\-\s]))",
    re.IGNORECASE,
)

DECISION_TS_RE = re.compile(
    r"(?:decision|order|forecast|pred(?:iction)?|request|created|event|scheduled|booking|triage|intake|date)[_\-\s]*(?:ts|time|date|at|stamp)?$",
    re.IGNORECASE,
)
OUTCOME_TS_RE = re.compile(
    r"(?:delivery|dropoff|drop_off|arrival|arrived|outcome|settled|completed|completion|resolved|discharge|logged|actual_end)",
    re.IGNORECASE,
)
TIME_COL_HINT_RE = re.compile(r"(?:^date$|^time$|^timestamp$|^datetime$|_ts$|_date$|_time$)", re.IGNORECASE)
GROUP_COL_HINT_RE = re.compile(
    r"(?:^(?:subject#?|patient|customer_?id|user_?id|client_?id|account_?id|store_?id|"
    r"warehouse_?block|hospital_?id|cohort|batch(?:_?month|_?id)?|group_?id)$|"
    r"(?:^|[_\-\s])(?:subject|patient|cohort|warehouse_block|group_id)(?:$|[_\-\s]))",
    re.IGNORECASE,
)
WHAT_IF_RE = re.compile(
    r"\b(what\s+if|if\s+we|increase|decrease|reduce|raise|lower|double|halve|from\s+\S+\s+to\s+\S+|counterfactual)\b",
    re.IGNORECASE,
)


@dataclass
class FirewallReport:
    """Structured pre-flight firewall verdict for a tabular DataFrame + query."""

    status: str  # PASS | WARN | BLOCK
    mode: str
    target_col: str | None
    task_type: str | None
    query_partition_mode: str
    n_rows_total: int
    n_cols_total: int
    n_labeled_rows: int
    n_query_rows: int
    n_usable_features: int
    dropped_columns: list[dict[str, Any]] = field(default_factory=list)
    quarantined_columns: list[dict[str, Any]] = field(default_factory=list)
    usable_features: list[str] = field(default_factory=list)
    candidate_time_col: str | None = None
    candidate_group_cols: list[str] = field(default_factory=list)
    imbalance_info: dict[str, Any] = field(default_factory=dict)
    duplicate_audit: dict[str, Any] = field(default_factory=dict)
    temporal_leakage: list[dict[str, Any]] = field(default_factory=list)
    operational_limits: dict[str, Any] = field(default_factory=dict)
    recommended_config: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    explanations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


def _norm_text(s: str) -> str:
    # Split CamelCase before lowercasing so 'RiskLevel' -> 'risk level', 'ArrivedLate' -> 'arrived late'
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return re.sub(r"[^a-z0-9]+", " ", spaced.lower()).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _match_target_column(df: pd.DataFrame, target_col: str | None, query: str | None) -> tuple[str | None, str]:
    """Match an explicit target column or infer best header from query text / NaNs."""
    cols = list(df.columns)
    if not cols:
        return None, "DataFrame has no columns."

    if target_col is not None:
        if target_col in cols:
            return target_col, f"Matched explicit target_col='{target_col}'."
        lower_map = {c.lower(): c for c in cols}
        if target_col.lower() in lower_map:
            matched = lower_map[target_col.lower()]
            return matched, f"Matched target_col='{matched}' (case-insensitive)."
        norm_map = {_norm_text(c): c for c in cols}
        nt = _norm_text(target_col)
        if nt in norm_map:
            matched = norm_map[nt]
            return matched, f"Matched target_col='{matched}' (normalized)."
        return None, f"Requested target_col='{target_col}' does not exist in columns {cols}."

    # No explicit target_col: combine NaN presence + whole-word token overlap + Levenshtein
    if query:
        q_norm = _norm_text(query)
        q_tokens = set(q_norm.split())
        best_col = None
        best_score = 0.0
        for col in cols:
            c_norm = _norm_text(col)
            c_tokens = set(c_norm.split())
            if not c_tokens:
                continue
            tok_overlap = len(q_tokens & c_tokens) / max(len(c_tokens), 1)
            best_word_sim = 0.0
            c_compact = c_norm.replace(" ", "")
            for qt in q_tokens:
                if len(qt) < 4 or len(c_compact) < 4:
                    continue
                d = _levenshtein(qt, c_compact)
                sim = 1.0 - d / max(len(qt), len(c_compact), 1)
                if sim > best_word_sim:
                    best_word_sim = sim
            # Strict whole-word boundary phrase match (prevents 'age' matching inside 'triage' or 'package')
            exact_phrase = 1.0 if re.search(rf"(?:^|\s){re.escape(c_norm)}(?:\s|$)", q_norm) else 0.0
            exact_compact = 1.0 if (len(c_compact) >= 5 and re.search(rf"(?:^|\s){re.escape(c_compact)}(?:\s|$)", q_norm)) else 0.0
            nan_bonus = 0.25 if df[col].isna().any() else 0.0
            # Light preference for canonical target-like column positions (last col) or keywords when tied
            target_hint = 0.05 if (col == cols[-1] or re.search(r"risk|late|target|count|label|price|score", c_norm)) else 0.0
            score = max(tok_overlap, best_word_sim, exact_phrase, exact_compact) + nan_bonus + target_hint
            if score > best_score:
                best_score = score
                best_col = col
        if best_col is not None and best_score >= 0.55:
            return best_col, f"Inferred target_col='{best_col}' from query keywords (score={best_score:.2f})."

    # Fallback: detect column having partial missingness (query slice) if unique
    nan_cols = [c for c in cols if 0 < int(df[c].isna().sum()) < len(df)]
    if len(nan_cols) == 1:
        return nan_cols[0], f"Inferred target_col='{nan_cols[0]}' from partial missing query rows."

    return None, "Could not match a target column from target_col, query keywords, or partial missing rows."


def _try_parse_datetime(series: pd.Series) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        return None
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return None
    # Heuristic: strings must look somewhat date/time-like before parsing
    if not sample.str.contains(r"[\-/:\s]|T\d{2}", regex=True).any():
        return None
    try:
        parsed = pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce")
    except Exception:
        try:
            parsed = pd.to_datetime(series, errors="coerce")
        except Exception:
            return None
    valid_frac = float(parsed.notna().mean())
    if valid_frac >= 0.95 and parsed.nunique(dropna=True) >= 5:
        return parsed
    return None


def _encode_numeric(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        arr = series.to_numpy(dtype=float)
        if np.isnan(arr).any():
            med = float(np.nanmedian(arr)) if np.isfinite(np.nanmedian(arr)) else 0.0
            arr = np.where(np.isnan(arr), med, arr)
        return arr
    codes = series.astype(str).astype("category").cat.codes.to_numpy(dtype=float)
    return codes


def _entropy_bits(labels: np.ndarray) -> float:
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))


def _row_sha256_series(df: pd.DataFrame, cols: list[str]) -> list[str]:
    if not cols:
        return []
    work = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(work[c]):
            work[c] = work[c].round(10).astype(str)
        else:
            work[c] = work[c].astype(str)
    joined = work.agg("|".join, axis=1)
    return [hashlib.sha256(val.encode("utf-8")).hexdigest() for val in joined]


def inspect_and_guard(
    df: pd.DataFrame,
    target_col: str | None = None,
    query: str | None = None,
    mode: str = "tabpfn4_default",
    eval_df: pd.DataFrame | None = None,
) -> FirewallReport:
    """Run operational, partitioning, structural, and 4-point leakage audit before TabPFN."""
    mode_key = mode.lower()
    if mode_key not in MODE_LIMITS:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {sorted(MODE_LIMITS.keys())}.")

    limits = MODE_LIMITS[mode_key]
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    n_cells = n_rows * n_cols
    warnings: list[str] = []
    explanations: list[str] = []
    dropped: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    temporal_issues: list[dict[str, Any]] = []
    status = "PASS"

    def elevate(new_status: str) -> None:
        nonlocal status
        order = {"PASS": 0, "WARN": 1, "BLOCK": 2}
        if order[new_status] > order[status]:
            status = new_status

    # 1) Operational limit check (pre-partition view)
    op_exceeded: list[str] = []
    if n_rows > limits["max_rows"]:
        op_exceeded.append(f"rows {n_rows:,} > {limits['max_rows']:,}")
    if n_cols > limits["max_cols"]:
        op_exceeded.append(f"cols {n_cols:,} > {limits['max_cols']:,}")
    if n_cells > limits["max_cells"]:
        op_exceeded.append(f"cells {n_cells:,} > {limits['max_cells']:,}")

    op_info: dict[str, Any] = {
        "mode": mode_key,
        "limits": limits,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_cells": n_cells,
        "within_limits": len(op_exceeded) == 0,
        "exceeded": op_exceeded,
        "subsampling_advice": None,
    }
    if op_exceeded:
        elevate("WARN")
        advice = (
            f"Mode '{mode_key}' limit exceeded ({'; '.join(op_exceeded)}). "
            f"Apply stratified (classification) or chronological/quantile-stratified (regression) "
            f"subsampling down to <= {limits['max_rows']:,} rows."
        )
        op_info["subsampling_advice"] = advice
        warnings.append(advice)
        explanations.append(advice)

    # 2) Target matching & partitioning
    matched_target, target_msg = _match_target_column(df, target_col=target_col, query=query)
    explanations.append(target_msg)
    if matched_target is None:
        elevate("BLOCK")
        return FirewallReport(
            status=status,
            mode=mode_key,
            target_col=None,
            task_type=None,
            query_partition_mode="blocked_missing_target",
            n_rows_total=n_rows,
            n_cols_total=n_cols,
            n_labeled_rows=0,
            n_query_rows=0,
            n_usable_features=0,
            operational_limits=op_info,
            recommended_config={"action": "BLOCK", "reason": target_msg},
            warnings=[target_msg, *warnings],
            explanations=explanations,
        )

    y_raw = df[matched_target]
    is_missing_y = y_raw.isna()
    if pd.api.types.is_object_dtype(y_raw) or pd.api.types.is_string_dtype(y_raw):
        stripped = y_raw.astype(str).str.strip().str.lower()
        is_missing_y = is_missing_y | stripped.isin(["", "nan", "none", "null", "?"])

    labeled_df = df.loc[~is_missing_y].copy()
    query_df = df.loc[is_missing_y].copy()
    n_labeled = int(len(labeled_df))
    n_query = int(len(query_df))

    if n_query > 0:
        partition_mode = "unlabeled_scoring"
    elif query and WHAT_IF_RE.search(query):
        partition_mode = "counterfactual_what_if"
    else:
        partition_mode = "holdout_evaluation"

    if n_labeled < 5:
        elevate("BLOCK")
        msg = f"Only {n_labeled} labeled rows available for target '{matched_target}' (minimum 5 required)."
        warnings.append(msg)
        explanations.append(msg)
        return FirewallReport(
            status=status,
            mode=mode_key,
            target_col=matched_target,
            task_type=None,
            query_partition_mode=partition_mode,
            n_rows_total=n_rows,
            n_cols_total=n_cols,
            n_labeled_rows=n_labeled,
            n_query_rows=n_query,
            n_usable_features=0,
            operational_limits=op_info,
            recommended_config={"action": "BLOCK", "reason": msg},
            warnings=warnings,
            explanations=explanations,
        )

    # Parse datetime candidates & infer task type / imbalance / structural flags
    y_lab = labeled_df[matched_target]
    parsed_dates: dict[str, pd.Series] = {}
    candidate_time_col: str | None = None
    for col in df.columns:
        if col == matched_target:
            continue
        dt_s = _try_parse_datetime(df[col])
        if dt_s is not None:
            parsed_dates[col] = dt_s
            if candidate_time_col is None and (dt_s.dropna().is_monotonic_increasing or TIME_COL_HINT_RE.search(col)):
                candidate_time_col = col

    n_unique_y = int(y_lab.nunique(dropna=True))
    is_numeric_y = pd.api.types.is_numeric_dtype(y_lab) and not pd.api.types.is_bool_dtype(y_lab)
    if not is_numeric_y:
        task_type = "binary" if n_unique_y == 2 else "multiclass"
    else:
        vals = y_lab.dropna().to_numpy(dtype=float)
        is_int_like = bool(np.all(np.isclose(vals, np.round(vals))))
        if n_unique_y == 2:
            task_type = "binary"
        elif is_int_like and n_unique_y <= 20 and (n_unique_y / max(n_labeled, 1)) < 0.05:
            task_type = "multiclass"
        elif candidate_time_col is not None:
            task_type = "temporal_regression"
        else:
            task_type = "regression"

    imbalance_info: dict[str, Any] = {"severe_imbalance": False}
    if task_type in {"binary", "multiclass"}:
        vc = y_lab.value_counts(dropna=True)
        min_cnt = int(vc.min())
        min_frac = float(min_cnt / max(n_labeled, 1))
        imbalance_info = {
            "n_classes": int(len(vc)),
            "class_counts": {str(k): int(v) for k, v in vc.items()},
            "minority_count": min_cnt,
            "minority_fraction": round(min_frac, 6),
            "severe_imbalance": bool(min_frac < 0.01 or min_cnt < 5),
        }
        if int(len(vc)) > limits["max_classes"]:
            elevate("BLOCK")
            msg = f"Target '{matched_target}' has {len(vc)} classes > max_classes={limits['max_classes']}."
            warnings.append(msg)
            explanations.append(msg)
        elif imbalance_info["severe_imbalance"]:
            elevate("WARN")
            msg = (
                f"Severe class imbalance on '{matched_target}' (minority={min_cnt} rows, "
                f"{min_frac * 100:.2f}%). Recommend sample_weight (Default mode) or calibrated prioritization."
            )
            warnings.append(msg)
            explanations.append(msg)

    # 3) Leakage Check 1: Identifier Column Trap
    candidate_features = [c for c in df.columns if c != matched_target]
    surviving_after_id: list[str] = []
    for col in candidate_features:
        s = labeled_df[col]
        uniq_ratio = float(s.nunique(dropna=True) / max(len(s), 1))
        name_hit = bool(ID_NAME_RE.search(col))
        is_float_col = pd.api.types.is_float_dtype(s)
        is_mono_int = False
        if pd.api.types.is_integer_dtype(s) and len(s) >= 20:
            diffs = s.diff().dropna()
            is_mono_int = bool(len(diffs) > 0 and (diffs == 1).all())

        non_text_high_uniq = bool(
            len(s) >= 50
            and uniq_ratio > 0.98
            and (
                is_mono_int
                or (not is_float_col and col not in parsed_dates)
            )
        )
        # Skip short sentence-like free text (>30 avg chars) unless ID-named
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            avg_len = float(s.dropna().astype(str).str.len().mean()) if s.notna().any() else 0.0
            if avg_len > 30 and not name_hit:
                non_text_high_uniq = False

        if name_hit or non_text_high_uniq:
            elevate("WARN")
            reason = (
                f"Dropped identifier trap '{col}' (name_match={name_hit}, "
                f"unique/N={uniq_ratio:.4f}). Identifiers cause spurious memorization."
            )
            dropped.append({"column": col, "check": "identifier_trap", "unique_ratio": round(uniq_ratio, 4), "reason": reason})
            warnings.append(reason)
            explanations.append(reason)
        else:
            surviving_after_id.append(col)

    # 4) Leakage Check 3: Temporal Leakage Check (decision timestamp vs later outcome/logged timestamp)
    decision_ts_cols = [c for c in parsed_dates if DECISION_TS_RE.search(c)]
    if decision_ts_cols:
        d_col = decision_ts_cols[0]
        d_series = parsed_dates[d_col]
        for o_col, o_series in parsed_dates.items():
            if o_col == d_col:
                continue
            valid = d_series.notna() & o_series.notna()
            if not valid.any():
                continue
            n_future = int((o_series[valid] > d_series[valid]).sum())
            frac_future = n_future / float(valid.sum())
            # Trigger on explicit outcome-named timestamps (>0 future rows) or any secondary timestamp logging consistently after decision (>50%)
            if (OUTCOME_TS_RE.search(o_col) and n_future > 0) or frac_future > 0.50:
                elevate("WARN")
                reason = (
                    f"Temporal leakage quarantined '{o_col}': {n_future}/{int(valid.sum())} rows "
                    f"occur after decision timestamp '{d_col}'."
                )
                temporal_issues.append(
                    {"decision_col": d_col, "leaky_col": o_col, "rows_after_decision": n_future, "reason": reason}
                )
                if o_col in surviving_after_id:
                    surviving_after_id.remove(o_col)
                    quarantined.append({"column": o_col, "check": "temporal_leakage", "rows_after_decision": n_future, "reason": reason})
                warnings.append(reason)
                explanations.append(reason)

    # 5) Leakage Check 2: Post-Outcome Feature Quarantine (AUC > 0.99, R2 > 0.98, or NMI > 0.95)
    usable_features: list[str] = []
    if task_type in {"binary", "multiclass"}:
        y_codes = y_lab.astype("category").cat.codes.to_numpy()
        h_y = _entropy_bits(y_codes)
    else:
        y_vals = y_lab.to_numpy(dtype=float)

    for col in surviving_after_id:
        x_raw = labeled_df[col]
        x_num = _encode_numeric(x_raw)
        is_leaky = False
        metrics_detail: dict[str, float] = {}

        if len(np.unique(x_num)) > 1:
            if task_type in {"binary", "multiclass"}:
                # Univariate out-of-fold shallow tree AUC + normalized MI
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                oof_probs = np.zeros((n_labeled, max(2, int(y_codes.max()) + 1)), dtype=float)
                if np.min(np.bincount(y_codes)) >= 3:
                    for tr_i, va_i in skf.split(x_num.reshape(-1, 1), y_codes):
                        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
                        clf.fit(x_num[tr_i].reshape(-1, 1), y_codes[tr_i])
                        probs = clf.predict_proba(x_num[va_i].reshape(-1, 1))
                        oof_probs[va_i, : probs.shape[1]] = probs
                if task_type == "binary":
                    raw_auc = roc_auc_score(y_codes, x_num)
                    raw_auc = max(raw_auc, 1.0 - raw_auc)
                    oof_auc = roc_auc_score(y_codes, oof_probs[:, 1]) if oof_probs[:, 1].any() else raw_auc
                    univ_auc = float(max(raw_auc, oof_auc))
                else:
                    try:
                        univ_auc = float(roc_auc_score(y_codes, oof_probs, multi_class="ovr", average="macro"))
                    except Exception:
                        univ_auc = 0.5
                mi_bits = float(mutual_info_classif(x_num.reshape(-1, 1), y_codes, random_state=42)[0] / np.log(2.0))
                # Discrete normalized MI fallback for exact categorical label copies
                if not pd.api.types.is_numeric_dtype(x_raw) or x_raw.nunique() <= 50:
                    x_disc = x_raw.astype(str).to_numpy()
                    mi_disc_bits = float(mutual_info_score(x_disc, y_codes) / np.log(2.0))
                    mi_bits = max(mi_bits, mi_disc_bits)
                nmi = float(mi_bits / max(h_y, 1e-9)) if h_y > 0 else 0.0
                metrics_detail = {"univariate_auc": round(univ_auc, 5), "normalized_mi": round(nmi, 5)}
                if univ_auc > 0.99 or nmi > 0.95:
                    is_leaky = True
            else:
                kf = KFold(n_splits=3, shuffle=True, random_state=42)
                oof_pred = np.zeros(n_labeled, dtype=float)
                for tr_i, va_i in kf.split(x_num.reshape(-1, 1)):
                    reg = DecisionTreeRegressor(max_depth=4, random_state=42)
                    reg.fit(x_num[tr_i].reshape(-1, 1), y_vals[tr_i])
                    oof_pred[va_i] = reg.predict(x_num[va_i].reshape(-1, 1))
                lin_r2 = float(np.corrcoef(x_num, y_vals)[0, 1] ** 2) if np.std(x_num) > 0 and np.std(y_vals) > 0 else 0.0
                tree_r2 = float(r2_score(y_vals, oof_pred))
                univ_r2 = float(max(lin_r2, tree_r2))
                mi_nats = float(mutual_info_regression(x_num.reshape(-1, 1), y_vals, random_state=42)[0])
                # Approximate continuous NMI using self-MI of y_vals as empirical ceiling
                self_mi = float(mutual_info_regression(y_vals.reshape(-1, 1), y_vals, random_state=42)[0])
                nmi = float(mi_nats / max(self_mi, 1e-9)) if self_mi > 0 else 0.0
                metrics_detail = {"univariate_r2": round(univ_r2, 5), "normalized_mi": round(nmi, 5)}
                if univ_r2 > 0.98 or nmi > 0.95:
                    is_leaky = True

        if is_leaky:
            elevate("WARN")
            reason = (
                f"Quarantined post-outcome leakage feature '{col}' ({metrics_detail}). "
                f"Univariate signal exceeds leakage gate (AUC>0.99, R2>0.98, or NMI>0.95)."
            )
            quarantined.append({"column": col, "check": "post_outcome_leakage", **metrics_detail, "reason": reason})
            warnings.append(reason)
            explanations.append(reason)
        else:
            usable_features.append(col)

    if not usable_features:
        elevate("BLOCK")
        msg = "Zero usable predictive features remain after dropping identifiers and quarantining leaked columns."
        warnings.append(msg)
        explanations.append(msg)

    # Candidate group columns among surviving features
    candidate_group_cols: list[str] = []
    for col in usable_features:
        n_uniq = int(labeled_df[col].nunique(dropna=True))
        if GROUP_COL_HINT_RE.search(col) and 2 <= n_uniq <= max(2, int(0.5 * n_labeled)):
            candidate_group_cols.append(col)

    # 6) Leakage Check 4: SHA-256 Duplicate & Contradictory-Label Noise Audit
    hashes = _row_sha256_series(labeled_df, usable_features)
    n_dup_feat = 0
    n_contradictory_groups = 0
    n_contradictory_rows = 0
    n_cross_split_dups = 0
    if hashes:
        tmp = pd.DataFrame({"h": hashes, "y": labeled_df[matched_target].astype(str).values})
        n_dup_feat = int(tmp["h"].duplicated().sum())
        grp_nunique = tmp.groupby("h")["y"].nunique()
        bad_hashes = grp_nunique[grp_nunique > 1].index
        n_contradictory_groups = int(len(bad_hashes))
        if n_contradictory_groups > 0:
            n_contradictory_rows = int(tmp["h"].isin(bad_hashes).sum())
            elevate("WARN")
            msg = (
                f"Detected {n_contradictory_groups} duplicate feature profiles ({n_contradictory_rows} rows) "
                f"with contradictory '{matched_target}' labels — recommend TabPFN-4 Default + 1D label_reliability."
            )
            warnings.append(msg)
            explanations.append(msg)
        elif n_dup_feat > 0:
            elevate("WARN")
            msg = f"Detected {n_dup_feat} exact feature-duplicate rows inside labeled data."
            warnings.append(msg)
            explanations.append(msg)

        train_hash_set = set(hashes)
        if query_df is not None and len(query_df) > 0:
            q_hashes = set(_row_sha256_series(query_df, usable_features))
            overlap_q = len(train_hash_set & q_hashes)
            if overlap_q > 0:
                n_cross_split_dups += overlap_q
                elevate("WARN")
                msg = f"SHA-256 check found {overlap_q} query rows with exact feature copies in labeled history."
                warnings.append(msg)
                explanations.append(msg)
        if eval_df is not None and len(eval_df) > 0:
            eval_cols_ok = all(c in eval_df.columns for c in usable_features)
            if eval_cols_ok:
                e_hashes = set(_row_sha256_series(eval_df, usable_features))
                overlap_e = len(train_hash_set & e_hashes)
                if overlap_e > 0:
                    n_cross_split_dups += overlap_e
                    elevate("WARN")
                    msg = (
                        f"SHA-256 train/test duplicate leakage detected: {overlap_e} evaluation rows match "
                        f"training feature vectors verbatim."
                    )
                    warnings.append(msg)
                    explanations.append(msg)

    dup_audit = {
        "duplicate_feature_rows": n_dup_feat,
        "contradictory_label_groups": n_contradictory_groups,
        "contradictory_label_rows": n_contradictory_rows,
        "cross_split_duplicates": n_cross_split_dups,
    }

    # Build plain-English TabPFN recommendation
    use_label_rel = n_contradictory_rows > 0
    use_sample_wt = bool(imbalance_info.get("severe_imbalance"))
    rec_cfg: dict[str, Any] = {
        "estimator": "TabPFNRegressor" if "regression" in task_type else "TabPFNClassifier",
        "model_path": "v4_default",
        "fit_mode": "fit_with_cache" if (n_labeled <= 4_000_000 and not use_label_rel) else "fit_preprocessors",
        "recommend_label_reliability": use_label_rel,
        "recommend_sample_weight": use_sample_wt,
        "candidate_time_col": candidate_time_col if task_type == "temporal_regression" else None,
        "candidate_group_cols": candidate_group_cols,
        "drop_before_fit": [d["column"] for d in dropped] + [q["column"] for q in quarantined],
    }

    return FirewallReport(
        status=status,
        mode=mode_key,
        target_col=matched_target,
        task_type=task_type,
        query_partition_mode=partition_mode,
        n_rows_total=n_rows,
        n_cols_total=n_cols,
        n_labeled_rows=n_labeled,
        n_query_rows=n_query,
        n_usable_features=len(usable_features),
        dropped_columns=dropped,
        quarantined_columns=quarantined,
        usable_features=usable_features,
        candidate_time_col=candidate_time_col,
        candidate_group_cols=candidate_group_cols,
        imbalance_info=imbalance_info,
        duplicate_audit=dup_audit,
        temporal_leakage=temporal_issues,
        operational_limits=op_info,
        recommended_config=rec_cfg,
        warnings=warnings,
        explanations=explanations,
    )
