"""Read-only DuckDB Analytics Sandbox for Tinsel (Door 10 Agent).

Enforces defense-in-depth:
  1. Comment/string-aware SQL guard allowing ONLY single SELECT / WITH statements
     and blocking mutating/DDL/pragma/external file-read keywords & functions.
  2. Engine-level DuckDB hardening: memory_limit='2GB', threads=2,
     enable_external_access=false, lock_configuration=true.
  3. Hard row cap (LIMIT 100) and execution timeout via conn.interrupt().
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "DROP",
        "DELETE",
        "INSERT",
        "UPDATE",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "REPLACE",
        "MERGE",
        "COPY",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "SET",
        "RESET",
        "CALL",
        "LOAD",
        "INSTALL",
        "EXPORT",
        "IMPORT",
        "VACUUM",
        "ANALYZE",
        "GRANT",
        "REVOKE",
        "EXECUTE",
        "PREPARE",
        "DEALLOCATE",
        "USE",
        "CHECKPOINT",
        "PIVOT_WIDER",
    }
)

FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "READ_CSV",
        "READ_CSV_AUTO",
        "READ_PARQUET",
        "READ_JSON",
        "READ_JSON_AUTO",
        "READ_JSON_OBJECTS",
        "READ_NDJSON",
        "READ_NDJSON_AUTO",
        "READ_TEXT",
        "READ_BLOB",
        "GLOB",
        "PARQUET_SCAN",
        "CSV_SCAN",
        "JSON_SCAN",
        "SQLITE_SCAN",
        "POSTGRES_SCAN",
        "MYSQL_SCAN",
        "ICEBERG_SCAN",
        "DELTA_SCAN",
        "DUCKDB_SETTINGS",
        "DUCKDB_SECRETS",
        "GETENV",
        "CURRENT_SETTING",
    }
)


class SQLGuardError(ValueError):
    """Raised when an untrusted SQL query fails read-only sandbox validation."""


@dataclass
class SQLResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    execution_ms: float
    executed_sql: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_comments_and_strings(sql: str) -> tuple[str, str]:
    """Return (sql_no_comments, sql_no_comments_no_string_literals) safely."""
    out_comments: list[str] = []
    out_plain: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        # Line comment --
        if ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out_comments.append(" ")
            out_plain.append(" ")
            continue
        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out_comments.append(" ")
            out_plain.append(" ")
            continue
        # Single-quoted string literal
        if ch == "'":
            j = i + 1
            while j < n:
                if sql[j] == "'" and j + 1 < n and sql[j + 1] == "'":
                    j += 2
                elif sql[j] == "'":
                    j += 1
                    break
                else:
                    j += 1
            out_comments.append(sql[i:j])
            out_plain.append(" '' ")
            i = j
            continue
        # Double-quoted identifier
        if ch == '"':
            j = i + 1
            while j < n:
                if sql[j] == '"' and j + 1 < n and sql[j + 1] == '"':
                    j += 2
                elif sql[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out_comments.append(sql[i:j])
            out_plain.append(sql[i:j])
            i = j
            continue
        out_comments.append(ch)
        out_plain.append(ch)
        i += 1
    return "".join(out_comments).strip(), "".join(out_plain).strip()


def validate_read_only_sql(sql: str) -> str:
    """Validate that SQL is a single read-only SELECT or WITH statement against view `data`."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLGuardError("SQL query must be a non-empty string.")

    cleaned, stripped = _strip_comments_and_strings(sql)
    # Reject any remaining unclosed block comment markers
    if "/*" in stripped or "*/" in stripped:
        raise SQLGuardError("Unbalanced SQL comment detected.")

    # Allow at most one optional trailing semicolon
    if stripped.endswith(";"):
        cleaned = cleaned[:-1].strip()
        stripped = stripped[:-1].strip()
    if ";" in stripped:
        raise SQLGuardError("Multiple SQL statements are strictly forbidden.")
    if not stripped:
        raise SQLGuardError("SQL query contains only comments/whitespace.")

    # Check leading token is SELECT or WITH
    m_lead = re.match(r"^\s*\(*\s*([A-Za-z_][A-Za-z0-9_]*)", stripped)
    if not m_lead:
        raise SQLGuardError("Unable to identify leading SQL statement keyword.")
    lead_kw = m_lead.group(1).upper()
    if lead_kw not in {"SELECT", "WITH"}:
        raise SQLGuardError(f"Only SELECT / WITH queries are permitted (got '{lead_kw}').")

    # Token check across non-string SQL
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stripped)
    for tok in tokens:
        up = tok.upper()
        if up in FORBIDDEN_KEYWORDS:
            raise SQLGuardError(f"Forbidden SQL keyword detected: '{up}'.")
        if up in FORBIDDEN_FUNCTIONS:
            raise SQLGuardError(f"Forbidden external/system function detected: '{up}'.")

    # Also block FROM read_*(...) style obfuscations or INTO OUTFILE
    if re.search(r"\bINTO\s+(OUTFILE|DUMPFILE)\b", stripped, re.IGNORECASE):
        raise SQLGuardError("File export clauses (INTO OUTFILE/DUMPFILE) are forbidden.")

    return cleaned


class DuckDBSandbox:
    """Isolated in-memory DuckDB read-only query sandbox bound to a single dataset."""

    def __init__(
        self,
        source: str | Path | pd.DataFrame,
        memory_limit: str = "2GB",
        threads: int = 2,
        max_rows: int = 100,
        timeout_s: float = 10.0,
    ) -> None:
        self.max_rows = int(max_rows)
        self.timeout_s = float(timeout_s)

        if isinstance(source, (str, Path)):
            df = pd.read_csv(source)
        elif isinstance(source, pd.DataFrame):
            df = source.copy()
        else:
            raise TypeError(f"Expected CSV path or DataFrame, got {type(source).__name__}.")

        self._conn = duckdb.connect(database=":memory:")
        self._conn.register("_raw_input_df", df)
        self._conn.execute("CREATE TABLE data AS SELECT * FROM _raw_input_df")
        self._conn.unregister("_raw_input_df")
        self._conn.execute(f"SET memory_limit = '{memory_limit}'")
        self._conn.execute(f"SET threads = {int(threads)}")
        self._conn.execute("SET enable_external_access = false")
        self._conn.execute("SET lock_configuration = true")

    def query(self, sql: str) -> SQLResult:
        safe_sql = validate_read_only_sql(sql)
        # Fetch max_rows + 1 to detect truncation reliably without altering inner ORDER BY
        capped_sql = f"SELECT * FROM ({safe_sql}) AS _tinsel_sub LIMIT {self.max_rows + 1}"

        timed_out = threading.Event()

        def _interrupt() -> None:
            timed_out.set()
            try:
                self._conn.interrupt()
            except Exception:
                pass

        timer = threading.Timer(self.timeout_s, _interrupt)
        t0 = time.perf_counter()
        timer.start()
        try:
            cur = self._conn.execute(capped_sql)
            cols = [desc[0] for desc in (cur.description or [])]
            fetched = cur.fetchall()
        except Exception as exc:
            if timed_out.is_set():
                raise TimeoutError(f"DuckDB query exceeded timeout ({self.timeout_s:.1f}s).") from exc
            raise
        finally:
            timer.cancel()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        truncated = len(fetched) > self.max_rows
        rows_raw = fetched[: self.max_rows]
        rows = [
            {col: _to_json_scalar(val) for col, val in zip(cols, r)}
            for r in rows_raw
        ]
        return SQLResult(
            columns=cols,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=round(elapsed_ms, 3),
            executed_sql=safe_sql,
        )

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> "DuckDBSandbox":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _to_json_scalar(val: Any) -> Any:
    if hasattr(val, "item"):
        return val.item()
    return val
