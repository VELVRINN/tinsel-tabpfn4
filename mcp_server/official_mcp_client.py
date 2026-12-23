"""Clean Streamable HTTP JSON-RPC client for Prior Labs Official TabPFN MCP Server.

Supports:
  - initialize(client_name, client_version)
  - list_tools()
  - call_tool(name, arguments)
  - fit_and_predict_inline(X_train, y_train, X_test, task): orchestrates the
    official 4-step MCP upload -> fit -> poll -> test-upload -> predict -> fetch
    pipeline against https://api.priorlabs.ai/mcp/server.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MCP_URL = "https://api.priorlabs.ai/mcp/server"


def _load_tabpfn_token() -> str:
    env_vals = dotenv_values(ROOT / ".env") if (ROOT / ".env").exists() else {}
    tok = os.environ.get("TABPFN_TOKEN") or env_vals.get("TABPFN_TOKEN") or ""
    if not tok:
        raise RuntimeError("Missing TABPFN_TOKEN in environment or .env.")
    return tok


class OfficialPriorLabsMCPClient:
    """JSON-RPC 2.0 Streamable HTTP client for Prior Labs' hosted TabPFN MCP server."""

    def __init__(self, endpoint: str = DEFAULT_MCP_URL, token: str | None = None, timeout_s: float = 45.0) -> None:
        self.endpoint = endpoint
        self.token = token or _load_tabpfn_token()
        self.timeout_s = timeout_s
        self.session_id: str | None = None
        self._req_id = 0

    def _headers(self) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            h["mcp-session-id"] = self.session_id
        return h

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        with httpx.Client(timeout=self.timeout_s) as hc:
            resp = hc.post(self.endpoint, json=payload, headers=self._headers())
            resp.raise_for_status()
            if "mcp-session-id" in resp.headers:
                self.session_id = resp.headers["mcp-session-id"]
            ctype = resp.headers.get("content-type", "")
            if "text/event-stream" in ctype:
                for line in resp.text.splitlines():
                    if line.startswith("data:"):
                        data = json.loads(line[5:].strip())
                        if "result" in data or "error" in data:
                            if "error" in data:
                                raise RuntimeError(f"MCP error: {data['error']}")
                            return data["result"]
                raise RuntimeError(f"No JSON-RPC payload in SSE stream: {resp.text[:300]}")
            data = resp.json()
            if "error" in data:
                raise RuntimeError(f"MCP error: {data['error']}")
            return data["result"]

    def initialize(self, client_name: str = "tinsel-mcp-client", client_version: str = "1.0.0") -> dict[str, Any]:
        res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": client_version},
            },
        )
        # Send initialized notification (best effort)
        try:
            with httpx.Client(timeout=self.timeout_s) as hc:
                hc.post(
                    self.endpoint,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                    headers=self._headers(),
                )
        except Exception:
            pass
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._rpc("tools/list", {})
        return list(res.get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise RuntimeError(f"MCP tool '{name}' returned error: {res}")
        # Prefer structuredContent when available, else parse text JSON cleanly
        if "structuredContent" in res and isinstance(res["structuredContent"], dict):
            return res["structuredContent"]
        for item in res.get("content", []):
            if item.get("type") == "text":
                txt = item.get("text", "")
                try:
                    return json.loads(txt)
                except Exception:
                    return {"text": txt}
        return res

    @staticmethod
    def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False).encode("utf-8")

    @staticmethod
    def _extract_upload_spec(uploads_list: list[dict[str, Any]], filename_prefix: str) -> tuple[str, dict[str, str]]:
        for entry in uploads_list:
            fname = str(entry.get("file", ""))
            if fname.startswith(filename_prefix):
                cmd = str(entry.get("upload_command", ""))
                urls = re.findall(r"(https://[^\s'\"]+)", cmd)
                url = entry.get("signed_url") or entry.get("url") or (urls[-1] if urls else "")
                headers: dict[str, str] = {}
                for h_line in re.findall(r"-H\s+'([^']+)'", cmd):
                    if ":" in h_line:
                        k, v = h_line.split(":", 1)
                        k_s, v_s = k.strip(), v.strip()
                        if k_s.lower() != "host":
                            headers[k_s] = v_s
                if "Content-Type" not in headers and "content-type" not in {k.lower() for k in headers}:
                    headers["Content-Type"] = "text/csv"
                if url:
                    return url, headers
        raise RuntimeError(f"Could not extract signed URL for '{filename_prefix}' from {uploads_list}")

    @staticmethod
    def _extract_download_url(pred_res: dict[str, Any]) -> str | None:
        for k in ("prediction_uri", "download_url", "predictions_url", "result_url", "signed_url"):
            if pred_res.get(k):
                return str(pred_res[k])
        for k in ("download_command", "next_step", "command"):
            val = pred_res.get(k)
            if isinstance(val, str):
                urls = re.findall(r"(https://[^\s'\"]+)", val)
                if urls:
                    return urls[-1]
        return None

    @staticmethod
    def _put_signed(url: str, data: bytes, headers: dict[str, str] | None = None) -> None:
        with httpx.Client(timeout=60.0) as hc:
            r = hc.put(url, content=data, headers=headers or {"Content-Type": "text/csv"})
            r.raise_for_status()

    @staticmethod
    def _get_signed_predictions(url: str, classes: list[str] | None = None) -> pd.DataFrame:
        with httpx.Client(timeout=60.0) as hc:
            r = hc.get(url)
            r.raise_for_status()
            txt = r.text.strip()
            if txt.startswith("[") or txt.startswith("{"):
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    if parsed and isinstance(parsed[0], list):
                        cols = [str(c) for c in classes] if classes and len(classes) == len(parsed[0]) else [f"col_{i}" for i in range(len(parsed[0]))]
                        return pd.DataFrame(parsed, columns=cols)
                    return pd.DataFrame({"pred": parsed})
                if isinstance(parsed, dict):
                    return pd.DataFrame(parsed)
            return pd.read_csv(io.BytesIO(r.content))

    def fit_and_predict_inline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | pd.DataFrame,
        X_test: pd.DataFrame,
        task: str = "classification",
        description: str = "tinsel_official_mcp_parity",
        max_poll_s: float = 90.0,
    ) -> dict[str, Any]:
        """Run complete official MCP pipeline: prepare_train -> PUT -> fit -> poll -> prepare_test -> PUT -> predict -> fetch."""
        t0 = time.perf_counter()
        init_res = self.initialize()
        tools = self.list_tools()

        prep_tr = self.call_tool("prepare_train_set_upload", {"x_format": "csv", "y_format": "csv", "description": description})
        train_upload_id = prep_tr["train_set_upload_id"]
        y_df = y_train.to_frame() if isinstance(y_train, pd.Series) else y_train

        if isinstance(prep_tr.get("uploads"), list):
            x_put_url, x_hdrs = self._extract_upload_spec(prep_tr["uploads"], "x_train")
            y_put_url, y_hdrs = self._extract_upload_spec(prep_tr["uploads"], "y_train")
        else:
            x_put_url = prep_tr.get("x_train_upload_url") or prep_tr.get("x_upload_url") or (prep_tr.get("upload_urls") or {}).get("x_train")
            y_put_url = prep_tr.get("y_train_upload_url") or prep_tr.get("y_upload_url") or (prep_tr.get("upload_urls") or {}).get("y_train")
            x_hdrs = {"Content-Type": "text/csv"}
            y_hdrs = {"Content-Type": "text/csv"}
        if not x_put_url or not y_put_url:
            raise RuntimeError(f"Unexpected prepare_train_set_upload keys: {list(prep_tr.keys())} -> {prep_tr}")

        self._put_signed(x_put_url, self._df_to_csv_bytes(X_train), x_hdrs)
        self._put_signed(y_put_url, self._df_to_csv_bytes(y_df), y_hdrs)

        fit_res = self.call_tool("fit", {"train_set_upload_id": train_upload_id, "task": task})
        fitted_train_id = fit_res["fitted_train_set_id"]

        deadline = time.perf_counter() + max_poll_s
        while True:
            st = self.call_tool("get_fit_status", {"fitted_train_set_id": fitted_train_id})
            status = str(st.get("status", "")).lower()
            if status in {"completed", "complete", "succeeded", "ready", "done"}:
                break
            if status in {"failed", "error"}:
                raise RuntimeError(f"Official MCP fit failed: {st}")
            if time.perf_counter() > deadline:
                raise TimeoutError(f"Official MCP fit polling timed out: {st}")
            time.sleep(float(st.get("retry_in_secs", 1.0)))

        prep_te = self.call_tool("prepare_test_set_upload", {"fitted_train_set_id": fitted_train_id, "x_format": "csv"})
        test_upload_id = prep_te["test_set_upload_id"]
        if isinstance(prep_te.get("uploads"), list):
            te_put_url, te_hdrs = self._extract_upload_spec(prep_te["uploads"], "x_test")
        else:
            te_put_url = prep_te.get("x_test_upload_url") or prep_te.get("x_upload_url") or (prep_te.get("upload_urls") or {}).get("x_test")
            te_hdrs = {"Content-Type": "text/csv"}
        if not te_put_url:
            raise RuntimeError(f"Unexpected prepare_test_set_upload keys: {list(prep_te.keys())} -> {prep_te}")
        self._put_signed(te_put_url, self._df_to_csv_bytes(X_test), te_hdrs)

        pred_res = self.call_tool("predict", {
            "test_set_upload_id": test_upload_id,
            "fitted_train_set_id": fitted_train_id,
            "task": task,
        })
        dl_url = self._extract_download_url(pred_res)
        while not dl_url:
            ft_id = pred_res.get("fitted_test_set_id")
            status = str(pred_res.get("status", "")).lower()
            if status in {"failed", "error"}:
                raise RuntimeError(f"Official MCP predict failed: {pred_res}")
            if not ft_id:
                raise RuntimeError(f"Unexpected predict response: {pred_res}")
            if time.perf_counter() > deadline:
                raise TimeoutError(f"Official MCP predict polling timed out: {pred_res}")
            time.sleep(float(pred_res.get("retry_in_secs", 1.0)))
            pred_res = self.call_tool("get_predict_result", {"fitted_test_set_id": ft_id})
            dl_url = self._extract_download_url(pred_res)

        meta = pred_res.get("metadata") or {}
        preds_df = self._get_signed_predictions(dl_url, classes=meta.get("classes"))
        latency_s = time.perf_counter() - t0
        return {
            "server_info": init_res.get("serverInfo"),
            "protocol_version": init_res.get("protocolVersion"),
            "tools": [t["name"] for t in tools],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "task": task,
            "fitted_train_set_id": fitted_train_id,
            "fitted_test_set_id": pred_res.get("fitted_test_set_id"),
            "server_metadata": meta,
            "latency_s": round(latency_s, 3),
            "prediction_columns": list(preds_df.columns),
            "predictions_head": preds_df.head(5).to_dict(orient="records"),
            "predictions_df": preds_df,
        }
