"""Dataset CSV resolution with zero-dependency processed-split fallback for fresh clones."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FALLBACK_DIR = Path(tempfile.gettempdir()) / "tinsel_clone_data"

BUILTIN_DATASETS = ("ecommerce_shipping", "maternal_health", "seoul_bike")


def resolve_dataset_csv(dataset_id: str) -> Path:
    """Return raw CSV path when present, or reconstruct full table from tracked processed splits."""
    raw_p = DATA_RAW / f"{dataset_id}.csv"
    if raw_p.exists():
        return raw_p
    if dataset_id == "workshop_inventory":
        ws_p = ROOT / "data" / "demo" / "workshop_inventory.csv"
        if ws_p.exists():
            return ws_p
    if dataset_id in BUILTIN_DATASETS:
        out_p = FALLBACK_DIR / f"{dataset_id}.csv"
        if out_p.exists() and out_p.stat().st_size > 0:
            return out_p
        FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
        parts = [pd.read_csv(DATA_PROC / dataset_id / f"{sp}.csv") for sp in ("train", "calib", "test")]
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        return out_p
    raise FileNotFoundError(f"Dataset CSV not found for '{dataset_id}'.")


def load_dataset_df(dataset_id: str) -> pd.DataFrame:
    """Load full table for dataset_id seamlessly in both raw workspace and fresh clones."""
    return pd.read_csv(resolve_dataset_csv(dataset_id))
