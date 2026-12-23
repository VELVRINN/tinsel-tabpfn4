"""Generate the 400-row North Pole Holiday Workshop Inventory CSV (data/demo/workshop_inventory.csv)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "data" / "demo" / "workshop_inventory.csv"


def build_workshop_inventory(n_rows: int = 400, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    toy_types = np.array(["Wooden Train", "Clockwork Robot", "Plush Reindeer", "Puzzle Box", "Sled Kit"])
    shifts = np.array(["Morning", "Swing", "Night"])
    sku_prefixes = {
        "Wooden Train": "TRN",
        "Clockwork Robot": "RBT",
        "Plush Reindeer": "RND",
        "Puzzle Box": "PZL",
        "Sled Kit": "SLD",
    }

    picked_type = rng.choice(toy_types, size=n_rows, p=[0.24, 0.20, 0.22, 0.18, 0.16])
    picked_shift = rng.choice(shifts, size=n_rows, p=[0.42, 0.35, 0.23])
    # Assign 3 recurring SKU lots per toy_type (~15 distinct SKUs -> non-ID grouped codes)
    lot_num = rng.integers(1, 4, size=n_rows)
    toy_sku = [f"NP-{sku_prefixes[t]}-{lot:02d}" for t, lot in zip(picked_type, lot_num)]

    stock_on_hand = rng.integers(6, 115, size=n_rows)
    daily_demand_7d = np.round(rng.uniform(2.0, 16.0, size=n_rows), 2)
    supplier_lead_days = rng.integers(1, 11, size=n_rows)
    defect_base = np.where(picked_shift == "Night", 0.048, np.where(picked_shift == "Swing", 0.032, 0.020))
    quality_defect_rate = np.round(np.clip(defect_base + rng.normal(0.0, 0.014, size=n_rows), 0.005, 0.12), 4)

    # True days of usable cover vs lead time + safety buffer
    usable_stock = stock_on_hand * (1.0 - quality_defect_rate)
    days_cover = usable_stock / np.maximum(daily_demand_7d, 0.5)
    logit = 1.35 * (supplier_lead_days - days_cover) + 12.0 * (quality_defect_rate - 0.03) + np.where(picked_shift == "Night", 0.35, 0.0)
    prob_stockout = 1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 8.0)))
    stockout = np.where(rng.uniform(0.0, 1.0, size=n_rows) < prob_stockout, "Yes", "No")

    df = pd.DataFrame({
        "toy_sku": toy_sku,
        "toy_type": picked_type,
        "workshop_shift": picked_shift,
        "stock_on_hand": stock_on_hand,
        "daily_demand_7d": daily_demand_7d,
        "supplier_lead_days": supplier_lead_days,
        "quality_defect_rate": quality_defect_rate,
        "stockout_before_24th": stockout,
    })
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    return OUT_CSV


if __name__ == "__main__":
    p = build_workshop_inventory()
    df_chk = pd.read_csv(p)
    print(f"Wrote {p}: shape={df_chk.shape}, counts={df_chk['stockout_before_24th'].value_counts().to_dict()}")
