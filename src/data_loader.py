"""Data pipeline for PricePulse.

Loads retail/e-commerce pricing data from CSV or auto-generates a realistic
50,000-row multi-SKU dataset with demand-price elasticity curves and
simulated flash-sale spikes. Also exports a ready-to-test 250-SKU batch
for the Streamlit dashboard and FastAPI demos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FULL_DATASET_PATH = DATA_DIR / "pricing_dataset_50k.csv"
SAMPLE_BATCH_PATH = DATA_DIR / "sample_pricing_batch.csv"

REQUIRED_COLUMNS: List[str] = [
    "sku_id",
    "category",
    "base_price",
    "competitor_price",
    "inventory_level",
    "click_rate",
    "order_count",
    "season",
    "is_promo",
    "optimal_price",
    "timestamp",
]

INPUT_COLUMNS: List[str] = [
    "sku_id",
    "category",
    "base_price",
    "competitor_price",
    "inventory_level",
    "click_rate",
    "order_count",
    "season",
    "is_promo",
]

CATEGORIES: List[str] = [
    "Electronics",
    "Apparel",
    "Home & Kitchen",
    "Beauty & Personal Care",
    "Sports & Outdoors",
    "Grocery & Pantry",
]

SEASONS: List[str] = ["Spring", "Summer", "Fall", "Winter"]


@dataclass(frozen=True)
class CategorySpec:
    price_min: float
    price_max: float
    elasticity: float
    base_demand: float
    base_click_rate: float
    cost_ratio: float
    season_mult: Dict[str, float]


CATEGORY_SPECS: Dict[str, CategorySpec] = {
    "Electronics": CategorySpec(
        price_min=110.0,
        price_max=680.0,
        elasticity=-1.85,
        base_demand=38.0,
        base_click_rate=0.048,
        cost_ratio=0.64,
        season_mult={"Spring": 0.92, "Summer": 0.96, "Fall": 1.08, "Winter": 1.28},
    ),
    "Apparel": CategorySpec(
        price_min=28.0,
        price_max=145.0,
        elasticity=-1.55,
        base_demand=64.0,
        base_click_rate=0.062,
        cost_ratio=0.45,
        season_mult={"Spring": 1.05, "Summer": 0.98, "Fall": 1.12, "Winter": 1.18},
    ),
    "Home & Kitchen": CategorySpec(
        price_min=36.0,
        price_max=240.0,
        elasticity=-1.40,
        base_demand=46.0,
        base_click_rate=0.044,
        cost_ratio=0.52,
        season_mult={"Spring": 1.08, "Summer": 0.94, "Fall": 1.06, "Winter": 1.16},
    ),
    "Beauty & Personal Care": CategorySpec(
        price_min=16.0,
        price_max=98.0,
        elasticity=-1.25,
        base_demand=78.0,
        base_click_rate=0.068,
        cost_ratio=0.38,
        season_mult={"Spring": 1.04, "Summer": 1.06, "Fall": 1.02, "Winter": 1.14},
    ),
    "Sports & Outdoors": CategorySpec(
        price_min=42.0,
        price_max=290.0,
        elasticity=-1.60,
        base_demand=42.0,
        base_click_rate=0.052,
        cost_ratio=0.54,
        season_mult={"Spring": 1.18, "Summer": 1.26, "Fall": 0.94, "Winter": 0.88},
    ),
    "Grocery & Pantry": CategorySpec(
        price_min=8.0,
        price_max=46.0,
        elasticity=-1.10,
        base_demand=115.0,
        base_click_rate=0.075,
        cost_ratio=0.68,
        season_mult={"Spring": 1.00, "Summer": 1.02, "Fall": 1.04, "Winter": 1.08},
    ),
}


def get_category_elasticity(category: str) -> float:
    """Return baseline price elasticity of demand for a category."""
    spec = CATEGORY_SPECS.get(category)
    return spec.elasticity if spec else -1.50


def get_category_cost_ratio(category: str) -> float:
    """Return approximate unit cost ratio (cost / base_price) for a category."""
    spec = CATEGORY_SPECS.get(category)
    return spec.cost_ratio if spec else 0.55


def _month_to_season(months: np.ndarray) -> np.ndarray:
    seasons = np.empty(len(months), dtype=object)
    seasons[np.isin(months, [3, 4, 5])] = "Spring"
    seasons[np.isin(months, [6, 7, 8])] = "Summer"
    seasons[np.isin(months, [9, 10, 11])] = "Fall"
    seasons[np.isin(months, [12, 1, 2])] = "Winter"
    return seasons


def generate_synthetic_pricing_data(
    n_rows: int = 50_000,
    n_skus: int = 1_200,
    seed: int = 42,
    flash_sale_rate: float = 0.04,
) -> pd.DataFrame:
    """Generate a realistic multi-SKU e-commerce pricing dataset.

    Models constant-elasticity demand curves, seasonal swings, promotional
    windows, competitor price positioning, inventory scarcity pressure, and
    simulated flash-sale traffic spikes.
    """
    rng = np.random.default_rng(seed)

    # Create a persistent SKU catalog so SKU properties stay realistic across time.
    sku_ids_catalog = np.array([f"SKU-{i:04d}" for i in range(1, n_skus + 1)])
    cat_probs = np.array([0.18, 0.20, 0.16, 0.16, 0.15, 0.15])
    sku_categories = rng.choice(CATEGORIES, size=n_skus, p=cat_probs)

    sku_base_prices = np.empty(n_skus, dtype=float)
    sku_elasticity = np.empty(n_skus, dtype=float)
    sku_base_demand = np.empty(n_skus, dtype=float)
    sku_base_ctr = np.empty(n_skus, dtype=float)

    for idx, cat in enumerate(sku_categories):
        spec = CATEGORY_SPECS[cat]
        # Log-uniform distribution favors realistic mid-market price points.
        sku_base_prices[idx] = np.round(
            np.exp(rng.uniform(np.log(spec.price_min), np.log(spec.price_max))), 2
        )
        sku_elasticity[idx] = spec.elasticity * rng.uniform(0.88, 1.12)
        sku_base_demand[idx] = spec.base_demand * rng.uniform(0.65, 1.45)
        sku_base_ctr[idx] = spec.base_click_rate * rng.uniform(0.75, 1.35)

    # Sample transactions across the catalog over the past 365 days.
    sku_indices = rng.integers(0, n_skus, size=n_rows)
    start_ts = pd.Timestamp("2025-11-01 00:00:00")
    seconds_offset = rng.integers(0, 365 * 24 * 3600, size=n_rows)
    timestamps = start_ts + pd.to_timedelta(seconds_offset, unit="s")
    months = timestamps.month.to_numpy()
    seasons = _month_to_season(months)

    sku_id = sku_ids_catalog[sku_indices]
    category = sku_categories[sku_indices]
    base_price = sku_base_prices[sku_indices]
    elasticity = sku_elasticity[sku_indices]
    base_demand = sku_base_demand[sku_indices]
    base_ctr = sku_base_ctr[sku_indices]

    # Seasonal multiplier lookup
    season_mult = np.array(
        [CATEGORY_SPECS[c].season_mult[s] for c, s in zip(category, seasons)],
        dtype=float,
    )

    # Promotional flag (~18% of observations, higher during Q4)
    promo_prob = np.where(np.isin(months, [11, 12]), 0.28, 0.16)
    is_promo = (rng.random(n_rows) < promo_prob).astype(int)

    # Competitor price tracks base_price with realistic dispersion
    comp_ratio = np.clip(rng.normal(loc=0.99, scale=0.075, size=n_rows), 0.78, 1.24)
    # Occasional aggressive undercut by competitors
    undercut_mask = rng.random(n_rows) < 0.08
    comp_ratio[undercut_mask] *= rng.uniform(0.86, 0.94, size=undercut_mask.sum())
    competitor_price = np.round(base_price * comp_ratio, 2)

    # Simulated flash-sale / viral demand spikes
    is_flash_sale = rng.random(n_rows) < flash_sale_rate

    # Inventory level (units on hand); flash sales drain stock faster
    inventory_level = np.round(rng.lognormal(mean=4.4, sigma=0.72, size=n_rows)).astype(int)
    inventory_level = np.clip(inventory_level, 3, 600)
    inventory_level[is_flash_sale] = np.clip(
        np.round(inventory_level[is_flash_sale] * rng.uniform(0.25, 0.75, size=is_flash_sale.sum())).astype(int),
        3,
        180,
    )

    # Click-through rate responds to promos, seasonality, competitor gap, and flash-sale spikes
    comp_advantage = np.clip((competitor_price / base_price) - 1.0, -0.25, 0.25)
    click_rate = (
        base_ctr
        * season_mult
        * (1.0 + 0.42 * is_promo)
        * (1.0 + 0.55 * comp_advantage)
        * rng.normal(1.0, 0.14, size=n_rows)
    )
    click_rate[is_flash_sale] *= rng.uniform(2.3, 4.1, size=is_flash_sale.sum())
    click_rate = np.round(np.clip(click_rate, 0.005, 0.45), 4)

    # Demand / order count follows elasticity curve relative to competitor price
    # Higher competitor price -> higher demand for our SKU; promo & clicks lift orders.
    rel_price_factor = np.power(np.clip(base_price / competitor_price, 0.75, 1.30), elasticity)
    ctr_lift = np.clip(click_rate / np.maximum(base_ctr, 0.01), 0.4, 4.5)
    raw_orders = (
        base_demand
        * season_mult
        * (1.0 + 0.35 * is_promo)
        * rel_price_factor
        * np.power(ctr_lift, 0.52)
        * rng.normal(1.0, 0.12, size=n_rows)
    )
    raw_orders[is_flash_sale] *= rng.uniform(1.5, 2.4, size=is_flash_sale.sum())
    order_count = np.clip(np.round(raw_orders).astype(int), 1, 800)

    # Ground-truth optimal price combines:
    # 1) Elasticity-informed anchor around base price & competitor price
    # 2) Inventory scarcity premium (low stock -> raise price to prevent stockout)
    # 3) Excess inventory clearance discount (high stock -> lower price to move units)
    # 4) Demand velocity (click_rate & order_count) surge adjustment
    # 5) Promo discount vs. flash-sale scarcity surge
    scarcity_adj = np.where(
        inventory_level < 20,
        0.13,
        np.where(
            inventory_level < 50,
            0.07,
            np.where(inventory_level > 220, -0.07, np.where(inventory_level > 140, -0.03, 0.0)),
        ),
    )

    demand_ratio = np.clip(order_count / np.maximum(base_demand, 1.0), 0.3, 4.0)
    demand_adj = np.clip(0.08 * np.log(demand_ratio), -0.09, 0.18)

    ctr_ratio = np.clip(click_rate / np.maximum(base_ctr, 0.01), 0.4, 4.0)
    ctr_adj = np.clip(0.06 * np.log(ctr_ratio), -0.06, 0.14)

    # Less elastic categories support slightly higher margins
    elasticity_margin = np.clip((1.0 / np.abs(elasticity) - 0.60) * 0.18, -0.04, 0.08)

    promo_adj = -0.08 * is_promo
    flash_adj = np.where(is_flash_sale, 0.11, 0.0)

    anchor_price = 0.62 * base_price + 0.38 * competitor_price
    multiplier = (
        1.0
        + scarcity_adj
        + demand_adj
        + ctr_adj
        + elasticity_margin
        + promo_adj
        + flash_adj
        + rng.normal(0.0, 0.018, size=n_rows)
    )
    multiplier = np.clip(multiplier, 0.72, 1.48)
    optimal_price = np.round(anchor_price * multiplier, 2)

    df = pd.DataFrame(
        {
            "sku_id": sku_id,
            "category": category,
            "base_price": base_price,
            "competitor_price": competitor_price,
            "inventory_level": inventory_level,
            "click_rate": click_rate,
            "order_count": order_count,
            "season": seasons,
            "is_promo": is_promo,
            "optimal_price": optimal_price,
            "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def build_sample_batch(df: pd.DataFrame, n_samples: int = 250, seed: int = 42) -> pd.DataFrame:
    """Select a diverse 250-SKU batch including flash-sale spikes and low-stock SKUs."""
    # Flag likely spike rows so the demo batch visibly exercises Tab 3 alerts.
    ctr_thresh = df["click_rate"].quantile(0.95)
    ord_thresh = df["order_count"].quantile(0.92)
    is_spike = (df["click_rate"] >= ctr_thresh) | (df["order_count"] >= ord_thresh)
    is_low_stock = df["inventory_level"] < 25

    n_spike = min(28, int(is_spike.sum()))
    n_low = min(32, int((is_low_stock & ~is_spike).sum()))
    n_normal = max(0, n_samples - n_spike - n_low)

    spike_df = df[is_spike].sample(n=n_spike, random_state=seed)
    low_df = df[is_low_stock & ~is_spike].sample(n=n_low, random_state=seed)
    normal_df = df[~is_spike & ~is_low_stock].sample(n=n_normal, random_state=seed)

    batch = pd.concat([spike_df, low_df, normal_df], ignore_index=True)
    batch = batch.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return batch


def ensure_datasets(
    n_rows: int = 50_000,
    sample_size: int = 250,
    force_regenerate: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure the 50k dataset and 250-SKU sample batch exist on disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if force_regenerate or not FULL_DATASET_PATH.exists():
        df_full = generate_synthetic_pricing_data(n_rows=n_rows)
        df_full.to_csv(FULL_DATASET_PATH, index=False)
    else:
        df_full = pd.read_csv(FULL_DATASET_PATH)

    if force_regenerate or not SAMPLE_BATCH_PATH.exists():
        df_sample = build_sample_batch(df_full, n_samples=sample_size)
        df_sample.to_csv(SAMPLE_BATCH_PATH, index=False)
    else:
        df_sample = pd.read_csv(SAMPLE_BATCH_PATH)

    return df_full, df_sample


def load_pricing_data(csv_path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load pricing dataset from a custom path or default 50k dataset."""
    if csv_path is not None:
        return pd.read_csv(csv_path)
    df_full, _ = ensure_datasets()
    return df_full


def load_sample_batch() -> pd.DataFrame:
    """Load the ready-to-test 250-SKU sample batch."""
    if SAMPLE_BATCH_PATH.exists():
        return pd.read_csv(SAMPLE_BATCH_PATH)
    _, df_sample = ensure_datasets()
    return df_sample


if __name__ == "__main__":
    full_df, sample_df = ensure_datasets(force_regenerate=True)
    print(f"Generated full dataset: {FULL_DATASET_PATH} ({len(full_df):,} rows)")
    print(f"Generated sample batch: {SAMPLE_BATCH_PATH} ({len(sample_df):,} rows)")
    print("Columns:", list(full_df.columns))
    print(full_df.head(3).to_string(index=False))
