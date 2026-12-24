"""Modeling, optimization, and KPI simulation engine for PricePulse.

Trains a baseline Random Forest Regressor and a tuned XGBoost Regressor,
computes price elasticity of demand, applies 70/30 ML-competitor blending
with inventory-aware and flash-sale surge multipliers, and simulates revenue
uplift and stockout risk reduction versus static pricing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

from src.data_loader import (
    CATEGORIES,
    SEASONS,
    ensure_datasets,
    get_category_cost_ratio,
    get_category_elasticity,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
XGB_MODEL_PATH = MODELS_DIR / "xgb_pricing_model.joblib"
RF_MODEL_PATH = MODELS_DIR / "rf_baseline_model.joblib"
SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
METRICS_PATH = MODELS_DIR / "benchmark_metrics.json"

NUMERIC_FEATURES: List[str] = [
    "base_price",
    "competitor_price",
    "inventory_level",
    "click_rate",
    "order_count",
    "is_promo",
    "price_ratio",
    "price_gap",
    "demand_per_stock",
    "click_order_signal",
    "log_inventory",
    "log_orders",
    "category_elasticity",
]

CATEGORY_COLS: List[str] = [f"cat_{c}" for c in CATEGORIES]
SEASON_COLS: List[str] = [f"season_{s}" for s in SEASONS]
FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORY_COLS + SEASON_COLS


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic model feature matrix from raw pricing rows."""
    out = pd.DataFrame(index=df.index)

    base_price = df["base_price"].astype(float).clip(lower=0.01)
    comp_price = df["competitor_price"].astype(float).clip(lower=0.01)
    inventory = df["inventory_level"].astype(float).clip(lower=1.0)
    click_rate = df["click_rate"].astype(float).clip(lower=0.0)
    orders = df["order_count"].astype(float).clip(lower=0.0)
    is_promo = df["is_promo"].astype(int).clip(lower=0, upper=1)

    out["base_price"] = base_price
    out["competitor_price"] = comp_price
    out["inventory_level"] = inventory
    out["click_rate"] = click_rate
    out["order_count"] = orders
    out["is_promo"] = is_promo

    out["price_ratio"] = base_price / comp_price
    out["price_gap"] = base_price - comp_price
    out["demand_per_stock"] = orders / inventory
    out["click_order_signal"] = click_rate * orders
    out["log_inventory"] = np.log1p(inventory)
    out["log_orders"] = np.log1p(orders)
    out["category_elasticity"] = df["category"].map(get_category_elasticity).fillna(-1.50)

    for c in CATEGORIES:
        out[f"cat_{c}"] = (df["category"] == c).astype(float)
    for s in SEASONS:
        out[f"season_{s}"] = (df["season"] == s).astype(float)

    return out[FEATURE_COLUMNS]


def compute_inventory_multiplier(
    inventory_level: np.ndarray,
    expected_demand: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Inventory-aware scarcity/clearance adjustment multiplier.

    When expected_demand is supplied, incorporates continuous stock-coverage
    pressure (demand / inventory) so constrained SKUs move closer to their
    market-clearing price and avoid stockouts.
    """
    inv = np.asarray(inventory_level, dtype=float)
    base_mult = np.where(
        inv < 15,
        1.16,
        np.where(
            inv < 40,
            1.10,
            np.where(inv > 280, 0.89, np.where(inv > 160, 0.93, 1.00)),
        ),
    )
    if expected_demand is None:
        return base_mult

    dem = np.asarray(expected_demand, dtype=float)
    pressure = dem / np.maximum(inv, 1.0)
    scarcity_boost = np.where(
        pressure > 1.0,
        np.clip(0.16 * np.log1p(pressure - 1.0) + 0.08, 0.0, 0.28),
        np.where(pressure < 0.55, -0.07, 0.0),
    )
    combined = np.where(
        pressure > 1.0,
        np.maximum(base_mult, 1.0 + scarcity_boost),
        np.minimum(base_mult, 1.0 + scarcity_boost),
    )
    return np.clip(combined, 0.86, 1.36)


def compute_category_baselines(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute per-category baseline CTR and order thresholds for spike detection."""
    baselines: Dict[str, Dict[str, float]] = {}
    for cat in CATEGORIES:
        sub = df[df["category"] == cat]
        if sub.empty:
            continue
        baselines[cat] = {
            "ctr_mean": float(sub["click_rate"].mean()),
            "ctr_p95": float(sub["click_rate"].quantile(0.95)),
            "ctr_p98": float(sub["click_rate"].quantile(0.98)),
            "orders_mean": float(sub["order_count"].mean()),
            "orders_p92": float(sub["order_count"].quantile(0.92)),
            "orders_p97": float(sub["order_count"].quantile(0.97)),
            "elasticity": float(get_category_elasticity(cat)),
            "cost_ratio": float(get_category_cost_ratio(cat)),
        }
    return baselines


def detect_flash_sale_spikes(
    df: pd.DataFrame,
    baselines: Dict[str, Dict[str, float]],
    ctr_sensitivity: float = 1.0,
    order_sensitivity: float = 1.0,
) -> pd.DataFrame:
    """Identify flash-sale / viral demand spikes and severity scores."""
    ctr_vals = df["click_rate"].astype(float).to_numpy()
    ord_vals = df["order_count"].astype(float).to_numpy()
    inv_vals = df["inventory_level"].astype(float).to_numpy()
    cats = df["category"].astype(str).to_numpy()

    ctr_thresh = np.array(
        [baselines.get(c, {}).get("ctr_p95", 0.14) * ctr_sensitivity for c in cats],
        dtype=float,
    )
    ord_thresh = np.array(
        [baselines.get(c, {}).get("orders_p92", 120.0) * order_sensitivity for c in cats],
        dtype=float,
    )
    ctr_mean = np.array(
        [max(baselines.get(c, {}).get("ctr_mean", 0.05), 0.01) for c in cats],
        dtype=float,
    )
    ord_mean = np.array(
        [max(baselines.get(c, {}).get("orders_mean", 50.0), 1.0) for c in cats],
        dtype=float,
    )

    ctr_ratio = ctr_vals / ctr_mean
    ord_ratio = ord_vals / ord_mean
    spike_score = np.clip(0.55 * (ctr_vals / np.maximum(ctr_thresh, 0.01)) + 0.45 * (ord_vals / np.maximum(ord_thresh, 1.0)), 0.0, 4.0)

    is_ctr_spike = ctr_vals >= ctr_thresh
    is_ord_spike = ord_vals >= ord_thresh
    is_flash = is_ctr_spike | is_ord_spike

    severity = np.where(
        (is_ctr_spike & is_ord_spike) | (spike_score >= 1.35),
        "CRITICAL",
        np.where(is_flash, "HIGH", np.where(inv_vals < 20, "WATCH", "NORMAL")),
    )

    suggested_mult = np.where(
        severity == "CRITICAL",
        1.12,
        np.where(severity == "HIGH", 1.07, 1.00),
    )

    reason = np.where(
        is_ctr_spike & is_ord_spike,
        "CTR + Order Velocity Surge",
        np.where(
            is_ctr_spike,
            "Click-Rate Spike",
            np.where(
                is_ord_spike,
                "Order Volume Spike",
                np.where(inv_vals < 20, "Low-Stock Scarcity Watch", "Normal Demand"),
            ),
        ),
    )

    return pd.DataFrame(
        {
            "is_flash_sale": is_flash,
            "spike_severity": severity,
            "spike_score": np.round(spike_score, 3),
            "ctr_vs_baseline": np.round(ctr_ratio, 2),
            "orders_vs_baseline": np.round(ord_ratio, 2),
            "suggested_surge_multiplier": np.round(suggested_mult, 3),
            "alert_reason": reason,
        },
        index=df.index,
    )


def optimize_prices(
    df: pd.DataFrame,
    ml_predictions: np.ndarray,
    baselines: Dict[str, Dict[str, float]],
    ml_weight: float = 0.70,
    competitor_weight: float = 0.30,
    enable_inventory_adj: bool = True,
    enable_flash_surge: bool = True,
    flash_surge_override: Optional[float] = None,
) -> pd.DataFrame:
    """Apply competitor blending, inventory multipliers, and flash-sale surge guardrails."""
    base_price = df["base_price"].astype(float).to_numpy()
    comp_price = df["competitor_price"].astype(float).to_numpy()
    inv = df["inventory_level"].astype(float).to_numpy()
    cats = df["category"].astype(str).to_numpy()
    cost_ratios = np.array([get_category_cost_ratio(c) for c in cats], dtype=float)
    elasticities = np.array([get_category_elasticity(c) for c in cats], dtype=float)

    # 1) 70% ML prediction / 30% competitor price blending (normalized if weights changed)
    w_sum = max(ml_weight + competitor_weight, 1e-6)
    w_ml = ml_weight / w_sum
    w_comp = competitor_weight / w_sum
    blended_price = w_ml * np.asarray(ml_predictions, dtype=float) + w_comp * comp_price

    # 2) Inventory-aware scarcity/clearance adjustment
    base_orders = df["order_count"].astype(float).to_numpy()
    inv_mult = (
        compute_inventory_multiplier(inv, expected_demand=base_orders)
        if enable_inventory_adj
        else np.ones(len(df))
    )

    # 3) Flash-sale surge multiplier
    spike_info = detect_flash_sale_spikes(df, baselines)
    if enable_flash_surge:
        if flash_surge_override is not None:
            surge_mult = np.where(spike_info["is_flash_sale"].to_numpy(), float(flash_surge_override), 1.0)
        else:
            surge_mult = spike_info["suggested_surge_multiplier"].to_numpy()
    else:
        surge_mult = np.ones(len(df))

    # Apply combined multipliers with realistic commercial guardrails
    raw_combined_mult = np.clip(inv_mult * surge_mult, 0.85, 1.38)
    raw_rec_price = blended_price * raw_combined_mult

    # Guardrails: respect minimum margin above cost & reasonable bounds vs base price
    floor_price = np.maximum(base_price * cost_ratios * 1.08, base_price * 0.72)
    cap_price = base_price * np.where(spike_info["is_flash_sale"].to_numpy(), 1.60, 1.48)
    recommended_price = np.round(np.clip(raw_rec_price, floor_price, cap_price), 2)

    # Expected demand under recommended price via constant elasticity curve
    price_ratio = np.clip(recommended_price / np.maximum(base_price, 0.01), 0.65, 1.65)
    expected_demand_dynamic = np.clip(base_orders * np.power(price_ratio, elasticities), 1.0, 1200.0)

    # Static vs dynamic revenue (stock-capped)
    units_static = np.minimum(base_orders, inv)
    units_dynamic = np.minimum(expected_demand_dynamic, inv)
    rev_static = units_static * base_price
    rev_dynamic = units_dynamic * recommended_price
    uplift_pct = np.where(rev_static > 0, ((rev_dynamic - rev_static) / rev_static) * 100.0, 0.0)

    result = df.copy()
    result["ml_predicted_price"] = np.round(ml_predictions, 2)
    result["blended_price"] = np.round(blended_price, 2)
    result["inventory_multiplier"] = np.round(inv_mult, 3)
    result["surge_multiplier"] = np.round(surge_mult, 3)
    result["recommended_price"] = recommended_price
    result["price_change_pct"] = np.round(((recommended_price - base_price) / np.maximum(base_price, 0.01)) * 100.0, 2)
    result["elasticity"] = np.round(elasticities, 2)
    result["expected_demand_static"] = np.round(base_orders, 1)
    result["expected_demand_dynamic"] = np.round(expected_demand_dynamic, 1)
    result["static_revenue"] = np.round(rev_static, 2)
    result["dynamic_revenue"] = np.round(rev_dynamic, 2)
    result["revenue_uplift_pct"] = np.round(uplift_pct, 2)
    result["stockout_risk_static"] = (base_orders > inv).astype(int)
    result["stockout_risk_dynamic"] = (expected_demand_dynamic > inv).astype(int)
    result["is_flash_sale"] = spike_info["is_flash_sale"].to_numpy()
    result["spike_severity"] = spike_info["spike_severity"].to_numpy()
    result["spike_score"] = spike_info["spike_score"].to_numpy()
    result["ctr_vs_baseline"] = spike_info["ctr_vs_baseline"].to_numpy()
    result["orders_vs_baseline"] = spike_info["orders_vs_baseline"].to_numpy()
    result["alert_reason"] = spike_info["alert_reason"].to_numpy()
    return result


def simulate_revenue_kpis(
    df_test: pd.DataFrame,
    optimized_df: pd.DataFrame,
) -> Dict[str, float]:
    """Compute portfolio-level revenue uplift and stockout risk reduction KPIs."""
    static_rev = float(optimized_df["static_revenue"].sum())
    dynamic_rev = float(optimized_df["dynamic_revenue"].sum())
    revenue_uplift_pct = ((dynamic_rev - static_rev) / max(static_rev, 1e-6)) * 100.0

    # Also compute uncapped potential vs realized margin
    base_price = df_test["base_price"].astype(float).to_numpy()
    cost_ratios = np.array([get_category_cost_ratio(c) for c in df_test["category"]], dtype=float)
    unit_cost = base_price * cost_ratios
    inv = df_test["inventory_level"].astype(float).to_numpy()

    units_static = np.minimum(optimized_df["expected_demand_static"].to_numpy(), inv)
    units_dynamic = np.minimum(optimized_df["expected_demand_dynamic"].to_numpy(), inv)
    profit_static = float(np.sum(units_static * (base_price - unit_cost)))
    profit_dynamic = float(np.sum(units_dynamic * (optimized_df["recommended_price"].to_numpy() - unit_cost)))
    profit_uplift_pct = ((profit_dynamic - profit_static) / max(profit_static, 1e-6)) * 100.0

    # Stockout risk rate (% of SKUs whose demand exceeds inventory)
    stockout_rate_static = float(optimized_df["stockout_risk_static"].mean()) * 100.0
    stockout_rate_dynamic = float(optimized_df["stockout_risk_dynamic"].mean()) * 100.0
    stockout_reduction_pct = (
        ((stockout_rate_static - stockout_rate_dynamic) / max(stockout_rate_static, 1e-6)) * 100.0
    )

    avg_price_change_pct = float(optimized_df["price_change_pct"].mean())
    flash_sale_count = int(optimized_df["is_flash_sale"].sum())

    return {
        "static_revenue_total": round(static_rev, 2),
        "dynamic_revenue_total": round(dynamic_rev, 2),
        "revenue_uplift_pct": round(revenue_uplift_pct, 2),
        "static_profit_total": round(profit_static, 2),
        "dynamic_profit_total": round(profit_dynamic, 2),
        "profit_uplift_pct": round(profit_uplift_pct, 2),
        "stockout_rate_static_pct": round(stockout_rate_static, 2),
        "stockout_rate_dynamic_pct": round(stockout_rate_dynamic, 2),
        "stockout_reduction_pct": round(stockout_reduction_pct, 2),
        "avg_price_change_pct": round(avg_price_change_pct, 2),
        "flash_sale_alerts": flash_sale_count,
    }


def _evaluate_model(model: Any, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, float]:
    t0 = time.perf_counter()
    preds = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Single-row latency measurement (average over 20 calls)
    single_row = X_test.iloc[[0]]
    s0 = time.perf_counter()
    for _ in range(20):
        model.predict(single_row)
    single_ms = ((time.perf_counter() - s0) / 20.0) * 1000.0

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    mape = float(np.mean(np.abs((y_test - preds) / np.maximum(y_test, 1e-6))) * 100.0)

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
        "batch_latency_ms": round(elapsed_ms, 2),
        "single_latency_ms": round(single_ms, 2),
    }


def train_and_evaluate(force_regenerate_data: bool = False) -> Dict[str, Any]:
    """Train Random Forest baseline and tuned XGBoost model; save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_full, _ = ensure_datasets(force_regenerate=force_regenerate_data)

    X = engineer_features(df_full)
    y = df_full["optimal_price"].astype(float).to_numpy()

    idx_train, idx_test = train_test_split(
        np.arange(len(df_full)), test_size=0.20, random_state=42
    )
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    df_train = df_full.iloc[idx_train].reset_index(drop=True)
    df_test = df_full.iloc[idx_test].reset_index(drop=True)

    baselines = compute_category_baselines(df_train)

    # 1) Baseline Random Forest Regressor (kept compact so total models/ stays < 20 MB)
    rf_model = RandomForestRegressor(
        n_estimators=45,
        max_depth=11,
        min_samples_leaf=6,
        n_jobs=-1,
        random_state=42,
    )
    rf_model.fit(X_train, y_train)
    rf_metrics = _evaluate_model(rf_model, X_test, y_test)

    # 2) Tuned XGBoost Regressor
    xgb_model = xgb.XGBRegressor(
        n_estimators=320,
        max_depth=6,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=4,
        reg_alpha=0.1,
        reg_lambda=1.2,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    xgb_metrics = _evaluate_model(xgb_model, X_test, y_test)

    # 3) Optimize prices on holdout set using XGBoost predictions + 70/30 blending
    xgb_preds = xgb_model.predict(X_test)
    optimized_test = optimize_prices(
        df_test,
        xgb_preds,
        baselines=baselines,
        ml_weight=0.70,
        competitor_weight=0.30,
        enable_inventory_adj=True,
        enable_flash_surge=True,
    )
    sim_kpis = simulate_revenue_kpis(df_test, optimized_test)

    # Category-level breakdown for dashboard & README
    cat_summary: Dict[str, Dict[str, float]] = {}
    for cat in CATEGORIES:
        sub = optimized_test[optimized_test["category"] == cat]
        if sub.empty:
            continue
        s_rev = float(sub["static_revenue"].sum())
        d_rev = float(sub["dynamic_revenue"].sum())
        cat_summary[cat] = {
            "count": int(len(sub)),
            "avg_base_price": round(float(sub["base_price"].mean()), 2),
            "avg_recommended_price": round(float(sub["recommended_price"].mean()), 2),
            "elasticity": round(float(get_category_elasticity(cat)), 2),
            "revenue_uplift_pct": round(((d_rev - s_rev) / max(s_rev, 1e-6)) * 100.0, 2),
            "flash_alerts": int(sub["is_flash_sale"].sum()),
        }

    # Save lightweight serialized artifacts
    joblib.dump(xgb_model, XGB_MODEL_PATH, compress=3)
    joblib.dump(rf_model, RF_MODEL_PATH, compress=3)

    schema_payload = {
        "feature_columns": FEATURE_COLUMNS,
        "categories": CATEGORIES,
        "seasons": SEASONS,
        "category_baselines": baselines,
        "blending_weights": {"ml_weight": 0.70, "competitor_weight": 0.30},
    }
    SCHEMA_PATH.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    # Measure artifact sizes
    xgb_size_mb = XGB_MODEL_PATH.stat().st_size / (1024 * 1024)
    rf_size_mb = RF_MODEL_PATH.stat().st_size / (1024 * 1024)
    total_size_mb = xgb_size_mb + rf_size_mb

    benchmark_metrics: Dict[str, Any] = {
        "dataset_rows": int(len(df_full)),
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "models": {
            "random_forest_baseline": rf_metrics,
            "xgboost_tuned": xgb_metrics,
        },
        "kpi_targets": {
            "mae_target": "< $8.00",
            "mae_actual": xgb_metrics["mae"],
            "mae_passed": bool(xgb_metrics["mae"] < 8.0),
            "revenue_uplift_target": "10% - 20%",
            "revenue_uplift_actual_pct": sim_kpis["revenue_uplift_pct"],
            "stockout_reduction_target": "~15%",
            "stockout_reduction_actual_pct": sim_kpis["stockout_reduction_pct"],
            "latency_target": "< 1000 ms",
            "latency_actual_single_ms": xgb_metrics["single_latency_ms"],
            "latency_actual_batch_ms": xgb_metrics["batch_latency_ms"],
            "latency_passed": bool(xgb_metrics["single_latency_ms"] < 1000.0),
        },
        "simulation": sim_kpis,
        "category_summary": cat_summary,
        "artifacts": {
            "xgb_model_mb": round(xgb_size_mb, 2),
            "rf_model_mb": round(rf_size_mb, 2),
            "total_models_mb": round(total_size_mb, 2),
            "under_20mb": bool(total_size_mb < 20.0),
        },
        "blending_weights": {"ml_weight": 0.70, "competitor_weight": 0.30},
        "mae_improvement_vs_rf_pct": round(
            ((rf_metrics["mae"] - xgb_metrics["mae"]) / max(rf_metrics["mae"], 1e-6)) * 100.0, 2
        ),
    }
    METRICS_PATH.write_text(json.dumps(benchmark_metrics, indent=2), encoding="utf-8")
    return benchmark_metrics


def load_artifacts() -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Load trained XGBoost model, schema, and benchmark metrics."""
    if not (XGB_MODEL_PATH.exists() and SCHEMA_PATH.exists() and METRICS_PATH.exists()):
        train_and_evaluate()
    model = joblib.load(XGB_MODEL_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, schema, metrics


def predict_and_optimize_batch(
    df: pd.DataFrame,
    model: Optional[Any] = None,
    schema: Optional[Dict[str, Any]] = None,
    ml_weight: float = 0.70,
    competitor_weight: float = 0.30,
    enable_inventory_adj: bool = True,
    enable_flash_surge: bool = True,
    flash_surge_override: Optional[float] = None,
) -> Tuple[pd.DataFrame, float]:
    """Run batch pricing inference and return optimized DataFrame + latency in ms."""
    if model is None or schema is None:
        model, schema, _ = load_artifacts()

    t0 = time.perf_counter()
    X = engineer_features(df)
    preds = model.predict(X)
    optimized = optimize_prices(
        df,
        preds,
        baselines=schema["category_baselines"],
        ml_weight=ml_weight,
        competitor_weight=competitor_weight,
        enable_inventory_adj=enable_inventory_adj,
        enable_flash_surge=enable_flash_surge,
        flash_surge_override=flash_surge_override,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return optimized, round(latency_ms, 2)


if __name__ == "__main__":
    results = train_and_evaluate(force_regenerate_data=False)
    print("=== PricePulse Model Training & KPI Verification ===")
    print(f"RF Baseline  -> MAE: ${results['models']['random_forest_baseline']['mae']:.3f}, "
          f"RMSE: ${results['models']['random_forest_baseline']['rmse']:.3f}, "
          f"R2: {results['models']['random_forest_baseline']['r2']:.4f}")
    print(f"XGBoost Tuned-> MAE: ${results['models']['xgboost_tuned']['mae']:.3f}, "
          f"RMSE: ${results['models']['xgboost_tuned']['rmse']:.3f}, "
          f"R2: {results['models']['xgboost_tuned']['r2']:.4f}")
    print(f"MAE improvement vs RF: {results['mae_improvement_vs_rf_pct']:.2f}%")
    print(f"Single latency: {results['models']['xgboost_tuned']['single_latency_ms']:.2f} ms | "
          f"Batch (10k) latency: {results['models']['xgboost_tuned']['batch_latency_ms']:.2f} ms")
    print(f"Revenue uplift: {results['simulation']['revenue_uplift_pct']:.2f}% | "
          f"Profit uplift: {results['simulation']['profit_uplift_pct']:.2f}%")
    print(f"Stockout rate: {results['simulation']['stockout_rate_static_pct']:.2f}% (static) -> "
          f"{results['simulation']['stockout_rate_dynamic_pct']:.2f}% (dynamic) | "
          f"Reduction: {results['simulation']['stockout_reduction_pct']:.2f}%")
    print(f"Artifacts: XGB={results['artifacts']['xgb_model_mb']:.2f} MB, "
          f"RF={results['artifacts']['rf_model_mb']:.2f} MB, "
          f"Total={results['artifacts']['total_models_mb']:.2f} MB")
