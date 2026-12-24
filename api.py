"""FastAPI microservice for PricePulse Adaptive Dynamic Pricing Engine.

Exposes:
- GET  /health           -> Service health, loaded model info & KPI summary
- POST /price            -> Single or batch SKU pricing recommendation + latency
- POST /flash-sale-check -> Real-time spike / flash-sale anomaly detector
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data_loader import CATEGORIES, SEASONS
from src.model import detect_flash_sale_spikes, load_artifacts, predict_and_optimize_batch

app = FastAPI(
    title="PricePulse Dynamic Pricing API",
    description=(
        "Production-grade Adaptive Dynamic Pricing & Revenue Optimization microservice "
        "powered by tuned XGBoost, 70/30 competitor blending, inventory-aware pricing, "
        "and flash-sale surge detection."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load artifacts once at startup for sub-10ms inference latency.
_MODEL, _SCHEMA, _METRICS = load_artifacts()


class SKUInput(BaseModel):
    sku_id: str = Field(..., examples=["SKU-0104"])
    category: str = Field(..., examples=["Electronics"])
    base_price: float = Field(..., gt=0, examples=[199.99])
    competitor_price: float = Field(..., gt=0, examples=[189.50])
    inventory_level: int = Field(..., ge=1, examples=[28])
    click_rate: float = Field(..., ge=0.0, le=1.0, examples=[0.085])
    order_count: int = Field(..., ge=0, examples=[62])
    season: str = Field(default="Fall", examples=["Fall"])
    is_promo: int = Field(default=0, ge=0, le=1, examples=[0])


class PricingOptions(BaseModel):
    ml_weight: float = Field(default=0.70, ge=0.0, le=1.0)
    competitor_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    enable_inventory_adj: bool = True
    enable_flash_surge: bool = True
    flash_surge_override: Optional[float] = Field(default=None, ge=0.8, le=1.5)


class BatchPricingRequest(BaseModel):
    items: List[SKUInput] = Field(..., min_length=1, max_length=5000)
    options: Optional[PricingOptions] = None


class FlashSaleRequest(BaseModel):
    items: List[SKUInput] = Field(..., min_length=1, max_length=5000)
    ctr_sensitivity: float = Field(default=1.0, ge=0.5, le=2.0)
    order_sensitivity: float = Field(default=1.0, ge=0.5, le=2.0)


def _validate_categories_seasons(items: List[SKUInput]) -> None:
    for item in items:
        if item.category not in CATEGORIES:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported category '{item.category}'. Must be one of {CATEGORIES}.",
            )
        if item.season not in SEASONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported season '{item.season}'. Must be one of {SEASONS}.",
            )


def _items_to_df(items: List[SKUInput]) -> pd.DataFrame:
    return pd.DataFrame([item.model_dump() for item in items])


@app.get("/health", tags=["Monitoring"])
def health_check() -> Dict[str, Any]:
    """Return service status, artifact info, and headline KPI benchmarks."""
    return {
        "status": "healthy",
        "service": "PricePulse Dynamic Pricing API",
        "version": "1.0.0",
        "model_loaded": _MODEL is not None,
        "supported_categories": CATEGORIES,
        "supported_seasons": SEASONS,
        "kpi_summary": _METRICS.get("kpi_targets", {}),
        "artifacts": _METRICS.get("artifacts", {}),
    }


@app.post("/price", tags=["Pricing"])
def recommend_prices(
    payload: Union[BatchPricingRequest, SKUInput],
) -> Dict[str, Any]:
    """Recommend optimal dynamic prices for a single SKU or a batch of SKUs."""
    t0 = time.perf_counter()

    if isinstance(payload, SKUInput):
        items = [payload]
        opts = PricingOptions()
    else:
        items = payload.items
        opts = payload.options or PricingOptions()

    _validate_categories_seasons(items)
    df = _items_to_df(items)

    optimized_df, model_latency_ms = predict_and_optimize_batch(
        df,
        model=_MODEL,
        schema=_SCHEMA,
        ml_weight=opts.ml_weight,
        competitor_weight=opts.competitor_weight,
        enable_inventory_adj=opts.enable_inventory_adj,
        enable_flash_surge=opts.enable_flash_surge,
        flash_surge_override=opts.flash_surge_override,
    )

    recommendations = []
    for _, row in optimized_df.iterrows():
        recommendations.append(
            {
                "sku_id": row["sku_id"],
                "category": row["category"],
                "base_price": float(row["base_price"]),
                "competitor_price": float(row["competitor_price"]),
                "ml_predicted_price": float(row["ml_predicted_price"]),
                "blended_price": float(row["blended_price"]),
                "inventory_multiplier": float(row["inventory_multiplier"]),
                "surge_multiplier": float(row["surge_multiplier"]),
                "recommended_price": float(row["recommended_price"]),
                "price_change_pct": float(row["price_change_pct"]),
                "elasticity": float(row["elasticity"]),
                "expected_demand_static": float(row["expected_demand_static"]),
                "expected_demand_dynamic": float(row["expected_demand_dynamic"]),
                "static_revenue": float(row["static_revenue"]),
                "dynamic_revenue": float(row["dynamic_revenue"]),
                "revenue_uplift_pct": float(row["revenue_uplift_pct"]),
                "is_flash_sale": bool(row["is_flash_sale"]),
                "spike_severity": str(row["spike_severity"]),
                "alert_reason": str(row["alert_reason"]),
            }
        )

    total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    static_total = float(optimized_df["static_revenue"].sum())
    dynamic_total = float(optimized_df["dynamic_revenue"].sum())

    return {
        "count": len(recommendations),
        "model_latency_ms": model_latency_ms,
        "total_latency_ms": total_latency_ms,
        "blending_weights": {
            "ml_weight": opts.ml_weight,
            "competitor_weight": opts.competitor_weight,
        },
        "portfolio_summary": {
            "static_revenue": round(static_total, 2),
            "dynamic_revenue": round(dynamic_total, 2),
            "revenue_uplift_pct": round(((dynamic_total - static_total) / max(static_total, 1e-6)) * 100.0, 2),
            "flash_sale_alerts": int(optimized_df["is_flash_sale"].sum()),
        },
        "recommendations": recommendations,
    }


@app.post("/flash-sale-check", tags=["Anomaly Detection"])
def flash_sale_check(payload: Union[FlashSaleRequest, SKUInput]) -> Dict[str, Any]:
    """Detect demand spikes and flash-sale events with suggested surge multipliers."""
    t0 = time.perf_counter()

    if isinstance(payload, SKUInput):
        items = [payload]
        ctr_sens = 1.0
        ord_sens = 1.0
    else:
        items = payload.items
        ctr_sens = payload.ctr_sensitivity
        ord_sens = payload.order_sensitivity

    _validate_categories_seasons(items)
    df = _items_to_df(items)

    spikes_df = detect_flash_sale_spikes(
        df,
        baselines=_SCHEMA["category_baselines"],
        ctr_sensitivity=ctr_sens,
        order_sensitivity=ord_sens,
    )

    alerts = []
    for (_, raw_row), (_, sp_row) in zip(df.iterrows(), spikes_df.iterrows()):
        alerts.append(
            {
                "sku_id": raw_row["sku_id"],
                "category": raw_row["category"],
                "click_rate": float(raw_row["click_rate"]),
                "order_count": int(raw_row["order_count"]),
                "inventory_level": int(raw_row["inventory_level"]),
                "is_flash_sale": bool(sp_row["is_flash_sale"]),
                "spike_severity": str(sp_row["spike_severity"]),
                "spike_score": float(sp_row["spike_score"]),
                "ctr_vs_baseline": float(sp_row["ctr_vs_baseline"]),
                "orders_vs_baseline": float(sp_row["orders_vs_baseline"]),
                "suggested_surge_multiplier": float(sp_row["suggested_surge_multiplier"]),
                "alert_reason": str(sp_row["alert_reason"]),
            }
        )

    total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "count": len(alerts),
        "flash_sale_count": int(spikes_df["is_flash_sale"].sum()),
        "critical_count": int((spikes_df["spike_severity"] == "CRITICAL").sum()),
        "high_count": int((spikes_df["spike_severity"] == "HIGH").sum()),
        "latency_ms": total_latency_ms,
        "alerts": alerts,
    }
