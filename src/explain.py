"""Explainability and diagnostic visualization module for PricePulse.

Integrates SHAP TreeExplainer feature attributions for pricing decisions,
computes price-vs-demand elasticity curves and revenue optimization frontiers,
and exports crisp benchmark visuals to assets/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data_loader import (
    CATEGORIES,
    CATEGORY_SPECS,
    get_category_cost_ratio,
    get_category_elasticity,
    load_pricing_data,
)
from src.model import (
    engineer_features,
    load_artifacts,
    predict_and_optimize_batch,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"

# Clean enterprise palette (light background, navy/indigo accents)
NAVY = "#0F172A"
INDIGO = "#4F46E5"
INDIGO_LIGHT = "#818CF8"
TEAL = "#0D9488"
SLATE = "#64748B"
BORDER = "#E2E8F0"
AMBER = "#D97706"
CORAL = "#E11D48"
BG_LIGHT = "#FFFFFF"

CATEGORY_COLORS = {
    "Electronics": "#4F46E5",
    "Apparel": "#0D9488",
    "Home & Kitchen": "#2563EB",
    "Beauty & Personal Care": "#DB2777",
    "Sports & Outdoors": "#D97706",
    "Grocery & Pantry": "#059669",
}

PRETTY_FEATURE_NAMES: Dict[str, str] = {
    "base_price": "Base Price ($)",
    "competitor_price": "Competitor Price ($)",
    "inventory_level": "Inventory Level",
    "click_rate": "Click-Through Rate",
    "order_count": "Order Count",
    "is_promo": "Active Promo",
    "price_ratio": "Base / Competitor Ratio",
    "price_gap": "Price Gap ($)",
    "demand_per_stock": "Demand / Stock Ratio",
    "click_order_signal": "CTR x Order Signal",
    "log_inventory": "Log Inventory",
    "log_orders": "Log Orders",
    "category_elasticity": "Category Elasticity",
    "cat_Electronics": "Category: Electronics",
    "cat_Apparel": "Category: Apparel",
    "cat_Home & Kitchen": "Category: Home & Kitchen",
    "cat_Beauty & Personal Care": "Category: Beauty",
    "cat_Sports & Outdoors": "Category: Sports",
    "cat_Grocery & Pantry": "Category: Grocery",
    "season_Spring": "Season: Spring",
    "season_Summer": "Season: Summer",
    "season_Fall": "Season: Fall",
    "season_Winter": "Season: Winter",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_LIGHT,
            "axes.facecolor": BG_LIGHT,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "grid.color": "#F1F5F9",
            "grid.linewidth": 0.9,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10.5,
        }
    )


def build_elasticity_curve_df(
    category: str,
    base_price: float,
    base_demand: float,
    inventory_level: Optional[float] = None,
    min_mult: float = 0.65,
    max_mult: float = 1.50,
    steps: int = 50,
) -> pd.DataFrame:
    """Build price-vs-demand and revenue curve for a single SKU or category."""
    elasticity = get_category_elasticity(category)
    cost_ratio = get_category_cost_ratio(category)
    unit_cost = base_price * cost_ratio

    multipliers = np.linspace(min_mult, max_mult, steps)
    prices = base_price * multipliers
    demand_uncapped = np.maximum(1.0, base_demand * np.power(multipliers, elasticity))
    if inventory_level is not None and inventory_level > 0:
        demand_realized = np.minimum(demand_uncapped, float(inventory_level))
    else:
        demand_realized = demand_uncapped

    revenue = prices * demand_realized
    gross_profit = (prices - unit_cost) * demand_realized

    return pd.DataFrame(
        {
            "price_multiplier": np.round(multipliers, 3),
            "price": np.round(prices, 2),
            "demand_uncapped": np.round(demand_uncapped, 1),
            "demand_realized": np.round(demand_realized, 1),
            "revenue": np.round(revenue, 2),
            "gross_profit": np.round(gross_profit, 2),
            "elasticity": elasticity,
        }
    )


def compute_single_sku_shap(
    sku_row: pd.DataFrame,
    model: Optional[Any] = None,
) -> Tuple[float, float, pd.DataFrame]:
    """Compute SHAP attribution breakdown for a single SKU row.

    Returns (base_value, predicted_price, contribution_df).
    """
    if model is None:
        model, _, _ = load_artifacts()
    X_row = engineer_features(sku_row)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_row)

    base_val = float(np.ravel(explainer.expected_value)[0])
    row_shap = np.ravel(shap_vals[0])
    pred_price = float(model.predict(X_row)[0])

    contrib_df = pd.DataFrame(
        {
            "feature": X_row.columns,
            "label": [PRETTY_FEATURE_NAMES.get(c, c) for c in X_row.columns],
            "value": X_row.iloc[0].to_numpy(),
            "shap_impact": np.round(row_shap, 3),
            "abs_impact": np.round(np.abs(row_shap), 3),
        }
    ).sort_values("abs_impact", ascending=False).reset_index(drop=True)

    return round(base_val, 2), round(pred_price, 2), contrib_df


def generate_shap_plots(
    model: Any,
    df_sample: pd.DataFrame,
    max_samples: int = 800,
) -> Tuple[Path, Path]:
    """Generate SHAP summary beeswarm and mean absolute importance charts."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()

    sample = df_sample.sample(n=min(max_samples, len(df_sample)), random_state=42)
    X_sample = engineer_features(sample)
    X_pretty = X_sample.rename(columns=PRETTY_FEATURE_NAMES)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # 1) Beeswarm summary plot
    summary_path = ASSETS_DIR / "shap_summary.png"
    fig = plt.figure(figsize=(10.5, 6.2), dpi=160)
    shap.summary_plot(
        shap_values,
        X_pretty,
        max_display=12,
        show=False,
        plot_size=None,
    )
    plt.title("SHAP Feature Impact on Optimal Price Prediction", pad=14, fontsize=13, fontweight="bold", color=NAVY)
    plt.xlabel("SHAP Value (Impact on Predicted Optimal Price in USD)", fontsize=10, color=NAVY)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=160, bbox_inches="tight", facecolor=BG_LIGHT)
    plt.close("all")

    # 2) Mean |SHAP| bar plot
    importance_path = ASSETS_DIR / "shap_importance.png"
    mean_abs = np.abs(shap_values).mean(axis=0)
    imp_df = (
        pd.DataFrame({"label": X_pretty.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(12)
        .sort_values("mean_abs_shap", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=160)
    bars = ax.barh(imp_df["label"], imp_df["mean_abs_shap"], color=INDIGO, alpha=0.92, height=0.68)
    ax.set_title("Global Feature Importance (Mean |SHAP Value|)", pad=14, loc="left")
    ax.set_xlabel("Mean Absolute Impact on Optimal Price ($)")
    ax.grid(axis="x", linestyle="--", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_v = float(imp_df["mean_abs_shap"].max())
    for bar, val in zip(bars, imp_df["mean_abs_shap"]):
        ax.text(val + max_v * 0.015, bar.get_y() + bar.get_height() / 2, f"${val:.2f}", va="center", fontsize=8.8, color=NAVY)

    plt.tight_layout()
    plt.savefig(importance_path, dpi=160, bbox_inches="tight", facecolor=BG_LIGHT)
    plt.close(fig)

    return summary_path, importance_path


def generate_elasticity_curves_plot() -> Path:
    """Plot normalized price-vs-demand elasticity curves across all 6 categories."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()

    fig, ax = plt.subplots(figsize=(9.8, 5.6), dpi=160)
    mults = np.linspace(0.70, 1.45, 80)

    for cat in CATEGORIES:
        eps = CATEGORY_SPECS[cat].elasticity
        demand_idx = 100.0 * np.power(mults, eps)
        ax.plot(
            mults * 100.0,
            demand_idx,
            label=f"{cat} (e = {eps:.2f})",
            color=CATEGORY_COLORS.get(cat, INDIGO),
            linewidth=2.3,
        )

    ax.axvline(100.0, color=SLATE, linestyle="--", linewidth=1.2, alpha=0.8, label="Baseline Price (100%)")
    ax.axhline(100.0, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_title("Price vs. Demand Elasticity Curves by Category", pad=14, loc="left")
    ax.set_xlabel("Relative Price (% of Base Price)")
    ax.set_ylabel("Indexed Demand Volume (Base = 100)")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor=BG_LIGHT, edgecolor=BORDER, fontsize=8.8, ncol=2)

    out_path = ASSETS_DIR / "elasticity_curves.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_LIGHT)
    plt.close(fig)
    return out_path


def generate_revenue_frontier_plot(df_sample: pd.DataFrame) -> Path:
    """Plot aggregate portfolio revenue & gross profit optimization frontier."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()

    sample = df_sample.sample(n=min(2500, len(df_sample)), random_state=42)
    base_price = sample["base_price"].astype(float).to_numpy()
    base_orders = sample["order_count"].astype(float).to_numpy()
    inv = sample["inventory_level"].astype(float).to_numpy()
    elasticities = sample["category"].map(get_category_elasticity).to_numpy()
    cost_ratios = sample["category"].map(get_category_cost_ratio).to_numpy()
    unit_cost = base_price * cost_ratios

    mults = np.linspace(0.75, 1.45, 55)
    revs = []
    profits = []
    stockout_rates = []
    for m in mults:
        p = base_price * m
        d = base_orders * np.power(m, elasticities)
        sold = np.minimum(d, inv)
        revs.append(np.sum(p * sold) / 1000.0)
        profits.append(np.sum((p - unit_cost) * sold) / 1000.0)
        stockout_rates.append(np.mean(d > inv) * 100.0)

    revs_arr = np.array(revs)
    profits_arr = np.array(profits)
    best_rev_idx = int(np.argmax(revs_arr))

    fig, ax1 = plt.subplots(figsize=(9.8, 5.5), dpi=160)
    ax1.plot(mults * 100, revs_arr, color=INDIGO, linewidth=2.6, label="Realized Revenue ($K)")
    ax1.plot(mults * 100, profits_arr, color=TEAL, linewidth=2.3, linestyle="-.", label="Gross Profit ($K)")
    ax1.axvline(100, color=SLATE, linestyle="--", linewidth=1.2, label="Static Price (100%)")
    ax1.scatter(
        [mults[best_rev_idx] * 100],
        [revs_arr[best_rev_idx]],
        color=CORAL,
        s=75,
        zorder=5,
        label=f"Peak Revenue ({mults[best_rev_idx]*100:.1f}%)",
    )

    ax1.set_title("Portfolio Revenue Optimization Frontier vs. Price Multiplier", pad=14, loc="left")
    ax1.set_xlabel("Uniform Price Level (% of Base Price)")
    ax1.set_ylabel("Simulated Revenue / Gross Profit ($ Thousands)")
    ax1.grid(True, linestyle="--", alpha=0.7)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ax2.plot(mults * 100, stockout_rates, color=AMBER, linewidth=1.9, linestyle=":", label="Stockout Risk (%)")
    ax2.set_ylabel("Stockout Risk (% of SKUs)", color=AMBER)
    ax2.tick_params(axis="y", labelcolor=AMBER)
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor=BG_LIGHT, edgecolor=BORDER, fontsize=8.4)

    out_path = ASSETS_DIR / "revenue_frontier.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_LIGHT)
    plt.close(fig)
    return out_path


def generate_static_vs_dynamic_plot(metrics: Dict[str, Any]) -> Path:
    """Plot category-level simulated revenue uplift from dynamic pricing."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()

    cat_summary = metrics.get("category_summary", {})
    cats = list(cat_summary.keys())
    uplifts = [cat_summary[c]["revenue_uplift_pct"] for c in cats]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    colors = [INDIGO if u >= 0 else CORAL for u in uplifts]
    bars = ax.bar(cats, uplifts, color=colors, width=0.58, alpha=0.92)
    ax.axhline(metrics["simulation"]["revenue_uplift_pct"], color=TEAL, linestyle="--", linewidth=1.6,
               label=f"Portfolio Avg: +{metrics['simulation']['revenue_uplift_pct']:.2f}%")

    ax.set_title("Simulated Revenue Uplift vs. Static Pricing by Category", pad=14, loc="left")
    ax.set_ylabel("Revenue Uplift (%)")
    ax.set_xticklabels(cats, rotation=16, ha="right", fontsize=9.2)
    ax.grid(axis="y", linestyle="--", alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor=BG_LIGHT, edgecolor=BORDER)

    for bar, val in zip(bars, uplifts):
        y_off = 0.25 if val >= 0 else -0.55
        ax.text(bar.get_x() + bar.get_width() / 2, val + y_off, f"{val:+.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=9, fontweight="bold", color=NAVY)

    out_path = ASSETS_DIR / "static_vs_dynamic_revenue.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_LIGHT)
    plt.close(fig)
    return out_path


def generate_model_comparison_plot(metrics: Dict[str, Any]) -> Path:
    """Plot Random Forest baseline vs. tuned XGBoost error metrics."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()

    rf = metrics["models"]["random_forest_baseline"]
    xgbm = metrics["models"]["xgboost_tuned"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=160)

    # Panel 1: MAE & RMSE
    labels = ["MAE ($)", "RMSE ($)"]
    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, [rf["mae"], rf["rmse"]], w, label="Random Forest Baseline", color="#94A3B8")
    b2 = axes[0].bar(x + w / 2, [xgbm["mae"], xgbm["rmse"]], w, label="XGBoost Tuned", color=INDIGO)
    axes[0].axhline(8.0, color=CORAL, linestyle="--", linewidth=1.2, label="MAE Target ($8.00)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Error (USD)")
    axes[0].set_title("Error Metrics (Lower is Better)", loc="left", fontsize=11.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(fontsize=8.2, frameon=True, facecolor=BG_LIGHT, edgecolor=BORDER)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"${h:.2f}", ha="center", va="bottom", fontsize=8.4, color=NAVY)

    # Panel 2: R2 & MAPE
    model_names = ["Random Forest", "XGBoost Tuned"]
    r2_vals = [rf["r2"] * 100.0, xgbm["r2"] * 100.0]
    b3 = axes[1].bar(model_names, r2_vals, color=["#94A3B8", TEAL], width=0.52)
    axes[1].set_ylim(max(90.0, min(r2_vals) - 3.0), 100.5)
    axes[1].set_ylabel("R² Score (%)")
    axes[1].set_title("Explained Variance R² (Higher is Better)", loc="left", fontsize=11.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    out_path = ASSETS_DIR / "model_comparison.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_LIGHT)
    plt.close(fig)
    return out_path


def generate_all_assets() -> Dict[str, str]:
    """Generate all diagnostic and explainability charts in assets/."""
    model, _, metrics = load_artifacts()
    df_full = load_pricing_data()

    shap_sum, shap_imp = generate_shap_plots(model, df_full)
    elast = generate_elasticity_curves_plot()
    frontier = generate_revenue_frontier_plot(df_full)
    uplift = generate_static_vs_dynamic_plot(metrics)
    comp = generate_model_comparison_plot(metrics)

    return {
        "shap_summary": str(shap_sum),
        "shap_importance": str(shap_imp),
        "elasticity_curves": str(elast),
        "revenue_frontier": str(frontier),
        "static_vs_dynamic_revenue": str(uplift),
        "model_comparison": str(comp),
    }


if __name__ == "__main__":
    paths = generate_all_assets()
    print("=== Generated PricePulse Visual Assets ===")
    for k, v in paths.items():
        print(f"  {k}: {v}")
