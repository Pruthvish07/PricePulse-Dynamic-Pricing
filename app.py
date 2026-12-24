"""PricePulse - Adaptive Dynamic Pricing & Revenue Optimization SaaS Dashboard.

Four-tab interactive Streamlit app with Light Mode default and Dark Mode toggle:
  (a) Live Pricing Console
  (b) Elasticity & Revenue Uplift
  (c) Flash-Sale & Anomaly Alerts
  (d) KPI Benchmarks & Model Explainability
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_loader import (
    CATEGORIES,
    INPUT_COLUMNS,
    SEASONS,
    get_category_elasticity,
    load_sample_batch,
)
from src.explain import build_elasticity_curve_df, compute_single_sku_shap
from src.model import (
    detect_flash_sale_spikes,
    load_artifacts,
    predict_and_optimize_batch,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"

st.set_page_config(
    page_title="PricePulse | Dynamic Pricing Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading PricePulse ML engine...")
def get_engine() -> tuple[Any, Dict[str, Any], Dict[str, Any]]:
    return load_artifacts()


def get_theme_palette(dark: bool) -> Dict[str, str]:
    if dark:
        return {
            "bg": "#0B1120",
            "surface": "#111827",
            "surface_alt": "#1E293B",
            "border": "#334155",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "primary": "#6366F1",
            "primary_hover": "#818CF8",
            "accent": "#14B8A6",
            "success_bg": "rgba(16, 185, 129, 0.14)",
            "success_text": "#34D399",
            "warn_bg": "rgba(245, 158, 11, 0.14)",
            "warn_text": "#FBBF24",
            "danger_bg": "rgba(244, 63, 94, 0.16)",
            "danger_text": "#FB7185",
            "plotly_template": "plotly_dark",
            "grid": "#1E293B",
        }
    return {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#64748B",
        "primary": "#4F46E5",
        "primary_hover": "#4338CA",
        "accent": "#0D9488",
        "success_bg": "#ECFDF5",
        "success_text": "#047857",
        "warn_bg": "#FFFBEB",
        "warn_text": "#B45309",
        "danger_bg": "#FFF1F2",
        "danger_text": "#BE123C",
        "plotly_template": "plotly_white",
        "grid": "#E2E8F0",
    }


def inject_theme_css(p: Dict[str, str]) -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {p['bg']};
            color: {p['text']};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {p['surface']};
            border-right: 1px solid {p['border']};
        }}
        section[data-testid="stSidebar"] * {{
            color: {p['text']};
        }}
        h1, h2, h3, h4, h5, p, span, label, li {{
            color: {p['text']};
        }}
        .stCaption, small {{
            color: {p['muted']} !important;
        }}
        /* Header Banner */
        .pp-hero {{
            background: linear-gradient(135deg, {p['surface']} 0%, {p['surface_alt']} 100%);
            border: 1px solid {p['border']};
            border-left: 5px solid {p['primary']};
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.1rem;
        }}
        .pp-hero-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {p['text']};
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }}
        .pp-hero-sub {{
            font-size: 0.94rem;
            color: {p['muted']};
            margin: 0;
        }}
        /* Metric Cards */
        .pp-card {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .pp-card-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p['muted']};
            margin-bottom: 0.35rem;
        }}
        .pp-card-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {p['text']};
            line-height: 1.2;
        }}
        .pp-card-delta {{
            font-size: 0.80rem;
            font-weight: 600;
            margin-top: 0.3rem;
        }}
        .pp-badge {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}
        .pp-badge-ok {{
            background-color: {p['success_bg']};
            color: {p['success_text']};
        }}
        .pp-badge-warn {{
            background-color: {p['warn_bg']};
            color: {p['warn_text']};
        }}
        .pp-badge-danger {{
            background-color: {p['danger_bg']};
            color: {p['danger_text']};
        }}
        /* Tabs styling */
        div[data-baseweb="tab-list"] {{
            gap: 0.35rem;
            border-bottom: 1px solid {p['border']};
        }}
        button[data-baseweb="tab"] {{
            background-color: transparent !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 0.55rem 0.95rem !important;
            font-weight: 600 !important;
            color: {p['muted']} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {p['primary']} !important;
            border-bottom: 2px solid {p['primary']} !important;
        }}
        /* Ensure inputs & metrics respect contrast */
        div[data-testid="stMetric"] {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }}
        div[data-testid="stMetricValue"] * {{
            color: {p['text']} !important;
        }}
        div[data-testid="stMetricLabel"] * {{
            color: {p['muted']} !important;
        }}
        .pp-divider {{
            height: 1px;
            background-color: {p['border']};
            margin: 1rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta_text: str,
    p: Dict[str, str],
    tone: str = "ok",
) -> None:
    badge_cls = {
        "ok": "pp-badge-ok",
        "warn": "pp-badge-warn",
        "danger": "pp-badge-danger",
    }.get(tone, "pp-badge-ok")
    st.markdown(
        f"""
        <div class="pp-card">
            <div class="pp-card-label">{label}</div>
            <div class="pp-card-value">{value}</div>
            <div class="pp-card-delta"><span class="pp-badge {badge_cls}">{delta_text}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, p: Dict[str, str], height: int = 390) -> go.Figure:
    fig.update_layout(
        template=p["plotly_template"],
        height=height,
        paper_bgcolor=p["surface"],
        plot_bgcolor=p["surface"],
        font=dict(color=p["text"], family="Inter, sans-serif"),
        margin=dict(l=45, r=25, t=48, b=45),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["text"]),
        ),
        xaxis=dict(gridcolor=p["grid"], zerolinecolor=p["grid"]),
        yaxis=dict(gridcolor=p["grid"], zerolinecolor=p["grid"]),
    )
    return fig


def init_session_state(model: Any, schema: Dict[str, Any]) -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "ml_weight" not in st.session_state:
        st.session_state.ml_weight = 0.70
    if "enable_inv_adj" not in st.session_state:
        st.session_state.enable_inv_adj = True
    if "enable_flash_surge" not in st.session_state:
        st.session_state.enable_flash_surge = True
    if "flash_surge_override" not in st.session_state:
        st.session_state.flash_surge_override = None
    if "batch_df" not in st.session_state:
        demo_df = load_sample_batch()
        st.session_state.batch_df = demo_df
        st.session_state.data_source = "Demo Batch (250 SKUs)"
        opt_df, latency_ms = predict_and_optimize_batch(demo_df, model=model, schema=schema)
        st.session_state.optimized_df = opt_df
        st.session_state.last_latency_ms = latency_ms


def run_batch_optimization(model: Any, schema: Dict[str, Any]) -> None:
    df = st.session_state.batch_df
    ml_w = float(st.session_state.ml_weight)
    comp_w = round(1.0 - ml_w, 2)
    opt_df, latency_ms = predict_and_optimize_batch(
        df,
        model=model,
        schema=schema,
        ml_weight=ml_w,
        competitor_weight=comp_w,
        enable_inventory_adj=bool(st.session_state.enable_inv_adj),
        enable_flash_surge=bool(st.session_state.enable_flash_surge),
        flash_surge_override=st.session_state.flash_surge_override,
    )
    st.session_state.optimized_df = opt_df
    st.session_state.last_latency_ms = latency_ms


def main() -> None:
    model, schema, metrics = get_engine()
    init_session_state(model, schema)

    # Sidebar Controls
    with st.sidebar:
        st.markdown("### ⚡ PricePulse Controls")
        st.caption("Adaptive Dynamic Pricing & Revenue Optimization Engine")

        dark_mode = st.toggle("Dark Mode", value=st.session_state.dark_mode)
        st.session_state.dark_mode = dark_mode
        p = get_theme_palette(dark_mode)

        st.markdown("---")
        st.markdown("**Competitor Blending Weights**")
        ml_w = st.slider(
            "ML Prediction Weight",
            min_value=0.30,
            max_value=1.00,
            value=float(st.session_state.ml_weight),
            step=0.05,
            help="Remaining weight is applied to competitor price (default: 70% ML / 30% Competitor).",
        )
        comp_w = round(1.0 - ml_w, 2)
        st.caption(f"Active Blend: **{int(ml_w * 100)}% ML / {int(comp_w * 100)}% Competitor**")
        st.session_state.ml_weight = ml_w

        st.markdown("**Optimization Multipliers**")
        st.session_state.enable_inv_adj = st.checkbox(
            "Inventory-Aware Scarcity Pricing",
            value=bool(st.session_state.enable_inv_adj),
        )
        st.session_state.enable_flash_surge = st.checkbox(
            "Flash-Sale Surge Protection",
            value=bool(st.session_state.enable_flash_surge),
        )

        if st.button("Re-run Batch Optimization", use_container_width=True, type="primary"):
            st.session_state.flash_surge_override = None
            run_batch_optimization(model, schema)
            st.toast(f"Optimized {len(st.session_state.optimized_df)} SKUs in {st.session_state.last_latency_ms:.1f} ms")

        st.markdown("---")
        st.caption(f"Active Dataset: **{st.session_state.data_source}**")
        st.caption(f"Last Latency: **{st.session_state.last_latency_ms:.1f} ms**")
        if st.session_state.flash_surge_override is not None:
            st.caption(f"Emergency Surge Override: **{st.session_state.flash_surge_override:.2f}x**")

    # Inject active theme CSS
    inject_theme_css(p)

    # Top Header Banner
    opt_df: pd.DataFrame = st.session_state.optimized_df
    static_rev = float(opt_df["static_revenue"].sum())
    dynamic_rev = float(opt_df["dynamic_revenue"].sum())
    batch_uplift = ((dynamic_rev - static_rev) / max(static_rev, 1e-6)) * 100.0
    flash_count = int(opt_df["is_flash_sale"].sum())

    st.markdown(
        f"""
        <div class="pp-hero">
            <div class="pp-hero-title">⚡ PricePulse — Adaptive Dynamic Pricing Engine</div>
            <p class="pp-hero-sub">
                XGBoost elasticity modeling · {int(st.session_state.ml_weight*100)}/{int((1-st.session_state.ml_weight)*100)} ML-Competitor blending ·
                Inventory scarcity pricing · Real-time flash-sale surge protection
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Portfolio KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active Batch SKUs", f"{len(opt_df):,}", st.session_state.data_source, p, "ok")
    with k2:
        render_kpi_card("Simulated Batch Revenue", f"${dynamic_rev:,.0f}", f"{batch_uplift:+.2f}% vs Static", p, "ok" if batch_uplift >= 0 else "danger")
    with k3:
        render_kpi_card("Flash-Sale Alerts", f"{flash_count}", "Active Demand Spikes" if flash_count else "Normal Traffic", p, "warn" if flash_count else "ok")
    with k4:
        render_kpi_card("Inference Latency", f"{st.session_state.last_latency_ms:.1f} ms", "Target < 1000 ms", p, "ok")

    st.markdown("")

    # Main 4 Tabs
    tab_console, tab_elasticity, tab_alerts, tab_benchmarks = st.tabs(
        [
            "🎯 Live Pricing Console",
            "📈 Elasticity & Revenue Uplift",
            "🚨 Flash-Sale & Anomaly Alerts",
            "📊 KPI Benchmarks & Explainability",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE PRICING CONSOLE
    # ------------------------------------------------------------------
    with tab_console:
        c_left, c_right = st.columns([1.2, 1.8])
        with c_left:
            st.markdown("#### Batch Data Ingestion")
            if st.button("Load 250-SKU Demo Batch", use_container_width=True):
                demo_df = load_sample_batch()
                st.session_state.batch_df = demo_df
                st.session_state.data_source = "Demo Batch (250 SKUs)"
                st.session_state.flash_surge_override = None
                run_batch_optimization(model, schema)
                st.rerun()

        with c_right:
            st.markdown("#### Upload Custom SKU CSV")
            uploaded = st.file_uploader(
                "Required columns: sku_id, category, base_price, competitor_price, inventory_level, click_rate, order_count, season, is_promo",
                type=["csv"],
                label_visibility="collapsed",
            )
            if uploaded is not None:
                try:
                    up_df = pd.read_csv(uploaded)
                    missing = [col for col in INPUT_COLUMNS if col not in up_df.columns]
                    if missing:
                        st.error(f"Missing required columns: {missing}")
                    else:
                        st.session_state.batch_df = up_df
                        st.session_state.data_source = f"Uploaded: {uploaded.name} ({len(up_df)} SKUs)"
                        st.session_state.flash_surge_override = None
                        run_batch_optimization(model, schema)
                        st.success(f"Loaded & optimized {len(up_df):,} SKUs in {st.session_state.last_latency_ms:.1f} ms")
                except Exception as exc:
                    st.error(f"Could not read CSV file: {exc}")

        # Filters + Results Table
        opt_df = st.session_state.optimized_df
        st.markdown("#### Batch Pricing Recommendations")
        f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
        with f1:
            cat_filter = st.multiselect("Filter Category", CATEGORIES, default=[])
        with f2:
            search_sku = st.text_input("Search SKU ID", placeholder="e.g. SKU-0104")
        with f3:
            only_flash = st.checkbox("Show Flash-Sale Alerts Only", value=False)

        view_df = opt_df.copy()
        if cat_filter:
            view_df = view_df[view_df["category"].isin(cat_filter)]
        if search_sku.strip():
            view_df = view_df[view_df["sku_id"].str.contains(search_sku.strip(), case=False, na=False)]
        if only_flash:
            view_df = view_df[view_df["is_flash_sale"]]

        display_cols = [
            "sku_id", "category", "season", "base_price", "competitor_price",
            "ml_predicted_price", "blended_price", "recommended_price",
            "price_change_pct", "inventory_level", "click_rate", "order_count",
            "spike_severity", "revenue_uplift_pct",
        ]
        st.dataframe(
            view_df[display_cols].rename(
                columns={
                    "sku_id": "SKU",
                    "category": "Category",
                    "season": "Season",
                    "base_price": "Base ($)",
                    "competitor_price": "Competitor ($)",
                    "ml_predicted_price": "ML Pred ($)",
                    "blended_price": "Blended ($)",
                    "recommended_price": "Recommended ($)",
                    "price_change_pct": "Delta (%)",
                    "inventory_level": "Stock",
                    "click_rate": "CTR",
                    "order_count": "Orders",
                    "spike_severity": "Alert",
                    "revenue_uplift_pct": "Rev Uplift (%)",
                }
            ),
            use_container_width=True,
            height=300,
        )
        csv_bytes = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Optimized Pricing CSV",
            data=csv_bytes,
            file_name="pricepulse_optimized_batch.csv",
            mime="text/csv",
        )

        # Interactive Single-SKU Simulator
        st.markdown('<div class="pp-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Interactive Single-SKU Price Simulator")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            sim_cat = st.selectbox("Category", CATEGORIES, index=0)
            sim_season = st.selectbox("Season", SEASONS, index=2)
            sim_promo = st.selectbox("Promotional Campaign", [0, 1], format_func=lambda x: "Active Promo" if x else "Standard")
        with sc2:
            sim_base = st.slider("Base Price ($)", 8.0, 700.0, 199.0, step=1.0)
            sim_comp = st.slider("Competitor Price ($)", 8.0, 750.0, 189.0, step=1.0)
            sim_inv = st.slider("Inventory Level (units)", 3, 500, 26, step=1)
        with sc3:
            sim_ctr = st.slider("Click-Through Rate (CTR)", 0.005, 0.35, 0.075, step=0.005, format="%.3f")
            sim_orders = st.slider("Recent Order Count", 1, 450, 58, step=1)

        sim_row = pd.DataFrame(
            [{
                "sku_id": "SIM-SKU",
                "category": sim_cat,
                "base_price": sim_base,
                "competitor_price": sim_comp,
                "inventory_level": sim_inv,
                "click_rate": sim_ctr,
                "order_count": sim_orders,
                "season": sim_season,
                "is_promo": sim_promo,
            }]
        )
        sim_opt, sim_ms = predict_and_optimize_batch(
            sim_row,
            model=model,
            schema=schema,
            ml_weight=float(st.session_state.ml_weight),
            competitor_weight=round(1.0 - float(st.session_state.ml_weight), 2),
            enable_inventory_adj=bool(st.session_state.enable_inv_adj),
            enable_flash_surge=bool(st.session_state.enable_flash_surge),
        )
        r = sim_opt.iloc[0]

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_kpi_card("Base Price", f"${r['base_price']:.2f}", f"Elasticity {r['elasticity']:.2f}", p, "ok")
        with m2:
            render_kpi_card("ML Prediction", f"${r['ml_predicted_price']:.2f}", f"{sim_ms:.2f} ms latency", p, "ok")
        with m3:
            render_kpi_card("Blended Price", f"${r['blended_price']:.2f}", f"{int(st.session_state.ml_weight*100)}/{int((1-st.session_state.ml_weight)*100)} Blend", p, "ok")
        with m4:
            tone = "ok" if r["price_change_pct"] >= 0 else "warn"
            render_kpi_card("Recommended", f"${r['recommended_price']:.2f}", f"{r['price_change_pct']:+.2f}% vs Base", p, tone)
        with m5:
            a_tone = "danger" if r["spike_severity"] == "CRITICAL" else ("warn" if r["spike_severity"] in ("HIGH", "WATCH") else "ok")
            render_kpi_card("Est. Rev Uplift", f"{r['revenue_uplift_pct']:+.1f}%", str(r["spike_severity"]), p, a_tone)

        # Live SHAP explanation for simulated SKU
        base_val, pred_val, contrib_df = compute_single_sku_shap(sim_row, model=model)
        top_c = contrib_df.head(8).sort_values("shap_impact", ascending=True)
        fig_shap = go.Figure(
            go.Bar(
                x=top_c["shap_impact"],
                y=top_c["label"],
                orientation="h",
                marker_color=[p["primary"] if v >= 0 else "#E11D48" for v in top_c["shap_impact"]],
                text=[f"{v:+.2f}" for v in top_c["shap_impact"]],
                textposition="outside",
            )
        )
        fig_shap.update_layout(
            title=f"Local SHAP Price Drivers (Baseline ${base_val:.2f} → ML Prediction ${pred_val:.2f})",
            xaxis_title="SHAP Impact on Predicted Optimal Price ($)",
        )
        st.plotly_chart(style_plotly(fig_shap, p, height=310), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: ELASTICITY & REVENUE UPLIFT
    # ------------------------------------------------------------------
    with tab_elasticity:
        opt_df = st.session_state.optimized_df
        st.markdown("#### Interactive Demand Elasticity & Revenue Curve")

        el_c1, el_c2 = st.columns([1.4, 2.6])
        with el_c1:
            sku_choices = opt_df["sku_id"].tolist()
            selected_sku = st.selectbox("Select SKU from Active Batch", sku_choices, index=0)
            sku_r = opt_df[opt_df["sku_id"] == selected_sku].iloc[0]
            st.markdown(
                f"""
                <div class="pp-card">
                    <div class="pp-card-label">Selected SKU Profile</div>
                    <div class="pp-card-value">{sku_r['sku_id']}</div>
                    <p style="font-size:0.88rem; margin-top:0.5rem; color:{p['muted']};">
                        Category: <b style="color:{p['text']};">{sku_r['category']}</b><br/>
                        Elasticity: <b style="color:{p['text']};">{sku_r['elasticity']:.2f}</b><br/>
                        Inventory: <b style="color:{p['text']};">{int(sku_r['inventory_level'])} units</b><br/>
                        Base Price: <b style="color:{p['text']};">${sku_r['base_price']:.2f}</b><br/>
                        Recommended: <b style="color:{p['primary']};">${sku_r['recommended_price']:.2f}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with el_c2:
            curve_df = build_elasticity_curve_df(
                category=str(sku_r["category"]),
                base_price=float(sku_r["base_price"]),
                base_demand=float(sku_r["order_count"]),
                inventory_level=float(sku_r["inventory_level"]),
            )
            fig_el = make_subplots(specs=[[{"secondary_y": True}]])
            fig_el.add_trace(
                go.Scatter(
                    x=curve_df["price"],
                    y=curve_df["demand_realized"],
                    name="Realized Demand (Stock-Capped)",
                    line=dict(color=p["accent"], width=2.8),
                ),
                secondary_y=False,
            )
            fig_el.add_trace(
                go.Scatter(
                    x=curve_df["price"],
                    y=curve_df["revenue"],
                    name="Projected Revenue ($)",
                    line=dict(color=p["primary"], width=2.8),
                ),
                secondary_y=True,
            )
            fig_el.add_vline(
                x=float(sku_r["base_price"]),
                line_dash="dash",
                line_color=p["muted"],
                annotation_text="Base",
            )
            fig_el.add_vline(
                x=float(sku_r["recommended_price"]),
                line_dash="solid",
                line_color="#E11D48",
                annotation_text="Dynamic",
            )
            fig_el.update_layout(title=f"Price vs. Demand & Revenue Frontier — {sku_r['sku_id']}")
            fig_el.update_xaxes(title_text="Price ($)")
            fig_el.update_yaxes(title_text="Expected Units Sold", secondary_y=False)
            fig_el.update_yaxes(title_text="Projected Revenue ($)", secondary_y=True)
            st.plotly_chart(style_plotly(fig_el, p, height=370), use_container_width=True)

        st.markdown("#### Static vs. Dynamic Revenue Comparison (Active Batch)")
        cat_agg = (
            opt_df.groupby("category", as_index=False)
            .agg(
                skus=("sku_id", "count"),
                static_revenue=("static_revenue", "sum"),
                dynamic_revenue=("dynamic_revenue", "sum"),
                stockout_static=("stockout_risk_static", "mean"),
                stockout_dynamic=("stockout_risk_dynamic", "mean"),
            )
        )
        cat_agg["uplift_pct"] = (
            (cat_agg["dynamic_revenue"] - cat_agg["static_revenue"])
            / cat_agg["static_revenue"].clip(lower=1e-6)
        ) * 100.0
        cat_agg["stockout_static_pct"] = cat_agg["stockout_static"] * 100.0
        cat_agg["stockout_dynamic_pct"] = cat_agg["stockout_dynamic"] * 100.0

        fig_rev = go.Figure()
        fig_rev.add_bar(
            x=cat_agg["category"],
            y=cat_agg["static_revenue"],
            name="Static Pricing Revenue ($)",
            marker_color="#94A3B8",
        )
        fig_rev.add_bar(
            x=cat_agg["category"],
            y=cat_agg["dynamic_revenue"],
            name="PricePulse Dynamic Revenue ($)",
            marker_color=p["primary"],
        )
        fig_rev.update_layout(
            barmode="group",
            title="Category Revenue: Static Baseline vs. PricePulse Dynamic Pricing",
            yaxis_title="Simulated Revenue ($)",
        )
        st.plotly_chart(style_plotly(fig_rev, p, height=360), use_container_width=True)

        st.dataframe(
            cat_agg[["category", "skus", "static_revenue", "dynamic_revenue", "uplift_pct", "stockout_static_pct", "stockout_dynamic_pct"]].round(2).rename(
                columns={
                    "category": "Category",
                    "skus": "SKUs",
                    "static_revenue": "Static Revenue ($)",
                    "dynamic_revenue": "Dynamic Revenue ($)",
                    "uplift_pct": "Uplift (%)",
                    "stockout_static_pct": "Static Stockout (%)",
                    "stockout_dynamic_pct": "Dynamic Stockout (%)",
                }
            ),
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # TAB 3: FLASH-SALE & ANOMALY ALERTS
    # ------------------------------------------------------------------
    with tab_alerts:
        st.markdown("#### Real-Time Flash-Sale & Demand Spike Detector")
        a_c1, a_c2, a_c3 = st.columns(3)
        with a_c1:
            ctr_sens = st.slider("CTR Spike Sensitivity", 0.70, 1.40, 1.00, step=0.05,
                                 help="Lower values trigger alerts earlier.")
        with a_c2:
            ord_sens = st.slider("Order Velocity Sensitivity", 0.70, 1.40, 1.00, step=0.05)
        with a_c3:
            emerg_mult = st.slider("Emergency Surge Multiplier", 1.02, 1.35, 1.12, step=0.01)

        spikes = detect_flash_sale_spikes(
            st.session_state.batch_df,
            baselines=schema["category_baselines"],
            ctr_sensitivity=ctr_sens,
            order_sensitivity=ord_sens,
        )
        alert_df = st.session_state.batch_df.copy()
        for col in spikes.columns:
            alert_df[col] = spikes[col].to_numpy()

        n_crit = int((alert_df["spike_severity"] == "CRITICAL").sum())
        n_high = int((alert_df["spike_severity"] == "HIGH").sum())
        n_watch = int((alert_df["spike_severity"] == "WATCH").sum())
        n_norm = int((alert_df["spike_severity"] == "NORMAL").sum())

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_kpi_card("Critical Spikes", str(n_crit), "Immediate Surge Recommended", p, "danger" if n_crit else "ok")
        with s2:
            render_kpi_card("High Spikes", str(n_high), "Elevated Demand Velocity", p, "warn" if n_high else "ok")
        with s3:
            render_kpi_card("Low-Stock Watch", str(n_watch), "Inventory < 20 Units", p, "warn" if n_watch else "ok")
        with s4:
            render_kpi_card("Normal SKUs", str(n_norm), "Within Baseline Range", p, "ok")

        if st.button(f"Apply Emergency {emerg_mult:.2f}x Multiplier to Active Flash-Sale SKUs", type="primary"):
            st.session_state.flash_surge_override = emerg_mult
            st.session_state.enable_flash_surge = True
            run_batch_optimization(model, schema)
            st.success(f"Applied {emerg_mult:.2f}x emergency surge multiplier across flagged SKUs!")
            st.rerun()

        sev_colors = {
            "CRITICAL": "#E11D48",
            "HIGH": "#D97706",
            "WATCH": "#6366F1",
            "NORMAL": "#0D9488",
        }
        fig_sp = px.scatter(
            alert_df,
            x="click_rate",
            y="order_count",
            color="spike_severity",
            size="spike_score",
            hover_data=["sku_id", "category", "inventory_level", "alert_reason", "suggested_surge_multiplier"],
            color_discrete_map=sev_colors,
            category_orders={"spike_severity": ["CRITICAL", "HIGH", "WATCH", "NORMAL"]},
            title="Demand Anomaly Map: Click-Through Rate vs. Order Count",
        )
        fig_sp.update_layout(xaxis_title="Click-Through Rate (CTR)", yaxis_title="Order Count")
        st.plotly_chart(style_plotly(fig_sp, p, height=390), use_container_width=True)

        st.markdown("#### Prioritized Spike Alert Queue")
        queue_df = alert_df[alert_df["spike_severity"] != "NORMAL"].sort_values("spike_score", ascending=False)
        st.dataframe(
            queue_df[
                ["sku_id", "category", "spike_severity", "spike_score", "ctr_vs_baseline",
                 "orders_vs_baseline", "inventory_level", "suggested_surge_multiplier", "alert_reason"]
            ].rename(
                columns={
                    "sku_id": "SKU",
                    "category": "Category",
                    "spike_severity": "Severity",
                    "spike_score": "Spike Score",
                    "ctr_vs_baseline": "CTR x Base",
                    "orders_vs_baseline": "Orders x Base",
                    "inventory_level": "Stock",
                    "suggested_surge_multiplier": "Suggested Mult",
                    "alert_reason": "Trigger Reason",
                }
            ),
            use_container_width=True,
            height=290,
        )

    # ------------------------------------------------------------------
    # TAB 4: KPI BENCHMARKS & MODEL EXPLAINABILITY
    # ------------------------------------------------------------------
    with tab_benchmarks:
        st.markdown("#### Holdout Benchmark KPIs (10,000 Test Rows)")
        kt = metrics["kpi_targets"]
        sim = metrics["simulation"]
        art = metrics["artifacts"]
        xgb_m = metrics["models"]["xgboost_tuned"]
        rf_m = metrics["models"]["random_forest_baseline"]

        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            render_kpi_card("XGBoost MAE", f"${xgb_m['mae']:.2f}", f"Target < $8.00 | -{metrics['mae_improvement_vs_rf_pct']:.1f}% vs RF", p, "ok" if kt["mae_passed"] else "danger")
        with b2:
            render_kpi_card("Revenue Uplift", f"+{sim['revenue_uplift_pct']:.2f}%", f"Profit +{sim['profit_uplift_pct']:.2f}% vs Static", p, "ok")
        with b3:
            render_kpi_card("Stockout Reduction", f"-{sim['stockout_reduction_pct']:.1f}%", f"{sim['stockout_rate_static_pct']:.1f}% → {sim['stockout_rate_dynamic_pct']:.1f}%", p, "ok")
        with b4:
            render_kpi_card("Single Latency", f"{xgb_m['single_latency_ms']:.2f} ms", "Target < 1000 ms", p, "ok" if kt["latency_passed"] else "danger")
        with b5:
            render_kpi_card("Model Artifacts", f"{art['total_models_mb']:.2f} MB", "Target < 20 MB", p, "ok" if art["under_20mb"] else "danger")

        st.markdown("")
        comp_df = pd.DataFrame(
            [
                {
                    "Model": "Random Forest Regressor (Baseline)",
                    "MAE ($)": rf_m["mae"],
                    "RMSE ($)": rf_m["rmse"],
                    "R²": rf_m["r2"],
                    "MAPE (%)": rf_m["mape_pct"],
                    "Single Latency (ms)": rf_m["single_latency_ms"],
                    "Batch 10k Latency (ms)": rf_m["batch_latency_ms"],
                    "Artifact Size (MB)": art["rf_model_mb"],
                },
                {
                    "Model": "XGBoost Regressor (Tuned Primary)",
                    "MAE ($)": xgb_m["mae"],
                    "RMSE ($)": xgb_m["rmse"],
                    "R²": xgb_m["r2"],
                    "MAPE (%)": xgb_m["mape_pct"],
                    "Single Latency (ms)": xgb_m["single_latency_ms"],
                    "Batch 10k Latency (ms)": xgb_m["batch_latency_ms"],
                    "Artifact Size (MB)": art["xgb_model_mb"],
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("#### SHAP Explainability & Diagnostic Visuals")
        v1, v2 = st.columns(2)
        shap_sum_path = ASSETS_DIR / "shap_summary.png"
        shap_imp_path = ASSETS_DIR / "shap_importance.png"
        model_comp_path = ASSETS_DIR / "model_comparison.png"
        rev_front_path = ASSETS_DIR / "revenue_frontier.png"
        elast_path = ASSETS_DIR / "elasticity_curves.png"
        uplift_path = ASSETS_DIR / "static_vs_dynamic_revenue.png"

        with v1:
            if shap_sum_path.exists():
                st.image(str(shap_sum_path), caption="SHAP Beeswarm Feature Attribution", use_container_width=True)
            if model_comp_path.exists():
                st.image(str(model_comp_path), caption="Baseline Random Forest vs. Tuned XGBoost", use_container_width=True)
            if elast_path.exists():
                st.image(str(elast_path), caption="Normalized Category Elasticity Curves", use_container_width=True)

        with v2:
            if shap_imp_path.exists():
                st.image(str(shap_imp_path), caption="Global Feature Importance (Mean |SHAP|)", use_container_width=True)
            if rev_front_path.exists():
                st.image(str(rev_front_path), caption="Portfolio Revenue Optimization Frontier", use_container_width=True)
            if uplift_path.exists():
                st.image(str(uplift_path), caption="Simulated Category Revenue Uplift vs. Static", use_container_width=True)


if __name__ == "__main__":
    main()
