"""
pages/model_insights.py — ML Model Explainability & Feature Importance
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from models.ml_models import compute_price_elasticity


def show(df: pd.DataFrame):
    st.markdown("## 🧪 Model Insights & Explainability")
    st.info("Understand what drives predictions — feature importance, model diagnostics, and statistical insights.", icon="🔬")

    if df.empty:
        st.warning("No data for selected filters."); return

    tab1, tab2, tab3 = st.tabs(["📊 Feature Analysis", "📉 Statistical Diagnostics", "🎯 What-If Simulator"])

    # ── Tab 1: Feature Analysis ──────────────────────────────────────────────
    with tab1:
        st.markdown("#### Revenue Drivers — Correlation Analysis")

        num_df = df[["revenue","quantity","unit_price","discount_pct","margin_pct","quantity"]].copy()
        num_df["day_of_week"] = df["date"].dt.dayofweek
        num_df["month"] = df["date"].dt.month
        num_df["is_promo"] = df["is_promo"].astype(int)
        num_df["is_weekend"] = (num_df["day_of_week"] >= 5).astype(int)
        corr = num_df.corr()

        fig_corr = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns, y=corr.columns,
            colorscale=[[0,"#FF6B6B"],[0.5,"#1A1D2E"],[1,"#6C63FF"]],
            zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in corr.values],
            texttemplate="%{text}", textfont=dict(size=9),
            showscale=True,
        ))
        fig_corr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=420, margin=dict(l=0,r=0,t=10,b=0),
            title="Correlation Matrix — Revenue & Features",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        # Revenue by day of week
        c1, c2 = st.columns(2)
        with c1:
            dow = df.groupby("day_name")["revenue"].mean().reset_index()
            day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            dow["day_name"] = pd.Categorical(dow["day_name"], categories=day_order, ordered=True)
            dow = dow.sort_values("day_name")
            fig_dow = go.Figure(go.Bar(
                x=dow["day_name"], y=dow["revenue"],
                marker=dict(
                    color=dow["revenue"],
                    colorscale=[[0,"#2D3154"],[1,"#6C63FF"]],
                ),
                text=dow["revenue"].apply(lambda x: f"₹{x:,.0f}"),
                textposition="outside",
            ))
            fig_dow.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=300, margin=dict(l=0,r=0,t=30,b=0),
                xaxis=dict(gridcolor="#1E2340"),
                yaxis=dict(gridcolor="#1E2340", showticklabels=False),
                title="Avg Revenue by Day of Week",
            )
            st.plotly_chart(fig_dow, use_container_width=True)

        with c2:
            month_rev = df.groupby("month_name")["revenue"].mean().reset_index()
            mon_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            month_rev["month_name"] = pd.Categorical(month_rev["month_name"], categories=mon_order, ordered=True)
            month_rev = month_rev.sort_values("month_name")
            fig_mon = go.Figure(go.Scatter(
                x=month_rev["month_name"], y=month_rev["revenue"],
                mode="lines+markers",
                line=dict(color="#FF6B6B", width=2),
                fill="tozeroy", fillcolor="rgba(255,107,107,0.08)",
                marker=dict(size=8),
            ))
            fig_mon.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=300, margin=dict(l=0,r=0,t=30,b=0),
                xaxis=dict(gridcolor="#1E2340"),
                yaxis=dict(gridcolor="#1E2340", showticklabels=False),
                title="Avg Revenue by Month (Seasonality)",
            )
            st.plotly_chart(fig_mon, use_container_width=True)

    # ── Tab 2: Statistical Diagnostics ───────────────────────────────────────
    with tab2:
        st.markdown("#### Revenue Distribution Analysis")

        c1, c2 = st.columns(2)
        with c1:
            # Box plot by category
            fig_box = go.Figure()
            for i, cat in enumerate(df["category"].unique()):
                cat_data = df[df["category"]==cat]["revenue"]
                clr = ["#6C63FF","#FF6B6B","#00D4AA","#FFB347","#45B7D1","#96CEB4"][i % 6]
                fig_box.add_trace(go.Box(
                    y=cat_data, name=cat,
                    marker_color=clr, line_color=clr, opacity=0.8,
                    boxmean="sd",
                ))
            fig_box.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=380, margin=dict(l=0,r=0,t=10,b=0),
                yaxis=dict(gridcolor="#1E2340", title="Revenue (₹)"),
                xaxis=dict(gridcolor="#1E2340"),
                showlegend=False,
                title="Revenue Distribution by Category",
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with c2:
            # Revenue histogram
            fig_hist = go.Figure(go.Histogram(
                x=df["revenue"].clip(upper=df["revenue"].quantile(0.99)),
                nbinsx=60,
                marker=dict(
                    color="#6C63FF", opacity=0.8,
                    line=dict(color="#0A0D1A", width=0.5),
                ),
            ))
            fig_hist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=380, margin=dict(l=0,r=0,t=10,b=0),
                xaxis=dict(gridcolor="#1E2340", title="Revenue per Transaction (₹)"),
                yaxis=dict(gridcolor="#1E2340", title="Count"),
                title="Transaction Revenue Distribution",
            )
            # Add mean/median lines
            mean_rev = df["revenue"].mean()
            median_rev = df["revenue"].median()
            fig_hist.add_vline(x=mean_rev, line_dash="dash", line_color="#FF6B6B",
                               annotation_text=f"Mean ₹{mean_rev:,.0f}")
            fig_hist.add_vline(x=median_rev, line_dash="dot", line_color="#00D4AA",
                               annotation_text=f"Median ₹{median_rev:,.0f}")
            st.plotly_chart(fig_hist, use_container_width=True)

        # Percentile stats
        pct_df = df["revenue"].describe(percentiles=[0.1,0.25,0.5,0.75,0.9,0.95,0.99]).reset_index()
        pct_df.columns = ["Statistic","Value"]
        pct_df["Value"] = pct_df["Value"].apply(lambda x: f"₹{x:,.2f}" if x > 1 else f"{x:.4f}")
        st.dataframe(pct_df, use_container_width=True, hide_index=True)

    # ── Tab 3: What-If Simulator ──────────────────────────────────────────────
    with tab3:
        st.markdown("#### 🎯 Revenue Scenario Simulator")
        st.markdown("Adjust levers and see predicted revenue impact.")

        elas_df = compute_price_elasticity(df)

        c1, c2 = st.columns(2)
        with c1:
            sim_cat = st.selectbox("Category", sorted(df["category"].unique()))
            price_change = st.slider("Price Change (%)", -30, 30, 0, step=5)
            volume_change = st.slider("Volume Change (%)", -30, 30, 0, step=5)
            promo_on = st.toggle("Apply Promotion Multiplier", value=False)
            promo_mult = st.slider("Promo Uplift Multiplier", 1.0, 3.0, 1.8, step=0.1) if promo_on else 1.0

        with c2:
            base_rev = df[df["category"]==sim_cat]["revenue"].sum()

            # Get elasticity for selected category
            cat_elas = elas_df[elas_df["category"]==sim_cat]["elasticity"].values
            elasticity = cat_elas[0] if len(cat_elas) > 0 else -0.5

            # Demand adjustment via elasticity
            demand_adj = 1 + (elasticity * price_change / 100)
            price_adj = 1 + price_change / 100
            volume_adj = 1 + volume_change / 100
            total_adj = price_adj * demand_adj * volume_adj * promo_mult

            new_rev = base_rev * total_adj
            delta_rev = new_rev - base_rev
            delta_pct = (delta_rev / base_rev) * 100

            st.markdown(f"""
            <div style="background:#1A1D2E;border:1px solid #2D3154;border-radius:12px;padding:1.5rem;margin-top:1rem;">
                <div style="font-size:0.85rem;color:#9BA3C7;">Base Revenue</div>
                <div style="font-size:1.4rem;color:#F0F2FF;font-weight:700;">₹{base_rev/1e6:.2f}M</div>
                <hr style="border-color:#2D3154;margin:0.8rem 0;">
                <div style="font-size:0.85rem;color:#9BA3C7;">Projected Revenue</div>
                <div style="font-size:1.8rem;font-weight:700;color:{'#00D4AA' if delta_rev >= 0 else '#FF6B6B'};">₹{new_rev/1e6:.2f}M</div>
                <div style="font-size:0.9rem;color:{'#00D4AA' if delta_rev >= 0 else '#FF6B6B'};">
                    {'▲' if delta_rev >= 0 else '▼'} ₹{abs(delta_rev)/1e6:.2f}M ({delta_pct:+.1f}%)
                </div>
                <hr style="border-color:#2D3154;margin:0.8rem 0;">
                <div style="font-size:0.8rem;color:#9BA3C7;">Price Elasticity (OLS): <b style="color:#FFB347">{elasticity:.3f}</b></div>
                <div style="font-size:0.8rem;color:#9BA3C7;">Demand Adjustment: <b style="color:#FFB347">{demand_adj:.3f}x</b></div>
                <div style="font-size:0.8rem;color:#9BA3C7;">Promo Multiplier: <b style="color:#FFB347">{promo_mult:.2f}x</b></div>
            </div>
            """, unsafe_allow_html=True)

        # Sensitivity analysis chart
        price_range = list(range(-30, 35, 5))
        projected = [base_rev * (1 + p/100) * (1 + elasticity * p/100) for p in price_range]
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(
            x=price_range, y=[p/1e6 for p in projected],
            mode="lines+markers",
            line=dict(color="#6C63FF", width=2),
            marker=dict(size=7),
            fill="tozeroy", fillcolor="rgba(108,99,255,0.07)",
        ))
        fig_sens.add_vline(x=0, line_dash="dot", line_color="#9BA3C7")
        fig_sens.add_vline(x=price_change, line_dash="dash", line_color="#FF6B6B",
                           annotation_text=f"Selected: {price_change:+d}%")
        fig_sens.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=300, margin=dict(l=0,r=0,t=30,b=0),
            xaxis=dict(gridcolor="#1E2340", title="Price Change (%)"),
            yaxis=dict(gridcolor="#1E2340", title="Projected Revenue (₹M)"),
            title=f"Revenue Sensitivity to Price — {sim_cat} (Elasticity: {elasticity:.2f})",
        )
        st.plotly_chart(fig_sens, use_container_width=True)
