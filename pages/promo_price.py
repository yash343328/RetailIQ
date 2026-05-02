"""
pages/promo_price.py — Promotions & Price Elasticity Analysis
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.metrics import promo_impact
from models.ml_models import compute_price_elasticity

PALETTE = ["#6C63FF","#FF6B6B","#00D4AA","#FFB347","#45B7D1","#96CEB4"]


def show(df: pd.DataFrame):
    st.markdown("## 💰 Price & Promotion Analysis")
    if df.empty:
        st.warning("No data for selected filters."); return

    tab1, tab2 = st.tabs(["🎉 Promotion Impact", "📐 Price Elasticity"])

    # ── Tab 1: Promotion Impact ──────────────────────────────────────────────
    with tab1:
        promo_df = df[df["is_promo"]].copy()
        normal_df = df[~df["is_promo"]].copy()

        # KPIs
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Promo Days Revenue",
                  f"₹{promo_df['revenue'].sum()/1e6:.2f}M",
                  delta=f"{len(promo_df['promo_name'].unique())} events")
        k2.metric("Non-Promo Revenue", f"₹{normal_df['revenue'].sum()/1e6:.2f}M")
        k3.metric("Avg Promo Basket", f"₹{promo_df['revenue'].mean():,.0f}")
        k4.metric("Avg Normal Basket", f"₹{normal_df['revenue'].mean():,.0f}")

        st.markdown("---")

        # Revenue per promo event
        if not promo_df.empty:
            event_rev = (
                promo_df.groupby("promo_name")["revenue"]
                .sum().reset_index()
                .sort_values("revenue", ascending=True)
            )
            fig_event = go.Figure(go.Bar(
                x=event_rev["revenue"], y=event_rev["promo_name"],
                orientation="h",
                marker=dict(
                    color=event_rev["revenue"],
                    colorscale=[[0,"#2D3154"],[0.5,"#6C63FF"],[1,"#FF6B6B"]],
                    showscale=False,
                ),
                text=event_rev["revenue"].apply(lambda x: f"₹{x/1e6:.2f}M"),
                textposition="outside",
            ))
            fig_event.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=420, margin=dict(l=0,r=80,t=10,b=0),
                xaxis=dict(showgrid=False, showticklabels=False),
                yaxis=dict(gridcolor="#1E2340"),
                title="Revenue by Promotion Event",
            )
            st.plotly_chart(fig_event, use_container_width=True)

            # Promo uplift by category
            uplift = df.groupby(["category","is_promo"])["revenue"].mean().reset_index()
            uplift["type"] = uplift["is_promo"].map({True:"Promo","False":"Normal",False:"Normal"})
            fig_uplift = px.bar(
                uplift, x="category", y="revenue", color="type",
                barmode="group",
                color_discrete_map={"Promo":"#6C63FF","Normal":"#2D3154"},
                title="Avg Daily Revenue: Promo vs Non-Promo by Category",
            )
            fig_uplift.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=320, margin=dict(l=0,r=0,t=30,b=0),
                xaxis=dict(gridcolor="#1E2340"),
                yaxis=dict(gridcolor="#1E2340", title="Avg Revenue/Day (₹)"),
                legend=dict(title=""),
            )
            st.plotly_chart(fig_uplift, use_container_width=True)

            # Discount distribution analysis
            c1, c2 = st.columns(2)
            with c1:
                disc_rev = df.groupby("discount_pct")["revenue"].mean().reset_index()
                fig_disc = go.Figure(go.Scatter(
                    x=disc_rev["discount_pct"], y=disc_rev["revenue"],
                    mode="lines+markers",
                    line=dict(color="#FF6B6B", width=2),
                    marker=dict(size=6),
                    fill="tozeroy", fillcolor="rgba(255,107,107,0.08)",
                ))
                fig_disc.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#9BA3C7", family="DM Sans"),
                    height=260, margin=dict(l=0,r=0,t=30,b=0),
                    xaxis=dict(gridcolor="#1E2340", title="Discount %"),
                    yaxis=dict(gridcolor="#1E2340", title="Avg Revenue/Txn (₹)"),
                    title="Revenue vs Discount Level",
                )
                st.plotly_chart(fig_disc, use_container_width=True)

            with c2:
                disc_qty = df.groupby("discount_pct")["quantity"].mean().reset_index()
                fig_dq = go.Figure(go.Bar(
                    x=disc_qty["discount_pct"], y=disc_qty["quantity"],
                    marker=dict(
                        color=disc_qty["quantity"],
                        colorscale=[[0,"#2D3154"],[1,"#00D4AA"]],
                    ),
                ))
                fig_dq.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#9BA3C7", family="DM Sans"),
                    height=260, margin=dict(l=0,r=0,t=30,b=0),
                    xaxis=dict(gridcolor="#1E2340", title="Discount %"),
                    yaxis=dict(gridcolor="#1E2340", title="Avg Quantity"),
                    title="Avg Quantity Sold vs Discount",
                )
                st.plotly_chart(fig_dq, use_container_width=True)

    # ── Tab 2: Price Elasticity ──────────────────────────────────────────────
    with tab2:
        st.markdown("**Price Elasticity** = % change in quantity demanded / % change in price")
        st.markdown("Computed using log-log OLS regression: `log(Qty) ~ log(Price)`")

        with st.spinner("Computing price elasticity per category…"):
            elas_df = compute_price_elasticity(df)

        if elas_df.empty:
            st.warning("Insufficient data for elasticity computation."); return

        # Waterfall-style bar
        fig_el = go.Figure(go.Bar(
            x=elas_df["category"],
            y=elas_df["elasticity"],
            marker=dict(
                color=elas_df["elasticity"].apply(
                    lambda x: "#FF6B6B" if x < -1 else ("#FFB347" if x < 0 else "#00D4AA")
                ),
            ),
            text=elas_df["elasticity"].apply(lambda x: f"{x:.3f}"),
            textposition="outside",
        ))
        fig_el.add_hline(y=-1, line_dash="dot", line_color="#9BA3C7",
                         annotation_text="Elastic threshold (−1)",
                         annotation_position="right")
        fig_el.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=360, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340", title="Price Elasticity", zeroline=True,
                       zerolinecolor="#2D3154"),
            title="Price Elasticity of Demand by Category",
        )
        st.plotly_chart(fig_el, use_container_width=True)

        # Table
        elas_display = elas_df.copy()
        elas_display["avg_price"] = elas_display["avg_price"].apply(lambda x: f"₹{x:,.0f}")
        elas_display.columns = ["Category","Elasticity","R²","Type","Avg Price","Recommendation"]
        st.dataframe(elas_display, use_container_width=True, hide_index=True)

        st.info("💡 **Elastic** (|e| > 1): A price increase leads to proportionally larger demand drop. "
                "Consider promotions to drive volume. "
                "**Inelastic** (|e| < 1): Demand is relatively insensitive to price — margin optimization opportunity.")
