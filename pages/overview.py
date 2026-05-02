"""
pages/overview.py — Executive Overview Dashboard
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.metrics import (compute_kpis, revenue_by_period,
                            category_performance, store_performance)

PALETTE = ["#6C63FF","#FF6B6B","#00D4AA","#FFB347","#45B7D1","#96CEB4"]


def show(df: pd.DataFrame, df_all: pd.DataFrame, date_range):
    st.markdown("## 🏠 Executive Overview")
    st.markdown("Real-time retail intelligence across all stores and categories.")

    if df.empty:
        st.warning("No data for the selected filters."); return

    kpis = compute_kpis(df)

    # ── KPI Row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric("💰 Total Revenue",
                  f"₹{kpis['total_revenue']/1e7:.2f}Cr",
                  help="Net revenue (incl. promos)")
    with k2:
        st.metric("📦 Total Orders", f"{kpis['total_orders']:,}")
    with k3:
        st.metric("👥 Unique Customers", f"{kpis['unique_customers']:,}")
    with k4:
        st.metric("💎 Avg Order Value", f"₹{kpis['avg_order_value']:,.0f}")
    with k5:
        st.metric("📊 Gross Margin", f"{kpis['overall_margin']:.1f}%")
    with k6:
        st.metric("🔄 Return Rate", f"{kpis['return_rate']:.2f}%")

    st.markdown("---")

    # ── Revenue trend + Category breakdown ───────────────────────────────────
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown('<div class="section-header">📈 Monthly Revenue Trend</div>', unsafe_allow_html=True)
        rev_m = revenue_by_period(df, "M")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(
            x=rev_m["date"], y=rev_m["revenue"],
            mode="lines+markers", name="Revenue",
            line=dict(color="#6C63FF", width=2.5),
            fill="tozeroy", fillcolor="rgba(108,99,255,0.08)",
            marker=dict(size=5),
        ), secondary_y=False)
        fig.add_trace(go.Bar(
            x=rev_m["date"], y=rev_m["profit"],
            name="Profit", marker_color="rgba(0,212,170,0.5)",
            opacity=0.7,
        ), secondary_y=True)
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            height=320, margin=dict(l=0,r=0,t=30,b=0),
            xaxis=dict(gridcolor="#1E2340", showgrid=True),
            yaxis=dict(gridcolor="#1E2340", title="Revenue (₹)"),
            yaxis2=dict(title="Profit (₹)", showgrid=False),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">🧩 Category Revenue Mix</div>', unsafe_allow_html=True)
        cat_df = category_performance(df)
        fig_pie = go.Figure(go.Pie(
            labels=cat_df["category"],
            values=cat_df["revenue"],
            hole=0.55,
            marker=dict(colors=PALETTE),
            textinfo="label+percent",
            textfont=dict(size=11),
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            showlegend=False, height=320,
            margin=dict(l=0,r=0,t=10,b=0),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Store Performance Map ─────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">🏪 Store Performance</div>', unsafe_allow_html=True)
        store_df = store_performance(df).head(5)
        fig_bar = go.Figure(go.Bar(
            x=store_df["revenue"], y=store_df["store_name"],
            orientation="h",
            marker=dict(
                color=store_df["revenue"],
                colorscale=[[0,"#2D3154"],[0.5,"#6C63FF"],[1,"#FF6B6B"]],
                showscale=False,
            ),
            text=store_df["revenue"].apply(lambda x: f"₹{x/1e6:.1f}M"),
            textposition="outside",
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=280, margin=dict(l=0,r=60,t=10,b=0),
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(gridcolor="#1E2340"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">📅 Revenue Heatmap (Day × Month)</div>', unsafe_allow_html=True)
        pivot = df.pivot_table(
            index="day_name", columns="month_name", values="revenue",
            aggfunc="sum", fill_value=0
        )
        day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        pivot = pivot.reindex([d for d in day_order if d in pivot.index])
        mon_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        pivot = pivot.reindex(columns=[m for m in mon_order if m in pivot.columns])

        fig_heat = go.Figure(go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index,
            colorscale=[[0,"#0E1117"],[0.3,"#2D3154"],[0.6,"#6C63FF"],[1,"#FF6B6B"]],
            showscale=True,
            hoverongaps=False,
            text=[[f"₹{v/1e6:.1f}M" for v in row] for row in pivot.values],
            texttemplate="%{text}",
            textfont=dict(size=9),
        ))
        fig_heat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=280, margin=dict(l=0,r=0,t=10,b=0),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    # ── Top metrics table ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">📋 Category Scorecard</div>', unsafe_allow_html=True)
    cat_df["revenue_fmt"] = cat_df["revenue"].apply(lambda x: f"₹{x/1e6:.2f}M")
    cat_df["profit_fmt"] = cat_df["profit"].apply(lambda x: f"₹{x/1e6:.2f}M")
    cat_df["margin_fmt"] = cat_df["avg_margin"].apply(lambda x: f"{x:.1f}%")
    display_df = cat_df[["category","revenue_fmt","profit_fmt","margin_fmt","orders","units"]].copy()
    display_df.columns = ["Category","Revenue","Profit","Margin %","Orders","Units Sold"]
    st.dataframe(display_df, use_container_width=True, hide_index=True,
                 column_config={
                     "Revenue": st.column_config.TextColumn("💰 Revenue"),
                     "Profit": st.column_config.TextColumn("📈 Profit"),
                 })
