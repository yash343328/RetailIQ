"""
pages/sales_analytics.py — Deep Sales Analytics
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.metrics import revenue_by_period, payment_mix

PALETTE = ["#6C63FF","#FF6B6B","#00D4AA","#FFB347","#45B7D1","#96CEB4"]


def show(df: pd.DataFrame):
    st.markdown("## 📈 Sales Analytics")
    if df.empty:
        st.warning("No data for selected filters."); return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Trend Analysis", "🔄 YoY Comparison", "💳 Payment Mix", "📦 Category Deep-Dive"]
    )

    # ── Tab 1: Trend ─────────────────────────────────────────────────────────
    with tab1:
        freq = st.radio("Granularity", ["Daily","Weekly","Monthly"], horizontal=True, index=2)
        freq_map = {"Daily":"D","Weekly":"W","Monthly":"M"}
        rev = revenue_by_period(df, freq_map[freq])

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.65, 0.35], vertical_spacing=0.05)
        fig.add_trace(go.Scatter(
            x=rev["date"], y=rev["revenue"],
            name="Revenue", line=dict(color="#6C63FF", width=2),
            fill="tozeroy", fillcolor="rgba(108,99,255,0.07)",
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=rev["date"], y=rev["orders"],
            name="Orders", marker_color="#00D4AA", opacity=0.7,
        ), row=2, col=1)
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=480, margin=dict(l=0,r=0,t=10,b=0),
            xaxis2=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340", title="Revenue (₹)"),
            yaxis2=dict(gridcolor="#1E2340", title="Orders"),
            legend=dict(orientation="h", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Rolling stats
        rev["roll7"] = rev["revenue"].rolling(7, min_periods=1).mean()
        rev["roll30"] = rev["revenue"].rolling(30, min_periods=1).mean()

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Peak Revenue Day",
                      f"₹{rev['revenue'].max():,.0f}",
                      delta=f"{rev.loc[rev['revenue'].idxmax(),'date'].strftime('%d %b %Y')}")
        with c2:
            st.metric("Avg Daily Revenue",
                      f"₹{rev['revenue'].mean():,.0f}")

    # ── Tab 2: YoY Comparison ────────────────────────────────────────────────
    with tab2:
        df2 = df.copy()
        df2["year"] = df2["date"].dt.year
        yoy = df2.groupby(["year","month_name","month"])["revenue"].sum().reset_index()
        yoy = yoy.sort_values("month")
        mon_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        yoy["month_name"] = pd.Categorical(yoy["month_name"], categories=mon_order, ordered=True)

        fig_yoy = px.line(
            yoy, x="month_name", y="revenue", color="year",
            markers=True,
            color_discrete_sequence=PALETTE,
            labels={"revenue":"Revenue (₹)","month_name":"Month","year":"Year"},
        )
        fig_yoy.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=400, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340"),
        )
        st.plotly_chart(fig_yoy, use_container_width=True)

        # Growth table
        pivot_yoy = yoy.pivot_table(index="month_name", columns="year", values="revenue")
        years = sorted(df2["year"].unique())
        if len(years) > 1:
            pivot_yoy.columns = [str(y) for y in pivot_yoy.columns]
            for i in range(1, len(years)):
                col_curr = str(years[i])
                col_prev = str(years[i-1])
                if col_curr in pivot_yoy.columns and col_prev in pivot_yoy.columns:
                    pivot_yoy[f"Growth {col_prev}→{col_curr}"] = (
                        (pivot_yoy[col_curr] - pivot_yoy[col_prev]) / pivot_yoy[col_prev] * 100
                    ).round(1).astype(str) + "%"
        st.dataframe(pivot_yoy, use_container_width=True)

    # ── Tab 3: Payment Mix ───────────────────────────────────────────────────
    with tab3:
        pm = payment_mix(df)
        c1, c2 = st.columns(2)
        with c1:
            fig_pm = go.Figure(go.Bar(
                x=pm["payment_method"], y=pm["revenue"],
                marker=dict(
                    color=PALETTE[:len(pm)],
                    line=dict(color="#0A0D1A", width=1),
                ),
                text=pm["share"].apply(lambda x: f"{x:.1f}%"),
                textposition="outside",
            ))
            fig_pm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=360, margin=dict(l=0,r=0,t=10,b=0),
                yaxis=dict(gridcolor="#1E2340", title="Revenue (₹)"),
                xaxis=dict(gridcolor="#1E2340"),
                showlegend=False,
            )
            st.plotly_chart(fig_pm, use_container_width=True)

        with c2:
            fig_treemap = px.treemap(
                pm, path=["payment_method"], values="revenue",
                color="share",
                color_continuous_scale=[[0,"#1A1D2E"],[1,"#6C63FF"]],
                title="Revenue Share by Payment Method",
            )
            fig_treemap.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7"),
                height=360, margin=dict(l=0,r=0,t=30,b=0),
            )
            st.plotly_chart(fig_treemap, use_container_width=True)

    # ── Tab 4: Category Deep-Dive ────────────────────────────────────────────
    with tab4:
        sel_cat = st.selectbox("Select Category", sorted(df["category"].unique()))
        cat_df = df[df["category"] == sel_cat]

        c1, c2, c3 = st.columns(3)
        c1.metric("Revenue", f"₹{cat_df['revenue'].sum()/1e6:.2f}M")
        c2.metric("Avg Basket", f"₹{cat_df['revenue'].mean():,.0f}")
        c3.metric("Units Sold", f"{cat_df['quantity'].sum():,}")

        # Daily trend for category
        cat_daily = cat_df.groupby("date")["revenue"].sum().reset_index()
        fig_cat = go.Figure(go.Scatter(
            x=cat_daily["date"], y=cat_daily["revenue"],
            mode="lines", line=dict(color="#FF6B6B", width=1.5),
            fill="tozeroy", fillcolor="rgba(255,107,107,0.08)",
        ))
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=280, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340", title="Revenue (₹)"),
            title=f"{sel_cat} — Daily Revenue",
        )
        st.plotly_chart(fig_cat, use_container_width=True)

        # Discount distribution
        fig_disc = px.histogram(
            cat_df, x="discount_pct", nbins=20,
            color_discrete_sequence=["#6C63FF"],
            title="Discount Distribution (%)",
        )
        fig_disc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=240, margin=dict(l=0,r=0,t=30,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340"),
        )
        st.plotly_chart(fig_disc, use_container_width=True)
