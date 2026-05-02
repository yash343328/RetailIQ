"""
pages/forecasting.py — ML-Powered Sales Forecasting
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from models.ml_models import build_forecast


def show(df_all: pd.DataFrame, selected_stores: list, selected_cats: list):
    st.markdown("## 🤖 ML Sales Forecasting")
    st.info("🔬 **Model**: LightGBM with lag features, rolling statistics, and calendar features. "
            "Confidence intervals estimated via residual bootstrap.", icon="ℹ️")

    c1, c2, c3 = st.columns(3)
    with c1:
        stores_avail = df_all["store_id"].unique().tolist()
        sel_store = st.selectbox("Store", stores_avail,
                                  format_func=lambda x: df_all[df_all["store_id"]==x]["store_name"].iloc[0] + f" ({x})")
    with c2:
        cats_avail = sorted(df_all["category"].unique().tolist())
        sel_cat = st.selectbox("Category", cats_avail)
    with c3:
        horizon = st.slider("Forecast Horizon (days)", 30, 180, 90, step=15)

    if st.button("🚀 Run Forecast", type="primary"):
        with st.spinner(f"Training LightGBM model for {sel_cat} @ {sel_store}…"):
            try:
                hist_df, fc_df, metrics = build_forecast(df_all, sel_store, sel_cat, horizon)
            except Exception as e:
                st.error(f"Model error: {e}"); return

        # ── Metrics ───────────────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model", metrics["model"])
        if metrics["mape"]:
            m2.metric("MAPE", f"{metrics['mape']:.2f}%", help="Mean Absolute Percentage Error")
            m3.metric("RMSE", f"₹{metrics['rmse']:,.0f}", help="Root Mean Squared Error")
        m4.metric("Features", metrics["features"])

        # ── Forecast Chart ───────────────────────────────────────────────────
        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=hist_df["date"], y=hist_df["revenue"],
            name="Historical Revenue", mode="lines",
            line=dict(color="#6C63FF", width=1.8),
        ))

        # Test predictions (if available)
        if "test_pred" in hist_df.columns:
            test_part = hist_df.dropna(subset=["test_pred"])
            fig.add_trace(go.Scatter(
                x=test_part["date"], y=test_part["test_pred"],
                name="Backtest Predictions", mode="lines",
                line=dict(color="#FFB347", width=1.5, dash="dot"),
            ))

        # 95% CI band
        fig.add_trace(go.Scatter(
            x=pd.concat([fc_df["date"], fc_df["date"].iloc[::-1]]),
            y=pd.concat([fc_df["upper_95"], fc_df["lower_95"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(108,99,255,0.08)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% Confidence Interval", showlegend=True,
        ))

        # 80% CI band
        fig.add_trace(go.Scatter(
            x=pd.concat([fc_df["date"], fc_df["date"].iloc[::-1]]),
            y=pd.concat([fc_df["upper_80"], fc_df["lower_80"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(108,99,255,0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            name="80% Confidence Interval", showlegend=True,
        ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["forecast"],
            name="Forecast", mode="lines",
            line=dict(color="#FF6B6B", width=2, dash="dash"),
        ))

        # Vertical divider
        split_date = hist_df["date"].max()
        fig.add_vline(x=split_date, line_dash="dot", line_color="#9BA3C7",
                      annotation_text="Forecast Start", annotation_position="top right",
                      annotation_font=dict(color="#9BA3C7", size=11))

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=500, margin=dict(l=0,r=0,t=20,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340", title="Revenue (₹)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
            title=f"Sales Forecast: {sel_cat} — {sel_store} ({horizon}d)",
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Summary stats ─────────────────────────────────────────────────────
        st.markdown("### 📊 Forecast Summary")
        s1, s2, s3 = st.columns(3)
        s1.metric("Predicted Revenue", f"₹{fc_df['forecast'].sum()/1e6:.2f}M",
                  help=f"Next {horizon} days")
        s2.metric("Daily Avg Forecast", f"₹{fc_df['forecast'].mean():,.0f}")
        s3.metric("Peak Forecast Day",
                  fc_df.loc[fc_df["forecast"].idxmax(), "date"].strftime("%d %b %Y"),
                  delta=f"₹{fc_df['forecast'].max():,.0f}")

        # Forecast table (weekly rollup)
        fc_df["week"] = fc_df["date"].dt.to_period("W").astype(str)
        weekly = fc_df.groupby("week").agg(
            forecast=("forecast","sum"),
            lower_95=("lower_95","sum"),
            upper_95=("upper_95","sum"),
        ).reset_index()
        weekly["forecast"] = weekly["forecast"].apply(lambda x: f"₹{x:,.0f}")
        weekly["lower_95"] = weekly["lower_95"].apply(lambda x: f"₹{x:,.0f}")
        weekly["upper_95"] = weekly["upper_95"].apply(lambda x: f"₹{x:,.0f}")
        weekly.columns = ["Week","Forecast","Lower 95%","Upper 95%"]
        st.dataframe(weekly, use_container_width=True, hide_index=True)
    else:
        st.markdown("""
        <div style="background:#1A1D2E;border:1px solid #2D3154;border-radius:12px;padding:2rem;text-align:center;margin-top:2rem;">
            <div style="font-size:3rem">🤖</div>
            <div style="font-size:1.2rem;color:#F0F2FF;font-weight:600;margin-top:0.5rem">Configure & Run Forecast</div>
            <div style="color:#9BA3C7;margin-top:0.5rem">Select store, category, horizon and click <b>Run Forecast</b></div>
        </div>
        """, unsafe_allow_html=True)
