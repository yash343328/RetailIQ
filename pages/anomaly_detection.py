"""
pages/anomaly_detection.py — Isolation Forest Anomaly Detection
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from models.ml_models import detect_anomalies


def show(df: pd.DataFrame):
    st.markdown("## 🔍 Anomaly Detection")
    st.info("**Algorithm**: Isolation Forest — detects unusual revenue spikes, "
            "suspicious transaction patterns, and data quality issues in real-time.", icon="🤖")

    if df.empty:
        st.warning("No data for selected filters."); return

    contamination = st.slider(
        "Sensitivity (expected anomaly rate %)", 0.1, 5.0, 0.5, step=0.1
    ) / 100

    with st.spinner("Running Isolation Forest…"):
        daily = detect_anomalies(df, contamination=contamination)

    anomalies = daily[daily["is_anomaly"]]
    normal = daily[~daily["is_anomaly"]]

    # ── KPIs ─────────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Days Analyzed", f"{len(daily):,}")
    k2.metric("Anomalies Detected", f"{len(anomalies)}", delta=f"{len(anomalies)/len(daily)*100:.2f}%")
    k3.metric("Anomalous Revenue", f"₹{anomalies['revenue'].sum()/1e6:.2f}M")
    k4.metric("Max Anomaly Revenue", f"₹{anomalies['revenue'].max():,.0f}" if len(anomalies) else "—")

    st.markdown("---")

    # ── Main chart: Revenue with anomalies highlighted ─────────────────────
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normal["date"], y=normal["revenue"],
        mode="lines", name="Normal",
        line=dict(color="#6C63FF", width=1.5),
        fill="tozeroy", fillcolor="rgba(108,99,255,0.06)",
    ))
    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["roll7"],
        mode="lines", name="7-Day Rolling Avg",
        line=dict(color="#00D4AA", width=1.5, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=anomalies["date"], y=anomalies["revenue"],
        mode="markers", name="Anomaly",
        marker=dict(color="#FF6B6B", size=10, symbol="x-open",
                    line=dict(width=2, color="#FF6B6B")),
        text=anomalies["date"].dt.strftime("%d %b %Y"),
        hovertemplate="<b>%{text}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9BA3C7", family="DM Sans"),
        height=420, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(gridcolor="#1E2340"),
        yaxis=dict(gridcolor="#1E2340", title="Daily Revenue (₹)"),
        legend=dict(orientation="h", y=1.02),
        title="Daily Revenue — Anomalies Highlighted",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Decision Score Distribution ───────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        fig_score = go.Figure()
        fig_score.add_trace(go.Histogram(
            x=daily[~daily["is_anomaly"]]["decision_score"],
            name="Normal", marker_color="#6C63FF", opacity=0.7, nbinsx=40,
        ))
        fig_score.add_trace(go.Histogram(
            x=daily[daily["is_anomaly"]]["decision_score"],
            name="Anomaly", marker_color="#FF6B6B", opacity=0.8, nbinsx=10,
        ))
        fig_score.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            barmode="overlay", height=280, margin=dict(l=0,r=0,t=30,b=0),
            xaxis=dict(gridcolor="#1E2340", title="Decision Score"),
            yaxis=dict(gridcolor="#1E2340"),
            title="Anomaly Score Distribution",
            legend=dict(font=dict(size=10)),
        )
        st.plotly_chart(fig_score, use_container_width=True)

    with c2:
        # Z-score scatter
        fig_z = go.Figure()
        fig_z.add_trace(go.Scatter(
            x=normal["date"], y=normal["z_score"],
            mode="markers", name="Normal",
            marker=dict(color="#6C63FF", size=4, opacity=0.5),
        ))
        fig_z.add_trace(go.Scatter(
            x=anomalies["date"], y=anomalies["z_score"],
            mode="markers", name="Anomaly",
            marker=dict(color="#FF6B6B", size=9, symbol="diamond"),
        ))
        fig_z.add_hline(y=3, line_dash="dash", line_color="#FFB347",
                        annotation_text="3σ threshold")
        fig_z.add_hline(y=-3, line_dash="dash", line_color="#FFB347")
        fig_z.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=280, margin=dict(l=0,r=0,t=30,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340", title="Z-Score"),
            title="Revenue Z-Score Over Time",
        )
        st.plotly_chart(fig_z, use_container_width=True)

    # ── Anomaly Records Table ─────────────────────────────────────────────
    if len(anomalies) > 0:
        st.markdown("### 🚨 Anomaly Records")
        anom_display = anomalies[["date","revenue","orders","avg_basket","z_score","decision_score"]].copy()
        anom_display["date"] = anom_display["date"].dt.strftime("%d %b %Y")
        anom_display["revenue"] = anom_display["revenue"].apply(lambda x: f"₹{x:,.0f}")
        anom_display["avg_basket"] = anom_display["avg_basket"].apply(lambda x: f"₹{x:,.0f}")
        anom_display["z_score"] = anom_display["z_score"].round(2)
        anom_display["decision_score"] = anom_display["decision_score"].round(4)
        anom_display.columns = ["Date","Revenue","Orders","Avg Basket","Z-Score","Isolation Score"]
        st.dataframe(anom_display.sort_values("Revenue", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.success("✅ No anomalies detected with current sensitivity settings.")
