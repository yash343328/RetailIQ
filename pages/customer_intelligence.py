"""
pages/customer_intelligence.py — RFM + Clustering + Cohort Analysis
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils.metrics import rfm_analysis, cohort_analysis
from models.ml_models import cluster_customers

SEGMENT_COLORS = {
    "Champions":         "#6C63FF",
    "Loyal Customers":   "#00D4AA",
    "Potential Loyalists":"#FFB347",
    "At Risk":           "#FF6B6B",
    "Hibernating":       "#9BA3C7",
}

CLUSTER_COLORS = {"VIP":"#6C63FF","High Value":"#00D4AA","Mid Value":"#FFB347",
                  "Low Value":"#FF6B6B","Churned":"#9BA3C7"}


def show(df: pd.DataFrame):
    st.markdown("## 👥 Customer Intelligence")
    if df.empty:
        st.warning("No data for selected filters."); return

    tab1, tab2, tab3 = st.tabs(["🎯 RFM Analysis", "🔵 K-Means Clustering", "📅 Cohort Retention"])

    # ── Tab 1: RFM ───────────────────────────────────────────────────────────
    with tab1:
        with st.spinner("Computing RFM scores…"):
            rfm = rfm_analysis(df)

        # Summary counts
        seg_counts = rfm["segment"].value_counts().reset_index()
        seg_counts.columns = ["segment","count"]

        c1, c2 = st.columns([1, 1])
        with c1:
            fig_seg = go.Figure(go.Bar(
                x=seg_counts["count"], y=seg_counts["segment"],
                orientation="h",
                marker=dict(color=[SEGMENT_COLORS.get(s,"#6C63FF") for s in seg_counts["segment"]]),
                text=seg_counts["count"], textposition="outside",
            ))
            fig_seg.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=300, margin=dict(l=0,r=60,t=10,b=0),
                xaxis=dict(showgrid=False, showticklabels=False),
                yaxis=dict(gridcolor="#1E2340"),
                title="Customers per Segment",
            )
            st.plotly_chart(fig_seg, use_container_width=True)

        with c2:
            # RFM 3D scatter
            fig_3d = px.scatter_3d(
                rfm.sample(min(2000, len(rfm)), random_state=42),
                x="recency", y="frequency", z="monetary",
                color="segment",
                color_discrete_map=SEGMENT_COLORS,
                opacity=0.7, size_max=4,
                title="RFM 3D Scatter",
                labels={"recency":"Recency (days)","frequency":"Frequency","monetary":"Monetary (₹)"},
            )
            fig_3d.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=300, margin=dict(l=0,r=0,t=30,b=0),
                legend=dict(font=dict(size=10)),
                scene=dict(
                    xaxis=dict(backgroundcolor="#0A0D1A", gridcolor="#1E2340"),
                    yaxis=dict(backgroundcolor="#0A0D1A", gridcolor="#1E2340"),
                    zaxis=dict(backgroundcolor="#0A0D1A", gridcolor="#1E2340"),
                ),
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        # Revenue by segment
        rfm_rev = rfm.groupby("segment")["monetary"].agg(["sum","mean","count"]).reset_index()
        rfm_rev.columns = ["segment","total_revenue","avg_revenue","customers"]
        rfm_rev["revenue_share"] = rfm_rev["total_revenue"] / rfm_rev["total_revenue"].sum() * 100
        rfm_rev["total_revenue"] = rfm_rev["total_revenue"].apply(lambda x: f"₹{x/1e6:.2f}M")
        rfm_rev["avg_revenue"] = rfm_rev["avg_revenue"].apply(lambda x: f"₹{x:,.0f}")
        rfm_rev["revenue_share"] = rfm_rev["revenue_share"].apply(lambda x: f"{x:.1f}%")
        st.dataframe(rfm_rev, use_container_width=True, hide_index=True)

    # ── Tab 2: Clustering ────────────────────────────────────────────────────
    with tab2:
        n_clusters = st.slider("Number of Clusters (K)", 2, 8, 5)
        with st.spinner("Running K-Means clustering…"):
            rfm2 = rfm_analysis(df)
            labeled, elbow_df, centers = cluster_customers(rfm2, n_clusters)

        c1, c2 = st.columns(2)
        with c1:
            # Elbow curve
            fig_elbow = go.Figure(go.Scatter(
                x=elbow_df["k"], y=elbow_df["inertia"],
                mode="lines+markers",
                line=dict(color="#6C63FF", width=2),
                marker=dict(size=8, color="#FF6B6B"),
            ))
            fig_elbow.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=280, margin=dict(l=0,r=0,t=10,b=0),
                xaxis=dict(gridcolor="#1E2340", title="K"),
                yaxis=dict(gridcolor="#1E2340", title="Inertia"),
                title="Elbow Method for Optimal K",
            )
            st.plotly_chart(fig_elbow, use_container_width=True)

        with c2:
            # Cluster scatter: Recency vs Monetary
            sample = labeled.sample(min(1500, len(labeled)), random_state=42)
            fig_cl = px.scatter(
                sample, x="recency", y="monetary",
                color="cluster_label",
                size="frequency",
                opacity=0.7,
                color_discrete_map=CLUSTER_COLORS,
                title="Clusters: Recency vs Monetary",
                labels={"recency":"Recency (days)","monetary":"Monetary (₹)","cluster_label":"Cluster"},
            )
            fig_cl.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#9BA3C7", family="DM Sans"),
                height=280, margin=dict(l=0,r=0,t=30,b=0),
                xaxis=dict(gridcolor="#1E2340"),
                yaxis=dict(gridcolor="#1E2340"),
            )
            st.plotly_chart(fig_cl, use_container_width=True)

        # Cluster profile
        profile = labeled.groupby("cluster_label").agg(
            customers=("customer_id","count"),
            avg_recency=("recency","mean"),
            avg_frequency=("frequency","mean"),
            avg_monetary=("monetary","mean"),
        ).reset_index()
        profile["avg_recency"] = profile["avg_recency"].round(0).astype(int).astype(str) + "d"
        profile["avg_monetary"] = profile["avg_monetary"].apply(lambda x: f"₹{x:,.0f}")
        profile.columns = ["Cluster","Customers","Avg Recency","Avg Frequency","Avg Monetary"]
        st.dataframe(profile, use_container_width=True, hide_index=True)

    # ── Tab 3: Cohort ────────────────────────────────────────────────────────
    with tab3:
        st.info("Cohort analysis shows the % of customers from each acquisition month who returned in subsequent months.")
        with st.spinner("Computing cohort retention matrix…"):
            try:
                cohort = cohort_analysis(df)
                cohort = cohort.iloc[:, :12]  # show first 12 periods
            except Exception as e:
                st.error(f"Cohort computation error: {e}"); return

        fig_coh = go.Figure(go.Heatmap(
            z=cohort.values,
            x=[f"Period {i}" for i in cohort.columns],
            y=cohort.index.astype(str),
            colorscale=[[0,"#0A0D1A"],[0.3,"#2D3154"],[0.6,"#6C63FF"],[1,"#00D4AA"]],
            showscale=True,
            text=[[f"{v:.0f}%" if not pd.isna(v) else "" for v in row] for row in cohort.values],
            texttemplate="%{text}",
            textfont=dict(size=9, color="white"),
            hoverongaps=False,
        ))
        fig_coh.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=500, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(title="Months Since First Purchase"),
            yaxis=dict(title="Cohort (Acquisition Month)"),
            title="Monthly Cohort Retention Rates (%)",
        )
        st.plotly_chart(fig_coh, use_container_width=True)

        # Avg retention by period
        avg_retention = cohort.mean().reset_index()
        avg_retention.columns = ["period","avg_retention"]
        fig_ret = go.Figure(go.Bar(
            x=avg_retention["period"],
            y=avg_retention["avg_retention"],
            marker=dict(
                color=avg_retention["avg_retention"],
                colorscale=[[0,"#2D3154"],[1,"#6C63FF"]],
            ),
            text=avg_retention["avg_retention"].apply(lambda x: f"{x:.1f}%"),
            textposition="outside",
        ))
        fig_ret.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=260, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="#1E2340", title="Period (months)"),
            yaxis=dict(gridcolor="#1E2340", title="Avg Retention %"),
            title="Average Retention by Cohort Period",
        )
        st.plotly_chart(fig_ret, use_container_width=True)
