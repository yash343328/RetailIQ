"""
pages/inventory.py — Inventory Monitor & Stockout Risk
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

STATUS_COLORS = {"Critical":"#FF6B6B","Low":"#FFB347","Healthy":"#00D4AA"}


def show(df_inv: pd.DataFrame, df_sales: pd.DataFrame):
    st.markdown("## 📦 Inventory Monitor")

    if df_inv.empty:
        st.warning("No inventory data available."); return

    # ── KPIs ─────────────────────────────────────────────────────────────────
    total_skus = len(df_inv)
    critical = df_inv[df_inv["stock_status"] == "Critical"]
    low = df_inv[df_inv["stock_status"] == "Low"]
    healthy = df_inv[df_inv["stock_status"] == "Healthy"]
    inventory_value = (df_inv["current_stock"] * df_inv["unit_cost"]).sum()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total SKU-Locations", f"{total_skus:,}")
    k2.metric("🔴 Critical Stock", f"{len(critical)}", delta=f"{len(critical)/total_skus*100:.1f}% of SKUs")
    k3.metric("🟡 Low Stock", f"{len(low)}", delta=f"{len(low)/total_skus*100:.1f}%")
    k4.metric("🟢 Healthy", f"{len(healthy)}")
    k5.metric("Inventory Value", f"₹{inventory_value/1e6:.2f}M")

    st.markdown("---")

    # ── Stock status overview ─────────────────────────────────────────────
    c1, c2 = st.columns([1, 1])

    with c1:
        status_counts = df_inv["stock_status"].value_counts().reset_index()
        status_counts.columns = ["status","count"]
        fig_pie = go.Figure(go.Pie(
            labels=status_counts["status"],
            values=status_counts["count"],
            hole=0.6,
            marker=dict(colors=[STATUS_COLORS.get(s, "#6C63FF") for s in status_counts["status"]]),
            textinfo="label+percent",
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=280, margin=dict(l=0,r=0,t=10,b=0),
            showlegend=False,
            title="Stock Status Distribution",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        # Category-wise stock health
        cat_stock = df_inv.groupby("category").agg(
            avg_stock=("current_stock","mean"),
            avg_reorder=("reorder_point","mean"),
        ).reset_index()
        fig_cat = go.Figure()
        fig_cat.add_trace(go.Bar(
            name="Avg Stock", x=cat_stock["category"], y=cat_stock["avg_stock"],
            marker_color="#6C63FF", opacity=0.8,
        ))
        fig_cat.add_trace(go.Scatter(
            name="Reorder Point", x=cat_stock["category"], y=cat_stock["avg_reorder"],
            mode="markers+lines", marker=dict(size=10, color="#FF6B6B"),
            line=dict(dash="dot", color="#FF6B6B"),
        ))
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9BA3C7", family="DM Sans"),
            height=280, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="#1E2340"),
            yaxis=dict(gridcolor="#1E2340", title="Units"),
            legend=dict(orientation="h", y=1.1),
            title="Avg Stock vs Reorder Point by Category",
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    # ── Days of supply heatmap ────────────────────────────────────────────
    st.markdown("### 📊 Days of Supply by Store × Product")
    pivot_dos = df_inv.pivot_table(
        index="product_name", columns="store_id",
        values="days_of_supply", aggfunc="mean"
    )
    fig_dos = go.Figure(go.Heatmap(
        z=pivot_dos.values,
        x=pivot_dos.columns, y=pivot_dos.index,
        colorscale=[[0,"#FF6B6B"],[0.3,"#FFB347"],[0.7,"#6C63FF"],[1,"#00D4AA"]],
        showscale=True,
        text=[[f"{v:.1f}d" for v in row] for row in pivot_dos.values],
        texttemplate="%{text}", textfont=dict(size=10),
    ))
    fig_dos.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9BA3C7", family="DM Sans"),
        height=420, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(title="Store"),
        yaxis=dict(title="Product"),
        title="Days of Supply Heatmap (red = critical)",
    )
    st.plotly_chart(fig_dos, use_container_width=True)

    # ── Critical items table ──────────────────────────────────────────────
    st.markdown("### 🚨 Critical & Low Stock Items")
    alert_df = df_inv[df_inv["stock_status"].isin(["Critical","Low"])].copy()
    if not alert_df.empty:
        alert_df["fill_rate"] = (alert_df["current_stock"] / alert_df["reorder_point"] * 100).round(1)
        alert_df["unit_cost"] = alert_df["unit_cost"].apply(lambda x: f"₹{x:,.0f}")
        alert_df["selling_price"] = alert_df["selling_price"].apply(lambda x: f"₹{x:,.0f}")
        display = alert_df[[
            "store_id","product_name","category","stock_status",
            "current_stock","reorder_point","fill_rate","days_of_supply","selling_price"
        ]].copy()
        display.columns = [
            "Store","Product","Category","Status","Stock","Reorder Pt",
            "Fill Rate %","Days Supply","Price"
        ]
        st.dataframe(
            display.sort_values(["Status","Fill Rate %"]),
            use_container_width=True, hide_index=True,
            column_config={
                "Status": st.column_config.TextColumn("Status"),
                "Fill Rate %": st.column_config.ProgressColumn(
                    "Fill Rate %", min_value=0, max_value=100, format="%g%%"
                ),
            }
        )
    else:
        st.success("✅ All inventory levels are healthy!")
