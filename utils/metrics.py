"""
utils/metrics.py
KPI computation helpers used across all dashboard pages.
"""

import pandas as pd
import numpy as np


def compute_kpis(df: pd.DataFrame) -> dict:
    """Top-level KPIs for the current filtered window."""
    total_revenue = df["revenue"].sum()
    total_profit = df["profit"].sum()
    total_orders = len(df)
    unique_customers = df["customer_id"].nunique()
    avg_order_value = total_revenue / max(total_orders, 1)
    overall_margin = (total_profit / max(total_revenue, 1)) * 100
    return_rate = df["return_flag"].mean() * 100
    promo_rev_pct = (df[df["is_promo"]]["revenue"].sum() / max(total_revenue, 1)) * 100

    return {
        "total_revenue": total_revenue,
        "total_profit": total_profit,
        "total_orders": total_orders,
        "unique_customers": unique_customers,
        "avg_order_value": avg_order_value,
        "overall_margin": overall_margin,
        "return_rate": return_rate,
        "promo_revenue_pct": promo_rev_pct,
    }


def compute_delta(df_curr: pd.DataFrame, df_prev: pd.DataFrame, col: str = "revenue") -> float:
    """Percentage change between two periods."""
    curr = df_curr[col].sum()
    prev = df_prev[col].sum()
    if prev == 0:
        return 0.0
    return ((curr - prev) / prev) * 100


def revenue_by_period(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    return (
        df.groupby(pd.Grouper(key="date", freq=freq))
          .agg(revenue=("revenue", "sum"),
               profit=("profit", "sum"),
               orders=("revenue", "count"))
          .reset_index()
    )


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("category")
          .agg(
              revenue=("revenue", "sum"),
              profit=("profit", "sum"),
              orders=("revenue", "count"),
              avg_margin=("margin_pct", "mean"),
              units=("quantity", "sum"),
          )
          .reset_index()
          .sort_values("revenue", ascending=False)
    )


def store_performance(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["store_id", "store_name", "city", "store_tier"])
          .agg(
              revenue=("revenue", "sum"),
              profit=("profit", "sum"),
              orders=("revenue", "count"),
              customers=("customer_id", "nunique"),
          )
          .reset_index()
          .sort_values("revenue", ascending=False)
    )


def rfm_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """RFM segmentation on customer_id."""
    snapshot_date = df["date"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("customer_id")
          .agg(
              recency=("date", lambda x: (snapshot_date - x.max()).days),
              frequency=("date", "count"),
              monetary=("revenue", "sum"),
          )
          .reset_index()
    )
    # Score 1-5
    for col, label in [("recency", "R"), ("frequency", "F"), ("monetary", "M")]:
        ascending = col == "recency"  # lower recency = better
        rfm[f"{label}_score"] = pd.qcut(
            rfm[col], q=5,
            labels=[5, 4, 3, 2, 1] if ascending else [1, 2, 3, 4, 5],
            duplicates="drop"
        ).astype(int)

    rfm["rfm_score"] = rfm["R_score"] * 100 + rfm["F_score"] * 10 + rfm["M_score"]
    rfm["segment"] = rfm["rfm_score"].apply(_rfm_segment)
    return rfm


def _rfm_segment(score: int) -> str:
    r = score // 100
    f = (score % 100) // 10
    m = score % 10
    avg = (r + f + m) / 3
    if avg >= 4.5:
        return "Champions"
    elif avg >= 3.5:
        return "Loyal Customers"
    elif r >= 4 and avg < 3:
        return "At Risk"
    elif r <= 2:
        return "Hibernating"
    else:
        return "Potential Loyalists"


def cohort_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly cohort retention matrix."""
    df2 = df.copy()
    df2["cohort_month"] = df2.groupby("customer_id")["date"].transform("min").dt.to_period("M")
    df2["txn_month"] = df2["date"].dt.to_period("M")
    df2["period_number"] = (df2["txn_month"] - df2["cohort_month"]).apply(lambda x: x.n)

    cohort_size = df2.groupby("cohort_month")["customer_id"].nunique()
    retention = df2.groupby(["cohort_month", "period_number"])["customer_id"].nunique().reset_index()
    retention = retention.merge(cohort_size.rename("cohort_size"), on="cohort_month")
    retention["retention_rate"] = retention["customer_id"] / retention["cohort_size"] * 100

    pivot = retention.pivot_table(
        index="cohort_month", columns="period_number", values="retention_rate"
    )
    pivot.index = pivot.index.astype(str)
    return pivot


def payment_mix(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("payment_method")
          .agg(revenue=("revenue", "sum"), count=("revenue", "count"))
          .reset_index()
          .assign(share=lambda x: x["revenue"] / x["revenue"].sum() * 100)
          .sort_values("revenue", ascending=False)
    )


def promo_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Compare promo vs non-promo days."""
    return (
        df.groupby(["promo_name", "is_promo"])
          .agg(revenue=("revenue", "sum"),
               orders=("revenue", "count"),
               avg_basket=("revenue", "mean"))
          .reset_index()
    )
