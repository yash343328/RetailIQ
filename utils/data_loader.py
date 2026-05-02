"""
utils/data_loader.py
Centralized data loading & caching layer.
"""

import os
import subprocess
import sys
import pandas as pd
import streamlit as st


@st.cache_data(ttl=3600, show_spinner=False)
def load_sales_data() -> pd.DataFrame:
    parquet_path = "data/sales_data.parquet"
    csv_path = "data/sales_data.csv"

    if not os.path.exists(parquet_path):
        with st.spinner("🔄 First-run: Generating synthetic retail dataset (~30s)…"):
            subprocess.run([sys.executable, "data/generate_data.py"], check=True)

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    else:
        df = pd.read_csv(csv_path, parse_dates=["date"])

    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["day_name"] = df["date"].dt.strftime("%A")
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_inventory_data() -> pd.DataFrame:
    parquet_path = "data/inventory_data.parquet"
    if not os.path.exists(parquet_path):
        load_sales_data()  # triggers generation
    return pd.read_parquet(parquet_path)


def apply_filters(df: pd.DataFrame, stores, categories, date_range, cities=None) -> pd.DataFrame:
    mask = (
        (df["date"] >= pd.Timestamp(date_range[0])) &
        (df["date"] <= pd.Timestamp(date_range[1]))
    )
    if stores:
        mask &= df["store_id"].isin(stores)
    if categories:
        mask &= df["category"].isin(categories)
    if cities:
        mask &= df["city"].isin(cities)
    return df[mask].copy()
