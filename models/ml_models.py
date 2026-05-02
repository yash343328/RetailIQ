"""
models/ml_models.py
Machine Learning models:
  1. Sales Forecasting  — LightGBM + feature engineering
  2. Customer Clustering — K-Means on RFM
  3. Anomaly Detection   — Isolation Forest
  4. Price Elasticity    — OLS regression per category
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")


# ── 1. Sales Forecasting ──────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def build_forecast(df: pd.DataFrame, store_id: str, category: str, horizon: int = 90):
    """
    LightGBM-based sales forecast with lag features.
    Returns (history_df, forecast_df, metrics_dict).
    """
    try:
        import lightgbm as lgb
    except ImportError:
        return _fallback_forecast(df, store_id, category, horizon)

    sub = (
        df[(df["store_id"] == store_id) & (df["category"] == category)]
        .groupby("date")["revenue"].sum()
        .reset_index()
        .sort_values("date")
    )
    sub = sub.set_index("date").asfreq("D").fillna(0).reset_index()

    # Feature engineering
    sub["dayofweek"] = sub["date"].dt.dayofweek
    sub["month"] = sub["date"].dt.month
    sub["quarter"] = sub["date"].dt.quarter
    sub["dayofyear"] = sub["date"].dt.dayofyear
    sub["is_weekend"] = (sub["dayofweek"] >= 5).astype(int)
    for lag in [1, 7, 14, 30]:
        sub[f"lag_{lag}"] = sub["revenue"].shift(lag)
    for w in [7, 14, 30]:
        sub[f"roll_mean_{w}"] = sub["revenue"].shift(1).rolling(w).mean()
        sub[f"roll_std_{w}"] = sub["revenue"].shift(1).rolling(w).std()
    sub = sub.dropna()

    feat_cols = [c for c in sub.columns if c not in ["date", "revenue"]]
    split = int(len(sub) * 0.85)
    X_train, y_train = sub[feat_cols][:split], sub["revenue"][:split]
    X_test,  y_test  = sub[feat_cols][split:], sub["revenue"][split:]

    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                               num_leaves=31, random_state=42, verbose=-1)
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              callbacks=[lgb.early_stopping(30, verbose=False),
                         lgb.log_evaluation(-1)])

    y_pred_test = model.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, y_pred_test) * 100
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

    # Build future features iteratively
    last_date = sub["date"].max()
    history_vals = list(sub["revenue"])
    future_records = []
    for i in range(1, horizon + 1):
        fdate = last_date + pd.Timedelta(days=i)
        row = {
            "dayofweek": fdate.dayofweek,
            "month": fdate.month,
            "quarter": fdate.quarter,
            "dayofyear": fdate.dayofyear,
            "is_weekend": int(fdate.dayofweek >= 5),
        }
        for lag in [1, 7, 14, 30]:
            idx = len(history_vals) - lag
            row[f"lag_{lag}"] = history_vals[idx] if idx >= 0 else 0
        for w in [7, 14, 30]:
            window = history_vals[-w:] if len(history_vals) >= w else history_vals
            row[f"roll_mean_{w}"] = np.mean(window)
            row[f"roll_std_{w}"] = np.std(window)
        pred = model.predict(pd.DataFrame([row]))[0]
        pred = max(0, pred)
        history_vals.append(pred)
        future_records.append({"date": fdate, "forecast": pred})

    forecast_df = pd.DataFrame(future_records)

    # Confidence intervals via bootstrap residuals
    residuals = y_test.values - y_pred_test
    std_resid = np.std(residuals)
    forecast_df["lower_80"] = forecast_df["forecast"] - 1.28 * std_resid
    forecast_df["upper_80"] = forecast_df["forecast"] + 1.28 * std_resid
    forecast_df["lower_95"] = forecast_df["forecast"] - 1.96 * std_resid
    forecast_df["upper_95"] = forecast_df["forecast"] + 1.96 * std_resid
    forecast_df[["lower_80", "lower_95"]] = forecast_df[["lower_80", "lower_95"]].clip(lower=0)

    metrics = {"mape": round(mape, 2), "rmse": round(rmse, 2),
               "model": "LightGBM", "features": len(feat_cols)}

    hist_df = sub[["date", "revenue"]].copy()
    hist_df.loc[split:, "test_pred"] = y_pred_test
    return hist_df, forecast_df, metrics


def _fallback_forecast(df, store_id, category, horizon):
    """Simple exponential smoothing fallback."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    sub = (
        df[(df["store_id"] == store_id) & (df["category"] == category)]
        .groupby("date")["revenue"].sum()
        .reset_index().sort_values("date")
    )
    sub = sub.set_index("date").asfreq("D").fillna(method="ffill").reset_index()
    split = int(len(sub) * 0.85)
    train = sub["revenue"][:split]
    model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7).fit()
    future_dates = pd.date_range(sub["date"].max() + pd.Timedelta(days=1), periods=horizon)
    fc = model.forecast(horizon)
    forecast_df = pd.DataFrame({"date": future_dates, "forecast": fc.values})
    std = train.std()
    forecast_df["lower_80"] = (forecast_df["forecast"] - 1.28 * std).clip(0)
    forecast_df["upper_80"] = forecast_df["forecast"] + 1.28 * std
    forecast_df["lower_95"] = (forecast_df["forecast"] - 1.96 * std).clip(0)
    forecast_df["upper_95"] = forecast_df["forecast"] + 1.96 * std
    metrics = {"mape": None, "rmse": None, "model": "Holt-Winters", "features": 0}
    return sub[["date", "revenue"]], forecast_df, metrics


# ── 2. Customer Clustering ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def cluster_customers(rfm_df: pd.DataFrame, n_clusters: int = 5):
    """K-Means clustering on scaled RFM scores. Returns labeled rfm_df."""
    features = ["recency", "frequency", "monetary"]
    X = rfm_df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm_df = rfm_df.copy()
    rfm_df["cluster"] = km.fit_predict(X_scaled)

    # Label clusters by monetary value
    cluster_means = rfm_df.groupby("cluster")["monetary"].mean().sort_values(ascending=False)
    rank_map = {old: new for new, old in enumerate(cluster_means.index)}
    rfm_df["cluster_rank"] = rfm_df["cluster"].map(rank_map)

    cluster_labels = {0: "VIP", 1: "High Value", 2: "Mid Value", 3: "Low Value", 4: "Churned"}
    rfm_df["cluster_label"] = rfm_df["cluster_rank"].map(cluster_labels)

    # Inertia for elbow
    inertias = []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, random_state=42, n_init=5)
        km_k.fit(X_scaled)
        inertias.append({"k": k, "inertia": km_k.inertia_})

    return rfm_df, pd.DataFrame(inertias), km.cluster_centers_


# ── 3. Anomaly Detection ─────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def detect_anomalies(df: pd.DataFrame, contamination: float = 0.005):
    """Isolation Forest on daily aggregated revenue."""
    daily = (
        df.groupby("date")
          .agg(revenue=("revenue", "sum"),
               orders=("revenue", "count"),
               avg_basket=("revenue", "mean"))
          .reset_index()
    )
    daily["dayofweek"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["roll7"] = daily["revenue"].rolling(7, min_periods=1).mean()
    daily["roll7_std"] = daily["revenue"].rolling(7, min_periods=1).std().fillna(0)
    daily["z_score"] = ((daily["revenue"] - daily["roll7"]) /
                         (daily["roll7_std"] + 1e-6))

    feat_cols = ["revenue", "orders", "avg_basket", "dayofweek", "month", "z_score"]
    iso = IsolationForest(contamination=contamination, random_state=42)
    daily["anomaly_score"] = iso.fit_predict(daily[feat_cols])
    daily["is_anomaly"] = daily["anomaly_score"] == -1
    daily["decision_score"] = iso.decision_function(daily[feat_cols])
    return daily


# ── 4. Price Elasticity ───────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def compute_price_elasticity(df: pd.DataFrame) -> pd.DataFrame:
    """OLS log-log regression: elasticity = d(log Q)/d(log P) per category."""
    results = []
    for cat, g in df.groupby("category"):
        g = g[g["unit_price"] > 0].copy()
        g["log_price"] = np.log(g["unit_price"])
        g["log_qty"] = np.log(g["quantity"] + 1)
        if len(g) < 30:
            continue
        X = g[["log_price"]].values
        y = g["log_qty"].values
        reg = LinearRegression().fit(X, y)
        elasticity = reg.coef_[0]
        results.append({
            "category": cat,
            "elasticity": round(elasticity, 3),
            "r2": round(reg.score(X, y), 3),
            "interpretation": "Elastic" if abs(elasticity) > 1 else "Inelastic",
            "avg_price": round(g["unit_price"].mean(), 2),
            "recommendation": (
                "Price reduction may boost revenue" if elasticity < -1
                else "Price increase has limited demand impact"
            ),
        })
    return pd.DataFrame(results).sort_values("elasticity")
