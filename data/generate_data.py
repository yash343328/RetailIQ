"""
data/generate_data.py
Synthetic Retail Dataset Generator — Production-Grade
Generates realistic multi-store, multi-category retail data with
seasonal trends, promotions, anomalies, and customer segments.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
STORES = {
    "S001": {"name": "Downtown Flagship", "city": "Mumbai", "tier": "Premium"},
    "S002": {"name": "Suburb Express",    "city": "Mumbai", "tier": "Standard"},
    "S003": {"name": "Mall Outlet",       "city": "Delhi",  "tier": "Standard"},
    "S004": {"name": "Airport Kiosk",     "city": "Delhi",  "tier": "Express"},
    "S005": {"name": "City Centre",       "city": "Bengaluru","tier": "Premium"},
}

CATEGORIES = {
    "Electronics":   {"avg_price": 18000, "margin": 0.22, "seasonality": 1.3},
    "Apparel":       {"avg_price":  2500, "margin": 0.45, "seasonality": 1.5},
    "Grocery":       {"avg_price":   450, "margin": 0.18, "seasonality": 1.05},
    "Home & Living": {"avg_price":  5500, "margin": 0.35, "seasonality": 1.2},
    "Beauty":        {"avg_price":  1200, "margin": 0.55, "seasonality": 1.15},
    "Sports":        {"avg_price":  3800, "margin": 0.38, "seasonality": 1.25},
}

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash", "EMI", "Wallet"]
CUSTOMER_SEGMENTS = ["Champion", "Loyal", "At Risk", "New", "Hibernating"]

PROMO_EVENTS = [
    ("2023-01-26", "Republic Day Sale"),
    ("2023-03-08", "Women's Day Sale"),
    ("2023-08-15", "Independence Day Sale"),
    ("2023-10-15", "Navratri Sale"),
    ("2023-11-12", "Diwali Mega Sale"),
    ("2023-11-24", "Black Friday"),
    ("2023-12-24", "Christmas Eve Sale"),
    ("2024-01-26", "Republic Day Sale"),
    ("2024-03-25", "Holi Sale"),
    ("2024-08-15", "Independence Day Sale"),
    ("2024-10-03", "Navratri Sale"),
    ("2024-11-01", "Diwali Mega Sale"),
    ("2024-11-29", "Black Friday"),
    ("2024-12-24", "Christmas Eve Sale"),
    ("2025-01-26", "Republic Day Sale"),
    ("2025-04-14", "Baisakhi Sale"),
    ("2025-08-15", "Independence Day Sale"),
    ("2025-10-22", "Dussehra Sale"),
    ("2025-11-20", "Diwali Mega Sale"),
    ("2025-11-28", "Black Friday"),
    ("2025-12-24", "Christmas Eve Sale"),
]


def seasonal_multiplier(date: pd.Timestamp) -> float:
    """Monthly + weekly seasonality."""
    month_effect = {1:0.85, 2:0.80, 3:0.90, 4:0.88, 5:0.85,
                    6:0.82, 7:0.87, 8:0.95, 9:0.92, 10:1.10,
                    11:1.35, 12:1.20}
    dow_effect = {0:0.90, 1:0.88, 2:0.89, 3:0.91, 4:0.95, 5:1.18, 6:1.22}
    return month_effect[date.month] * dow_effect[date.dayofweek]


def promo_multiplier(date_str: str, promo_set: set) -> tuple:
    if date_str in promo_set:
        return round(random.uniform(1.6, 2.4), 2), True
    return 1.0, False


def generate_sales_data(start="2023-01-01", end="2025-12-31") -> pd.DataFrame:
    promo_set = set(PROMO_EVENTS[i][0] for i in range(len(PROMO_EVENTS)))
    promo_name_map = {d: n for d, n in PROMO_EVENTS}

    dates = pd.date_range(start, end, freq="D")
    records = []

    for date in dates:
        date_str = date.strftime("%Y-%m-%d")
        p_mult, is_promo = promo_multiplier(date_str, promo_set)
        s_mult = seasonal_multiplier(date)
        promo_label = promo_name_map.get(date_str, "None")

        for store_id, store_info in STORES.items():
            store_factor = 1.4 if store_info["tier"] == "Premium" else (0.7 if store_info["tier"] == "Express" else 1.0)

            for cat, cat_info in CATEGORIES.items():
                base_txns = int(np.random.poisson(18) * s_mult * p_mult * store_factor * cat_info["seasonality"])
                base_txns = max(1, base_txns)

                for _ in range(min(base_txns, 120)):
                    qty = int(np.random.lognormal(0.4, 0.6)) + 1
                    base_price = cat_info["avg_price"] * np.random.uniform(0.6, 1.8)
                    discount_pct = random.choice([0, 0, 0, 5, 10, 15, 20, 25, 30]) if is_promo else random.choice([0, 0, 5, 10])
                    unit_price = round(base_price * (1 - discount_pct / 100), 2)
                    revenue = round(unit_price * qty, 2)
                    cogs = round(revenue * (1 - cat_info["margin"]), 2)
                    profit = round(revenue - cogs, 2)

                    customer_id = f"CUST{random.randint(1000, 8999):04d}"
                    segment = random.choices(
                        CUSTOMER_SEGMENTS,
                        weights=[0.15, 0.25, 0.20, 0.25, 0.15]
                    )[0]

                    records.append({
                        "date": date,
                        "store_id": store_id,
                        "store_name": store_info["name"],
                        "city": store_info["city"],
                        "store_tier": store_info["tier"],
                        "category": cat,
                        "quantity": qty,
                        "unit_price": unit_price,
                        "discount_pct": discount_pct,
                        "revenue": revenue,
                        "cogs": cogs,
                        "profit": profit,
                        "margin_pct": round(cat_info["margin"] * 100, 1),
                        "payment_method": random.choices(
                            PAYMENT_METHODS,
                            weights=[0.35, 0.25, 0.18, 0.10, 0.07, 0.05]
                        )[0],
                        "customer_id": customer_id,
                        "customer_segment": segment,
                        "is_promo": is_promo,
                        "promo_name": promo_label,
                        "promo_multiplier": p_mult,
                        "return_flag": random.random() < 0.03,
                    })

    df = pd.DataFrame(records)
    # Inject 0.5% anomalies (fraud/data errors)
    anomaly_idx = np.random.choice(df.index, size=int(len(df) * 0.005), replace=False)
    df.loc[anomaly_idx, "revenue"] *= np.random.uniform(5, 15, len(anomaly_idx))
    df.loc[anomaly_idx, "anomaly"] = True
    df["anomaly"] = df["anomaly"].fillna(False)

    return df.reset_index(drop=True)


def generate_inventory_data() -> pd.DataFrame:
    records = []
    products = [
        ("P001", "iPhone 15 Pro", "Electronics", 89000),
        ("P002", "Samsung 65\" QLED", "Electronics", 120000),
        ("P003", "Denim Jacket", "Apparel", 2999),
        ("P004", "Running Shoes", "Sports", 5499),
        ("P005", "Basmati Rice 5kg", "Grocery", 399),
        ("P006", "Yoga Mat", "Sports", 1299),
        ("P007", "Face Serum", "Beauty", 1899),
        ("P008", "Coffee Maker", "Home & Living", 8999),
        ("P009", "Wireless Earbuds", "Electronics", 4499),
        ("P010", "Kurta Set", "Apparel", 1799),
    ]
    for store_id in STORES:
        for prod in products:
            pid, pname, cat, price = prod
            stock = random.randint(5, 500)
            reorder = random.randint(20, 80)
            records.append({
                "product_id": pid,
                "product_name": pname,
                "category": cat,
                "store_id": store_id,
                "current_stock": stock,
                "reorder_point": reorder,
                "max_capacity": reorder * random.randint(5, 10),
                "unit_cost": round(price * 0.65, 2),
                "selling_price": price,
                "stock_status": "Critical" if stock < reorder * 0.3 else ("Low" if stock < reorder else "Healthy"),
                "days_of_supply": round(stock / max(random.randint(1, 20), 1), 1),
            })
    return pd.DataFrame(records)


def save_data():
    os.makedirs("data", exist_ok=True)
    print("⏳ Generating sales data (this may take ~30s)...")
    df_sales = generate_sales_data()
    df_sales.to_parquet("data/sales_data.parquet", index=False)
    df_sales.to_csv("data/sales_data.csv", index=False)
    print(f"✅ Sales data: {len(df_sales):,} rows saved.")

    df_inv = generate_inventory_data()
    df_inv.to_parquet("data/inventory_data.parquet", index=False)
    print(f"✅ Inventory data: {len(df_inv):,} rows saved.")


if __name__ == "__main__":
    save_data()
