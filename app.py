"""
app.py — Smart Retail Sales Intelligence Dashboard
Entry point. Streamlit multi-page app with sidebar navigation.
"""

import streamlit as st
import os, sys

sys.path.insert(0, os.path.dirname(__file__))

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="RetailIQ — Sales Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "RetailIQ v2.0 — Advanced Retail Analytics Platform"},
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Google Font import */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* Root variables */
:root {
    --primary: #6C63FF;
    --primary-light: #8B85FF;
    --accent: #FF6B6B;
    --success: #00D4AA;
    --warning: #FFB347;
    --dark-bg: #0E1117;
    --card-bg: #1A1D2E;
    --card-border: #2D3154;
    --text-primary: #F0F2FF;
    --text-secondary: #9BA3C7;
}

/* Global font */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

/* Main background */
.stApp { background: #0A0D1A; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1117 0%, #141828 100%);
    border-right: 1px solid #1E2340;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1A1D2E 0%, #141828 100%);
    border: 1px solid #2D3154;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(108, 99, 255, 0.15);
}

/* Section headers */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #F0F2FF;
    letter-spacing: 0.02em;
    padding: 0.5rem 0;
    border-bottom: 2px solid #6C63FF;
    margin-bottom: 1rem;
}

/* Card container */
.card {
    background: linear-gradient(135deg, #1A1D2E 0%, #141828 100%);
    border: 1px solid #2D3154;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* Badge styles */
.badge-success { background:#00D4AA22; color:#00D4AA; padding:2px 8px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.badge-warning { background:#FFB34722; color:#FFB347; padding:2px 8px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.badge-danger  { background:#FF6B6B22; color:#FF6B6B; padding:2px 8px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.badge-info    { background:#6C63FF22; color:#6C63FF; padding:2px 8px; border-radius:20px; font-size:0.75rem; font-weight:600; }

/* Logo area */
.logo-text {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #FF6B6B);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
}

/* Streamlit tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    background: #1A1D2E;
    border: 1px solid #2D3154;
    border-radius: 8px;
    color: #9BA3C7;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF22, #8B85FF22);
    border-color: #6C63FF;
    color: #F0F2FF;
}

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #2D3154; border-radius: 8px; }

/* Selectbox, slider */
.stSelectbox > div > div, .stMultiSelect > div > div {
    background: #1A1D2E !important;
    border-color: #2D3154 !important;
}

/* Divider */
hr { border-color: #1E2340; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0E1117; }
::-webkit-scrollbar-thumb { background: #2D3154; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ────────────────────────────────────────────────────────
from utils.data_loader import load_sales_data, load_inventory_data, apply_filters

with st.sidebar:
    st.markdown('<div class="logo-text">📊 RetailIQ</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#9BA3C7;font-size:0.75rem;margin-top:-4px;">Sales Intelligence v2.0</p>', unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "🏠  Executive Overview",
            "📈  Sales Analytics",
            "🤖  ML Forecasting",
            "👥  Customer Intelligence",
            "🔍  Anomaly Detection",
            "💰  Price & Promo Analysis",
            "📦  Inventory Monitor",
            "🧪  Model Insights",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**⚙️ Global Filters**")

    # Load data for filter options
    with st.spinner("Loading data…"):
        df_all = load_sales_data()

    store_options = {v["store_id"]: f"{v['store_name']} ({v['store_id']})"
                    for v in [{"store_id": s, "store_name": n}
                    for s, n in df_all[["store_id","store_name"]].drop_duplicates().values]}

    selected_stores = st.multiselect(
        "Stores",
        options=df_all["store_id"].unique().tolist(),
        default=df_all["store_id"].unique().tolist(),
        format_func=lambda x: df_all[df_all["store_id"]==x]["store_name"].iloc[0] + f" ({x})",
    )
    selected_cats = st.multiselect(
        "Categories",
        options=sorted(df_all["category"].unique().tolist()),
        default=sorted(df_all["category"].unique().tolist()),
    )
    date_min = df_all["date"].min().date()
    date_max = df_all["date"].max().date()
    selected_dates = st.date_input(
        "Date Range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )
    if len(selected_dates) < 2:
        selected_dates = (selected_dates[0], date_max)

    st.markdown("---")
    st.caption("Data: Jan 2023 – Dec 2025")
    st.caption("Developed by Yash Jain")
    st.caption("Model: LightGBM + IsolationForest")

# ── Apply filters & route ─────────────────────────────────────────────────────
df = apply_filters(df_all, selected_stores, selected_cats, selected_dates)

if page.startswith("🏠"):
    from pages.overview import show
    show(df, df_all, selected_dates)

elif page.startswith("📈"):
    from pages.sales_analytics import show
    show(df)

elif page.startswith("🤖"):
    from pages.forecasting import show
    show(df_all, selected_stores, selected_cats)

elif page.startswith("👥"):
    from pages.customer_intelligence import show
    show(df)

elif page.startswith("🔍"):
    from pages.anomaly_detection import show
    show(df)

elif page.startswith("💰"):
    from pages.promo_price import show
    show(df)

elif page.startswith("📦"):
    from pages.inventory import show
    df_inv = load_inventory_data()
    show(df_inv, df)

elif page.startswith("🧪"):
    from pages.model_insights import show
    show(df)
