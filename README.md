# 📊 RetailIQ — Smart Retail Sales Intelligence Dashboard

> **Advanced Data Science & Analytics Platform**  
> Python · Streamlit · LightGBM · Plotly · Scikit-learn  
> **Developed by Yash Jain**
---

## 🚀 Overview

RetailIQ is a **production-grade retail analytics dashboard** built entirely with the Data Science stack. It transforms raw retail transaction data into actionable intelligence using machine learning, statistical analysis, and interactive visualizations.



---

## 🎯 Features

| Module | Description | ML/Stats |
|--------|-------------|----------|
| 🏠 **Executive Overview** | KPIs, revenue trends, heatmaps, category mix | — |
| 📈 **Sales Analytics** | Daily/weekly/monthly trends, YoY comparison, payment mix | — |
| 🤖 **ML Forecasting** | 90-day sales predictions with CI bands | LightGBM, Lag features |
| 👥 **Customer Intelligence** | RFM segmentation, K-Means clustering, Cohort retention | K-Means, RFM |
| 🔍 **Anomaly Detection** | Detect revenue spikes & fraud | Isolation Forest |
| 💰 **Price & Promo Analysis** | Promotion uplift, price elasticity | OLS Log-Log Regression |
| 📦 **Inventory Monitor** | Stock status, days of supply heatmap, stockout alerts | — |
| 🧪 **Model Insights** | Correlation matrix, distributions, What-If simulator | Price Elasticity |

---

## 🛠 Tech Stack

```
Python 3.10+
├── streamlit          # Dashboard framework
├── pandas             # Data manipulation
├── numpy              # Numerical computing
├── plotly             # Interactive visualizations
├── scikit-learn       # K-Means, Isolation Forest, StandardScaler
├── lightgbm           # Gradient boosting for forecasting
├── statsmodels        # Exponential smoothing fallback
└── scipy              # Statistical analysis
```

---

## ⚙️ Installation & Setup

### 1. Clone / Extract the project
```bash
cd retail_intelligence
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# OR
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate synthetic data (first run only, ~30s)
```bash
python data/generate_data.py
```

### 5. Launch the dashboard
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
retail_intelligence/
├── app.py                          # Main entry point + sidebar navigation
├── requirements.txt                # All dependencies
├── README.md
│
├── data/
│   ├── generate_data.py            # Synthetic dataset generator (3yr, 5 stores, 6 cats)
│   ├── sales_data.parquet          # Generated on first run
│   └── inventory_data.parquet      # Generated on first run
│
├── pages/
│   ├── overview.py                 # Executive KPIs & heatmaps
│   ├── sales_analytics.py          # Trend, YoY, payment mix
│   ├── forecasting.py              # LightGBM forecasting UI
│   ├── customer_intelligence.py    # RFM, K-Means, Cohort
│   ├── anomaly_detection.py        # Isolation Forest
│   ├── promo_price.py              # Promotions & elasticity
│   ├── inventory.py                # Stock monitoring
│   └── model_insights.py           # Explainability & simulator
│
├── models/
│   └── ml_models.py                # All ML: LightGBM, K-Means, IsoForest, OLS
│
└── utils/
    ├── data_loader.py              # Cached data loading & filtering
    └── metrics.py                  # KPI & aggregation functions
```

---

## 📊 Dataset Details

Synthetic data generated for **Jan 2023 – Dec 2025**:
- **5 Stores**: Mumbai (×2), Delhi (×2), Bengaluru (×1)
- **6 Categories**: Electronics, Apparel, Grocery, Home & Living, Beauty, Sports
- **~21 Promotion Events** across 3 years (Diwali, Black Friday, Republic Day, etc.)
- **Realistic seasonality**: Monthly + day-of-week patterns
- **0.5% injected anomalies** for anomaly detection testing
- **RFM-ready customer IDs** with 5 behavioral segments

---

## 🤖 ML Models

### 1. LightGBM Forecasting
- **Features**: Lags (1,7,14,30d), rolling mean/std, calendar features
- **Training**: 85% historical split, early stopping
- **Output**: Point forecast + 80% & 95% CI via residual bootstrap

### 2. K-Means Customer Clustering
- **Input**: RFM (Recency, Frequency, Monetary) scores
- **Preprocessing**: StandardScaler
- **Output**: 2–8 configurable clusters with elbow curve

### 3. Isolation Forest Anomaly Detection
- **Input**: Daily revenue, orders, avg basket, calendar features, z-score
- **Output**: Binary anomaly flag + decision score

### 4. Price Elasticity (OLS Log-Log)
- **Model**: `log(Qty) ~ β₀ + β₁·log(Price)`
- **Output**: Elasticity coefficient + R² + pricing recommendation

---

## 🎨 Design System

| Color | Usage |
|-------|-------|
| `#6C63FF` | Primary — charts, metrics, CTAs |
| `#FF6B6B` | Accent / alerts |
| `#00D4AA` | Success / positive delta |
| `#FFB347` | Warning / medium severity |
| `#9BA3C7` | Secondary text |
| `#1A1D2E` | Card backgrounds |
| `#0A0D1A` | App background |

Font: **DM Sans** (body) + **DM Mono** (code)

---
## 📸 Screenshots

### 🏠 Executive Overview
![Executive Overview](assets/Executive%20Overview.png)


---

### 📈 Sales Analytics
![Sales Analytics](assets/Sales%20Analytics.png)


---

### 🤖 Forecasting (ML)
![Forecasting](assets/Model%20Insights%20%26%20Explainability.png)


---

### 👥 Customer Intelligence
![Customer Intelligence](assets/Customer%20Intelligence.png)


---

### 🔍 Anomaly Detection
![Anomaly Detection](assets/Anomaly%20Detection.png)


---

### 💰 Price & Promotion Analysis
![Price & Promotion](assets/Price%20%26%20Promotion%20Analysis.png)


---

### 📦 Inventory Monitor
![Inventory Monitor](assets/Inventory%20Monitor.png)


---

### 🧪 Model Insights & Explainability
![Model Insights](assets/Model%20Insights%20%26%20Explainability.png)

---
## 📌 Notes

- First launch auto-generates data (~30 seconds, one-time)
- All ML models run **in-process** — no external API calls
- Streamlit `@st.cache_data` ensures fast subsequent loads
- Forecasting requires clicking **"Run Forecast"** per store/category pair

---

Built with ❤️ using Python Data Science stack — May 2026
