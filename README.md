# 🛒 Customer Segmentation & Prediction System

> **Comprehensive retail analytics: RFM segmentation, CLTV prediction, and Market Basket Analysis**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)

---

## 🎯 Problem Statement

**Course:** Machine Learning for Data Analytics (4th Semester)  
**Institution:** SRM Institute of Science and Technology, Vadapalani Campus

**Objective:** Analyze retail sales data to:
1. **Segment customers** using RFM Analysis + K-Means clustering
2. **Predict Customer Lifetime Value (CLTV)** using Gradient Boosting
3. **Discover product associations** using Market Basket Analysis (Apriori)
4. **Predict segments** for new customers using Random Forest

**Dataset:** 1,015,000 retail transactions with 13 features

---

## 💡 Solution Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    ANALYTICS PIPELINE                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   📂 Raw Transaction Data (1M+ rows)                           │
│      │                                                          │
│      ├──► 🔧 RFM Feature Engineering (10+ features)            │
│      │       │                                                  │
│      │       ├──► 🎯 K-Means Segmentation (auto-K)             │
│      │       │       └── Champions, Loyal, At-Risk, Lost       │
│      │       │                                                  │
│      │       ├──► 💰 CLTV Prediction                           │
│      │       │       └── Gradient Boosting Regressor           │
│      │       │                                                  │
│      │       └──► 🤖 Segment Classifier                        │
│      │               └── Random Forest / XGBoost               │
│      │                                                          │
│      └──► 🛒 Market Basket Analysis                            │
│              └── Apriori Algorithm → Association Rules         │
│                                                                 │
│   📱 Interactive Dashboard (6 Tabs)                            │
│      └── Overview | Segments | CLTV | Market Basket | Predict  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 Key Features & Algorithms

| Feature | Description | Algorithm | Output |
|---------|-------------|-----------|--------|
| **Customer Segmentation** | Group customers by behavior | RFM + K-Means | 3-5 segments |
| **CLTV Prediction** | Predict future customer value | Gradient Boosting | $ value per customer |
| **Market Basket Analysis** | Find product associations | Apriori | "X → Y" rules |
| **Segment Prediction** | Classify new customers | Random Forest | Segment label |
| **Cost Prediction** | Predict transaction value | XGBoost | $ transaction cost |

---

## 🏆 Analysis Outputs

### 1. Customer Segments

| Segment | Characteristics | Recommended Action |
|---------|-----------------|-------------------|
| 🏆 **Champions** | Low recency, high frequency & spend | Exclusive rewards, referral program |
| 💎 **Loyal Customers** | Consistent buyers | Upsell, loyalty program |
| 🌱 **Potential Loyalists** | Recent with growth potential | Nurture campaigns |
| ⚠️ **At Risk** | Decreasing engagement | Win-back offers, surveys |
| ❌ **Lost** | High recency, low engagement | Reactivation campaigns |

### 2. CLTV Insights

- **Predicted 12-month value** for each customer
- **Revenue contribution** by segment (Top 20% = ~80% revenue)
- **High-value customer identification** for targeted marketing

### 3. Market Basket Rules

| Rule Example | Support | Confidence | Lift |
|--------------|---------|------------|------|
| Bread → Butter | 0.05 | 0.72 | 3.2 |
| Milk, Eggs → Cheese | 0.03 | 0.65 | 2.8 |

*"Customers who buy Bread also buy Butter 72% of the time"*

---

## 📁 Project Structure

```
customer-segmentation-prediction/
│
├── main.py                    # Pipeline entry point
├── app.py                     # Streamlit dashboard (6 tabs)
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py     # Data loading & RFM features
│   ├── modeling.py            # Clustering & classification
│   ├── cltv.py                # Customer Lifetime Value prediction
│   └── market_basket.py       # Apriori & association rules
│
├── data/
│   ├── raw/                   # Place dataset here
│   │   └── Retail_Transactions_Dataset.csv
│   └── processed/
│       └── rfm_analyzed.csv   # Output with segments + CLTV
│
├── models/                    # Saved models (.pkl)
│   ├── scaler.pkl
│   ├── kmeans_model.pkl
│   ├── classifier_model.pkl
│   ├── cltv_model.pkl
│   └── cost_predictor.pkl
│
└── outputs/figures/           # Generated visualizations
    ├── eda_overview.png
    ├── segmentation_results.png
    ├── cltv_analysis.png
    ├── market_basket_analysis.png
    └── association_rules.csv
```

---

## ⚙️ Installation

```bash
# Clone/extract the project
cd customer-segmentation-prediction

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Step 1: Add Dataset

Download from [Kaggle](https://www.kaggle.com/datasets/prasad22/retail-transactions-dataset) and place in:
```
data/raw/Retail_Transactions_Dataset.csv
```

### Step 2: Run Full Pipeline

```bash
python main.py
```

**Pipeline Steps:**
1. ✅ Load & Clean Data
2. ✅ EDA Visualizations
3. ✅ RFM Feature Engineering
4. ✅ K-Means Segmentation
5. ✅ CLTV Prediction
6. ✅ Market Basket Analysis
7. ✅ Classifier Training

### Step 3: Launch Dashboard

```bash
streamlit run app.py
```

Open browser at `http://localhost:8501`

### Optional: Skip Slow Analyses

```bash
# Skip Market Basket Analysis (faster for testing)
python main.py --skip-mba

# Skip CLTV (faster for testing)
python main.py --skip-cltv

# Set specific number of clusters
python main.py --clusters 5
```

---

## 📐 Methodology

### 1. RFM Analysis

| Metric | Calculation | Interpretation |
|--------|-------------|----------------|
| **Recency (R)** | Days since last purchase | Lower = Better |
| **Frequency (F)** | Total transactions | Higher = Better |
| **Monetary (M)** | Total spend ($) | Higher = Better |

**Extended Features:** Avg transaction value, purchase rate, promo response, customer lifespan, etc.

### 2. Customer Lifetime Value (CLTV)

```
Historical CLTV = AOV × Purchase Frequency × Customer Lifespan

Predictive CLTV = Gradient Boosting Model (features: RFM + extended)
```

### 3. Market Basket Analysis (Apriori)

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Support** | P(X ∩ Y) | How often X and Y appear together |
| **Confidence** | P(Y\|X) | Probability of Y given X |
| **Lift** | Confidence / P(Y) | >1 means positive association |

---

## 📱 Dashboard Features (6 Tabs)

| Tab | Features |
|-----|----------|
| **📈 Overview** | Key metrics, RFM distributions, correlation matrix |
| **👥 Segmentation** | 3D RFM scatter, segment profiles, business interpretation |
| **💰 CLTV Analysis** | CLTV distribution, by-segment breakdown, scatter plots |
| **🛒 Market Basket** | Top rules table, support vs confidence plot, recommendation simulator |
| **🔮 Predict Customer** | Real-time segment prediction with recommendations |
| **💡 Insights** | Revenue analysis, strategic actions, trends |

---

## 📈 Sample Dashboard Screenshots

### Segmentation View
- Interactive 3D scatter plot (Recency × Frequency × Monetary)
- Color-coded by segment
- Hover for customer details

### CLTV Analysis
- Distribution histogram with mean line
- CLTV by segment bar chart
- Scatter: CLTV vs Historical Spending

### Market Basket
- Top 15 association rules by Lift
- Support vs Confidence scatter
- **Product Recommendation Simulator**: Select products → Get recommendations

---

## 🔧 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_support` | 0.005 | Minimum support for Apriori (0.5%) |
| `min_confidence` | 0.2 | Minimum confidence for rules (20%) |
| `n_clusters` | Auto | Number of segments (Silhouette-optimized) |
| `cltv_period` | 12 months | CLTV prediction horizon |

---

## 👨‍💻 Author

**Gurumurthy Seetharaman**

- 📧 Email: gurumurthyseetharaman280@gmail.com
- 🔗 GitHub: [github.com/gurumurthy_s](https://github.com/gurumurthy_s)

**Course:** Machine Learning for Data Analytics  
**Semester:** 4th (2024-2026)  
**Institution:** SRM Institute of Science and Technology, Vadapalani Campus

---

## 📚 References

1. RFM Analysis: Hughes, A.M. (1994). Strategic Database Marketing
2. Apriori Algorithm: Agrawal, R., & Srikant, R. (1994). Fast Algorithms for Mining Association Rules
3. CLTV: Fader, P.S., & Hardie, B.G. (2009). Probability Models for Customer-Base Analysis

---

## 📄 License

This project is part of academic coursework at SRM Institute of Science and Technology.

---

<p align="center">
  <b>⭐ Star this repository if you found it helpful!</b>
</p>
