"""
Streamlit Dashboard
===================
Interactive dashboard for customer segmentation analysis and prediction.

Author: Gurumurthy Seetharaman

Features:
- Customer Segmentation Overview
- CLTV Analysis & Visualization
- Market Basket Analysis (Product Recommendations)
- Segment Prediction

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Page Config
st.set_page_config(
    page_title="Customer Segmentation Pro", 
    page_icon="🛒",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🛒 Customer Segmentation & Prediction System</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: gray;">Machine Learning for Data Analytics | Gurumurthy Seetharaman</p>', unsafe_allow_html=True)


# Data Loading Functions
@st.cache_data
def load_data():
    """Load analyzed RFM data."""
    paths = ['data/rfm_analyzed.csv', 'data/processed/rfm_analyzed.csv']
    for path in paths:
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


@st.cache_data
def load_raw_data():
    """Load raw transaction data."""
    paths = ['data/raw/Retail_Transactions_Dataset.csv', 'data/retail_transactions.csv']
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df['Date'] = pd.to_datetime(df['Date'])
            return df
    return None


@st.cache_resource
def load_models():
    """Load trained models."""
    models = {}
    if os.path.exists('models/scaler.pkl'):
        models['scaler'] = joblib.load('models/scaler.pkl')
    if os.path.exists('models/kmeans_model.pkl'):
        models['kmeans'] = joblib.load('models/kmeans_model.pkl')
    if os.path.exists('models/classifier_model.pkl'):
        models['classifier'] = joblib.load('models/classifier_model.pkl')
    if os.path.exists('models/cost_predictor.pkl'):
        models['cost_predictor'] = joblib.load('models/cost_predictor.pkl')
    if os.path.exists('models/cltv_model.pkl'):
        models['cltv_model'] = joblib.load('models/cltv_model.pkl')
    return models


@st.cache_data
def load_association_rules():
    """Load association rules from Market Basket Analysis."""
    path = 'outputs/figures/association_rules.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# Load data and models
df = load_data()
raw_df = load_raw_data()
models = load_models()
association_rules = load_association_rules()

# Check if data exists
if df is None:
    st.error("⚠️ Data not found! Please run `python main.py` first to generate the analysis.")
    st.info("""
    **Quick Start:**
    1. Place your dataset in `data/raw/Retail_Transactions_Dataset.csv`
    2. Run `python main.py` in your terminal
    3. Refresh this page
    """)
    st.stop()


# Sidebar
st.sidebar.header("📊 Dashboard")
st.sidebar.markdown("---")
st.sidebar.subheader("Data Summary")
st.sidebar.metric("Total Customers", f"{len(df):,}")
st.sidebar.metric("Segments", df['Segment_Label'].nunique() if 'Segment_Label' in df.columns else df['Cluster'].nunique())
st.sidebar.metric("Avg RFM Score", f"{df['RFM_Score'].mean():.1f}" if 'RFM_Score' in df.columns else "N/A")
if 'Predicted_CLTV' in df.columns:
    st.sidebar.metric("Avg CLTV", f"${df['Predicted_CLTV'].mean():.0f}")
st.sidebar.markdown("---")
st.sidebar.markdown("**Author:** Gurumurthy S.")


# Main Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Overview", 
    "👥 Segmentation", 
    "💰 CLTV Analysis",
    "🛒 Market Basket",
    "🔮 Predict Customer",
    "💡 Insights"
])


# TAB 1: OVERVIEW
with tab1:
    st.subheader("Dashboard Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", f"{len(df):,}")
    with col2:
        st.metric("Total Revenue", f"${df['Monetary'].sum():,.0f}")
    with col3:
        st.metric("Avg Frequency", f"{df['Frequency'].mean():.1f}")
    with col4:
        st.metric("Avg Recency", f"{df['Recency'].mean():.0f} days")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 RFM Distribution")
        fig = make_subplots(rows=1, cols=3, subplot_titles=['Recency', 'Frequency', 'Monetary'])
        fig.add_trace(go.Histogram(x=df['Recency'], name='Recency', marker_color='#1E88E5'), row=1, col=1)
        fig.add_trace(go.Histogram(x=df['Frequency'], name='Frequency', marker_color='#43A047'), row=1, col=2)
        fig.add_trace(go.Histogram(x=df['Monetary'], name='Monetary', marker_color='#FB8C00'), row=1, col=3)
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Segment Distribution")
        segment_col = 'Segment_Label' if 'Segment_Label' in df.columns else 'Cluster'
        segment_counts = df[segment_col].value_counts()
        fig = px.pie(values=segment_counts.values, names=segment_counts.index, color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 🔗 RFM Correlation Matrix")
    corr_cols = ['Recency', 'Frequency', 'Monetary']
    if 'Avg_Discount' in df.columns:
        corr_cols.append('Avg_Discount')
    corr_matrix = df[corr_cols].corr()
    fig = px.imshow(corr_matrix, text_auto='.2f', color_continuous_scale='RdBu_r', aspect='auto')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


# TAB 2: SEGMENTATION
with tab2:
    st.subheader("Customer Segmentation Analysis")
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("### 🎯 Customer Segments (3D View)")
        df_sample = df.sample(min(5000, len(df)), random_state=42)
        segment_col = 'Segment_Label' if 'Segment_Label' in df.columns else 'Cluster'
        
        fig = px.scatter_3d(
            df_sample, x='Recency', y='Frequency', z='Monetary',
            color=segment_col, opacity=0.7,
            hover_data=['Customer_Name'] if 'Customer_Name' in df.columns else None,
            title="3D Segmentation: RFM Space"
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📋 Segment Characteristics")
        agg_cols = ['Recency', 'Frequency', 'Monetary']
        if 'Avg_Discount' in df.columns:
            agg_cols.append('Avg_Discount')
        
        avg_df = df.groupby(segment_col)[agg_cols].mean().round(2).reset_index()
        avg_df['Count'] = df.groupby(segment_col).size().values
        
        st.dataframe(
            avg_df.style.highlight_max(axis=0, subset=agg_cols, color='lightgreen')
                       .highlight_min(axis=0, subset=['Recency'], color='lightgreen'),
            use_container_width=True, hide_index=True
        )
        
        st.markdown("### 📖 Segment Guide")
        interpretations = {
            'Champions': ('🏆', 'High value, frequent, recent buyers. Reward and retain!'),
            'High Value': ('🏆', 'Your best customers. Focus on retention.'),
            'Loyal Customers': ('💎', 'Consistent buyers. Upsell opportunities.'),
            'Medium Value': ('📊', 'Average customers. Nurture to grow.'),
            'Potential Loyalists': ('🌱', 'Recent buyers with potential. Nurture them!'),
            'At Risk': ('⚠️', 'Were good customers, now slipping. Re-engage!'),
            'Low Value': ('📉', 'Low engagement. Win-back campaigns needed.'),
            'Lost': ('❌', 'Churned customers. Consider win-back offers.')
        }
        
        for segment in avg_df[segment_col].unique():
            if segment in interpretations:
                emoji, desc = interpretations[segment]
                st.markdown(f"**{emoji} {segment}:** {desc}")
    
    st.markdown("### 📊 Segment Comparison")
    fig = px.bar(
        avg_df.melt(id_vars=[segment_col], value_vars=['Recency', 'Frequency', 'Monetary']),
        x=segment_col, y='value', color='variable', barmode='group', title='RFM Metrics by Segment'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


# TAB 3: CLTV ANALYSIS (NEW)
with tab3:
    st.subheader("💰 Customer Lifetime Value (CLTV) Analysis")
    
    if 'Predicted_CLTV' not in df.columns:
        st.warning("⚠️ CLTV data not available. Run `python main.py` to generate CLTV predictions.")
        st.info("CLTV analysis predicts the future value of each customer based on their historical behavior.")
    else:
        # Key CLTV metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Average CLTV", f"${df['Predicted_CLTV'].mean():.2f}")
        with col2:
            st.metric("Median CLTV", f"${df['Predicted_CLTV'].median():.2f}")
        with col3:
            st.metric("Total Customer Value", f"${df['Predicted_CLTV'].sum():,.0f}")
        with col4:
            top_20_pct = df.nlargest(int(len(df)*0.2), 'Predicted_CLTV')['Predicted_CLTV'].sum() / df['Predicted_CLTV'].sum() * 100
            st.metric("Top 20% Contribution", f"{top_20_pct:.1f}%")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 CLTV Distribution")
            fig = px.histogram(
                df, x='Predicted_CLTV', nbins=50,
                title='Customer Lifetime Value Distribution',
                color_discrete_sequence=['steelblue']
            )
            fig.add_vline(x=df['Predicted_CLTV'].mean(), line_dash="dash", 
                         annotation_text=f"Mean: ${df['Predicted_CLTV'].mean():.0f}")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🎯 CLTV by Segment")
            segment_col = 'Segment_Label' if 'Segment_Label' in df.columns else 'Cluster'
            cltv_by_segment = df.groupby(segment_col)['Predicted_CLTV'].mean().sort_values(ascending=True)
            
            fig = px.bar(
                x=cltv_by_segment.values, y=cltv_by_segment.index,
                orientation='h', color=cltv_by_segment.values,
                color_continuous_scale='Greens',
                title='Average CLTV by Customer Segment'
            )
            fig.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # CLTV vs RFM scatter
        st.markdown("### 🔗 CLTV Relationships")
        col1, col2 = st.columns(2)
        
        with col1:
            sample_df = df.sample(min(3000, len(df)))
            fig = px.scatter(
                sample_df, x='Monetary', y='Predicted_CLTV',
                color=segment_col if segment_col in df.columns else None,
                opacity=0.5, title='CLTV vs Historical Spending'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(
                sample_df, x='Frequency', y='Predicted_CLTV',
                color=segment_col if segment_col in df.columns else None,
                opacity=0.5, title='CLTV vs Purchase Frequency'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # CLTV segments table
        st.markdown("### 📋 CLTV Summary by Segment")
        cltv_summary = df.groupby(segment_col).agg({
            'Customer_Name': 'count',
            'Predicted_CLTV': ['mean', 'sum', 'std']
        }).round(2)
        cltv_summary.columns = ['Customers', 'Avg CLTV', 'Total CLTV', 'CLTV Std']
        cltv_summary['Revenue %'] = (cltv_summary['Total CLTV'] / cltv_summary['Total CLTV'].sum() * 100).round(1)
        st.dataframe(cltv_summary.sort_values('Avg CLTV', ascending=False), use_container_width=True)


# TAB 4: MARKET BASKET ANALYSIS (NEW)
with tab4:
    st.subheader("🛒 Market Basket Analysis")
    st.markdown("*Discover which products are frequently bought together*")
    
    if association_rules is None or len(association_rules) == 0:
        st.warning("⚠️ Association rules not available. Run `python main.py` to generate Market Basket Analysis.")
        st.info("""
        **What is Market Basket Analysis?**
        - Discovers product associations (e.g., "Customers who buy bread also buy butter")
        - Uses the Apriori algorithm to find frequent itemsets
        - Generates rules with confidence and lift metrics
        """)
    else:
        # Key metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rules", len(association_rules))
        with col2:
            st.metric("Avg Lift", f"{association_rules['lift'].mean():.2f}")
        with col3:
            st.metric("Max Lift", f"{association_rules['lift'].max():.2f}")
        
        st.markdown("---")
        
        # Top rules table
        st.markdown("### 🔝 Top Association Rules")
        st.markdown("*Rules sorted by Lift (higher lift = stronger association)*")
        
        top_rules = association_rules.nlargest(15, 'lift')[['antecedent', 'consequent', 'support', 'confidence', 'lift']]
        top_rules.columns = ['If Customer Buys', 'They Also Buy', 'Support', 'Confidence', 'Lift']
        
        st.dataframe(
            top_rules.style.format({
                'Support': '{:.3f}',
                'Confidence': '{:.2%}',
                'Lift': '{:.2f}'
            }).background_gradient(subset=['Lift'], cmap='Greens'),
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Support vs Confidence")
            fig = px.scatter(
                association_rules, x='support', y='confidence',
                color='lift', size='lift',
                color_continuous_scale='RdYlGn',
                hover_data=['antecedent', 'consequent'],
                title='Rule Quality Analysis'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📈 Lift Distribution")
            fig = px.histogram(
                association_rules, x='lift', nbins=30,
                title='Distribution of Lift Values',
                color_discrete_sequence=['coral']
            )
            fig.add_vline(x=1.0, line_dash="dash", annotation_text="Lift=1 (No association)")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Product recommendation simulator
        st.markdown("---")
        st.markdown("### 🎯 Product Recommendation Simulator")
        
        # Get unique products from rules
        all_products = set()
        for _, row in association_rules.iterrows():
            all_products.update(row['antecedent'].split(', '))
        all_products = sorted(list(all_products))
        
        selected_products = st.multiselect(
            "Select products in customer's basket:",
            options=all_products,
            default=all_products[:2] if len(all_products) >= 2 else all_products
        )
        
        if selected_products:
            # Find recommendations
            recommendations = []
            for _, rule in association_rules.iterrows():
                antecedent_items = set(rule['antecedent'].split(', '))
                if antecedent_items.issubset(set(selected_products)):
                    consequent_items = rule['consequent'].split(', ')
                    for item in consequent_items:
                        if item not in selected_products:
                            recommendations.append({
                                'Product': item,
                                'Confidence': rule['confidence'],
                                'Lift': rule['lift'],
                                'Based On': rule['antecedent']
                            })
            
            if recommendations:
                rec_df = pd.DataFrame(recommendations).drop_duplicates(subset=['Product'])
                rec_df = rec_df.nlargest(5, 'Lift')
                
                st.success(f"**Recommended Products** (based on basket: {', '.join(selected_products)})")
                st.dataframe(
                    rec_df.style.format({'Confidence': '{:.2%}', 'Lift': '{:.2f}'})
                          .background_gradient(subset=['Lift'], cmap='Greens'),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No recommendations found for this basket combination.")
        
        # Metrics explanation
        with st.expander("📖 Understanding the Metrics"):
            st.markdown("""
            - **Support**: Proportion of transactions containing both items (0.01 = 1% of transactions)
            - **Confidence**: Probability of buying Y given X was bought (0.5 = 50% chance)
            - **Lift**: How much more likely Y is bought when X is bought vs random
                - Lift > 1: Positive association (products bought together more than random)
                - Lift = 1: No association
                - Lift < 1: Negative association (products rarely bought together)
            """)


# TAB 5: PREDICTION
with tab5:
    st.subheader("🔮 Predict Customer Segment")
    st.markdown("Enter customer RFM details to predict their segment:")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        recency = st.number_input("📅 Days Since Last Purchase", min_value=0, max_value=1000, value=30)
    with col2:
        frequency = st.number_input("🔄 Total Transactions", min_value=1, max_value=500, value=10)
    with col3:
        monetary = st.number_input("💰 Total Spend ($)", min_value=0.0, max_value=50000.0, value=500.0)
    with col4:
        discount = st.number_input("🏷️ Avg Discount Rate", min_value=0.0, max_value=1.0, value=0.2)
    
    if st.button("🎯 Predict Segment", type="primary", use_container_width=True):
        if 'classifier' not in models:
            st.error("Classifier model not found. Please run `python main.py` first.")
        else:
            new_data = pd.DataFrame([[recency, frequency, monetary, discount]], 
                                    columns=['Recency', 'Frequency', 'Monetary', 'Avg_Discount'])
            
            prediction = models['classifier'].predict(new_data)[0]
            
            segment_col = 'Segment_Label' if 'Segment_Label' in df.columns else 'Cluster'
            if segment_col == 'Segment_Label':
                cluster_to_label = df.groupby('Cluster')['Segment_Label'].first().to_dict()
                segment_label = cluster_to_label.get(prediction, f"Cluster {prediction}")
            else:
                segment_label = f"Cluster {prediction}"
            
            st.success(f"### This customer belongs to: **{segment_label}**")
            
            st.markdown("---")
            st.markdown("### 📊 Comparison with Segment Average")
            
            col1, col2 = st.columns(2)
            
            with col1:
                segment_avg = df[df['Cluster'] == prediction][['Recency', 'Frequency', 'Monetary']].mean()
                comparison = pd.DataFrame({
                    'Metric': ['Recency (days)', 'Frequency', 'Monetary ($)'],
                    'This Customer': [recency, frequency, monetary],
                    'Segment Average': [segment_avg['Recency'], segment_avg['Frequency'], segment_avg['Monetary']]
                })
                st.dataframe(comparison, use_container_width=True, hide_index=True)
            
            with col2:
                fig = go.Figure()
                fig.add_trace(go.Bar(name='This Customer', x=['Recency', 'Frequency', 'Monetary'],
                                     y=[recency, frequency, monetary], marker_color='#1E88E5'))
                fig.add_trace(go.Bar(name='Segment Avg', x=['Recency', 'Frequency', 'Monetary'],
                                     y=[segment_avg['Recency'], segment_avg['Frequency'], segment_avg['Monetary']],
                                     marker_color='#90CAF9'))
                fig.update_layout(barmode='group', height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### 💡 Recommended Action")
            recommendations = {
                'Champions': "Offer exclusive rewards, early access to new products, and referral bonuses.",
                'High Value': "Maintain engagement with personalized offers and excellent service.",
                'Loyal Customers': "Upsell premium products and introduce loyalty programs.",
                'Medium Value': "Increase engagement through targeted campaigns and promotions.",
                'Potential Loyalists': "Nurture with welcome sequences and special first-time offers.",
                'At Risk': "Re-engage with win-back campaigns and personalized outreach.",
                'Low Value': "Consider reactivation campaigns with significant incentives.",
                'Lost': "Send win-back offers, survey to understand churn reasons."
            }
            rec = recommendations.get(segment_label, "Analyze customer behavior and tailor engagement accordingly.")
            st.info(rec)


# TAB 6: INSIGHTS
with tab6:
    st.subheader("💡 Business Insights & Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Segment Performance")
        segment_col = 'Segment_Label' if 'Segment_Label' in df.columns else 'Cluster'
        
        segment_revenue = df.groupby(segment_col)['Monetary'].agg(['sum', 'mean', 'count']).round(2)
        segment_revenue.columns = ['Total Revenue', 'Avg Revenue', 'Customers']
        segment_revenue['Revenue %'] = (segment_revenue['Total Revenue'] / segment_revenue['Total Revenue'].sum() * 100).round(1)
        segment_revenue = segment_revenue.sort_values('Total Revenue', ascending=False)
        
        st.dataframe(segment_revenue, use_container_width=True)
        
        fig = px.bar(x=segment_revenue.index, y=segment_revenue['Revenue %'],
                     color=segment_revenue['Revenue %'], color_continuous_scale='Greens',
                     title='Revenue Contribution by Segment (%)')
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Strategic Recommendations")
        
        top_segment = segment_revenue.index[0]
        bottom_segment = segment_revenue.index[-1]
        
        st.markdown(f"""
        **🏆 Focus Area: {top_segment}**
        - Contributes {segment_revenue.loc[top_segment, 'Revenue %']}% of total revenue
        - Priority: Retention and upselling
        
        **⚠️ Improvement Area: {bottom_segment}**
        - Contributes only {segment_revenue.loc[bottom_segment, 'Revenue %']}% of revenue
        - Priority: Reactivation campaigns
        """)
        
        st.markdown("---")
        st.markdown("### 📋 Action Items")
        
        actions = [
            ("🏆 Reward Top Customers", "Implement VIP program for Champions/High Value segments"),
            ("📧 Re-engage At-Risk", "Send personalized win-back emails with special offers"),
            ("📊 Analyze Churn", "Survey lost customers to understand why they left"),
            ("🎯 Target Potential", "Create nurture campaigns for Potential Loyalists"),
        ]
        
        for title, desc in actions:
            with st.expander(title):
                st.write(desc)
    
    if raw_df is not None:
        st.markdown("---")
        st.markdown("### 📈 Transaction Trends")
        
        col1, col2 = st.columns(2)
        
        with col1:
            raw_df['Month'] = raw_df['Date'].dt.to_period('M').astype(str)
            monthly = raw_df.groupby('Month').agg({'Transaction_ID': 'count', 'Total_Cost': 'sum'}).reset_index()
            monthly.columns = ['Month', 'Transactions', 'Revenue']
            
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=monthly['Month'], y=monthly['Transactions'], name="Transactions", marker_color='#1E88E5'), secondary_y=False)
            fig.add_trace(go.Scatter(x=monthly['Month'], y=monthly['Revenue'], name="Revenue", marker_color='#43A047', mode='lines+markers'), secondary_y=True)
            fig.update_layout(height=350, title='Monthly Performance')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            store_perf = raw_df.groupby('Store_Type')['Total_Cost'].mean().sort_values(ascending=True)
            fig = px.bar(x=store_perf.values, y=store_perf.index, orientation='h',
                        color=store_perf.values, color_continuous_scale='Blues',
                        title='Avg Transaction by Store Type')
            fig.update_layout(height=350, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)


# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: gray;">'
    'Customer Segmentation & Prediction System | '
    'Built by Gurumurthy Seetharaman | '
    'Machine Learning for Data Analytics Coursework'
    '</p>',
    unsafe_allow_html=True
)
