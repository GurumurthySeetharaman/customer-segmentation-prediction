"""
Main Pipeline Script
====================
Orchestrates the complete customer segmentation and prediction pipeline.

Author: Gurumurthy Seetharaman

Features:
- RFM Analysis & Customer Segmentation
- Customer Lifetime Value (CLTV) Prediction
- Market Basket Analysis (Association Rules)
- Segment Classification

Usage:
    python main.py
    python main.py --data path/to/data.csv
    python main.py --clusters 5
    python main.py --skip-mba   # Skip Market Basket Analysis (faster)
"""

import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_processing import (
    load_and_clean_data, 
    create_rfm_features, 
    prepare_transaction_features
)
from modeling import (
    perform_clustering, 
    train_classifier, 
    train_cost_predictor
)
from cltv import run_cltv_analysis
from market_basket import run_market_basket_analysis


def print_banner():
    """Print project banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                                                                  ║
    ║   🛒 CUSTOMER SEGMENTATION & PREDICTION SYSTEM 🛒               ║
    ║                                                                  ║
    ║   Machine Learning for Data Analytics - Coursework Project      ║
    ║   Author: Gurumurthy Seetharaman                                ║
    ║   SRM Institute of Science and Technology                       ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_eda(df: pd.DataFrame, output_dir: str):
    """Run basic exploratory data analysis."""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    print(f"\nDataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Unique Customers: {df['Customer_Name'].nunique():,}")
    print(f"Total Revenue: ${df['Total_Cost'].sum():,.2f}")
    print(f"Avg Transaction: ${df['Total_Cost'].mean():.2f}")
    
    # Create EDA plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].hist(df['Total_Cost'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].set_xlabel('Total Cost ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Transaction Cost Distribution')
    axes[0, 0].axvline(df['Total_Cost'].mean(), color='red', linestyle='--', label=f'Mean: ${df["Total_Cost"].mean():.2f}')
    axes[0, 0].legend()
    
    store_counts = df['Store_Type'].value_counts()
    axes[0, 1].barh(store_counts.index, store_counts.values, color='coral')
    axes[0, 1].set_xlabel('Number of Transactions')
    axes[0, 1].set_title('Transactions by Store Type')
    
    cat_revenue = df.groupby('Customer_Category')['Total_Cost'].sum().sort_values()
    axes[1, 0].barh(cat_revenue.index, cat_revenue.values, color='green')
    axes[1, 0].set_xlabel('Total Revenue ($)')
    axes[1, 0].set_title('Revenue by Customer Category')
    
    df_temp = df.copy()
    df_temp['Month'] = df_temp['Date'].dt.to_period('M')
    monthly = df_temp.groupby('Month').size()
    axes[1, 1].plot(range(len(monthly)), monthly.values, marker='o', color='purple')
    axes[1, 1].set_xlabel('Month')
    axes[1, 1].set_ylabel('Transactions')
    axes[1, 1].set_title('Monthly Transaction Volume')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/eda_overview.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n>> Saved EDA plots to {output_dir}/eda_overview.png")


def run_segmentation(rfm_df: pd.DataFrame, n_clusters: int, output_dir: str):
    """Run customer segmentation analysis."""
    print("\n" + "="*60)
    print("CUSTOMER SEGMENTATION (RFM + K-MEANS)")
    print("="*60)
    
    rfm_df, kmeans = perform_clustering(
        rfm_df, 
        n_clusters=n_clusters,
        auto_find_k=(n_clusters is None)
    )
    
    print("\n--- Segment Summary ---")
    summary = rfm_df.groupby(['Cluster', 'Segment_Label']).agg({
        'Customer_Name': 'count',
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean'
    }).round(2)
    summary.columns = ['Count', 'Avg_Recency', 'Avg_Frequency', 'Avg_Monetary']
    print(summary)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    segment_counts = rfm_df['Segment_Label'].value_counts()
    colors = plt.cm.Set2(range(len(segment_counts)))
    axes[0].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%', colors=colors)
    axes[0].set_title('Customer Segment Distribution')
    
    segment_rfm = rfm_df.groupby('Segment_Label')[['Recency', 'Frequency', 'Monetary']].mean()
    segment_rfm.plot(kind='bar', ax=axes[1], rot=45)
    axes[1].set_title('Average RFM by Segment')
    axes[1].set_ylabel('Value')
    axes[1].legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/segmentation_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n>> Saved segmentation plots to {output_dir}/segmentation_results.png")
    
    return rfm_df


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Customer Segmentation Pipeline')
    parser.add_argument('--data', type=str, default='data/raw/Retail_Transactions_Dataset.csv',
                        help='Path to transaction data CSV')
    parser.add_argument('--clusters', type=int, default=None,
                        help='Number of clusters (default: auto-detect)')
    parser.add_argument('--skip-eda', action='store_true', help='Skip EDA step')
    parser.add_argument('--skip-prediction', action='store_true', help='Skip cost prediction')
    parser.add_argument('--skip-cltv', action='store_true', help='Skip CLTV analysis')
    parser.add_argument('--skip-mba', action='store_true', help='Skip Market Basket Analysis')
    args = parser.parse_args()
    
    print_banner()
    print("--- STARTING PIPELINE ---")
    
    # Ensure directories exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('outputs/figures', exist_ok=True)
    
    # Check for data file
    if not os.path.exists(args.data):
        alt_path = 'data/retail_transactions.csv'
        if os.path.exists(alt_path):
            args.data = alt_path
        else:
            print(f"\n❌ ERROR: Data file not found!")
            print(f"   Looked for: {args.data}")
            print(f"   Also tried: {alt_path}")
            print("\n   Please place your dataset in one of these locations:")
            print("   - data/raw/Retail_Transactions_Dataset.csv")
            print("   - data/retail_transactions.csv")
            sys.exit(1)
    
    # Step 1: Load Data
    print("\n" + "="*60)
    print("STEP 1: LOADING DATA")
    print("="*60)
    df = load_and_clean_data(args.data)
    
    # Step 2: EDA
    if not args.skip_eda:
        run_eda(df, 'outputs/figures')
    
    # Step 3: Feature Engineering
    print("\n" + "="*60)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*60)
    print("\nCreating RFM features...")
    rfm_df = create_rfm_features(df, include_extended=True)
    
    # Step 4: Clustering
    print("\n" + "="*60)
    print("STEP 3: CUSTOMER SEGMENTATION")
    print("="*60)
    rfm_df = run_segmentation(rfm_df, args.clusters, 'outputs/figures')
    
    # Save analyzed data
    rfm_df.to_csv('data/rfm_analyzed.csv', index=False)
    rfm_df.to_csv('data/processed/rfm_analyzed.csv', index=False)
    print(f"\n>> Saved processed data to data/rfm_analyzed.csv")
    
    # Step 5: Classification Training
    print("\n" + "="*60)
    print("STEP 4: TRAINING SEGMENT CLASSIFIER")
    print("="*60)
    train_classifier(rfm_df)
    
    # Step 6: CLTV Analysis (NEW)
    if not args.skip_cltv:
        print("\n" + "="*60)
        print("STEP 5: CUSTOMER LIFETIME VALUE (CLTV) ANALYSIS")
        print("="*60)
        rfm_df = run_cltv_analysis(rfm_df, 'outputs/figures')
        
        # Save updated data with CLTV
        rfm_df.to_csv('data/rfm_analyzed.csv', index=False)
        rfm_df.to_csv('data/processed/rfm_analyzed.csv', index=False)
    
    # Step 7: Market Basket Analysis (NEW)
    if not args.skip_mba:
        print("\n" + "="*60)
        print("STEP 6: MARKET BASKET ANALYSIS")
        print("="*60)
        mba, rules = run_market_basket_analysis(
            df, 
            output_dir='outputs/figures',
            min_support=0.005,  # 0.5% of transactions
            min_confidence=0.2  # 20% confidence
        )
    
    # Step 8: Cost Prediction
    if not args.skip_prediction:
        print("\n" + "="*60)
        print("STEP 5: TRAINING COST PREDICTOR")
        print("="*60)
        df_features = prepare_transaction_features(df)
        train_cost_predictor(df_features)
    
    # Final summary
    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETE SUCCESSFULLY")
    print("="*60)
    
    print(f"""
    Generated Files:
    ├── data/rfm_analyzed.csv          (Customer segments + CLTV)
    ├── models/scaler.pkl              (Feature scaler)
    ├── models/kmeans_model.pkl        (Clustering model)
    ├── models/classifier_model.pkl    (Segment predictor)
    ├── models/cltv_model.pkl          (CLTV predictor)
    ├── models/cost_predictor.pkl      (Cost predictor)
    ├── outputs/figures/               (Visualizations)
    │   ├── eda_overview.png
    │   ├── segmentation_results.png
    │   ├── cltv_analysis.png
    │   ├── market_basket_analysis.png
    │   └── association_rules.csv
    
    Analysis Completed:
    ✅ RFM Customer Segmentation
    ✅ Customer Lifetime Value (CLTV) Prediction
    ✅ Market Basket Analysis (Product Associations)
    ✅ Segment Classification Model
    
    Next Steps:
    1. Launch the dashboard:
       streamlit run app.py
       
    2. View at: http://localhost:8501
    """)


if __name__ == "__main__":
    main()
