"""
Data Processing Module
======================
Handles data loading, cleaning, and RFM feature engineering.

Original Author: Gurumurthy Seetharaman
Enhanced: March 2026
"""

import pandas as pd
import numpy as np
import datetime as dt
from ast import literal_eval
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Loads the CSV file and performs cleaning.
    
    Args:
        filepath: Path to the retail transactions CSV
        
    Returns:
        Cleaned DataFrame
    """
    print(f"Loading data from {filepath}...")
    
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found at {filepath}. Please check the 'data' folder.")
    
    print(f"  Raw data shape: {df.shape}")
    
    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'], format='mixed')
    
    # Convert Discount_Applied to boolean/numeric
    if df['Discount_Applied'].dtype == object:
        df['Discount_Applied'] = df['Discount_Applied'].map({
            'TRUE': 1, 'FALSE': 0, 
            'True': 1, 'False': 0,
            True: 1, False: 0
        }).fillna(0).astype(int)
    
    # Drop rows where Customer_Name is missing
    df.dropna(subset=['Customer_Name'], inplace=True)
    
    # Remove duplicates
    initial_len = len(df)
    df.drop_duplicates(inplace=True)
    print(f"  Removed {initial_len - len(df)} duplicates")
    
    print(f"  Cleaned data shape: {df.shape}")
    
    return df


def parse_product_list(product_str: str) -> list:
    """Safely parse product list from string representation."""
    if isinstance(product_str, list):
        return product_str
    try:
        return literal_eval(product_str)
    except:
        return []


def create_rfm_features(df: pd.DataFrame, include_extended: bool = True) -> pd.DataFrame:
    """
    Converts transaction data into Customer-Level RFM features.
    
    Args:
        df: Transaction-level DataFrame
        include_extended: Whether to include extended features beyond basic RFM
        
    Returns:
        Customer-level DataFrame with RFM and additional features
    """
    print("Creating RFM features...")
    
    # 1. Determine the 'Analysis Date' (1 day after the last transaction)
    analysis_date = df['Date'].max() + dt.timedelta(days=1)
    print(f"  Analysis date: {analysis_date.date()}")
    
    # 2. Basic RFM Aggregation
    rfm = df.groupby('Customer_Name').agg({
        'Date': lambda x: (analysis_date - x.max()).days,  # Recency
        'Transaction_ID': 'count',                          # Frequency
        'Total_Cost': 'sum',                                # Monetary
        'Discount_Applied': 'mean'                          # Avg Discount
    }).reset_index()
    
    # 3. Rename columns
    rfm.columns = ['Customer_Name', 'Recency', 'Frequency', 'Monetary', 'Avg_Discount']
    
    if include_extended:
        # 4. EXTENDED FEATURES
        
        # Average transaction value
        avg_transaction = df.groupby('Customer_Name')['Total_Cost'].mean().reset_index()
        avg_transaction.columns = ['Customer_Name', 'Avg_Transaction_Value']
        rfm = rfm.merge(avg_transaction, on='Customer_Name', how='left')
        
        # Transaction value standard deviation
        std_transaction = df.groupby('Customer_Name')['Total_Cost'].std().fillna(0).reset_index()
        std_transaction.columns = ['Customer_Name', 'Transaction_Std']
        rfm = rfm.merge(std_transaction, on='Customer_Name', how='left')
        
        # Average items per transaction
        avg_items = df.groupby('Customer_Name')['Total_Items'].mean().reset_index()
        avg_items.columns = ['Customer_Name', 'Avg_Items_Per_Transaction']
        rfm = rfm.merge(avg_items, on='Customer_Name', how='left')
        
        # Preferred payment method
        preferred_payment = df.groupby('Customer_Name')['Payment_Method'].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
        ).reset_index()
        preferred_payment.columns = ['Customer_Name', 'Preferred_Payment']
        rfm = rfm.merge(preferred_payment, on='Customer_Name', how='left')
        
        # Preferred store type
        preferred_store = df.groupby('Customer_Name')['Store_Type'].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
        ).reset_index()
        preferred_store.columns = ['Customer_Name', 'Preferred_Store']
        rfm = rfm.merge(preferred_store, on='Customer_Name', how='left')
        
        # Customer category
        customer_category = df.groupby('Customer_Name')['Customer_Category'].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
        ).reset_index()
        customer_category.columns = ['Customer_Name', 'Customer_Category']
        rfm = rfm.merge(customer_category, on='Customer_Name', how='left')
        
        # Customer lifespan
        lifespan = df.groupby('Customer_Name')['Date'].agg(
            lambda x: (x.max() - x.min()).days
        ).reset_index()
        lifespan.columns = ['Customer_Name', 'Customer_Lifespan_Days']
        rfm = rfm.merge(lifespan, on='Customer_Name', how='left')
        
        # Purchase rate
        rfm['Purchase_Rate'] = rfm.apply(
            lambda row: row['Frequency'] / max(row['Customer_Lifespan_Days'] / 30, 1),
            axis=1
        )
        
        # Promotion responsiveness
        promo_usage = df.groupby('Customer_Name').apply(
            lambda x: (x['Promotion'] != 'None').mean()
        ).reset_index()
        promo_usage.columns = ['Customer_Name', 'Promo_Response_Rate']
        rfm = rfm.merge(promo_usage, on='Customer_Name', how='left')
    
    # 5. Handle missing values
    rfm.fillna(0, inplace=True)
    
    # 6. Create RFM Scores
    rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1], duplicates='drop').astype(int)
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5], duplicates='drop').astype(int)
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5], duplicates='drop').astype(int)
    rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']
    
    print(f"  Created RFM features for {len(rfm):,} customers")
    
    return rfm


def prepare_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare transaction-level features for cost prediction.
    """
    print("Preparing transaction-level features...")
    
    df = df.copy()
    
    # Temporal features
    df['Hour'] = df['Date'].dt.hour
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Month'] = df['Date'].dt.month
    df['Quarter'] = df['Date'].dt.quarter
    df['Is_Weekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
    
    # Parse product list
    df['Product_List'] = df['Product'].apply(parse_product_list)
    df['Num_Unique_Products'] = df['Product_List'].apply(lambda x: len(set(x)))
    
    # Encode categorical variables
    categorical_cols = ['Payment_Method', 'City', 'Store_Type', 'Customer_Category', 'Season', 'Promotion']
    
    for col in categorical_cols:
        if col in df.columns:
            df[f'{col}_encoded'] = pd.factorize(df[col])[0]
    
    print(f"  Prepared {len(df.columns)} features")
    
    return df


if __name__ == "__main__":
    print("Data Processing Module - Import or run via main.py")
