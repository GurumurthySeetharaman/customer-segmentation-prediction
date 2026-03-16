"""
Customer Lifetime Value (CLTV) Module
======================================
Predicts future customer value using multiple approaches.

Author: Gurumurthy Seetharaman
Enhanced: March 2026

Methods:
1. Simple CLTV: Average Revenue × Predicted Lifespan
2. Historical CLTV: Based on past transaction data
3. Predictive CLTV: ML-based prediction of future value
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class CLTVPredictor:
    """
    Customer Lifetime Value Prediction System.
    
    Implements three approaches:
    1. Historical CLTV - Based on actual past spending
    2. Simple Predictive CLTV - Using average metrics
    3. ML-based CLTV - Using Gradient Boosting/Random Forest
    """
    
    def __init__(self, time_period_months: int = 12):
        """
        Initialize CLTV Predictor.
        
        Args:
            time_period_months: Number of months to predict CLTV for
        """
        self.time_period_months = time_period_months
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def calculate_historical_cltv(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Historical CLTV based on past transactions.
        
        Formula: CLTV = (Average Order Value) × (Purchase Frequency) × (Customer Lifespan)
        
        Args:
            rfm_df: DataFrame with RFM features
            
        Returns:
            DataFrame with Historical CLTV added
        """
        print("Calculating Historical CLTV...")
        
        rfm_df = rfm_df.copy()
        
        # Average Order Value
        if 'Avg_Transaction_Value' in rfm_df.columns:
            rfm_df['AOV'] = rfm_df['Avg_Transaction_Value']
        else:
            rfm_df['AOV'] = rfm_df['Monetary'] / rfm_df['Frequency'].clip(lower=1)
        
        # Purchase Frequency per month
        if 'Customer_Lifespan_Days' in rfm_df.columns:
            lifespan_months = rfm_df['Customer_Lifespan_Days'].clip(lower=30) / 30
        else:
            # Estimate lifespan from recency (assume they've been customer since earliest transaction)
            lifespan_months = (365 - rfm_df['Recency'].clip(upper=365)) / 30
            lifespan_months = lifespan_months.clip(lower=1)
        
        rfm_df['Purchase_Freq_Monthly'] = rfm_df['Frequency'] / lifespan_months
        
        # Historical CLTV = AOV × Monthly Frequency × Prediction Period
        rfm_df['Historical_CLTV'] = (
            rfm_df['AOV'] * 
            rfm_df['Purchase_Freq_Monthly'] * 
            self.time_period_months
        )
        
        print(f"  Average Historical CLTV: ${rfm_df['Historical_CLTV'].mean():.2f}")
        print(f"  Median Historical CLTV: ${rfm_df['Historical_CLTV'].median():.2f}")
        
        return rfm_df
    
    def calculate_simple_cltv(
        self, 
        rfm_df: pd.DataFrame,
        profit_margin: float = 0.20,
        discount_rate: float = 0.10
    ) -> pd.DataFrame:
        """
        Calculate Simple CLTV with profit margin and discount rate.
        
        Formula: CLTV = ((AOV × Frequency × Margin) / Churn Rate) × (1 / (1 + Discount - Retention))
        
        Simplified: CLTV = Monetary × Margin × Expected Lifespan Multiplier
        
        Args:
            rfm_df: DataFrame with RFM features
            profit_margin: Average profit margin (default 20%)
            discount_rate: Discount rate for NPV calculation (default 10%)
            
        Returns:
            DataFrame with Simple CLTV added
        """
        print("Calculating Simple CLTV...")
        
        rfm_df = rfm_df.copy()
        
        # Estimate churn probability based on recency
        # Higher recency = higher churn probability
        max_recency = rfm_df['Recency'].max()
        rfm_df['Churn_Probability'] = rfm_df['Recency'] / max_recency
        rfm_df['Retention_Rate'] = 1 - rfm_df['Churn_Probability']
        
        # Expected lifespan multiplier (based on retention)
        # If retention is 80%, expected transactions = 1/(1-0.8) = 5
        rfm_df['Lifespan_Multiplier'] = 1 / (1 - rfm_df['Retention_Rate'].clip(upper=0.95) + 0.01)
        
        # Simple CLTV
        rfm_df['Simple_CLTV'] = (
            rfm_df['Monetary'] * 
            profit_margin * 
            rfm_df['Lifespan_Multiplier'] *
            (1 / (1 + discount_rate))
        )
        
        print(f"  Average Simple CLTV: ${rfm_df['Simple_CLTV'].mean():.2f}")
        
        return rfm_df
    
    def prepare_features_for_ml(self, rfm_df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
        """
        Prepare features for ML-based CLTV prediction.
        
        Args:
            rfm_df: DataFrame with RFM features
            
        Returns:
            Feature DataFrame and list of feature names
        """
        # Select numeric features for prediction
        potential_features = [
            'Recency', 'Frequency', 'Monetary', 'Avg_Discount',
            'Avg_Transaction_Value', 'Transaction_Std',
            'Avg_Items_Per_Transaction', 'Customer_Lifespan_Days',
            'Purchase_Rate', 'Promo_Response_Rate',
            'R_Score', 'F_Score', 'M_Score', 'RFM_Score',
            'AOV', 'Purchase_Freq_Monthly', 'Retention_Rate'
        ]
        
        # Filter to available features
        available_features = [f for f in potential_features if f in rfm_df.columns]
        
        X = rfm_df[available_features].copy()
        X = X.fillna(0)
        
        return X, available_features
    
    def train_predictive_model(
        self, 
        rfm_df: pd.DataFrame,
        target_col: str = 'Historical_CLTV',
        model_type: str = 'gradient_boosting'
    ) -> Dict:
        """
        Train ML model to predict CLTV.
        
        Args:
            rfm_df: DataFrame with RFM features and target CLTV
            target_col: Column to use as target (Historical or Simple CLTV)
            model_type: 'gradient_boosting' or 'random_forest'
            
        Returns:
            Dictionary with model performance metrics
        """
        print(f"\nTraining Predictive CLTV Model ({model_type})...")
        print("-" * 50)
        
        # Prepare features
        X, feature_names = self.prepare_features_for_ml(rfm_df)
        y = rfm_df[target_col]
        
        self.feature_names = feature_names
        
        # Remove any rows with invalid target
        valid_idx = ~(y.isna() | np.isinf(y))
        X = X[valid_idx]
        y = y[valid_idx]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Train model
        if model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=5, scoring='r2')
        metrics['cv_r2_mean'] = cv_scores.mean()
        metrics['cv_r2_std'] = cv_scores.std()
        
        print(f"  RMSE: ${metrics['rmse']:.2f}")
        print(f"  MAE:  ${metrics['mae']:.2f}")
        print(f"  R²:   {metrics['r2']:.4f}")
        print(f"  CV R²: {metrics['cv_r2_mean']:.4f} (+/- {metrics['cv_r2_std']:.4f})")
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': self.model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            print("\n  Top 5 Features for CLTV Prediction:")
            for _, row in importance.head().iterrows():
                print(f"    - {row['Feature']}: {row['Importance']:.3f}")
        
        # Save model
        joblib.dump(self.model, 'models/cltv_model.pkl')
        joblib.dump(self.scaler, 'models/cltv_scaler.pkl')
        joblib.dump(feature_names, 'models/cltv_features.pkl')
        print("\n  >> Saved cltv_model.pkl")
        
        return metrics
    
    def predict_cltv(self, rfm_df: pd.DataFrame) -> np.ndarray:
        """
        Predict CLTV for customers using trained model.
        
        Args:
            rfm_df: DataFrame with RFM features
            
        Returns:
            Array of predicted CLTV values
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_predictive_model first.")
        
        X, _ = self.prepare_features_for_ml(rfm_df)
        X = X[self.feature_names]  # Ensure same features
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
    def segment_by_cltv(
        self, 
        rfm_df: pd.DataFrame,
        cltv_col: str = 'Predicted_CLTV',
        n_segments: int = 4
    ) -> pd.DataFrame:
        """
        Segment customers by CLTV value.
        
        Args:
            rfm_df: DataFrame with CLTV column
            cltv_col: Name of CLTV column to use
            n_segments: Number of segments to create
            
        Returns:
            DataFrame with CLTV segments
        """
        rfm_df = rfm_df.copy()
        
        # Create CLTV segments using quantiles
        labels = ['Low Value', 'Medium Value', 'High Value', 'Premium'][:n_segments]
        rfm_df['CLTV_Segment'] = pd.qcut(
            rfm_df[cltv_col].rank(method='first'), 
            n_segments, 
            labels=labels,
            duplicates='drop'
        )
        
        return rfm_df
    
    def get_cltv_summary(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate CLTV summary by segment.
        
        Args:
            rfm_df: DataFrame with CLTV and segment columns
            
        Returns:
            Summary DataFrame
        """
        cltv_cols = [col for col in rfm_df.columns if 'CLTV' in col and col != 'CLTV_Segment']
        
        if 'CLTV_Segment' in rfm_df.columns:
            group_col = 'CLTV_Segment'
        elif 'Segment_Label' in rfm_df.columns:
            group_col = 'Segment_Label'
        else:
            group_col = 'Cluster'
        
        summary = rfm_df.groupby(group_col).agg({
            'Customer_Name': 'count',
            **{col: ['mean', 'sum'] for col in cltv_cols if col in rfm_df.columns}
        }).round(2)
        
        # Flatten column names
        summary.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col 
                          for col in summary.columns]
        
        return summary


def run_cltv_analysis(rfm_df: pd.DataFrame, output_dir: str = 'outputs/figures') -> pd.DataFrame:
    """
    Run complete CLTV analysis pipeline.
    
    Args:
        rfm_df: DataFrame with RFM features
        output_dir: Directory to save plots
        
    Returns:
        DataFrame with CLTV predictions
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("CUSTOMER LIFETIME VALUE (CLTV) ANALYSIS")
    print("="*60)
    
    # Initialize predictor
    cltv = CLTVPredictor(time_period_months=12)
    
    # Calculate Historical CLTV
    rfm_df = cltv.calculate_historical_cltv(rfm_df)
    
    # Calculate Simple CLTV
    rfm_df = cltv.calculate_simple_cltv(rfm_df)
    
    # Train predictive model
    metrics = cltv.train_predictive_model(rfm_df, target_col='Historical_CLTV')
    
    # Add predictions
    rfm_df['Predicted_CLTV'] = cltv.predict_cltv(rfm_df)
    
    # Segment by CLTV
    rfm_df = cltv.segment_by_cltv(rfm_df)
    
    # Generate summary
    print("\n--- CLTV by Customer Segment ---")
    if 'Segment_Label' in rfm_df.columns:
        segment_cltv = rfm_df.groupby('Segment_Label').agg({
            'Customer_Name': 'count',
            'Predicted_CLTV': ['mean', 'sum']
        }).round(2)
        segment_cltv.columns = ['Customers', 'Avg_CLTV', 'Total_CLTV']
        segment_cltv['Revenue_Share_%'] = (segment_cltv['Total_CLTV'] / segment_cltv['Total_CLTV'].sum() * 100).round(1)
        print(segment_cltv.sort_values('Avg_CLTV', ascending=False))
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. CLTV Distribution
    axes[0, 0].hist(rfm_df['Predicted_CLTV'].clip(upper=rfm_df['Predicted_CLTV'].quantile(0.95)), 
                    bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].axvline(rfm_df['Predicted_CLTV'].mean(), color='red', linestyle='--', 
                       label=f'Mean: ${rfm_df["Predicted_CLTV"].mean():.2f}')
    axes[0, 0].set_xlabel('Predicted CLTV ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Customer Lifetime Value Distribution')
    axes[0, 0].legend()
    
    # 2. CLTV by Segment
    if 'Segment_Label' in rfm_df.columns:
        segment_avg = rfm_df.groupby('Segment_Label')['Predicted_CLTV'].mean().sort_values()
        axes[0, 1].barh(segment_avg.index, segment_avg.values, color='coral')
        axes[0, 1].set_xlabel('Average CLTV ($)')
        axes[0, 1].set_title('Average CLTV by Customer Segment')
    
    # 3. CLTV vs Monetary (scatter)
    sample = rfm_df.sample(min(5000, len(rfm_df)))
    axes[1, 0].scatter(sample['Monetary'], sample['Predicted_CLTV'], alpha=0.3, s=10)
    axes[1, 0].set_xlabel('Historical Monetary Value ($)')
    axes[1, 0].set_ylabel('Predicted CLTV ($)')
    axes[1, 0].set_title('CLTV vs Historical Spending')
    
    # 4. CLTV Segments pie chart
    cltv_segments = rfm_df['CLTV_Segment'].value_counts()
    axes[1, 1].pie(cltv_segments.values, labels=cltv_segments.index, autopct='%1.1f%%',
                   colors=plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(cltv_segments))))
    axes[1, 1].set_title('CLTV Segment Distribution')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cltv_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n>> Saved CLTV plots to {output_dir}/cltv_analysis.png")
    
    return rfm_df


if __name__ == "__main__":
    print("CLTV Module - Import or run via main.py")
