"""
Modeling Module
===============
Handles clustering (K-Means) and classification (Random Forest, XGBoost).

Original Author: Gurumurthy Seetharaman
Enhanced: March 2026
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, silhouette_score, 
    mean_squared_error, mean_absolute_error, r2_score
)
import joblib
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost (optional)
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Note: XGBoost not installed. Using Random Forest as fallback.")


def find_optimal_clusters(X_scaled: np.ndarray, k_range: Tuple[int, int] = (2, 8)) -> Tuple[int, Dict]:
    """
    Find optimal number of clusters using Elbow method and Silhouette score.
    """
    print("  Finding optimal number of clusters...")
    
    metrics = {'k': [], 'inertia': [], 'silhouette': []}
    
    for k in range(k_range[0], k_range[1] + 1):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        metrics['k'].append(k)
        metrics['inertia'].append(kmeans.inertia_)
        metrics['silhouette'].append(silhouette_score(X_scaled, labels))
    
    optimal_k = metrics['k'][np.argmax(metrics['silhouette'])]
    print(f"  Optimal K (by Silhouette): {optimal_k}")
    
    return optimal_k, metrics


def perform_clustering(
    rfm_df: pd.DataFrame, 
    n_clusters: Optional[int] = None,
    features: List[str] = None,
    auto_find_k: bool = True
) -> Tuple[pd.DataFrame, KMeans]:
    """
    Scales the data and performs K-Means clustering.
    Saves the Scaler and KMeans model.
    """
    # Default features
    if features is None:
        features = ['Recency', 'Frequency', 'Monetary', 'Avg_Discount']
    
    features = [f for f in features if f in rfm_df.columns]
    print(f"  Clustering features: {features}")
    
    X = rfm_df[features].copy()
    
    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Find optimal K if not specified
    if n_clusters is None and auto_find_k:
        n_clusters, cluster_metrics = find_optimal_clusters(X_scaled)
    elif n_clusters is None:
        n_clusters = 3
    
    # Fit KMeans
    print(f"  Fitting K-Means with {n_clusters} clusters...")
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    rfm_df = rfm_df.copy()
    rfm_df['Cluster'] = clusters
    
    # Add meaningful segment labels
    rfm_df = assign_segment_labels(rfm_df)
    
    # Save models
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(kmeans, 'models/kmeans_model.pkl')
    print("  >> Saved scaler.pkl and kmeans_model.pkl")
    
    return rfm_df, kmeans


def assign_segment_labels(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign meaningful labels to clusters based on RFM characteristics.
    """
    cluster_stats = rfm_df.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean'
    }).reset_index()
    
    # Normalize for comparison
    for col in ['Recency', 'Frequency', 'Monetary']:
        min_val = cluster_stats[col].min()
        max_val = cluster_stats[col].max()
        cluster_stats[f'{col}_norm'] = (cluster_stats[col] - min_val) / (max_val - min_val + 1e-5)
    
    # Score each cluster
    cluster_stats['Score'] = (
        (1 - cluster_stats['Recency_norm']) +
        cluster_stats['Frequency_norm'] +
        cluster_stats['Monetary_norm']
    )
    
    cluster_stats = cluster_stats.sort_values('Score', ascending=False).reset_index(drop=True)
    
    # Label mapping
    n_clusters = len(cluster_stats)
    if n_clusters >= 5:
        labels = ['Champions', 'Loyal Customers', 'Potential Loyalists', 'At Risk', 'Lost']
    elif n_clusters == 4:
        labels = ['Champions', 'Loyal Customers', 'At Risk', 'Lost']
    elif n_clusters == 3:
        labels = ['High Value', 'Medium Value', 'Low Value']
    else:
        labels = ['High Value', 'Low Value']
    
    label_map = {}
    for i, row in cluster_stats.iterrows():
        if i < len(labels):
            label_map[row['Cluster']] = labels[i]
        else:
            label_map[row['Cluster']] = f'Segment {row["Cluster"]}'
    
    rfm_df['Segment_Label'] = rfm_df['Cluster'].map(label_map)
    
    return rfm_df


def train_classifier(
    rfm_df: pd.DataFrame,
    features: List[str] = None,
    model_type: str = 'random_forest'
) -> object:
    """
    Trains a classifier to predict the cluster for new customers.
    """
    if features is None:
        features = ['Recency', 'Frequency', 'Monetary', 'Avg_Discount']
    
    features = [f for f in features if f in rfm_df.columns]
    
    X = rfm_df[features]
    y = rfm_df['Cluster']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    if model_type == 'xgboost' and XGBOOST_AVAILABLE:
        clf = XGBClassifier(
            n_estimators=100, 
            max_depth=5,
            random_state=42,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
    else:
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    
    clf.fit(X_train, y_train)
    
    print(f"\nClassifier Performance ({model_type}):")
    print("-" * 40)
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
    print(f"Cross-validation Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    
    joblib.dump(clf, 'models/classifier_model.pkl')
    print("\n  >> Saved classifier_model.pkl")
    
    return clf


def train_cost_predictor(
    df: pd.DataFrame,
    target_col: str = 'Total_Cost',
    model_type: str = 'xgboost'
) -> Tuple[object, Dict]:
    """
    Train a regression model to predict transaction cost.
    """
    print(f"\nTraining Cost Predictor ({model_type})...")
    print("-" * 40)
    
    feature_cols = [
        'Total_Items', 'Discount_Applied', 'Hour', 'DayOfWeek', 'Month',
        'Is_Weekend', 'Num_Unique_Products',
        'Payment_Method_encoded', 'City_encoded', 'Store_Type_encoded',
        'Customer_Category_encoded', 'Season_encoded', 'Promotion_encoded'
    ]
    
    feature_cols = [f for f in feature_cols if f in df.columns]
    print(f"  Using {len(feature_cols)} features")
    
    X = df[feature_cols].fillna(0)
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    if model_type == 'xgboost' and XGBOOST_AVAILABLE:
        model = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred)
    }
    
    print(f"  RMSE: ${metrics['rmse']:.2f}")
    print(f"  MAE:  ${metrics['mae']:.2f}")
    print(f"  R²:   {metrics['r2']:.4f}")
    
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        print("\n  Top 5 Important Features:")
        for _, row in importance.head().iterrows():
            print(f"    - {row['Feature']}: {row['Importance']:.3f}")
    
    joblib.dump(model, 'models/cost_predictor.pkl')
    joblib.dump(feature_cols, 'models/cost_predictor_features.pkl')
    print("\n  >> Saved cost_predictor.pkl")
    
    return model, metrics


if __name__ == "__main__":
    print("Modeling Module - Import or run via main.py")
