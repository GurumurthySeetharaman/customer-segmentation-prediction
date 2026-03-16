"""
Customer Segmentation & Prediction System
==========================================

Author: Gurumurthy Seetharaman
Course: Machine Learning for Data Analytics

Modules:
- data_processing: Data loading & RFM features
- modeling: K-Means clustering & ML models
- cltv: Customer Lifetime Value prediction
- market_basket: Association rule mining
"""

from .data_processing import (
    load_and_clean_data,
    create_rfm_features,
    prepare_transaction_features
)

from .modeling import (
    perform_clustering,
    train_classifier,
    train_cost_predictor,
    find_optimal_clusters
)

from .cltv import (
    CLTVPredictor,
    run_cltv_analysis
)

from .market_basket import (
    MarketBasketAnalyzer,
    run_market_basket_analysis
)

__version__ = "2.0.0"
__author__ = "Gurumurthy Seetharaman"
