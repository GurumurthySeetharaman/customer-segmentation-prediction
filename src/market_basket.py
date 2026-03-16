"""
Market Basket Analysis Module
==============================
Discovers product associations using Apriori algorithm.

Author: Gurumurthy Seetharaman
Enhanced: March 2026

Answers: "Customers who bought X also bought Y"

Methods:
1. Apriori Algorithm - Find frequent itemsets
2. Association Rules - Generate rules with confidence/lift
3. Product Recommendations - Based on basket contents
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from itertools import combinations
from ast import literal_eval
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class MarketBasketAnalyzer:
    """
    Market Basket Analysis using Apriori Algorithm.
    
    Discovers:
    - Frequent itemsets (products often bought together)
    - Association rules (if X then Y)
    - Product recommendations
    """
    
    def __init__(self, min_support: float = 0.01, min_confidence: float = 0.3):
        """
        Initialize Market Basket Analyzer.
        
        Args:
            min_support: Minimum support threshold (default 1%)
            min_confidence: Minimum confidence threshold (default 30%)
        """
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.frequent_itemsets = None
        self.association_rules = None
        self.product_counts = None
        self.n_transactions = 0
        
    def _parse_products(self, product_str) -> list:
        """Parse product string to list."""
        if isinstance(product_str, list):
            return product_str
        try:
            return literal_eval(product_str)
        except:
            return []
    
    def prepare_transactions(self, df: pd.DataFrame, product_col: str = 'Product') -> List[set]:
        """
        Convert transaction data to list of product sets.
        
        Args:
            df: DataFrame with product column
            product_col: Name of product column
            
        Returns:
            List of sets, each containing products in a transaction
        """
        print("Preparing transactions for Market Basket Analysis...")
        
        transactions = []
        for products in df[product_col]:
            product_list = self._parse_products(products)
            if product_list:
                # Remove duplicates within transaction
                transactions.append(set(product_list))
        
        self.n_transactions = len(transactions)
        print(f"  Prepared {self.n_transactions:,} transactions")
        
        # Count individual products
        self.product_counts = defaultdict(int)
        for basket in transactions:
            for product in basket:
                self.product_counts[product] += 1
        
        print(f"  Found {len(self.product_counts)} unique products")
        
        return transactions
    
    def _get_support(self, itemset: frozenset, transactions: List[set]) -> float:
        """Calculate support for an itemset."""
        count = sum(1 for t in transactions if itemset.issubset(t))
        return count / len(transactions)
    
    def find_frequent_itemsets(
        self, 
        transactions: List[set],
        max_length: int = 3
    ) -> Dict[int, List[Tuple[frozenset, float]]]:
        """
        Find frequent itemsets using Apriori algorithm.
        
        Args:
            transactions: List of transaction sets
            max_length: Maximum itemset size to consider
            
        Returns:
            Dictionary mapping itemset size to list of (itemset, support) tuples
        """
        print(f"Finding frequent itemsets (min_support={self.min_support})...")
        
        frequent_itemsets = {}
        
        # Level 1: Single items
        all_items = set()
        for t in transactions:
            all_items.update(t)
        
        # Find frequent 1-itemsets
        level_1 = []
        for item in all_items:
            itemset = frozenset([item])
            support = self._get_support(itemset, transactions)
            if support >= self.min_support:
                level_1.append((itemset, support))
        
        frequent_itemsets[1] = sorted(level_1, key=lambda x: x[1], reverse=True)
        print(f"  Level 1: {len(level_1)} frequent items")
        
        # Generate higher levels
        current_level = [item[0] for item in level_1]
        
        for k in range(2, max_length + 1):
            if len(current_level) < k:
                break
                
            # Generate candidates
            candidates = set()
            items_list = list(current_level)
            
            for i in range(len(items_list)):
                for j in range(i + 1, len(items_list)):
                    candidate = items_list[i].union(items_list[j])
                    if len(candidate) == k:
                        candidates.add(candidate)
            
            # Filter by support
            level_k = []
            for candidate in candidates:
                support = self._get_support(candidate, transactions)
                if support >= self.min_support:
                    level_k.append((candidate, support))
            
            if level_k:
                frequent_itemsets[k] = sorted(level_k, key=lambda x: x[1], reverse=True)
                current_level = [item[0] for item in level_k]
                print(f"  Level {k}: {len(level_k)} frequent itemsets")
            else:
                break
        
        self.frequent_itemsets = frequent_itemsets
        return frequent_itemsets
    
    def generate_association_rules(self) -> pd.DataFrame:
        """
        Generate association rules from frequent itemsets.
        
        Returns:
            DataFrame with rules, confidence, lift, and support
        """
        if self.frequent_itemsets is None:
            raise ValueError("Run find_frequent_itemsets first")
        
        print(f"Generating association rules (min_confidence={self.min_confidence})...")
        
        rules = []
        
        # Generate rules from itemsets of size >= 2
        for k in range(2, max(self.frequent_itemsets.keys()) + 1):
            if k not in self.frequent_itemsets:
                continue
                
            for itemset, support in self.frequent_itemsets[k]:
                items = list(itemset)
                
                # Generate all possible antecedent -> consequent combinations
                for i in range(1, len(items)):
                    for antecedent in combinations(items, i):
                        antecedent = frozenset(antecedent)
                        consequent = itemset - antecedent
                        
                        if len(consequent) == 0:
                            continue
                        
                        # Calculate confidence: P(consequent | antecedent)
                        antecedent_support = self._get_itemset_support(antecedent)
                        if antecedent_support == 0:
                            continue
                            
                        confidence = support / antecedent_support
                        
                        if confidence >= self.min_confidence:
                            # Calculate lift
                            consequent_support = self._get_itemset_support(consequent)
                            lift = confidence / consequent_support if consequent_support > 0 else 0
                            
                            rules.append({
                                'antecedent': ', '.join(sorted(antecedent)),
                                'consequent': ', '.join(sorted(consequent)),
                                'antecedent_set': antecedent,
                                'consequent_set': consequent,
                                'support': support,
                                'confidence': confidence,
                                'lift': lift,
                                'conviction': self._calculate_conviction(confidence, consequent_support)
                            })
        
        rules_df = pd.DataFrame(rules)
        
        if len(rules_df) > 0:
            rules_df = rules_df.sort_values('lift', ascending=False).reset_index(drop=True)
        
        self.association_rules = rules_df
        print(f"  Generated {len(rules_df)} association rules")
        
        return rules_df
    
    def _get_itemset_support(self, itemset: frozenset) -> float:
        """Get support for an itemset from cached frequent itemsets."""
        k = len(itemset)
        if k in self.frequent_itemsets:
            for item, support in self.frequent_itemsets[k]:
                if item == itemset:
                    return support
        return 0.0
    
    def _calculate_conviction(self, confidence: float, consequent_support: float) -> float:
        """Calculate conviction metric."""
        if confidence == 1:
            return float('inf')
        return (1 - consequent_support) / (1 - confidence + 1e-10)
    
    def get_top_rules(self, n: int = 20, sort_by: str = 'lift') -> pd.DataFrame:
        """
        Get top association rules.
        
        Args:
            n: Number of rules to return
            sort_by: Column to sort by ('lift', 'confidence', 'support')
            
        Returns:
            Top N rules DataFrame
        """
        if self.association_rules is None or len(self.association_rules) == 0:
            return pd.DataFrame()
        
        return self.association_rules.nlargest(n, sort_by)[
            ['antecedent', 'consequent', 'support', 'confidence', 'lift']
        ].round(3)
    
    def get_recommendations(self, basket: List[str], n: int = 5) -> List[Tuple[str, float]]:
        """
        Get product recommendations based on current basket.
        
        Args:
            basket: List of products currently in basket
            n: Number of recommendations to return
            
        Returns:
            List of (product, confidence) tuples
        """
        if self.association_rules is None or len(self.association_rules) == 0:
            return []
        
        basket_set = set(basket)
        recommendations = {}
        
        for _, rule in self.association_rules.iterrows():
            antecedent = rule['antecedent_set']
            consequent = rule['consequent_set']
            
            # Check if basket contains the antecedent
            if antecedent.issubset(basket_set):
                # Recommend items in consequent that aren't in basket
                for item in consequent:
                    if item not in basket_set:
                        # Use lift as recommendation score
                        score = rule['lift'] * rule['confidence']
                        if item not in recommendations or recommendations[item] < score:
                            recommendations[item] = score
        
        # Sort by score and return top N
        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return sorted_recs[:n]
    
    def get_frequently_bought_together(self, product: str, n: int = 5) -> List[Tuple[str, float]]:
        """
        Find products frequently bought together with given product.
        
        Args:
            product: Product to find associations for
            n: Number of products to return
            
        Returns:
            List of (product, lift) tuples
        """
        if self.association_rules is None or len(self.association_rules) == 0:
            return []
        
        related = {}
        
        for _, rule in self.association_rules.iterrows():
            if product in rule['antecedent_set']:
                for item in rule['consequent_set']:
                    if item not in related or related[item] < rule['lift']:
                        related[item] = rule['lift']
            elif product in rule['consequent_set']:
                for item in rule['antecedent_set']:
                    if item not in related or related[item] < rule['lift']:
                        related[item] = rule['lift']
        
        sorted_related = sorted(related.items(), key=lambda x: x[1], reverse=True)
        return sorted_related[:n]
    
    def plot_top_rules(self, n: int = 15, figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Visualize top association rules.
        
        Args:
            n: Number of rules to plot
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        if self.association_rules is None or len(self.association_rules) == 0:
            print("No association rules to plot")
            return None
        
        top_rules = self.get_top_rules(n)
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 1. Top rules by lift
        rule_labels = [f"{row['antecedent']} → {row['consequent']}" 
                       for _, row in top_rules.head(10).iterrows()]
        axes[0, 0].barh(range(len(rule_labels)), top_rules.head(10)['lift'].values, color='steelblue')
        axes[0, 0].set_yticks(range(len(rule_labels)))
        axes[0, 0].set_yticklabels(rule_labels, fontsize=8)
        axes[0, 0].set_xlabel('Lift')
        axes[0, 0].set_title('Top 10 Rules by Lift')
        axes[0, 0].invert_yaxis()
        
        # 2. Support vs Confidence scatter
        if len(self.association_rules) > 0:
            axes[0, 1].scatter(
                self.association_rules['support'], 
                self.association_rules['confidence'],
                c=self.association_rules['lift'],
                cmap='RdYlGn',
                alpha=0.6,
                s=50
            )
            axes[0, 1].set_xlabel('Support')
            axes[0, 1].set_ylabel('Confidence')
            axes[0, 1].set_title('Support vs Confidence (color = Lift)')
            plt.colorbar(axes[0, 1].collections[0], ax=axes[0, 1], label='Lift')
        
        # 3. Top products by frequency
        top_products = sorted(self.product_counts.items(), key=lambda x: x[1], reverse=True)[:15]
        products, counts = zip(*top_products)
        axes[1, 0].barh(range(len(products)), counts, color='coral')
        axes[1, 0].set_yticks(range(len(products)))
        axes[1, 0].set_yticklabels(products, fontsize=9)
        axes[1, 0].set_xlabel('Frequency')
        axes[1, 0].set_title('Top 15 Products by Purchase Frequency')
        axes[1, 0].invert_yaxis()
        
        # 4. Rule metrics distribution
        if len(self.association_rules) > 0:
            axes[1, 1].hist(self.association_rules['lift'], bins=30, alpha=0.7, label='Lift', color='green')
            axes[1, 1].axvline(1.0, color='red', linestyle='--', label='Lift = 1 (no association)')
            axes[1, 1].set_xlabel('Lift Value')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Distribution of Lift Values')
            axes[1, 1].legend()
        
        plt.tight_layout()
        return fig
    
    def get_summary(self) -> Dict:
        """Get summary statistics of the analysis."""
        summary = {
            'total_transactions': self.n_transactions,
            'unique_products': len(self.product_counts),
            'total_rules': len(self.association_rules) if self.association_rules is not None else 0,
            'avg_lift': self.association_rules['lift'].mean() if self.association_rules is not None and len(self.association_rules) > 0 else 0,
            'max_lift': self.association_rules['lift'].max() if self.association_rules is not None and len(self.association_rules) > 0 else 0,
        }
        
        # Add frequent itemset counts
        if self.frequent_itemsets:
            for k, items in self.frequent_itemsets.items():
                summary[f'frequent_{k}_itemsets'] = len(items)
        
        return summary


def run_market_basket_analysis(
    df: pd.DataFrame, 
    output_dir: str = 'outputs/figures',
    min_support: float = 0.005,
    min_confidence: float = 0.2
) -> Tuple[MarketBasketAnalyzer, pd.DataFrame]:
    """
    Run complete Market Basket Analysis pipeline.
    
    Args:
        df: Transaction DataFrame with Product column
        output_dir: Directory to save plots
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold
        
    Returns:
        MarketBasketAnalyzer instance and rules DataFrame
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("MARKET BASKET ANALYSIS")
    print("="*60)
    
    # Initialize analyzer
    mba = MarketBasketAnalyzer(min_support=min_support, min_confidence=min_confidence)
    
    # Prepare transactions
    transactions = mba.prepare_transactions(df)
    
    # Find frequent itemsets
    frequent_itemsets = mba.find_frequent_itemsets(transactions, max_length=3)
    
    # Generate association rules
    rules = mba.generate_association_rules()
    
    # Print summary
    summary = mba.get_summary()
    print(f"\n--- Analysis Summary ---")
    print(f"  Transactions analyzed: {summary['total_transactions']:,}")
    print(f"  Unique products: {summary['unique_products']}")
    print(f"  Association rules found: {summary['total_rules']}")
    if summary['total_rules'] > 0:
        print(f"  Average lift: {summary['avg_lift']:.2f}")
        print(f"  Maximum lift: {summary['max_lift']:.2f}")
    
    # Print top rules
    if len(rules) > 0:
        print("\n--- Top 10 Association Rules (by Lift) ---")
        top_rules = mba.get_top_rules(10)
        for _, rule in top_rules.iterrows():
            print(f"  {rule['antecedent']} → {rule['consequent']}")
            print(f"    Support: {rule['support']:.3f}, Confidence: {rule['confidence']:.3f}, Lift: {rule['lift']:.2f}")
    
    # Example recommendations
    print("\n--- Example Product Recommendations ---")
    sample_products = list(mba.product_counts.keys())[:3]
    for product in sample_products:
        related = mba.get_frequently_bought_together(product, n=3)
        if related:
            related_str = ', '.join([f"{p} (lift={l:.2f})" for p, l in related])
            print(f"  Customers who buy '{product}' also buy: {related_str}")
    
    # Save visualization
    fig = mba.plot_top_rules()
    if fig:
        fig.savefig(f'{output_dir}/market_basket_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n>> Saved Market Basket plots to {output_dir}/market_basket_analysis.png")
    
    # Save rules to CSV
    if len(rules) > 0:
        rules[['antecedent', 'consequent', 'support', 'confidence', 'lift']].to_csv(
            f'{output_dir}/association_rules.csv', index=False
        )
        print(f">> Saved association rules to {output_dir}/association_rules.csv")
    
    return mba, rules


if __name__ == "__main__":
    print("Market Basket Analysis Module - Import or run via main.py")
