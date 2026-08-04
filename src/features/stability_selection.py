"""
Feature Importance Stability Selection Engine
Evaluates feature contribution stability across purged time-series CV folds using mean importance and rank standard deviation.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

def evaluate_feature_stability(
    fold_importances: List[Dict[str, float]]
) -> pd.DataFrame:
    """
    Computes mean importance and rank standard deviation for features across folds.
    
    Args:
        fold_importances: List of dicts mapping feature_name -> importance_value for each fold.
        
    Returns:
        DataFrame with columns ['feature', 'mean_importance', 'rank_std', 'stability_score', 'keep_feature']
    """
    df_imp = pd.DataFrame(fold_importances)
    
    # Compute per-fold ranks (rank 1 = highest importance)
    df_ranks = df_imp.rank(axis=1, ascending=False)
    
    mean_imp = df_imp.mean(axis=0)
    rank_std = df_ranks.std(axis=0)
    
    # Stability score: mean_importance / (rank_std + 1.0)
    stability = mean_imp / (rank_std + 1.0)
    
    result = pd.DataFrame({
        'feature': df_imp.columns,
        'mean_importance': mean_imp.values,
        'rank_std': rank_std.values,
        'stability_score': stability.values
    }).sort_values('stability_score', ascending=False).reset_index(drop=True)
    
    # Keep top 70% or features with stability score > 0.1 * max
    cutoff = result['stability_score'].max() * 0.05
    result['keep_feature'] = result['stability_score'] >= cutoff
    
    return result

def prune_unstable_features(
    feature_cols: List[str],
    stability_df: pd.DataFrame
) -> List[str]:
    """
    Returns list of selected stable feature names.
    """
    selected = stability_df[stability_df['keep_feature']]['feature'].tolist()
    # Retain order from feature_cols
    return [f for f in feature_cols if f in selected]
