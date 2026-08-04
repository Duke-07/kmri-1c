"""
Rank-Averaged Ensemble Engine
Combines multiple base models by computing within-date percentile ranks and averaging them with optional IC weights.
"""

import numpy as np
import pandas as pd
from typing import List, Optional

def rank_average_ensemble(
    panel: pd.DataFrame,
    score_cols: List[str],
    weights: Optional[List[float]] = None
) -> pd.DataFrame:
    """
    Computes scale-free within-date percentile rank average across multiple base scores.
    """
    df = panel.copy()
    
    if weights is None:
        w = np.ones(len(score_cols))
    else:
        w = np.asarray(weights)
    w = w / np.sum(w)
    
    ranks = []
    for col in score_cols:
        r = df.groupby('date')[col].rank(pct=True, method='first')
        ranks.append(r.to_numpy())
        
    stacked_ranks = np.vstack(ranks) # (n_models, n_rows)
    ens_score = np.average(stacked_ranks, axis=0, weights=w)
    
    df['ens_score'] = ens_score
    df['ens_rank'] = df.groupby('date')['ens_score'].rank(ascending=False, method='first')
    df['ens_rank_pct'] = df.groupby('date')['ens_score'].rank(pct=True, method='first')
    
    return df
