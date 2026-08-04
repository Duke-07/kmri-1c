"""
Fama-MacBeth Cross-Sectional Regression & Baseline Composite Ranker
Implements the Fama-MacBeth (1973) procedure to estimate factor premia, t-statistics,
and data-driven factor weights for the composite z-score ranker.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import List, Tuple, Dict

def fama_macbeth_regression(
    panel: pd.DataFrame,
    factor_cols: List[str],
    ret_col: str = 'fwd_ret'
) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
    """
    Runs cross-sectional OLS regressions on each date, returns mean factor betas,
    t-statistics, and the full time-series of daily betas.
    """
    betas = []
    dates = []
    
    for dt, group in panel.dropna(subset=[ret_col] + factor_cols).groupby('date'):
        if len(group) < len(factor_cols) + 5:
            continue
            
        X = sm.add_constant(group[factor_cols])
        y = group[ret_col]
        
        try:
            model = sm.OLS(y, X).fit()
            betas.append(model.params)
            dates.append(dt)
        except Exception:
            continue
            
    if not betas:
        mean_betas = pd.Series(0.0, index=['const'] + factor_cols)
        t_stats = pd.Series(0.0, index=['const'] + factor_cols)
        return mean_betas, t_stats, pd.DataFrame()
        
    df_betas = pd.DataFrame(betas, index=dates)
    mean_betas = df_betas.mean()
    
    # Fama-MacBeth t-statistic: mean / (std / sqrt(T))
    T = len(df_betas)
    std_err = df_betas.std(ddof=1) / np.sqrt(T)
    t_stats = mean_betas / (std_err + 1e-12)
    
    return mean_betas, t_stats, df_betas

def compute_composite_zscore(
    panel: pd.DataFrame,
    z_cols: List[str],
    weights: Optional[List[float]] = None
) -> pd.DataFrame:
    """
    Computes a weighted composite score from z-scored factor exposures.
    Ranks stocks per date descending by composite score.
    """
    df = panel.copy()
    
    if weights is None:
        w = np.ones(len(z_cols)) / len(z_cols)
    else:
        w = np.array(weights) / np.sum(np.abs(weights))
        
    X = df[z_cols].fillna(0.0).to_numpy()
    composite = X @ w
    
    df['composite_score'] = composite
    df['composite_rank'] = df.groupby('date')['composite_score'].rank(ascending=False, method='first')
    df['composite_rank_pct'] = df.groupby('date')['composite_score'].rank(pct=True, method='first')
    
    return df
