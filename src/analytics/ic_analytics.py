"""
Information Coefficient (IC) Evaluation Layer & Analytics Engine
Measures skill directly: Daily Spearman Rank IC, Pearson IC, IC-IR, t-statistic, hit rate, and IC decay curve across horizons.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from typing import Dict, Tuple, Sequence, Optional

def compute_daily_ic(
    panel: pd.DataFrame,
    score_col: str = 'score',
    ret_col: str = 'fwd_ret',
    method: str = 'rank'
) -> pd.Series:
    """
    Computes cross-sectional correlation between score and forward return for each date.
    """
    def _ic(g: pd.DataFrame) -> float:
        valid = g.dropna(subset=[score_col, ret_col])
        if len(valid) < 15:
            return np.nan
        if method == 'rank':
            res, _ = spearmanr(valid[score_col], valid[ret_col])
            return res
        else:
            res, _ = pearsonr(valid[score_col], valid[ret_col])
            return res
            
    return panel.groupby('date').apply(_ic).rename('IC')

def summarize_ic_series(ic_series: pd.Series) -> Dict[str, float]:
    """
    Computes summary metrics for IC time-series: Mean IC, IC-IR, t-statistic, hit rate.
    """
    ic = ic_series.dropna()
    if len(ic) == 0:
        return {'mean_ic': 0.0, 'ic_ir': 0.0, 't_stat': 0.0, 'hit_rate': 0.0, 'n_dates': 0}
        
    mean_ic = float(ic.mean())
    std_ic = float(ic.std(ddof=1))
    ic_ir = mean_ic / (std_ic + 1e-12)
    t_stat = ic_ir * np.sqrt(len(ic))
    hit_rate = float((ic > 0).mean())
    
    return {
        'mean_ic': round(mean_ic, 4),
        'ic_ir': round(ic_ir, 4),
        't_stat': round(t_stat, 4),
        'hit_rate': round(hit_rate, 4),
        'n_dates': len(ic)
    }

def compute_ic_decay_curve(
    panel: pd.DataFrame,
    score_col: str = 'score',
    horizons: Sequence[int] = (1, 5, 10, 21, 42, 63)
) -> pd.Series:
    """
    Computes mean IC across forward horizons to evaluate signal decay and optimal rebalance horizon.
    """
    out = {}
    
    for h in horizons:
        temp = panel.copy()
        temp['fwd_h'] = temp.groupby('symbol')['close'].shift(-h) / temp['close'] - 1.0
        
        daily_h = temp.groupby('date').apply(
            lambda g: spearmanr(g[score_col], g['fwd_h'], nan_policy='omit').correlation
            if len(g.dropna(subset=[score_col, 'fwd_h'])) >= 15 else np.nan
        )
        out[f"{h}d"] = float(daily_h.dropna().mean())
        
    return pd.Series(out, name='mean_rank_ic')
