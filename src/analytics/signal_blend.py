"""
IC-Weighted Signal Combination Engine
Weights standardized factor signals by their rolling IC-IR and re-standardizes the composite blend cross-sectionally.
"""

import numpy as np
import pandas as pd
from typing import List
from src.analytics.ic_analytics import compute_daily_ic

def compute_ic_weighted_blend(
    panel: pd.DataFrame,
    signal_cols: List[str],
    lookback: int = 126
) -> pd.DataFrame:
    """
    Computes rolling IC-IR weights for factor signals and generates cross-sectionally standardized blend.
    """
    df = panel.copy()
    weights_dict = {}
    
    for col in signal_cols:
        ic_series = compute_daily_ic(df, score_col=col, method='rank')
        roll_mean = ic_series.rolling(lookback, min_periods=30).mean()
        roll_std = ic_series.rolling(lookback, min_periods=30).std()
        
        # Trailing IC-IR
        ic_ir = roll_mean / (roll_std + 1e-9)
        # Reindex to match dataframe dates
        weights_dict[col] = ic_ir.reindex(df['date']).fillna(0.0).to_numpy()
        
    blend_vals = np.zeros(len(df))
    total_w = np.zeros(len(df))
    
    for col in signal_cols:
        signal_v = df[col].fillna(0.0).to_numpy()
        w_v = np.maximum(weights_dict[col], 0.0) # Non-negative weights or allow signed
        blend_vals += signal_v * w_v
        total_w += np.abs(w_v)
        
    total_w = np.where(total_w < 1e-9, 1.0, total_w)
    df['ic_blend'] = blend_vals / total_w
    
    # Re-standardize cross-sectionally
    df['ic_blend_z'] = df.groupby('date')['ic_blend'].transform(
        lambda s: (s - s.mean()) / (s.std() + 1e-9)
    )
    
    return df
