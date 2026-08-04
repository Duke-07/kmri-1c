"""
Cross-Sectional Neutralization and Winsorization Engine
Neutralizes raw factors against sector dummies and log-market-cap using cross-sectional OLS residuals,
followed by robust winsorization (+/- 3 MAD or 1%/99% quantiles) and z-score standardization.
"""

import numpy as np
import pandas as pd
from typing import List, Optional

def winsorize_series(s: pd.Series, n_mad: float = 3.5) -> pd.Series:
    """
    Winsorizes a pandas Series around median using Median Absolute Deviation (MAD).
    """
    med = s.median()
    mad = (s - med).abs().median()
    if mad < 1e-9:
        mad = s.std() + 1e-9
    lower = med - n_mad * mad * 1.4826 # scale factor for normal dist
    upper = med + n_mad * mad * 1.4826
    return s.clip(lower, upper)

def cross_sectional_zscore(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_mad: float = 3.5
) -> pd.DataFrame:
    """
    Applies per-date winsorization and z-score standardization across the cross-section.
    """
    out = df.copy()
    
    def _z(s: pd.Series) -> pd.Series:
        w_s = winsorize_series(s, n_mad=n_mad)
        std_val = w_s.std()
        if std_val < 1e-9:
            return pd.Series(0.0, index=s.index)
        return (w_s - w_s.mean()) / std_val
        
    for col in feature_cols:
        if col in out.columns:
            out[col + '_z'] = out.groupby('date')[col].transform(_z)
            
    return out

def neutralise_feature_series(group: pd.DataFrame, factor_col: str, size_col: str = 'log_mcap') -> pd.Series:
    """
    Regresses factor_col on sector dummies + size_col for a single date group, returning OLS residuals.
    """
    if len(group) < 10:
        return group[factor_col] - group[factor_col].mean()
        
    y = group[factor_col].values
    # Sector one-hot encoding
    sector_dummies = pd.get_dummies(group['sector'], drop_first=True).astype(float).values
    size_vals = group[size_col].values.reshape(-1, 1)
    
    X = np.hstack([np.ones((len(group), 1)), sector_dummies, size_vals])
    
    # Solve OLS via least squares: y = X @ beta + eps
    try:
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ beta
    except Exception:
        residuals = y - np.mean(y)
        
    return pd.Series(residuals, index=group.index)

def neutralise_cross_section(
    df: pd.DataFrame,
    feature_cols: List[str],
    size_col: str = 'log_mcap'
) -> pd.DataFrame:
    """
    Neutralizes all specified feature columns against sector and log-market-cap per date.
    Outputs feature_col + '_neu' columns.
    """
    out = df.copy()
    
    for col in feature_cols:
        if col in out.columns:
            neu_series = out.groupby('date', group_keys=False).apply(
                lambda g: neutralise_feature_series(g, col, size_col)
            )
            out[col + '_neu'] = neu_series
            
    return out
