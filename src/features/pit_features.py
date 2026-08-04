"""
Cross-Sectional Feature Engineering Engine
Implements the 6 core feature families (Value, Momentum, Quality, Growth, Low-risk, Microstructure)
under strict Point-In-Time (PIT) as-of joining to eliminate look-ahead bias.
"""

import numpy as np
import pandas as pd
from typing import List

FEATURE_FAMILIES = {
    'Value': ['earnings_yield', 'book_to_price', 'fcf_yield'],
    'Momentum': ['mom_12_1', 'mom_3m', 'high_52w_prox'],
    'Quality': ['roe', 'roce', 'accruals_inv', 'debt_eq_inv'],
    'Growth': ['sales_growth', 'eps_rev_3m'],
    'LowRisk': ['idio_vol_inv', 'beta_inv'],
    'Flow': ['delivery_pct', 'fii_dii_change', 'adv_20']
}

ALL_RAW_FEATURES = [f for fam in FEATURE_FAMILIES.values() for f in fam]

def engineer_cross_sectional_features(
    daily_panel: pd.DataFrame,
    fundamentals: pd.DataFrame,
    winsor_pct: float = 0.01
) -> pd.DataFrame:
    """
    Engineers point-in-time cross-sectional features for all stocks.
    
    1. Computes technical & momentum features on price panel.
    2. Performs backward point-in-time merge_asof with availability-dated fundamentals.
    3. Transforms features into intuitive directions (e.g. inverted accruals/debt/vol).
    """
    f = daily_panel.sort_values(['symbol', 'date']).copy()
    
    # --- MOMENTUM & TECHNICAL FEATURES ---
    # 12-1 Month momentum (ret between t-252 and t-21)
    close_s = f.groupby('symbol')['close']
    f['mom_12_1'] = close_s.shift(21) / close_s.shift(252) - 1.0
    f['mom_3m'] = close_s.shift(21) / close_s.shift(63) - 1.0
    
    # 52-Week High Proximity (close / max(high) over 252 days)
    high_252 = f.groupby('symbol')['high'].transform(lambda s: s.rolling(252, min_periods=63).max())
    f['high_52w_prox'] = f['close'] / (high_252 + 1e-9)
    
    # Daily returns & Volatility / Beta proxies
    f['daily_ret'] = close_s.pct_change()
    f['idio_vol'] = f.groupby('symbol')['daily_ret'].transform(lambda s: s.rolling(63, min_periods=21).std())
    f['idio_vol_inv'] = -1.0 * f['idio_vol'] # Low vol anomaly
    
    # Market return for Beta calculation
    mkt_ret = f.groupby('date')['daily_ret'].transform('mean')
    cov_mkt = f.groupby('symbol').apply(
        lambda g: g['daily_ret'].rolling(63, min_periods=21).cov(mkt_ret.loc[g.index])
    ).reset_index(level=0, drop=True)
    var_mkt = mkt_ret.rolling(63, min_periods=21).var()
    f['beta'] = cov_mkt / (var_mkt + 1e-9)
    f['beta_inv'] = -1.0 * f['beta']
    
    # ADV 20d (Average Daily Value Traded in INR Cr)
    f['turnover_cr'] = (f['close'] * f['volume']) / 1e7
    f['adv_20'] = f.groupby('symbol')['turnover_cr'].transform(lambda s: s.rolling(20, min_periods=5).mean())
    
    # --- POINT-IN-TIME FUNDAMENTAL MERGE ---
    # Sort panel and fundamentals by date/avail_date for merge_asof
    f = f.sort_values('date')
    fund_sorted = fundamentals.sort_values('avail_date')
    
    merged = pd.merge_asof(
        f,
        fund_sorted,
        by='symbol',
        left_on='date',
        right_on='avail_date',
        direction='backward'
    )
    
    # Quality inversions (lower debt/accruals is better quality)
    merged['accruals_inv'] = -1.0 * merged['accruals']
    merged['debt_eq_inv'] = -1.0 * merged['debt_to_equity']
    
    # Forward return & labels computation (Section A2)
    # Forward 21-day return
    fwd_close = merged.groupby('symbol')['close'].shift(-21)
    merged['fwd_ret'] = fwd_close / merged['close'] - 1.0
    
    # Fill any remaining NaNs in features with cross-sectional median
    for feat in ALL_RAW_FEATURES:
        if feat in merged.columns:
            merged[feat] = merged.groupby('date')[feat].transform(lambda s: s.fillna(s.median()))
            merged[feat] = merged[feat].fillna(0.0)
            
    return merged
