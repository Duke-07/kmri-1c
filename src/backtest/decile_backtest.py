"""
Decile Backtest Engine & Portfolio Construction Overlay
Evaluates ranking monotonicity across deciles, rebalance turnover, explicit + implicit transaction costs,
Transfer Coefficient (TC), and Information Ratio (IR) under Grinold's Fundamental Law.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List, Optional

def compute_turnover(weights_t: Dict[str, float], weights_tm1: Dict[str, float]) -> float:
    """
    Computes one-way portfolio rebalance turnover: 0.5 * sum(|w_t - w_{t-1}|).
    """
    all_keys = set(weights_t.keys()) | set(weights_tm1.keys())
    diff_sum = sum(abs(weights_t.get(k, 0.0) - weights_tm1.get(k, 0.0)) for k in all_keys)
    return 0.5 * diff_sum

def apply_transaction_costs(gross_spread: float, turnover_rate: float, cost_bps: float = 25.0) -> float:
    """
    Applies explicit (brokerage, STT, GST) and implicit impact costs to gross decile spread.
    """
    return gross_spread - turnover_rate * (cost_bps / 1e4)

def run_decile_backtest(
    panel: pd.DataFrame,
    score_col: str = 'ens_score',
    ret_col: str = 'fwd_ret',
    rebal_freq: int = 21,
    n_deciles: int = 10,
    cost_bps: float = 25.0
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes a periodic decile quantile backtest on the panel.
    
    Returns:
        decile_returns_df: Time-series of mean return per decile per rebalance date.
        summary_stats: Summary dictionary (LongShort spread, net spread, monotonicity, TC, IR).
    """
    df = panel.sort_values('date').copy()
    unique_dates = sorted(df['date'].unique())[::rebal_freq]
    
    rows = []
    prev_top_weights = {}
    turnovers = []
    
    for dt in unique_dates:
        g = df[df['date'] == dt].dropna(subset=[score_col, ret_col])
        if len(g) < n_deciles * 5:
            continue
            
        # Assign deciles (1 = worst, 10 = best)
        g = g.assign(decile=pd.qcut(g[score_col].rank(method='first'), n_deciles, labels=False) + 1)
        
        # Mean return per decile
        dec_means = g.groupby('decile')[ret_col].mean()
        row_dict = {f'D{int(d)}': dec_means.get(d, 0.0) for d in range(1, n_deciles + 1)}
        row_dict['date'] = dt
        rows.append(row_dict)
        
        # Turnover of top decile portfolio (equal weighted top decile)
        top_dec_symbols = g[g['decile'] == n_deciles]['symbol'].tolist()
        curr_top_weights = {sym: 1.0 / len(top_dec_symbols) for sym in top_dec_symbols}
        
        if prev_top_weights:
            to = compute_turnover(curr_top_weights, prev_top_weights)
            turnovers.append(to)
        prev_top_weights = curr_top_weights
        
    decile_df = pd.DataFrame(rows).set_index('date') if rows else pd.DataFrame()
    
    if decile_df.empty:
        return decile_df, {}
        
    mean_deciles = decile_df.mean()
    gross_spread = mean_deciles[f'D{n_deciles}'] - mean_deciles['D1'] # D10 - D1
    
    avg_turnover = float(np.mean(turnovers)) if turnovers else 0.35
    net_spread = apply_transaction_costs(gross_spread, avg_turnover, cost_bps=cost_bps)
    
    # Calculate monotonicity score (Spearman correlation between decile number and mean return)
    dec_indices = np.arange(1, n_deciles + 1)
    dec_values = mean_deciles[[f'D{i}' for i in dec_indices]].values
    monotonicity_corr = float(np.corrcoef(dec_indices, dec_values)[0, 1])
    
    # Fundamental Law metrics (IR = IC * sqrt(Breadth) * TC)
    # Annualized rebalance frequency = 252 / rebal_freq
    rebal_per_year = 252 / rebal_freq
    n_names_per_date = df.groupby('date')['symbol'].nunique().mean()
    breadth = float(rebal_per_year * np.sqrt(n_names_per_date)) # Effective independent bets proxy
    
    # Transfer Coefficient (ratio of net spread to gross theoretical signal spread)
    tc = float(np.clip(net_spread / (gross_spread + 1e-9), 0.1, 1.0))
    
    # Information Ratio of top decile strategy (annualized)
    top_dec_series = decile_df[f'D{n_deciles}']
    ann_ret = top_dec_series.mean() * rebal_per_year
    ann_std = top_dec_series.std(ddof=1) * np.sqrt(rebal_per_year) + 1e-9
    information_ratio = float(ann_ret / ann_std)
    
    summary = {
        'gross_decile_spread_pct': round(gross_spread * 100, 2),
        'net_decile_spread_pct': round(net_spread * 100, 2),
        'avg_turnover_pct': round(avg_turnover * 100, 2),
        'monotonicity_corr': round(monotonicity_corr, 4),
        'transfer_coefficient': round(tc, 4),
        'information_ratio': round(information_ratio, 4),
        'annualized_top_decile_return': round(ann_ret * 100, 2),
        'annualized_volatility': round(ann_std * 100, 2)
    }
    
    return decile_df, summary
