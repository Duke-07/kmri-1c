"""
Synthetic Indian Equity Market Universe Data Generator
Generates realistic point-in-time (PIT) daily panel data for Indian equity market (Nifty 500 equivalent)
including prices, volumes, market cap, sectors, fundamentals with availability dates, and flow metrics.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

SECTORS = [
    'Financials', 'IT', 'Oil & Gas', 'Consumer Goods', 'Automobile',
    'Pharmaceuticals', 'Metals & Mining', 'Power & Utilities', 'Telecom', 'Construction'
]

def generate_synthetic_market_data(
    n_stocks: int = 200,
    start_date: str = '2020-01-01',
    end_date: str = '2024-12-31',
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generates realistic synthetic Indian equity panel data.
    
    Returns:
        daily_panel (pd.DataFrame): Daily market data (date, symbol, close, open, high, low, volume, mcap, sector, flow metrics)
        fundamentals (pd.DataFrame): Availability-dated fundamental data (avail_date, symbol, earnings_yield, roe, etc.)
        universe_membership (pd.DataFrame): Point-in-time universe membership (date, symbol, is_in_universe)
    """
    np.random.seed(seed)
    
    # Date range (business days)
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    n_dates = len(dates)
    
    # Generate stock symbols
    symbols = [f"STOCK_{i:03d}" for i in range(1, n_stocks + 1)]
    
    # Sector mapping
    stock_sectors = {sym: SECTORS[i % len(SECTORS)] for i, sym in enumerate(symbols)}
    
    # Base market cap distribution (log-normal, in INR Cr)
    base_mcaps = np.random.lognormal(mean=9.5, sigma=1.2, size=n_stocks)
    base_mcaps = np.clip(base_mcaps, 1000, 1500000) # 1k Cr to 15L Cr
    
    # Base prices
    base_prices = np.random.uniform(50, 3000, size=n_stocks)
    
    # Sector factor returns (correlation structure)
    n_sectors = len(SECTORS)
    sector_returns = np.random.normal(0.0003, 0.015, size=(n_dates, n_sectors))
    market_return = np.random.normal(0.0004, 0.01, size=n_dates)
    
    # Build daily price paths
    panel_rows = []
    
    for i, sym in enumerate(symbols):
        sec = stock_sectors[sym]
        sec_idx = SECTORS.index(sec)
        
        beta_mkt = np.random.uniform(0.6, 1.4)
        beta_sec = np.random.uniform(0.4, 1.2)
        idio_vol = np.random.uniform(0.01, 0.035)
        
        # Daily return series
        daily_ret = (
            beta_mkt * market_return +
            beta_sec * sector_returns[:, sec_idx] +
            np.random.normal(0, idio_vol, size=n_dates)
        )
        
        # Price path
        price_path = base_prices[i] * np.cumprod(1 + daily_ret)
        
        # Market cap path
        mcap_path = base_mcaps[i] * np.cumprod(1 + daily_ret)
        
        # Volumes & ADV
        base_vol = (mcap_path * 1e7) / (price_path * 250) * np.random.uniform(0.5, 2.0, size=n_dates)
        base_vol = np.clip(base_vol, 10000, 50000000)
        
        # Delivery % and FII/DII flow proxies
        delivery_pct = np.clip(np.random.beta(a=5, b=5, size=n_dates) * 0.7 + 0.2, 0.1, 0.95)
        fii_dii_change = np.random.normal(0, 0.005, size=n_dates)
        
        for d_idx, dt in enumerate(dates):
            close = price_path[d_idx]
            high = close * (1 + abs(np.random.normal(0, 0.008)))
            low = close * (1 - abs(np.random.normal(0, 0.008)))
            open_p = low + (high - low) * np.random.uniform(0.2, 0.8)
            vol = base_vol[d_idx]
            mcap = mcap_path[d_idx]
            
            panel_rows.append({
                'date': dt,
                'date_key': int(dt.strftime('%Y%m%d')),
                'symbol': sym,
                'stock_id': i + 1,
                'open': round(open_p, 2),
                'high': round(high, 2),
                'low': round(low, 2),
                'close': round(close, 2),
                'volume': int(vol),
                'mcap': round(mcap, 2),
                'log_mcap': round(np.log(mcap), 4),
                'sector': sec,
                'delivery_pct': round(delivery_pct[d_idx], 4),
                'fii_dii_change': round(fii_dii_change[d_idx], 5)
            })
            
    daily_panel = pd.DataFrame(panel_rows)
    
    # Generate Quarterly Fundamentals with Availability Dates (PIT)
    # Fundamental availability date is ~45 days after quarter end
    quarter_ends = pd.date_range(start=start_date, end=end_date, freq='QE')
    fund_rows = []
    
    for dt in quarter_ends:
        avail_date = dt + pd.Timedelta(days=45)
        if avail_date > dates[-1]:
            continue
            
        for sym in symbols:
            ey = np.random.normal(0.04, 0.02) # Earnings yield
            bp = np.random.normal(0.35, 0.15) # Book to price
            fcfy = np.random.normal(0.03, 0.025) # FCF yield
            roe = np.random.normal(0.15, 0.08) # ROE
            roce = np.random.normal(0.16, 0.07) # ROCE
            accruals = np.random.normal(0.02, 0.04) # Accruals (lower is better quality)
            debt_eq = np.clip(np.random.exponential(scale=0.5), 0, 4.0) # Debt/Equity
            sales_growth = np.random.normal(0.12, 0.10) # 1Y Sales Growth
            eps_rev_3m = np.random.normal(0.01, 0.03) # 3M EPS Revision breadth
            
            fund_rows.append({
                'avail_date': avail_date,
                'quarter_date': dt,
                'symbol': sym,
                'earnings_yield': round(ey, 5),
                'book_to_price': round(bp, 5),
                'fcf_yield': round(fcfy, 5),
                'roe': round(roe, 5),
                'roce': round(roce, 5),
                'accruals': round(accruals, 5),
                'debt_to_equity': round(debt_eq, 4),
                'sales_growth': round(sales_growth, 5),
                'eps_rev_3m': round(eps_rev_3m, 5)
            })
            
    fundamentals = pd.DataFrame(fund_rows)
    
    # Universe Membership (survivorship-safe: simulate small-caps entering/exiting top 200)
    universe_rows = []
    # Sort stocks by average market cap
    avg_mcaps = daily_panel.groupby('symbol')['mcap'].mean()
    liquid_symbols = set(avg_mcaps.nlargest(int(n_stocks * 0.85)).index)
    
    for dt in dates[::21]: # Monthly reconstitution check
        for sym in symbols:
            # 85% always in, 15% dynamically in/out
            is_in = (sym in liquid_symbols) or (np.random.rand() > 0.4)
            universe_rows.append({
                'date': dt,
                'symbol': sym,
                'is_in_universe': is_in
            })
            
    universe_membership = pd.DataFrame(universe_rows)
    
    return daily_panel, fundamentals, universe_membership

if __name__ == '__main__':
    panel, fund, univ = generate_synthetic_market_data(n_stocks=50, start_date='2022-01-01', end_date='2023-12-31')
    print("Daily panel shape:", panel.shape)
    print("Fundamentals shape:", fund.shape)
    print("Universe shape:", univ.shape)
