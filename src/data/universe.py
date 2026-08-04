"""
Point-in-Time Universe Management
Provides survivorship-bias safe universe filtering. Reconstructs as-of index membership on each trade date.
"""

import pandas as pd
import numpy as np
from typing import Set

class PointInTimeUniverse:
    def __init__(self, universe_df: pd.DataFrame):
        """
        universe_df must contain ['date', 'symbol', 'is_in_universe']
        """
        self.universe_df = universe_df.sort_values('date').copy()
        
    def get_eligible_symbols(self, as_of_date: pd.Timestamp) -> Set[str]:
        """
        Returns the set of eligible stock symbols active as of date t.
        """
        # Find latest membership status on or before as_of_date
        past_records = self.universe_df[self.universe_df['date'] <= as_of_date]
        if past_records.empty:
            # Default to all symbols known in the first snapshot
            first_date = self.universe_df['date'].min()
            first_snap = self.universe_df[self.universe_df['date'] == first_date]
            return set(first_snap[first_snap['is_in_universe']]['symbol'])
            
        latest_date = past_records['date'].max()
        latest_snap = past_records[past_records['date'] == latest_date]
        return set(latest_snap[latest_snap['is_in_universe']]['symbol'])

    def filter_panel(self, panel_df: pd.DataFrame) -> pd.DataFrame:
        """
        Filters input daily panel DataFrame to retain only point-in-time eligible stocks for each date.
        """
        unique_dates = panel_df['date'].unique()
        filtered_dfs = []
        
        for dt in unique_dates:
            eligible = self.get_eligible_symbols(pd.to_datetime(dt))
            dt_mask = (panel_df['date'] == dt) & (panel_df['symbol'].isin(eligible))
            filtered_dfs.append(panel_df[dt_mask])
            
        return pd.concat(filtered_dfs, ignore_index=True)
