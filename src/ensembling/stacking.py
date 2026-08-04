"""
Stacked Generalization with Purged Time-Aware Out-of-Fold Scores
Implements leak-free out-of-fold (OOF) base model score generation under purged, embargoed time splits
and fits an auditable meta-learner.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from typing import List, Dict, Callable, Tuple, Generator, Set

def purged_time_splits(
    dates_sorted: np.ndarray,
    n_splits: int = 5,
    embargo: int = 21
) -> Generator[Tuple[Set[pd.Timestamp], Set[pd.Timestamp]], None, None]:
    """
    Yields (train_dates_set, valid_dates_set) with an embargo gap to prevent label overlap.
    """
    unique_dates = np.array(sorted(pd.unique(dates_sorted)))
    fold_size = len(unique_dates) // (n_splits + 1)
    
    for k in range(1, n_splits + 1):
        tr_end = fold_size * k
        va_start = tr_end + embargo
        va_end = va_start + fold_size
        
        train_dates = unique_dates[:tr_end]
        valid_dates = unique_dates[va_start:va_end]
        
        if len(valid_dates) == 0:
            break
            
        yield set(train_dates), set(valid_dates)

def generate_oof_base_scores(
    panel: pd.DataFrame,
    base_model_fit_predict_fns: Dict[str, Callable[[pd.DataFrame, pd.DataFrame, List[str]], np.ndarray]],
    feature_cols: List[str],
    n_splits: int = 5,
    embargo: int = 21
) -> pd.DataFrame:
    """
    Generates leak-free out-of-fold predictions for stacking.
    """
    df = panel.copy()
    oof_dict = {name: np.full(len(df), np.nan) for name in base_model_fit_predict_fns}
    dates = df['date'].to_numpy()
    
    for tr_d, va_d in purged_time_splits(dates, n_splits=n_splits, embargo=embargo):
        tr_mask = df['date'].isin(tr_d)
        va_mask = df['date'].isin(va_d)
        
        train_df = df[tr_mask]
        valid_df = df[va_mask]
        
        if train_df.empty or valid_df.empty:
            continue
            
        for name, fit_pred_fn in base_model_fit_predict_fns.items():
            preds = fit_pred_fn(train_df, valid_df, feature_cols)
            oof_dict[name][va_mask] = preds
            
    for name in base_model_fit_predict_fns:
        df[f'oof_{name}'] = oof_dict[name]
        
    return df

def fit_meta_stacker(
    panel: pd.DataFrame,
    base_names: List[str],
    label_col: str = 'label'
) -> Tuple[LogisticRegression, List[str]]:
    """
    Fits Logistic Regression meta-learner on out-of-fold base model scores.
    """
    cols = [f'oof_{n}' for n in base_names]
    m = panel.dropna(subset=cols + [label_col])
    
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta.fit(m[cols], m[label_col])
    
    return meta, cols
