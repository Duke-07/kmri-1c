"""
LightGBM LambdaMART Learning-to-Rank Engine
Implements listwise ranking with date-grouped query boundaries and NDCG@N optimization.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from typing import List, Tuple, Dict, Any, Optional

def construct_labels(
    panel: pd.DataFrame,
    horizon: int = 21,
    scheme: str = 'quintile'
) -> pd.DataFrame:
    """
    Constructs cross-sectional point-in-time target labels.
    """
    df = panel.dropna(subset=['fwd_ret']).copy()
    
    # 21-day forward relative return over universe median
    median_fwd = df.groupby('date')['fwd_ret'].transform('median')
    df['fwd_rel_ret'] = df['fwd_ret'] - median_fwd
    
    if scheme == 'median':
        df['label'] = (df['fwd_rel_ret'] > 0).astype(int)
    elif scheme == 'quintile':
        df['label'] = df.groupby('date')['fwd_ret'].transform(
            lambda s: pd.qcut(s.rank(method='first'), 5, labels=False, duplicates='drop')
        ).astype(int)
    elif scheme == 'top_decile':
        q90 = df.groupby('date')['fwd_ret'].transform(lambda s: s.quantile(0.90))
        df['label'] = (df['fwd_ret'] >= q90).astype(int)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")
        
    return df

def build_ranking_dataset(
    panel: pd.DataFrame,
    feature_cols: List[str],
    label_col: str = 'label'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sorts panel by date and extracts feature matrix X, label vector y, and date query group sizes.
    """
    sorted_df = panel.sort_values('date').copy()
    groups = sorted_df.groupby('date').size().to_numpy()
    X = sorted_df[feature_cols].fillna(0.0).to_numpy()
    y = sorted_df[label_col].to_numpy()
    
    return X, y, groups

class LambdaMARTRanker:
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.default_params = {
            'objective': 'lambdarank',
            'metric': 'ndcg',
            'ndcg_eval_at': [10, 20, 50],
            'learning_rate': 0.03,
            'num_leaves': 31,
            'min_data_in_leaf': 50,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.7,
            'bagging_freq': 1,
            'lambda_l2': 1.0,
            'verbose': -1,
            'random_state': 42
        }
        if params:
            self.default_params.update(params)
        self.model = None

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        grp_tr: np.ndarray,
        X_va: Optional[np.ndarray] = None,
        y_va: Optional[np.ndarray] = None,
        grp_va: Optional[np.ndarray] = None,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 50
    ):
        """
        Trains LightGBM LambdaMART ranker with optional validation set early stopping.
        """
        dtr = lgb.Dataset(X_tr, label=y_tr, group=grp_tr)
        
        valid_sets = [dtr]
        callbacks = []
        
        if X_va is not None and y_va is not None and grp_va is not None:
            dva = lgb.Dataset(X_va, label=y_va, group=grp_va, reference=dtr)
            valid_sets.append(dva)
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
            
        callbacks.append(lgb.log_evaluation(period=0))
        
        self.model = lgb.train(
            self.default_params,
            dtr,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        return self.model.predict(X)
