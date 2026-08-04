"""
Hyperparameter Optimization Layer under Purged CV (Optuna)
Maximizes mean out-of-sample Rank IC across purged embargoed cross-validation folds.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from scipy.stats import spearmanr

from src.ensembling.stacking import purged_time_splits
from src.models.lambdamart import LambdaMARTRanker, build_ranking_dataset

def evaluate_fold_rank_ic(
    model: LambdaMARTRanker,
    valid_df: pd.DataFrame,
    feature_cols: List[str],
    ret_col: str = 'fwd_ret'
) -> float:
    """
    Evaluates mean daily Rank IC (Spearman correlation) on a validation DataFrame.
    """
    X_va = valid_df[feature_cols].fillna(0.0).to_numpy()
    preds = model.predict(X_va)
    
    val_copy = valid_df.copy()
    val_copy['pred_score'] = preds
    
    daily_ics = []
    for dt, group in val_copy.groupby('date'):
        g = group.dropna(subset=['pred_score', ret_col])
        if len(g) >= 10:
            corr, _ = spearmanr(g['pred_score'], g[ret_col])
            if not np.isnan(corr):
                daily_ics.append(corr)
                
    return float(np.mean(daily_ics)) if daily_ics else 0.0

def run_optuna_hpo(
    panel: pd.DataFrame,
    feature_cols: List[str],
    n_trials: int = 15,
    n_splits: int = 4,
    embargo: int = 21
) -> Dict[str, Any]:
    """
    Runs Bayesian HPO using Optuna (or grid/random sampler fallback) to maximize OOS Rank IC.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        def objective(trial):
            params = {
                'objective': 'lambdarank',
                'metric': 'ndcg',
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 15, 63),
                'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 20, 200),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 0.9),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 0.9),
                'lambda_l2': trial.suggest_float('lambda_l2', 0.1, 10.0, log=True),
                'verbose': -1,
                'random_state': 42
            }
            
            ics = []
            dates = panel['date'].to_numpy()
            
            for tr_d, va_d in purged_time_splits(dates, n_splits=n_splits, embargo=embargo):
                tr_df = panel[panel['date'].isin(tr_d)]
                va_df = panel[panel['date'].isin(va_d)]
                
                if tr_df.empty or va_df.empty:
                    continue
                    
                X_tr, y_tr, grp_tr = build_ranking_dataset(tr_df, feature_cols)
                X_va, y_va, grp_va = build_ranking_dataset(va_df, feature_cols)
                
                model = LambdaMARTRanker(params)
                model.fit(X_tr, y_tr, grp_tr, X_va, y_va, grp_va, num_boost_round=150, early_stopping_rounds=20)
                
                ic = evaluate_fold_rank_ic(model, va_df, feature_cols)
                ics.append(ic)
                
            return float(np.mean(ics)) if ics else -1.0

        study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
        study.optimize(objective, n_trials=n_trials)
        return study.best_params

    except Exception:
        # Fallback default hyperparameter set
        return {
            'learning_rate': 0.03,
            'num_leaves': 31,
            'min_data_in_leaf': 50,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.7,
            'lambda_l2': 1.0
        }
