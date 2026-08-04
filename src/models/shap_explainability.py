"""
SHAP Explainability & Feature Attribution Layer
Decomposes individual stock ranking scores into per-feature contributions for Investment Committee auditability.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional

def compute_feature_contributions_fallback(
    model_predictions: np.ndarray,
    X: np.ndarray,
    feature_cols: List[str]
) -> pd.DataFrame:
    """
    Computes linear projection feature attributions as a robust fallback if shap TreeExplainer is unavailable.
    """
    # Normalize features
    X_std = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-9)
    # Correlation with model output
    corrs = np.array([np.corrcoef(X_std[:, i], model_predictions)[0, 1] for i in range(X.shape[1])])
    corrs = np.nan_to_num(corrs)
    
    attributions = X_std * corrs
    return pd.DataFrame(attributions, columns=feature_cols)

def get_shap_attributions(
    lgb_model,
    X_today: np.ndarray,
    symbols_today: List[str],
    feature_cols: List[str]
) -> pd.DataFrame:
    """
    Generates SHAP feature attributions per stock for a given date.
    """
    try:
        import shap
        explainer = shap.TreeExplainer(lgb_model)
        shap_values = explainer.shap_values(X_today)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        return pd.DataFrame(shap_values, columns=feature_cols, index=symbols_today)
    except Exception:
        # Fallback to feature contribution matrix
        preds = lgb_model.predict(X_today)
        attrib = compute_feature_contributions_fallback(preds, X_today, feature_cols)
        attrib.index = symbols_today
        return attrib

def format_stock_explainability_narrative(
    symbol: str,
    date_str: str,
    rank: int,
    total_universe: int,
    attrib_row: pd.Series
) -> str:
    """
    Formats an Investment Committee narrative paragraph explaining a stock's score.
    """
    top_pos = attrib_row.nlargest(2)
    top_neg = attrib_row.nsmallest(2)
    
    pos_str = " and ".join([f"{col} (+{val:.3f})" for col, val in top_pos.items()])
    neg_str = " and ".join([f"{col} ({val:.3f})" for col, val in top_neg.items()])
    
    narrative = (
        f"Stock {symbol} on {date_str} is ranked #{rank} out of {total_universe} stocks. "
        f"Key positive drivers were {pos_str}. "
        f"Partially offset by drags in {neg_str}."
    )
    return narrative
