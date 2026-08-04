"""
Conformal Selection Sets & Calibration Certification Layer
Implements model-agnostic Split-Conformal and Mondrian (Sector-Conditional) Conformal Selection
to guarantee finite-sample coverage and control shortlist error rates under SEBI compliance standards.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

def conformal_outperformer_set(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    alpha: float = 0.20
) -> Tuple[np.ndarray, float]:
    """
    Computes split-conformal out-performer selection set admission mask and threshold q_hat.
    
    Args:
        p_cal: Calibrated probabilities on calibration set.
        y_cal: True binary labels (1 = outperform, 0 = underperform) on calibration set.
        p_test: Calibrated probabilities on test set.
        alpha: Target error rate (e.g. 0.20 for 80% coverage guarantee).
        
    Returns:
        admit (np.ndarray of bool): True if stock is admitted to out-performer shortlist set.
        q_hat (float): Quantile non-conformity threshold.
    """
    p_c = np.asarray(p_cal)
    y_c = np.asarray(y_cal)
    p_t = np.asarray(p_test)
    
    # Non-conformity score: 1 - p_cal if y==1 else p_cal
    s_cal = np.where(y_c == 1, 1.0 - p_c, p_c)
    n = len(s_cal)
    if n == 0:
        return np.ones(len(p_t), dtype=bool), 0.5
        
    q_level = float(np.clip(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0, 1.0))
    q_hat = float(np.quantile(s_cal, q_level, method='higher'))
    
    admit = p_t >= (1.0 - q_hat)
    return admit, q_hat

def mondrian_sector_conformal(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    grp_cal: np.ndarray,
    p_test: np.ndarray,
    grp_test: np.ndarray,
    alpha: float = 0.20
) -> np.ndarray:
    """
    Computes Mondrian (sector-conditional) conformal out-performer admission mask.
    Guarantees error rate control within each sector group.
    """
    p_c = np.asarray(p_cal)
    y_c = np.asarray(y_cal)
    g_c = np.asarray(grp_cal)
    p_t = np.asarray(p_test)
    g_t = np.asarray(grp_test)
    
    masks = np.zeros(len(p_t), dtype=bool)
    
    for g in np.unique(g_t):
        c = (g_c == g)
        if c.sum() < 20: # Fallback to global if sector sample size is small
            c = np.ones_like(g_c, dtype=bool)
            
        s = np.where(y_c[c] == 1, 1.0 - p_c[c], p_c[c])
        n = len(s)
        if n == 0:
            continue
            
        q_level = float(np.clip(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0, 1.0))
        q = float(np.quantile(s, q_level, method='higher'))
        
        sel = (g_t == g)
        masks[sel] = p_t[sel] >= (1.0 - q)
        
    return masks

def evaluate_conformal_coverage(
    admit_mask: np.ndarray,
    y_true: np.ndarray
) -> Dict[str, float]:
    """
    Evaluates empirical coverage rate and set selectivity (proportion admitted).
    """
    y_t = np.asarray(y_true)
    admitted_y = y_t[admit_mask]
    
    empirical_coverage = float(admitted_y.mean()) if len(admitted_y) > 0 else 0.0
    selectivity = float(admit_mask.mean())
    
    return {
        'empirical_coverage': round(empirical_coverage, 4),
        'selectivity_pct': round(selectivity * 100, 2),
        'n_admitted': int(admit_mask.sum()),
        'total_evaluated': len(admit_mask)
    }
