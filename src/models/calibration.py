"""
Probability Calibration & ECE Diagnostic Layer
Transforms raw ranking scores into calibrated probabilities P(outperform) using Isotonic Regression
or Platt Scaling (Logistic Regression). Computes Expected Calibration Error (ECE) and reliability diagrams.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from typing import Tuple, Dict, Any

def calibrate_scores(
    p_raw_cal: np.ndarray,
    y_cal: np.ndarray,
    p_raw_test: np.ndarray,
    method: str = 'isotonic'
) -> np.ndarray:
    """
    Calibrates raw scores p_raw using calibration labels y_cal.
    
    Returns:
        Calibrated probabilities P(outperform) on test set.
    """
    p_cal_flat = np.asarray(p_raw_cal).ravel()
    y_cal_flat = np.asarray(y_cal).ravel()
    p_test_flat = np.asarray(p_raw_test).ravel()
    
    if method == 'isotonic':
        cal = IsotonicRegression(out_of_bounds='clip')
        cal.fit(p_cal_flat, y_cal_flat)
        return cal.predict(p_test_flat)
    elif method == 'platt':
        lr = LogisticRegression(C=1.0)
        lr.fit(p_cal_flat.reshape(-1, 1), y_cal_flat)
        return lr.predict_proba(p_test_flat.reshape(-1, 1))[:, 1]
    else:
        raise ValueError(f"Unknown calibration method: {method}")

def reliability_diagram_data(
    p_calibrated: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes bin accuracy, confidence, and count for reliability diagrams.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    acc, conf, cnt = [], [], []
    
    p = np.asarray(p_calibrated)
    correct = np.asarray(y_true)
    
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi)
        if m.sum() > 0:
            acc.append(float(correct[m].mean()))
            conf.append(float(p[m].mean()))
            cnt.append(int(m.sum()))
        else:
            acc.append(0.0)
            conf.append(float((lo + hi) / 2.0))
            cnt.append(0)
            
    return np.array(acc), np.array(conf), np.array(cnt)

def expected_calibration_error(
    p_calibrated: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10
) -> float:
    """
    Computes Expected Calibration Error (ECE).
    """
    acc, conf, cnt = reliability_diagram_data(p_calibrated, y_true, n_bins=n_bins)
    total = np.sum(cnt)
    if total == 0:
        return 0.0
    ece = np.sum((cnt / total) * np.abs(acc - conf))
    return float(ece)
