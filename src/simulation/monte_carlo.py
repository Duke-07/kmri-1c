"""
Shortlist Monte Carlo Outcome Simulator
Simulates joint outcome distributions of top-N shortlists, conditional on per-name out-perform probabilities
and empirical covariance of relative returns.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

class ShortlistMonteCarlo:
    """
    Monte Carlo simulator for shortlist performance distributions.
    """
    def __init__(
        self,
        probs: np.ndarray,
        mu_rel: np.ndarray,
        cov_rel: np.ndarray,
        seed: int = 42
    ):
        self.p = np.asarray(probs) # Calibrated P(outperform)
        self.mu = np.asarray(mu_rel) # Expected forward relative return per name
        self.cov = np.asarray(cov_rel) # Covariance matrix of relative returns
        
        # Regularize covariance matrix if needed
        n = len(self.mu)
        if self.cov.shape != (n, n):
            self.cov = np.eye(n) * 0.001
        else:
            self.cov += np.eye(n) * 1e-6
            
        self.rng = np.random.default_rng(seed)

    def simulate(self, n_sims: int = 10000) -> Dict[str, Any]:
        """
        Runs Monte Carlo simulation draws from multivariate normal return distribution.
        """
        try:
            draws = self.rng.multivariate_normal(self.mu, self.cov, size=n_sims)
        except Exception:
            # Fallback to independent draws if cov matrix is singular
            std_devs = np.sqrt(np.diag(self.cov))
            draws = self.rng.normal(self.mu, std_devs, size=(n_sims, len(self.mu)))
            
        out_rate = (draws > 0).mean(axis=0)
        port_rel = draws.mean(axis=1) # Equal-weighted shortlist return
        
        return {
            'p_majority_outperform': float((out_rate.mean() > 0.5)),
            'port_p5': float(np.percentile(port_rel, 5)),
            'port_p50': float(np.percentile(port_rel, 50)),
            'port_p95': float(np.percentile(port_rel, 95)),
            'prob_beats_bench': float((port_rel > 0).mean()),
            'expected_relative_return': float(np.mean(port_rel)),
            'volatility_relative_return': float(np.std(port_rel))
        }
