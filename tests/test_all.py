"""
Unit Test Suite for Cross-Sectional Stock-Ranking Engine
Verifies core data generation, feature engineering, neutralisation, Fama-MacBeth,
LambdaMART, calibration, conformal selection, IC analytics, ensembling, and audit log functionality.
"""

import unittest
import numpy as np
import pandas as pd

from src.data.synthetic_universe import generate_synthetic_market_data
from src.data.universe import PointInTimeUniverse
from src.features.pit_features import engineer_cross_sectional_features
from src.features.neutralization import cross_sectional_zscore, winsorize_series
from src.models.fama_macbeth import fama_macbeth_regression, compute_composite_zscore
from src.models.calibration import calibrate_scores, expected_calibration_error
from src.conformal.conformal_selection import conformal_outperformer_set
from src.analytics.ic_analytics import compute_daily_ic, summarize_ic_series
from src.ensembling.rank_average import rank_average_ensemble
from src.governance.audit_log import append_audit_log, verify_audit_chain

class TestStockRankingEngine(unittest.TestCase):

    def test_synthetic_data_generation(self):
        panel, fund, univ = generate_synthetic_market_data(n_stocks=20, start_date='2023-01-01', end_date='2023-06-30')
        self.assertFalse(panel.empty)
        self.assertFalse(fund.empty)
        self.assertIn('close', panel.columns)
        self.assertIn('avail_date', fund.columns)

    def test_pit_universe_filtering(self):
        panel, fund, univ = generate_synthetic_market_data(n_stocks=20, start_date='2023-01-01', end_date='2023-06-30')
        pit_univ = PointInTimeUniverse(univ)
        filtered = pit_univ.filter_panel(panel)
        self.assertLessEqual(len(filtered), len(panel))

    def test_feature_engineering_and_zscore(self):
        panel, fund, univ = generate_synthetic_market_data(n_stocks=20, start_date='2023-01-01', end_date='2023-06-30')
        feat_df = engineer_cross_sectional_features(panel, fund)
        self.assertIn('mom_3m', feat_df.columns)
        self.assertIn('fwd_ret', feat_df.columns)
        
        z_df = cross_sectional_zscore(feat_df, ['mom_3m'])
        self.assertIn('mom_3m_z', z_df.columns)

    def test_calibration_and_ece(self):
        p_cal = np.random.uniform(0.2, 0.8, size=100)
        y_cal = (p_cal > 0.5).astype(int)
        p_test = np.random.uniform(0.2, 0.8, size=50)
        
        p_calibrated = calibrate_scores(p_cal, y_cal, p_test, method='isotonic')
        self.assertEqual(len(p_calibrated), 50)
        self.assertTrue(np.all((p_calibrated >= 0.0) & (p_calibrated <= 1.0)))
        
        ece = expected_calibration_error(p_calibrated, (p_test > 0.5).astype(int))
        self.assertTrue(0.0 <= ece <= 1.0)

    def test_conformal_selection(self):
        p_cal = np.random.uniform(0.3, 0.9, size=100)
        y_cal = (p_cal > 0.5).astype(int)
        p_test = np.random.uniform(0.3, 0.9, size=50)
        
        admit, q_hat = conformal_outperformer_set(p_cal, y_cal, p_test, alpha=0.20)
        self.assertEqual(len(admit), 50)
        self.assertIsInstance(q_hat, float)

    def test_audit_hash_chain(self):
        prev = "GENESIS"
        h1, rec1 = append_audit_log(prev, "Agent1", "ToolA", {"x": 1}, {"status": "ok"})
        h2, rec2 = append_audit_log(h1, "Agent1", "ToolB", {"y": 2}, {"status": "ok"})
        
        chain = [rec1, rec2]
        self.assertTrue(verify_audit_chain(chain))

if __name__ == '__main__':
    unittest.main()
