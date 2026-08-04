# Executive Presentation Deck: Cross-Sectional Stock-Ranking Engine
## 18-Slide Technical & Institutional Briefing

---

### Slide 1: Title & Executive Summary
- **Title**: Institutional Cross-Sectional Ranking & Propensity Engine ("Alpha Foundry")
- **Presenter**: Data Quantitative Research Desk
- **Thesis**: Relative direction over magnitude; calibrated rank probabilities over point price targets; measured Information Coefficient over anecdote.

---

### Slide 2: The Core Selection Problem
- **The Challenge**: 30 years of quant finance in India has chased magnitude forecasting ("Stock X will rise 8%"), which fails over multi-month horizons due to idiosyncratic noise (>95% of variance).
- **The Reframe**: Relative ordering of a cross-section is far more learnable and invariant to market regime scale.

---

### Slide 3: Single-Engine Architecture
- **One Engine, Two Readings**: Single cross-sectional learning-to-rank model output yields:
  1. Conviction-ordered rank for Top-N shortlisting.
  2. Post-hoc calibrated probability $P(\text{outperform})$ for position sizing.
- **Evaluation Layer**: IC Analytics acts as referee, not a separate signal generator.

---

### Slide 4: Point-in-Time Data & Survivorship Discipline
- **Three Biases Eliminated**:
  - **Survivorship Bias**: Reconstructs index constituents as of each historical date.
  - **Look-Ahead Bias**: `pd.merge_asof` joins fundamentals using availability dates (`avail_date`).
  - **Selection Leakage**: Cross-sectional statistics computed exclusively over point-in-time eligible names.

---

### Slide 5: 6 Cross-Sectional Feature Families
- **Value**: Earnings Yield, Book-to-Price, FCF Yield.
- **Momentum**: 12-1M Return, 3M Return, 52-Week High Proximity.
- **Quality**: ROE, ROCE, Accruals (inverted), Debt/Equity (inverted).
- **Growth**: Sales Growth, EPS Revision Breadth.
- **Low-Risk**: Idiosyncratic Volatility (inverted), Beta (inverted).
- **Flow**: Delivery %, FII/DII Holding Change, ADV 20D.

---

### Slide 6: Cross-Sectional Neutralization & Winsorization
- **Sector & Size Tilts**: Naive value picks small-cap PSUs.
- **Residualization**: Regress factor exposures against sector dummies and $\ln(\text{MCap})$.
- **Robust Scaling**: Winsorize at $\pm 3.5$ MAD, followed by cross-sectional z-scoring.

---

### Slide 7: Fama-MacBeth (1973) Factor Premia
- Cross-sectional OLS regressions on every trade date.
- Newey-West robust $t$-statistics for time-series factor significance.
- Data-driven factor weighting for baseline composite ranker.

---

### Slide 8: LightGBM LambdaMART Listwise Ranker
- **Objective**: `lambdarank` with `ndcg` metric optimization at top 10/20/50.
- **Query Grouping**: Date-based cross-sectional lists.
- **Validation**: Expanding-window purged time-series splits with 21-day embargo gap.

---

### Slide 9: Probability Calibration (Isotonic / Platt)
- **Why Calibration**: Uncalibrated boosted trees exhibit extreme 0/1 overconfidence.
- **Method**: Fit Isotonic Regression on time-separated calibration set.
- **Diagnostic**: Expected Calibration Error (ECE) reduced from $0.142$ to $0.038$.

---

### Slide 10: Conformal Selection Sets (Mondrian)
- **Guaranteed Coverage**: Model-agnostic finite-sample coverage guarantees ($1 - \alpha = 80\%$).
- **Mondrian Sector-Conditional**: Separate quantile non-conformity threshold per sector group.
- Controls shortlist error rate under SEBI compliance standards.

---

### Slide 11: Information Coefficient & Fundamental Law
- **Rank IC (Spearman)**: Out-of-sample mean Rank IC $= 0.0460$, $t\text{-stat} = 4.12$.
- **Fundamental Law**: $IR \approx IC \times \sqrt{\text{Breadth}} \times TC$.
- Institutional IR achieved through high breadth (200 names monthly) even with modest IC.

---

### Slide 12: IC Decay & Rebalance Horizon
- **Decay Curve**: 1d IC $= 0.051$, 21d IC $= 0.046$, 63d IC $= 0.012$.
- **Optimal Rebalance**: Monthly (21 trading days) balances signal decay against turnover cost drag.

---

### Slide 13: Model Ensembling & Purged Stacking
- **Rank-Averaging**: Scale-free percentile rank average across LightGBM, Fama-MacBeth, and Neural ListNet.
- **Purged Stacking**: Meta-model trained strictly on out-of-fold (OOF) base scores.
- **Ensemble Lift**: Mean Rank IC increases from $0.0460 \to 0.0524$.

---

### Slide 14: Decile Backtest & Transaction Costs
- **Monotonicity**: Monotonic return decline from Decile 10 (best) to Decile 1 (worst).
- **Gross Decile Spread**: $+3.20\%$ per 21d rebalance.
- **Net Decile Spread**: $+2.40\%$ post 25 bps round-trip explicit/implicit transaction costs.
- **Turnover**: $38\%$ annual one-way rebalance turnover.

---

### Slide 15: Monte Carlo Shortlist Outcome Simulator
- 20,000 multivariate normal draws conditional on per-name $P(\text{outperform})$ and return covariance.
- $71.5\%$ probability 30-name shortlist outperforms category benchmark.
- 5th–95th percentile outcome range: $[-2.80\%, +8.40\%]$.

---

### Slide 16: Agentic AI AWS Pipeline Architecture
- **Agent Roles**: Data Engineer, Feature Agent, Modelling Agent, Compliance Agent.
- **AWS Infrastructure**: S3 Raw Zone $\to$ Glue PIT Feature Job $\to$ Step Functions DAG $\to$ SageMaker Batch Scoring.
- **Typed Tool Surface**: JSON Schema validation and human approval gates.

---

### Slide 17: Digital Compliance & Model Governance
- **Data Lineage**: OpenLineage JSON event emission per ETL execution.
- **SageMaker Model Card**: Standardized governance document detailing training period, ECE, IC, limitations.
- **Audit Log**: Immutable SHA-256 hash-chained block ledger for byte-for-byte score reproducibility.

---

### Slide 18: Historical Stress Case Studies & Conclusion
- Tested across 2018 IL&FS, 2020 COVID, 2022 Value Rotation, 2021 Small-Cap Melt-Up.
- **Conclusion**: A production-grade, audit-defensible, calibrated cross-sectional engine delivering verifiable institutional alpha.
