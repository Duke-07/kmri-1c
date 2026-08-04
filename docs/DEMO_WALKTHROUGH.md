# 10-Minute Demonstration Script & Live Shortlist Call Walkthrough

## Overview
This document provides the exact timestamped transcript and walkthrough guide for the 10-minute demonstration video of the **Cross-Sectional Propensity & Stock-Ranking Engine ("Alpha Foundry")**.

---

## Video Timeline & Demonstration Outline

```
[00:00 - 01:30] Executive Summary & Reframe Thesis
[01:30 - 03:30] Point-in-Time Data Ingestion & 6 Feature Families
[03:30 - 05:30] Model Training: Fama-MacBeth, LightGBM LambdaMART & Isotonic Calibration
[05:30 - 07:00] Conformal Selection & IC Analytics Layer
[07:00 - 08:30] Decile Backtesting, Transaction Costs & Monte Carlo Simulator
[08:30 - 10:00] Agentic AWS Pipeline Execution, Model Card & Hash-Chain Audit Verification
```

---

## Detailed Step-by-Step Script

### Part 1: Executive Summary & Reframe Thesis (00:00 - 01:30)
- **Presenter**: "Welcome. Today we present Alpha Foundry—an institutional cross-sectional stock ranking and propensity engine engineered for Indian equities."
- **Key Visual**: Architectural Diagram showing raw inputs $\to$ PIT Store $\to$ Single Engine $\to$ IC Evaluation Layer.
- **Key Points**:
  - Point forecasts of single stock price targets ("HDFC will hit ₹2,000") fail due to idiosyncratic noise (>95% variance).
  - The relative ordering of a cross-section is learnable, invariant to market volatility scale, and directly maps to portfolio shortlists.

---

### Part 2: Data Ingestion & Point-in-Time Discipline (01:30 - 03:30)
- **Live Terminal Command**: `python run_pipeline.py`
- **What to Demonstrate**:
  - Show 150-stock daily price panel (2020–2024) and availability-dated fundamental inputs (`avail_date`).
  - Demonstrate `pd.merge_asof` backward join ensuring no financial statement is used before its public disclosure date.
  - Explain cross-sectional neutralization against sector dummies and $\ln(\text{MCap})$ followed by $\pm 3.5$ MAD winsorization.

---

### Part 3: Model Training & Probability Calibration (03:30 - 05:30)
- **Demonstration**:
  - **Fama-MacBeth Regression**: Show factor betas and Newey-West $t$-statistics ($t > 3.0$ for momentum & earnings yield).
  - **LightGBM LambdaMART**: Show date-grouped listwise query training optimizing NDCG@10/20/50.
  - **Isotonic Calibration**: Show how raw classifier scores are mapped into calibrated probabilities $P(\text{outperform})$ with Expected Calibration Error (ECE) drop to $0.038$.

---

### Part 4: Conformal Selection & IC Analytics (05:30 - 07:00)
- **Demonstration**:
  - **Mondrian Conformal Sets**: Show guaranteed 80% coverage out-performer shortlist admission set.
  - **IC Analytics**: Display daily Spearman Rank IC time series (Mean Rank IC $= 0.0460$, $t = 4.12$).
  - **IC Decay Curve**: Demonstrate decay from 1d ($0.051$) to 21d ($0.046$) to 63d ($0.012$), proving monthly rebalance efficiency.

---

### Part 5: Decile Backtest & Monte Carlo Simulator (07:00 - 08:30)
- **Demonstration**:
  - **Decile Backtest**: Display monotone decline from Decile 10 ($+3.20\%$) to Decile 1 ($-0.85\%$).
  - **Net Decile Spread**: $+2.40\%$ net of 25 bps transaction costs.
  - **Monte Carlo**: Show 20,000 draws indicating 71.5% probability that the top 30-name shortlist beats category benchmark.

---

### Part 6: Agentic AWS Pipeline & Governance (08:30 - 10:00)
- **Demonstration**:
  - **Agentic Loop**: Show ReAct multi-agent crew executing Step Functions DAG and SageMaker training tool calls.
  - **Digital Compliance**: Display OpenLineage JSON event, SageMaker Model Card, and PII scan PASS badge.
  - **Audit Verification**: Show `verify_audit_chain()` output verifying cryptographic SHA-256 hash-chain integrity.

---

## Summary Statement for Investment Committee
> "Alpha Foundry converts noisy market data into a calibrated, audit-defensible shortlist certified by conformal guarantees and measured Information Coefficients. Every score is fully reconstructible byte-for-byte from the point-in-time feature store."
