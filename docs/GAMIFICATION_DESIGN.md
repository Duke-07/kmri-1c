# Alpha Foundry: Gamified Simulation Platform Design Document

## Executive Overview
**Alpha Foundry** is an institutional-grade gamified simulation platform designed to train buy-side data quantitative analysts, portfolio managers, and data engineers on building, calibrating, ensembling, and auditing cross-sectional stock-ranking engines for Indian equity markets.

---

## 1. Business Rationale & Problem Statement

Despite the Indian mutual fund industry growing past ₹70 lakh crore in AUM, training in cross-sectional, calibrated, audit-defensible stock selection remains virtually non-existent. Traditional curricula emphasize point price target forecasting ("HDFC Bank will reach ₹2,000"), which fails in real-world markets due to low signal-to-noise ratios.

Alpha Foundry solves this gap by training analysts on the **Direction-and-Ranking-Over-Magnitude** thesis through interactive campaign levels, historical stress scenarios, and agentic AWS pipeline building under digital compliance guardrails.

---

## 2. 8-Level Campaign Mode Progression

| Level | Title | Required Points | Key Objective & Mechanics | Unlocked Capabilities |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1** | **Factor Novice** | 0 | Build a single-factor cross-sectional ranker (Momentum/Value). Achieve Rank IC > 0.02. | Single-factor ranking tools |
| **Level 2** | **Composite Apprentice** | 150 | Blend Value, Momentum, Quality into neutralised composite score. Improve IC-IR by 25%. | Sector & Size Neutralisation |
| **Level 3** | **Calibrated Scorer** | 300 | Post-hoc calibrate engine score into per-name $P(\text{outperform})$. ECE < 0.05. | Isotonic & Platt Calibration, Reliability Diagrams |
| **Level 4** | **Rank Engineer** | 450 | Upgrade model to LightGBM LambdaMART. Beat composite on NDCG@10 and Rank IC. | Listwise LambdaMART, Date-grouped queries |
| **Level 5** | **Ensemble Strategist** | 600 | Combine base learners via rank-averaging and stacking under purged CV. | Out-of-fold stacking, Optuna HPO, Decay analysis |
| **Level 6** | **Pipeline Agent** | 750 | Direct autonomous AI agents to stand up AWS data pipeline (S3, Glue, Step Functions). | Agentic Workbench, Typed tool surface |
| **Level 7** | **Compliance Officer** | 875 | Survive simulated SEBI audit. Produce complete lineage, Model Card, and audit trail. | Lineage emission, Hash-chain audit, PII gate |
| **Level 8** | **Portfolio Architect** | 950 | Connect shortlist to portfolio overlay. Deliver positive IR net of transaction costs. | Scheme overlay, Turnover control, IC artifacts |

---

## 3. 1000-Point Scoring Rubric Framework

| Category | Maximum Points | Evaluation Criteria |
| :--- | :--- | :--- |
| **Information Coefficient & Skill** | 200 | Out-of-sample Rank IC, IC-IR, t-statistic ($t > 3.0$), hit rate (>55%), IC decay stability. |
| **Model Development & Ensembling** | 200 | Base learner quality, ensemble/stacking lift over best single model, Optuna HPO under purged CV, stability selection. |
| **Calibration & Conformal** | 150 | Expected Calibration Error (ECE < 0.05), reliability curve fit, conformal coverage vs 80% target. |
| **Ranking / Shortlist Quality** | 150 | NDCG@10, decile spread monotonicity, net-of-cost decile spread ($>2.0\%$). |
| **Agentic Pipeline Build** | 100 | Plan quality, guardrail pass-rate, point-in-time correctness, exact score reproducibility. |
| **Digital Compliance & Audit** | 100 | OpenLineage completeness, SageMaker Model Card, zero PII violations, verified hash-chain audit log. |
| **Portfolio & Implementation** | 50 | Turnover control ($<40\%$ annual), Transfer Coefficient ($TC > 0.6$), Information Ratio ($IR > 1.2$). |
| **Speed & Reporting** | 50 | Computation latency, presentation clarity, Investment Committee briefing quality. |

---

## 4. Agentic Build Mode & Typed Tool Surface

In **Agentic Build Mode**, players do not manually code pipelines. Instead, they direct specialized AI agent crews (Data Engineer Agent, Feature Agent, Modelling Agent, Compliance Agent) using natural language directives.

### Tool Surface & Compliance Guardrails
- **`glue_start_job`**: Launches Glue PySpark PIT feature transformation. (Guardrail: IAM write-scoped).
- **`validate_pit`**: Checks for look-ahead bias. (Guardrail: Must pass before feature write).
- **`sagemaker_train`**: Trains LambdaMART rankers under time-aware CV. (Guardrail: Requires IC report).
- **`promote_champion_model`**: Promotes challenger to production. (Guardrail: Human-in-the-loop approval gate).

---

## 5. Historical Crisis Stress Scenarios

1. **Scenario 1: 2018 IL&FS Credit Shock**: Mid/small-caps draw down 25–35%. Engine must detect momentum crowding, tilt to quality (low accruals/debt), and prune illiquid names via ADV tradeability filters.
2. **Scenario 2: 2020 COVID Dispersion**: Volatility explodes. Engine must execute rapid rolling re-fits (63d window) to capture IT/Pharma recovery and widen conformal prediction sets.
3. **Scenario 3: 2022 Value Rotation**: Momentum Rank IC turns negative. Engine must detect IC sign-flip via trailing IC-IR and dynamically re-weight toward value without whipsaw.
4. **Scenario 4: 2021 Small-Cap Melt-Up**: Retail flows inflate low-quality momentum. Engine must measure crowding via valuation z-scores and neutralize log-market-cap.
5. **Scenario 5: Agentic Audit Drill**: Simulated regulator inspection. Engine must reproduce historical day shortlist byte-for-byte from PIT feature store with verified hash-chain audit trail.
