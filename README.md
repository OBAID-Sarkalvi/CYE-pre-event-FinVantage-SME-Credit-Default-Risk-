# FinVantage SME Credit Default Risk — Capital Youth Expo 2026 (Pre-Event)

**Track:** Capital Youth Expo 2026 — Applied AI/ML Challenge (Competition 06 · Pre-Event)  
**Author:** Obaid-Ur-Rehman (`PIEAS`)

An end-to-end, leak-free tabular ML pipeline predicting working-capital loan default (`default_risk`: `0` = repaid 84.24%, `1` = defaulted 15.76%) on **8,000 labeled SME applications** and **2,000 blind test applications**, evaluated on **Macro-Averaged F1-Score (70%)** and **Technical Methodology & Interpretability (30%)**.

---

## Key Results

| Evaluation Split | Macro-F1 (Primary) | ROC-AUC | PR-AUC | Brier Score | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full-Train 5-Fold Stratified CV (`n=8,000`)** | **0.8264 ± 0.0071** | **0.9250** | **0.7826** | **0.0658** | `0.415` *(smoothed)* |
| **Unseen 20% Holdout (`n=1,600`)** | **0.8089** *(95% CI: 0.7803–0.8373)* | **0.9122** | **0.7541** | **0.0709** | `0.410` *(OOF smoothed)* |
| **Naive All-Zero Baseline (`n=1,600`)** | `0.4573` *(84.25% acc)* | `0.5000` | `0.1575` | — | — |

* **Final Model:** Tuned `GradientBoostingClassifier` (`max_depth=2`, `n_estimators=564`, `learning_rate=0.04739`, `min_samples_leaf=27`, `max_features=0.55674`, `subsample=0.95094`), refit across 5 full-data seeds (`42–46`, min pairwise test correlation `0.99701`).
* **Holdout Confusion Matrix (`thr=0.410`):** Caught **154/252 defaults** (`61.11%` recall, `74.76%` precision) while approving **1,296/1,348 solvent SMEs** (`96.14%` specificity, `90.62%` accuracy, `0.6227` MCC).
* **Blind Test Submission (`submission.csv`):** 2,000 verified binary predictions (`12.90%` predicted default rate: `258` defaults / `1,742` repaid), passing all schema, ID-order, and disk re-read checks.

---

## Methodology Highlights

1. **Structural Missingness & Zero-Leakage Cleaning**
   * Identified structural missingness in `collateral_value` (`22.28%` missing in train, **34.46%** default rate vs. **10.41%** when present — a **3.31× risk lift**), encoded via `collateral_missing` + `0.0` (unsecured loan).
   * Mapped missing `overdraft_usage_frequency` to explicit `"Unknown"`, and deferred numeric NaNs (`credit_score`, `payment_delay_days_avg`, `cash_reserve_months`) to fold-safe `SimpleImputer(strategy="median")` inside `ColumnTransformer`.
   * Dropped proven flat noise (`application_weekday`, 3.06 pp spread across 7 days).
2. **Domain-Driven Feature Engineering (30 Row-Wise Features)**
   * Built guarded financial leverage ratios (`collateral_coverage` AUC `0.6954`, `uncovered_exposure` `0.6643`, `loan_to_balance` `0.5875`), liquidity metrics (`reserve_gap` `0.6289`, `balance_runway_months` `0.6168`, breaking `r = 0.9654` collinearity between revenue and burn), monotonic behavioral scores, and compound distress flags.
   * Summing 8 binary distress flags into `distress_count` created the **#1 standalone predictor overall (AUC `0.7721`)**, with default rates escalating from **5.26%** (`0` flags) to **68.03%** (`3+` flags, **12.93× lift**).
3. **Multi-Model Benchmarking, Tuning & Blend Verification**
   * Benchmarked 7 models (`Dummy`, `LogisticRegression`, `RandomForest`, `GradientBoosting`, `XGBoost`, `LightGBM`, `HistGradientBoosting`) via 5-fold CV on `X_tr`.
   * 40-trial `RandomizedSearchCV` optimizing PR-AUC improved `GradientBoosting` OOF Macro-F1 from `0.8228` to `0.8245` while cutting fold std by 27%. Rejected blending because the best blend gain (`+0.0019`) was well below CV std (`0.0123`).
4. **Interpretability (Permutation Importance + Exact TreeSHAP)**
   * Holdout permutation importance and TreeSHAP showed **7/10 exact** (**9/10 conceptual**) top-10 overlap, highlighting `debt_to_equity_ratio`, `credit_score`, `distress_count`, collateral protection (`uncovered_exposure`, `collateral_coverage`, `collateral_value`), `loan_purpose`, `business_type`, `cash_reserve_months`, and tax compliance.

![5-Fold CV Model Benchmark](figures/model_benchmark.png)
![Unseen Holdout Diagnostics](figures/holdout_diagnostics.png)
![SHAP Summary Plot](figures/shap_summary.png)

---

## Repository Structure

```text
.
├── figures/                                                  # 16 EDA, benchmark, diagnostic & SHAP PNGs
├── solution.ipynb                                            # Full reproducible pipeline (Steps 0–9)
├── submission.csv                                            # Final verified blind-test predictions
├── train.csv / test.csv / sample_submission.csv              # Competition datasets
├── problem_statement.pdf                                     # Official competition brief
├── Obaid_Ur_rehman_ PIEAS-Obaid-Ahmad-Technical_report.pdf   # Technical report
├── Obaid_Ur_rehman_ PIEAS-Obaid-Ahmed-Ai-Disclosure.pdf      # AI & compute disclosure
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook solution.ipynb
```

Run **Kernel → Restart & Run All** to reproduce all 16 charts and `submission.csv` deterministically (`SEED = 42`).
