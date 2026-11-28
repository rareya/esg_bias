# Auditing Geographic Bias in AI-Driven ESG Scoring

**Do machine-learning ESG scoring models treat Global South firms differently from Global North firms, and if so, can the gap be measured and corrected?**

This repository contains the full, reproducible pipeline for a study that combines out-of-sample machine learning (XGBoost with nested tuning), econometric gap decomposition (Blinder–Oaxaca), SHAP explainability, and controlled-bias simulations to audit North–South disparities in ESG scores. It also evaluates a proposed correction, *Disclosure-Adjusted ESG Scoring* (DAES).

*Aarya Patankar · Aarya Kulkarni*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)

---

## Research questions

1. Is there a North–South gap in ESG scores, and is it explained by observable firm fundamentals (size, profitability, emissions, resource intensity, industry)?
2. Does a predictive ESG model make systematically larger or more biased errors for Global South firms?
3. How much of the model's predictive power comes from geography rather than firm characteristics?
4. Can each bias measure (Oaxaca unexplained gap, SHAP geography attribution, error gaps) recover a bias of *known* size? And does DAES correct it?

## Key results

All model results are out-of-sample, from 5-fold cross-validation split **by company** (no company appears in both train and test). Confidence intervals come from a **company-level bootstrap**.

**1. A large gap that firm fundamentals do not explain.** Global North firms score **16.1 points higher** (95% CI 14.4–17.8; company-clustered OLS). Controlling for revenue, margins, market cap, growth, emissions, water, energy, resource intensities and industry leaves the gap unchanged (16.5). In a Blinder–Oaxaca decomposition, the *explained* part is −0.30 (CI −1.44 to 0.91) and the *unexplained* part is **16.40** (CI 15.10–17.72).

**2. The gap is entirely in the Social and Governance pillars.**

| Pillar | North − South gap | 95% CI |
|---|---:|---:|
| Environmental | −0.90 | −4.28 to 2.52 |
| Social | **22.32** | 19.69 to 24.88 |
| Governance | **26.92** | 24.29 to 29.50 |

Environmental scores, the pillar most tied to measurable physical data, show no regional gap.

**3. Geography is the model's main signal.** The tuned XGBoost model reaches pooled out-of-fold R² = **0.577** (CI 0.538–0.612), MAE 8.35. Removing `Region` and `Market_Type` drops R² to **0.274**, and a model using *only* region reaches 0.287. Without geography, the model over-predicts South firms by 7.0 points and under-predicts North firms by 9.3.

**4. Prediction errors are only slightly larger for the South.** The South − North MAE gap is **0.75 points** (CI 0.05–1.48, bootstrap p ≈ 0.03), about 9% of MAE. None of the 21 pairwise region differences survives Holm correction.

**5. Error-gap fairness metrics miss level bias.** In simulations with a planted South penalty of 0–16 points, the Oaxaca unexplained gap recovers the true bias almost exactly (planted 10 → estimated 10.04; planted 16 → 16.04), and so does SHAP geography attribution. The MAE gap stays flat at about 0.2 regardless of bias size. A model can be biased and still look "fair" on accuracy parity.

**6. DAES does not pass the simulation test.** DAES scales targets by `1 + α(1 − DII)`, where DII is a region-level index built from World Bank Regulatory Quality. When **no bias is planted**, DAES *creates* a North–South distortion (bias difference +8.2 points at α = 0.25). When bias is planted, it removes only part of it. A simple Oaxaca-based shift fitted on training folds matches the oracle in every scenario (RMSE vs. true scores 10.89 vs. oracle 10.90). On the real data, DAES at α = 0.25 lowers R² from 0.577 to 0.335.

**7. Model choice.** On the same company-level folds, regularised linear regression (Ridge, R² 0.611 ± 0.062) slightly outperforms the tuned XGBoost (0.572 ± 0.055). Random Forest (0.480) and MLP (0.419) are lower.

> **Data caveat.** The provenance of the company-level dataset is not verified (generic company names, a perfectly balanced 1,000 × 11-year panel). It may be synthetic. Results should be read as a methodological demonstration until replicated on a verified source. See [`data/DATA_SOURCES.md`](data/DATA_SOURCES.md).

## Repository structure

```
├── data/
│   ├── raw/                     company_esg_financial_dataset.csv, world_bank_governance.csv
│   ├── processed/               cleaned_esg.csv (raw + Market_Type), dii_by_region.csv
│   └── DATA_SOURCES.md          provenance, transformations, known limitations
├── pipeline/                    analysis scripts, run in numeric order (see below)
├── configs/                     tuned XGBoost hyper-parameters (final_config_v2.json is the final model)
├── results/
│   ├── tables/                  CV metrics, bootstrap CIs, ablation, SHAP, Oaxaca, DAES
│   ├── predictions/             out-of-fold predictions for every model variant
│   └── simulations/             controlled-bias simulation outputs
└── legacy/                      superseded v1 analysis, kept for transparency (see legacy/README.md)
```

## Pipeline

| Step | Script | What it does | Main output |
|---|---|---|---|
| 0 | `step_0_compute_dii.py` | Region-level DII from World Bank Regulatory Quality (2024) | `data/processed/dii_by_region.csv` |
| 1.1–1.3 | `step_1_*` | Data checks, feature matrix, company-level hold-out sanity check | console |
| 1.4–1.5 | `step_1_4_baseline_cv.py`, `step_1_5_baseline_summary.py` | Baseline XGBoost, 5-fold company CV | `cv_results_baseline.csv`, `table_cv_summary.csv` |
| 2.1 | `step_2_1_engineered_features.py` | Adds intensity features (carbon/water/energy per revenue) | `step2_1_results.csv` |
| 2.2–2.4 | `step_2_2_*` → `step_2_4_nested_tuning.py` | Hyper-parameter tuning; nested CV (3-fold inner, grouped) | `configs/final_config_v2.json`, `oof_predictions_tuned2.csv` |
| 3.1–3.4 | `step_3_*` | Company bootstrap CIs: overall, by region (Holm), paired vs. baseline; LaTeX tables | `bootstrap_overall.csv`, `table_region_*.csv` |
| 4.0 | `step_4_0_descriptive_regressions.py` | Clustered OLS gap, region effects vs. DII, slope heterogeneity | console |
| 4.1 | `step_4_1_geography_ablation.py` | Full vs. no-Market_Type vs. no-geography vs. region-only | `table_ablation_*.csv` |
| 4.2 | `step_4_2_grouped_shap.py` | Out-of-fold TreeSHAP, grouped by feature family | `table_shap_grouped.csv` |
| 4.3 | `step_4_3_oaxaca_bootstrap.py` | Blinder–Oaxaca, overall and by pillar, company bootstrap | `table_bo_bootstrap.csv` |
| 4.4 | `step_4_4_bias_recovery_simulation.py` | Plants a known bias δ ∈ {0, 2, 5, 10, 16}; checks each measure recovers it | `sim_summary.csv` |
| 4.5 | `step_4_5_daes_simulation.py` | Compares DAES, drop-geography and Oaxaca shift against an oracle | `sim_daes_summary.csv` |
| 5 | `step_5_model_comparison_and_daes.py` | Ridge / RF / MLP / XGBoost; DAES on real data | `table_multimodel_folds.csv`, `table_daes_real.csv` |
| 6.1–6.3 | `step_6_*` | Extended scenarios: region-specific bias, pillar-specific bias, legitimate gaps, slope heterogeneity | `sim_scen_*.csv` (not yet committed) |

## Reproducing

```bash
git clone https://github.com/rareya/esg_bias.git
cd esg_bias
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run from the repository root, in order
python pipeline/step_0_compute_dii.py
python pipeline/step_1_4_baseline_cv.py
# ... and so on through step_5; step_6_* take arguments, see each script's docstring
```

All randomness is seeded (`SEED = 42`) and every step uses the same company-to-fold assignment. XGBoost results can still differ slightly in the third decimal across library versions and thread counts.

## Limitations

- **Unverified data.** See the caveat above. Any claim about real-world rating agencies needs a verified dataset such as MSCI, Sustainalytics or Refinitiv scores.
- **"Unexplained" is not "bias".** The Oaxaca unexplained component also absorbs any legitimate driver that is not among the covariates (for example disclosure quality or governance practices). Scenario C2 in step 6.3 tests this.
- **Geography is coarse.** Firms carry only a broad region label, so DII is region-level, and `Market_Type` is identical to the North/South split (a deterministic function of region). SHAP credit between `Region` and `Market_Type` is therefore interchangeable and should be read jointly.
- **DII is a proxy.** Regulatory Quality is not a direct measure of ESG disclosure infrastructure.

## License

MIT. See [LICENSE](LICENSE).
