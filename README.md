# Auditing Geographic Bias in AI-Driven ESG Scoring

**Do machine-learning ESG scoring models treat Global South firms differently from Global North firms, and if so, can the gap be measured and corrected?**

This repository contains the full, reproducible pipeline for a study that combines out-of-sample machine learning (XGBoost with nested tuning), econometric gap decomposition (Blinder–Oaxaca), SHAP explainability, and controlled-bias simulations to audit North–South disparities in ESG scores. It also evaluates a proposed correction, *Disclosure-Adjusted ESG Scoring* (DAES).

*Aarya Patankar*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)

---

## The problem

ESG scores now steer how capital is allocated: investors, lenders and regulators use them to judge corporate sustainability. The rating frameworks behind these scores were largely built by Western agencies and calibrated on Global North firms. Machine-learning models trained on such scores can learn and reproduce any regional disadvantage built into them. If that happens, firms in Africa, Asia, Latin America and the Middle East could receive systematically lower ratings than comparable firms elsewhere, and so face higher costs of capital, for reasons unrelated to their actual environmental or social performance.

This project builds an audit to detect, measure and explain such geographic disparities, and tests whether they can be corrected.

## Research questions

1. Is there a North–South gap in ESG scores, and is it explained by observable firm fundamentals (size, profitability, emissions, resource intensity, industry)?
2. Does a predictive ESG model make systematically larger or more biased errors for Global South firms?
3. How much of the model's predictive power comes from geography rather than firm characteristics?
4. Can each bias measure (Oaxaca unexplained gap, SHAP geography attribution, error gaps) recover a bias of *known* size? And can a correction such as DAES remove it?

## Approach

- **Out-of-sample prediction:** XGBoost with nested hyper-parameter tuning, benchmarked against Ridge, Random Forest and MLP, using 5-fold cross-validation split by company.
- **Gap decomposition:** Blinder–Oaxaca decomposition of the North–South gap into a part explained by firm fundamentals and an unexplained part, overall and for each E/S/G pillar.
- **Explainability:** out-of-fold TreeSHAP, grouped by feature family, plus ablations that remove geographic features.
- **Uncertainty:** company-level bootstrap confidence intervals and paired comparisons.
- **Controlled-bias simulations:** a bias of known size is planted in simulated scores to test whether each measure recovers it.
- **Correction:** Disclosure-Adjusted ESG Scoring (DAES), which rescales targets using a region-level Disclosure Infrastructure Index (DII) built from World Bank Regulatory Quality data.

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

## License

MIT. See [LICENSE](LICENSE).
