# Legacy pipeline (v1) — superseded

This folder keeps the first version of the analysis for transparency. **Its results should not be cited.** The current analysis is in [`../pipeline/`](../pipeline/).

## Why v1 was replaced

| Issue in v1 | Fix in the current pipeline |
|---|---|
| **Target leakage.** The first models used the E, S and G pillar scores as features to predict `ESG_Overall`, which is their mean. That is why `results/model_comparison.csv` and `research_report_v1.md` report R² ≈ 0.998. | Pillar scores are never used as features. |
| **Row-level random splits.** Each company appears 11 times (2015–2025), so the same company ended up in both train and test. | 5-fold CV split by company (200 companies per fold, same folds in every step). |
| **No uncertainty.** Point estimates only. | Company-level (cluster) bootstrap confidence intervals and paired comparisons. |
| **Hard-coded DII values** in the first version of `daes.py`. | DII computed from World Bank Regulatory Quality data (`pipeline/step_0_compute_dii.py`). |
| **DAES judged by how much it shrinks the gap**, which any upward shift of Global South targets will do. | DAES tested against a known ground truth in controlled simulations (`pipeline/step_4_5_daes_simulation.py`). |

## Contents

- `scripts/`: the v1 scripts (`ablation_shap.py`, `daes.py`, `daes_alpha_sweep.py`, `multimodal_eval.py`, `oaxaca_decomposition.py`, `stat_analysis.py`). Run them from the repository root.
- `data/cleaned_esg_imputed.csv`: the v1 cleaned file, where `GrowthRate` was imputed. The current pipeline uses `data/processed/cleaned_esg.csv`, which keeps first-year `GrowthRate` missing.
- `results/`, `figures/`: v1 outputs.
- `research_report_v1.md`: v1 write-up. Its image links point to a local Windows path and will not render on GitHub.
