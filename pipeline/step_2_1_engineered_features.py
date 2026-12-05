"""
Step 2.1 - Intensity-feature ablation (with the all-four set)

Same five-fold, company-level evaluation as step 1.4 (same seed, same
company-to-fold assignment, same XGBoost parameters). Five
configurations are compared:

    A_baseline          base features only
    B_carbon_revenue    base + Carbon_per_Rev
    C_water_revenue     base + Water_per_Rev
    D_carbon_energy     base + Carbon_per_Energy
    E_all_four          base + all four intensity features
                        (Carbon_per_Rev, Water_per_Rev, Carbon_per_Energy,
                         Energy_per_Rev) - the set used by steps 2.2 onward

Note: differences among B, C and E are small relative to fold-to-fold
noise; compare them with the paired-fold table, not by eye.

Run from the repository root:
    python pipeline/step_2_1_feature_ablation.py
"""

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from xgboost import XGBRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
N_FOLDS = 5

DATA_PATH = "data/processed/cleaned_esg.csv"

OUTPUT_DIR = "results/tables"
PREDICTION_DIR = "results/predictions"

# Output prefix differs from the earlier 10-set ablation so nothing is overwritten.
PREFIX = "step2_1_feature_ablation"

ID_COL = "CompanyID"
TARGET = "ESG_Overall"

NORTH_REGIONS = ["Europe", "North America", "Oceania"]

NUM = [
    "Year",
    "Revenue",
    "ProfitMargin",
    "MarketCap",
    "GrowthRate",
    "CarbonEmissions",
    "WaterUsage",
    "EnergyConsumption"
]

CAT = [
    "Industry",
    "Region",
    "Market_Type"
]

PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED,
    n_jobs=-1
)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

required_cols = [ID_COL, TARGET] + NUM + CAT

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(f"Missing columns: {missing_cols}")

if df[ID_COL].isna().any():
    raise ValueError("CompanyID contains missing values.")

if df[TARGET].isna().any():
    raise ValueError("Target contains missing values.")

if df[required_cols].duplicated().all():
    raise ValueError("Unexpected duplicate dataset records.")

df["North"] = df["Region"].isin(NORTH_REGIONS).astype(int)

df["Group"] = np.where(
    df["North"] == 1,
    "North",
    "South"
)

if df["Group"].nunique() != 2:
    raise ValueError("Expected both North and South observations.")

print("Dataset shape:", df.shape)
print("Companies:", df[ID_COL].nunique())
print("Observations:", len(df))
print("Missing GrowthRate:", df["GrowthRate"].isna().sum())

print("\nGeographic observation counts:")
print(df["Group"].value_counts())


# ============================================================
# 3. ENGINEER INTENSITY FEATURES (four)
# ============================================================

# Ratios use company-year financial/environmental features.
# No ESG pillar scores or target-derived features are used.

def safe_ratio(numerator, denominator):

    valid_denominator = denominator.where(denominator > 0)

    ratio = numerator / valid_denominator

    # XGBoost can handle NaN, but not infinite values.
    ratio = ratio.replace([np.inf, -np.inf], np.nan)

    return ratio


df["Carbon_per_Rev"] = safe_ratio(
    df["CarbonEmissions"],
    df["Revenue"]
)

df["Water_per_Rev"] = safe_ratio(
    df["WaterUsage"],
    df["Revenue"]
)

df["Carbon_per_Energy"] = safe_ratio(
    df["CarbonEmissions"],
    df["EnergyConsumption"]
)

df["Energy_per_Rev"] = safe_ratio(
    df["EnergyConsumption"],
    df["Revenue"]
)

INTENSITY_FEATURES = [
    "Carbon_per_Rev",
    "Water_per_Rev",
    "Carbon_per_Energy",
    "Energy_per_Rev"
]


# ============================================================
# 4. INTENSITY FEATURE DIAGNOSTICS
# ============================================================

diagnostic_rows = []

denominator_map = {
    "Carbon_per_Rev": "Revenue",
    "Water_per_Rev": "Revenue",
    "Carbon_per_Energy": "EnergyConsumption",
    "Energy_per_Rev": "Revenue"
}

for feature in INTENSITY_FEATURES:

    denominator = denominator_map[feature]
    values = df[feature].dropna()

    diagnostic_rows.append({
        "feature": feature,
        "denominator": denominator,

        "denominator_nonpositive_count": int(
            (df[denominator] <= 0).sum()
        ),

        "missing_count": int(df[feature].isna().sum()),

        "missing_percentage": (
            df[feature].isna().mean() * 100
        ),

        "valid_count": len(values),

        "mean": values.mean() if len(values) else np.nan,
        "median": values.median() if len(values) else np.nan,
        "std": values.std() if len(values) else np.nan,

        "p95": values.quantile(0.95) if len(values) else np.nan,
        "p99": values.quantile(0.99) if len(values) else np.nan,
        "maximum": values.max() if len(values) else np.nan
    })

diagnostics = pd.DataFrame(diagnostic_rows)

print("\n========== INTENSITY DIAGNOSTICS ==========")
print(diagnostics.round(4).to_string(index=False))

print("\n========== INTENSITY CORRELATIONS ==========")
print(
    df[INTENSITY_FEATURES]
    .corr()
    .round(4)
    .to_string()
)


# ============================================================
# 5. DEFINE THE FIVE FEATURE CONFIGURATIONS
# ============================================================

C = "Carbon_per_Rev"
W = "Water_per_Rev"
CE = "Carbon_per_Energy"
ER = "Energy_per_Rev"

FEATSETS = {
    "A_baseline": NUM,

    "B_carbon_revenue": NUM + [C],
    "C_water_revenue": NUM + [W],
    "D_carbon_energy": NUM + [CE],

    "E_all_four": NUM + [C, W, CE, ER]
}

assert len(FEATSETS) == 5
assert set(FEATSETS["E_all_four"]) - set(NUM) == set(INTENSITY_FEATURES)

print("\n========== FEATURE CONFIGURATIONS ==========")

for name, features in FEATSETS.items():
    added = [f for f in features if f not in NUM]
    print(f"{name}: {added if added else 'Baseline only'}")


# ============================================================
# 6. RECREATE STEP 1.4 COMPANY-LEVEL FOLDS
# ============================================================

y = df[TARGET].to_numpy()
groups = df[ID_COL].to_numpy()
is_north = df["North"].to_numpy()

rng = np.random.default_rng(SEED)

companies = np.array(sorted(df[ID_COL].unique()))
rng.shuffle(companies)

fold_of = {
    company: i % N_FOLDS
    for i, company in enumerate(companies)
}

fold_id = np.array([
    fold_of[company]
    for company in groups
])

fold_check = pd.DataFrame({
    "CompanyID": groups,
    "fold": fold_id
})

if fold_check.groupby("CompanyID")["fold"].nunique().max() != 1:
    raise ValueError("Company leakage detected.")

print("\nCompany-level fold assignment verified.")

print(
    "Companies per fold:",
    pd.Series(fold_of.values()).value_counts().sort_index().to_dict()
)


# ============================================================
# 7. PREPARE CATEGORICAL ENCODING
# ============================================================

# Same one-hot encoded categorical columns for every experiment.
# This is a fixed representation of the known dataset categories.

all_fold_rows = []
all_group_rows = []
all_prediction_rows = []


# ============================================================
# 8. TRAIN AND EVALUATE EACH CONFIGURATION
# ============================================================

for name, features in FEATSETS.items():

    print(f"\nRunning: {name}")

    X = pd.get_dummies(
        df[features + CAT],
        columns=CAT,
        drop_first=False,
        dtype=int
    )

    for fold in range(N_FOLDS):

        train_idx = np.where(fold_id != fold)[0]
        test_idx = np.where(fold_id == fold)[0]

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        model = XGBRegressor(**PARAMS)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        errors = np.abs(y_test - predictions)
        signed_errors = predictions - y_test

        north_mask = is_north[test_idx] == 1
        south_mask = ~north_mask

        if not north_mask.any() or not south_mask.any():
            raise ValueError(
                f"Fold {fold} does not contain both geographic groups."
            )

        actual_north = y_test[north_mask].mean()
        actual_south = y_test[south_mask].mean()

        predicted_north = predictions[north_mask].mean()
        predicted_south = predictions[south_mask].mean()

        north_mae = errors[north_mask].mean()
        south_mae = errors[south_mask].mean()

        north_bias = signed_errors[north_mask].mean()
        south_bias = signed_errors[south_mask].mean()

        # ----------------------------------------------------
        # Fold-level overall results
        # ----------------------------------------------------

        all_fold_rows.append({

            "set": name,
            "fold": fold,

            "n_train_companies": df.iloc[train_idx][ID_COL].nunique(),
            "n_test_companies": df.iloc[test_idx][ID_COL].nunique(),

            "R2": r2_score(y_test, predictions),
            "MAE": mean_absolute_error(y_test, predictions),

            "RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),

            "Actual_North_Mean": actual_north,
            "Actual_South_Mean": actual_south,

            "Actual_South_Minus_North": (
                actual_south - actual_north
            ),

            "Predicted_North_Mean": predicted_north,
            "Predicted_South_Mean": predicted_south,

            "Predicted_South_Minus_North": (
                predicted_south - predicted_north
            ),

            "MAE_North": north_mae,
            "MAE_South": south_mae,

            "MAE_Gap_South_Minus_North": (
                south_mae - north_mae
            ),

            "Bias_North": north_bias,
            "Bias_South": south_bias
        })

        # ----------------------------------------------------
        # Fold-level geographic group results
        # ----------------------------------------------------

        for group_name, mask in [
            ("North", north_mask),
            ("South", south_mask)
        ]:

            group_rows = {
                "set": name,
                "fold": fold,
                "group": group_name,

                "n_observations": int(mask.sum()),

                "Actual_Mean": y_test[mask].mean(),
                "Predicted_Mean": predictions[mask].mean(),

                "MAE": errors[mask].mean(),

                "RMSE": np.sqrt(
                    mean_squared_error(
                        y_test[mask],
                        predictions[mask]
                    )
                ),

                "Mean_Signed_Error": signed_errors[mask].mean()
            }

            all_group_rows.append(group_rows)

        # ----------------------------------------------------
        # Out-of-fold predictions
        # ----------------------------------------------------

        for j, idx in enumerate(test_idx):

            all_prediction_rows.append({

                "set": name,

                "CompanyID": groups[idx],
                "Year": df.iloc[idx]["Year"],

                "fold": fold,
                "Group": df.iloc[idx]["Group"],

                "Actual_ESG": y[idx],
                "Predicted_ESG": predictions[j],

                "Absolute_Error": errors[j],
                "Signed_Error": signed_errors[j]
            })


# ============================================================
# 9. BUILD RESULTS DATAFRAMES
# ============================================================

fold_results = pd.DataFrame(all_fold_rows)
group_results = pd.DataFrame(all_group_rows)
oof = pd.DataFrame(all_prediction_rows)


# ============================================================
# 10. FOLD-AVERAGE SUMMARY
# ============================================================

fold_summary = fold_results.groupby("set").agg(

    R2_mean=("R2", "mean"),
    R2_sd=("R2", "std"),

    MAE_mean=("MAE", "mean"),
    MAE_sd=("MAE", "std"),

    RMSE_mean=("RMSE", "mean"),
    RMSE_sd=("RMSE", "std"),

    Actual_Score_Gap=("Actual_South_Minus_North", "mean"),

    Predicted_Score_Gap=(
        "Predicted_South_Minus_North", "mean"
    ),

    MAE_North=("MAE_North", "mean"),
    MAE_South=("MAE_South", "mean"),

    MAE_Gap=("MAE_Gap_South_Minus_North", "mean"),

    Bias_North=("Bias_North", "mean"),
    Bias_South=("Bias_South", "mean")

).round(4)

print("\n========== FOLD-AVERAGE SUMMARY ==========")
print(fold_summary.to_string())


# ============================================================
# 11. POOLED OUT-OF-FOLD METRICS
# ============================================================

pooled_rows = []

for name in FEATSETS:

    pred = oof[oof["set"] == name].copy()

    actual = pred["Actual_ESG"].to_numpy()
    predicted = pred["Predicted_ESG"].to_numpy()

    absolute_error = pred["Absolute_Error"].to_numpy()
    signed_error = pred["Signed_Error"].to_numpy()

    north = pred["Group"].to_numpy() == "North"
    south = ~north

    actual_north = actual[north].mean()
    actual_south = actual[south].mean()

    predicted_north = predicted[north].mean()
    predicted_south = predicted[south].mean()

    mae_north = absolute_error[north].mean()
    mae_south = absolute_error[south].mean()

    pooled_rows.append({

        "set": name,
        "n_observations": len(pred),

        "R2": r2_score(actual, predicted),
        "MAE": mean_absolute_error(actual, predicted),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "Actual_North_Mean": actual_north,
        "Actual_South_Mean": actual_south,

        "Actual_South_Minus_North": (
            actual_south - actual_north
        ),

        "Predicted_North_Mean": predicted_north,
        "Predicted_South_Mean": predicted_south,

        "Predicted_South_Minus_North": (
            predicted_south - predicted_north
        ),

        "MAE_North": mae_north,
        "MAE_South": mae_south,

        "MAE_Gap_South_Minus_North": (
            mae_south - mae_north
        ),

        "Bias_North": signed_error[north].mean(),
        "Bias_South": signed_error[south].mean()
    })

pooled_results = pd.DataFrame(pooled_rows)

print("\n========== POOLED OOF RESULTS ==========")
print(pooled_results.round(4).to_string(index=False))


# ============================================================
# 12. PAIRED FOLD COMPARISON AGAINST BASELINE
# ============================================================

baseline = (
    fold_results[fold_results["set"] == "A_baseline"]
    .set_index("fold")
)

comparison_metrics = [
    "R2",
    "MAE",
    "RMSE",
    "Predicted_South_Minus_North",
    "MAE_Gap_South_Minus_North"
]

comparison_rows = []

for name in FEATSETS:

    if name == "A_baseline":
        continue

    candidate = (
        fold_results[fold_results["set"] == name]
        .set_index("fold")
    )

    for metric in comparison_metrics:

        differences = candidate[metric] - baseline[metric]

        comparison_rows.append({

            "set": name,
            "metric": metric,

            "mean_difference": differences.mean(),

            "folds_improved": (
                int((differences > 0).sum())
                if metric in ["R2"]
                else int((differences < 0).sum())
                if metric in ["MAE", "RMSE"]
                else np.nan
            ),

            "fold_differences": str(
                differences.round(4).tolist()
            )
        })

comparison_results = pd.DataFrame(comparison_rows)

print("\n========== PAIRED FOLD COMPARISONS ==========")
print(comparison_results.to_string(index=False))


# ============================================================
# 13. SAVE RESULTS
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PREDICTION_DIR, exist_ok=True)

fold_results.to_csv(
    f"{OUTPUT_DIR}/{PREFIX}_fold_results.csv",
    index=False
)

pooled_results.to_csv(
    f"{OUTPUT_DIR}/{PREFIX}_pooled_results.csv",
    index=False
)

group_results.to_csv(
    f"{OUTPUT_DIR}/{PREFIX}_group_results.csv",
    index=False
)

oof.to_csv(
    f"{PREDICTION_DIR}/{PREFIX}_predictions.csv",
    index=False
)

diagnostics.to_csv(
    f"{OUTPUT_DIR}/{PREFIX}_intensity_diagnostics.csv",
    index=False
)

comparison_results.to_csv(
    f"{OUTPUT_DIR}/{PREFIX}_comparisons.csv",
    index=False
)

print("\nAll experiment outputs saved separately.")