
import pandas as pd
import numpy as np

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from xgboost import XGBRegressor


SEED = 42
DATA_PATH = "data/processed/cleaned_esg.csv"

df = pd.read_csv(DATA_PATH)

ID_COL = "CompanyID"
TARGET = "ESG_Overall"

north = ["Europe", "North America", "Oceania"]
df["North"] = df["Region"].isin(north).astype(int)

NUM = [
    "Year", "Revenue", "ProfitMargin", "MarketCap",
    "GrowthRate", "CarbonEmissions", "WaterUsage",
    "EnergyConsumption"
]

CAT = ["Industry", "Region", "Market_Type"]

# ------------------------------------------------------------
# Validate missingness
# ------------------------------------------------------------

required = NUM + CAT + [ID_COL, TARGET]

if df[required].drop(columns=["GrowthRate"]).isna().any().any():
    raise ValueError(
        "Unexpected missing values outside GrowthRate."
    )

print(
    "Missing GrowthRate observations:",
    int(df["GrowthRate"].isna().sum())
)

# ------------------------------------------------------------
# Prepare features
# Preserve GrowthRate NaNs for native XGBoost handling.
# ------------------------------------------------------------

X = pd.get_dummies(
    df[NUM + CAT],
    columns=CAT,
    drop_first=False
)

y = df[TARGET].to_numpy()
groups = df[ID_COL].to_numpy()
is_north = df["North"].to_numpy()

# ------------------------------------------------------------
# Reproducible company-level five-fold assignment
# ------------------------------------------------------------

rng = np.random.default_rng(SEED)

companies = np.array(sorted(df[ID_COL].unique()))
rng.shuffle(companies)

fold_of = {
    company: i % 5
    for i, company in enumerate(companies)
}

fold_id = np.array([
    fold_of[company] for company in groups
])

# Validate that each company belongs to exactly one fold.
company_fold_counts = (
    pd.DataFrame({
        "CompanyID": groups,
        "fold": fold_id
    })
    .groupby("CompanyID")["fold"]
    .nunique()
)

if not (company_fold_counts == 1).all():
    raise ValueError(
        "A company has been assigned to multiple folds."
    )

# ------------------------------------------------------------
# Model configuration
# ------------------------------------------------------------

PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED,
    n_jobs=-1
)

# ------------------------------------------------------------
# Cross-validation
# ------------------------------------------------------------

rows = []
oof_pred = np.zeros(len(df))

for k in range(5):

    tr = np.where(fold_id != k)[0]
    te = np.where(fold_id == k)[0]

    X_train = X.iloc[tr].copy()
    X_test = X.iloc[te].copy()

    # Verify company-level separation.
    train_companies = set(groups[tr])
    test_companies = set(groups[te])

    overlap = train_companies.intersection(test_companies)

    if overlap:
        raise ValueError(
            f"Company leakage detected in fold {k}: {len(overlap)}"
        )

    # Confirm that original GrowthRate NaNs are preserved.
    if (
        X_train["GrowthRate"].isna().sum()
        != df.iloc[tr]["GrowthRate"].isna().sum()
    ):
        raise ValueError(
            f"Training GrowthRate missingness mismatch in fold {k}"
        )

    if (
        X_test["GrowthRate"].isna().sum()
        != df.iloc[te]["GrowthRate"].isna().sum()
    ):
        raise ValueError(
            f"Test GrowthRate missingness mismatch in fold {k}"
        )

    model = XGBRegressor(**PARAMS)

    # XGBoost handles missing numerical values natively.
    model.fit(X_train, y[tr])

    pred = model.predict(X_test)
    oof_pred[te] = pred

    err = np.abs(y[te] - pred)
    n = is_north[te] == 1

    rows.append({
        "fold": k,
        "n_companies": len(np.unique(groups[te])),
        "R2": r2_score(y[te], pred),
        "MAE": mean_absolute_error(y[te], pred),
        "RMSE": np.sqrt(mean_squared_error(y[te], pred)),
        "MAE_North": err[n].mean(),
        "MAE_South": err[~n].mean(),
        "Gap_S_minus_N": err[~n].mean() - err[n].mean()
    })

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

res = pd.DataFrame(rows)

pd.set_option("display.width", 200)

print("\nFold results:")
print(res.round(4).to_string(index=False))

print("\n=== Mean ± Std over 5 folds ===")

for col in [
    "R2", "MAE", "RMSE",
    "MAE_North", "MAE_South", "Gap_S_minus_N"
]:
    print(
        f"{col:14s}: "
        f"{res[col].mean():.4f} ± {res[col].std(ddof=1):.4f}"
    )

print(
    "\nFolds where South error > North error:",
    int((res["Gap_S_minus_N"] > 0).sum()),
    "/ 5"
)

# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

res.to_csv(
    "results/tables/cv_results_baseline.csv",
    index=False
)

df_oof = df[
    [ID_COL, "Region", "North", TARGET]
].copy()

df_oof["pred"] = oof_pred
df_oof["fold"] = fold_id

df_oof.to_csv(
    "results/predictions/oof_predictions_baseline.csv",
    index=False
)

print("\nSaved baseline CV results and OOF predictions.")
