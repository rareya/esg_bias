
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_PATH = "results/predictions/oof_predictions_baseline.csv"

OUTPUT_GROUP = "results/tables/step1_4_signed_error_by_group.csv"
OUTPUT_FOLD = "results/tables/step1_4_signed_error_by_fold.csv"
OUTPUT_COMPANY = "results/tables/step1_4_signed_error_by_company.csv"

REQUIRED_COLUMNS = [
    "CompanyID",
    "North",
    "ESG_Overall",
    "pred",
    "fold"
]

# --------------------------------------------------
# 1. LOAD AND VALIDATE DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df[REQUIRED_COLUMNS].isna().any().any():
    raise ValueError("Missing values found in required columns.")

if not set(df["North"].unique()).issubset({0, 1}):
    raise ValueError("North must contain only 0 and 1.")

# Every company should belong to exactly one fold.
company_fold_counts = df.groupby("CompanyID")["fold"].nunique()

if (company_fold_counts > 1).any():
    raise ValueError("Some companies appear in multiple folds.")

# --------------------------------------------------
# 2. CALCULATE SIGNED ERRORS
# --------------------------------------------------

# Positive = underprediction
# Negative = overprediction

df["signed_error"] = df["ESG_Overall"] - df["pred"]

df["error_direction"] = np.select(
    [
        df["signed_error"] > 0,
        df["signed_error"] < 0
    ],
    [
        "Underprediction",
        "Overprediction"
    ],
    default="Exact"
)

df["Group"] = df["North"].map({
    1: "North",
    0: "South"
})

# --------------------------------------------------
# 3. OVERALL NORTH VS SOUTH ANALYSIS
# --------------------------------------------------

group_results = (
    df.groupby("Group")
    .agg(
        observations=("signed_error", "size"),
        companies=("CompanyID", "nunique"),
        mean_signed_error=("signed_error", "mean"),
        median_signed_error=("signed_error", "median"),
        mean_absolute_error=("signed_error",
                             lambda x: x.abs().mean()),
        underprediction_pct=(
            "error_direction",
            lambda x: (x == "Underprediction").mean() * 100
        ),
        overprediction_pct=(
            "error_direction",
            lambda x: (x == "Overprediction").mean() * 100
        ),
        exact_pct=(
            "error_direction",
            lambda x: (x == "Exact").mean() * 100
        )
    )
    .reset_index()
)

print("\n========== OVERALL SIGNED ERROR ==========")
print(group_results.round(4).to_string(index=False))

# --------------------------------------------------
# 4. SIGNED ERROR FOR EACH FOLD
# --------------------------------------------------

fold_results = (
    df.groupby(["fold", "Group"])
    .agg(
        observations=("signed_error", "size"),
        companies=("CompanyID", "nunique"),
        mean_signed_error=("signed_error", "mean"),
        mean_absolute_error=(
            "signed_error",
            lambda x: x.abs().mean()
        ),
        underprediction_pct=(
            "error_direction",
            lambda x: (x == "Underprediction").mean() * 100
        ),
        overprediction_pct=(
            "error_direction",
            lambda x: (x == "Overprediction").mean() * 100
        )
    )
    .reset_index()
)

print("\n========== SIGNED ERROR BY FOLD ==========")
print(fold_results.round(4).to_string(index=False))

# --------------------------------------------------
# 5. COMPANY-LEVEL ERROR ANALYSIS
# --------------------------------------------------

# First average the 11 yearly errors for each company.
# This prevents individual yearly observations from
# being mistaken for independent companies.

company_results = (
    df.groupby(["CompanyID", "Group", "fold"])
    .agg(
        mean_signed_error=("signed_error", "mean"),
        mean_absolute_error=(
            "signed_error",
            lambda x: x.abs().mean()
        )
    )
    .reset_index()
)

company_group_results = (
    company_results.groupby("Group")
    .agg(
        companies=("CompanyID", "nunique"),
        mean_company_signed_error=(
            "mean_signed_error", "mean"
        ),
        median_company_signed_error=(
            "mean_signed_error", "median"
        ),
        companies_underpredict_pct=(
            "mean_signed_error",
            lambda x: (x > 0).mean() * 100
        ),
        companies_overpredict_pct=(
            "mean_signed_error",
            lambda x: (x < 0).mean() * 100
        )
    )
    .reset_index()
)

print("\n========== COMPANY-LEVEL RESULTS ==========")
print(company_group_results.round(4).to_string(index=False))

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

Path("results/tables").mkdir(parents=True, exist_ok=True)

group_results.to_csv(OUTPUT_GROUP, index=False)
fold_results.to_csv(OUTPUT_FOLD, index=False)
company_group_results.to_csv(OUTPUT_COMPANY, index=False)

print("\nSaved:")
print(OUTPUT_GROUP)
print(OUTPUT_FOLD)
print(OUTPUT_COMPANY)

print("\nAnalysis completed successfully.")


# ============================================================
# PART 2: COMPANY-LEVEL SIGNED ERROR ANALYSIS
# ============================================================

import os
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. LOAD OOF PREDICTIONS
# ------------------------------------------------------------

INPUT_PATH = "results/predictions/oof_predictions_baseline.csv"

OUTPUT_DIR = "results/tables"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

ID_COL = "CompanyID"
ACTUAL_COL = "ESG_Overall"
PRED_COL = "pred"

# ------------------------------------------------------------
# 2. VALIDATE DATA
# ------------------------------------------------------------

required_columns = [
    ID_COL,
    "Region",
    "North",
    ACTUAL_COL,
    PRED_COL
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[[ID_COL, ACTUAL_COL, PRED_COL]].isna().any().any():
    raise ValueError(
        "Missing CompanyID, actual scores, or predictions found."
    )

# Every company should have exactly 11 yearly predictions.
company_counts = df.groupby(ID_COL).size()

if len(company_counts) != 1000:
    raise ValueError(
        f"Expected 1000 companies, found {len(company_counts)}."
    )

if not (company_counts == 11).all():
    raise ValueError(
        "Not every company has exactly 11 observations."
    )

# ------------------------------------------------------------
# 3. CALCULATE SIGNED ERROR FOR EACH COMPANY-YEAR
# ------------------------------------------------------------

df["signed_error"] = df[ACTUAL_COL] - df[PRED_COL]

# Positive = underprediction
# Negative = overprediction

# ------------------------------------------------------------
# 4. CALCULATE COMPANY-LEVEL AVERAGE SIGNED ERROR
# ------------------------------------------------------------

company_results = (
    df.groupby(ID_COL)
    .agg(
        Region=("Region", "first"),
        North=("North", "first"),
        observations=("signed_error", "count"),
        mean_signed_error=("signed_error", "mean")
    )
    .reset_index()
)

# Verify exactly 1000 company-level records.
assert len(company_results) == 1000

# ------------------------------------------------------------
# 5. RANK COMPANIES
# ------------------------------------------------------------

# Highest positive errors = strongest average underprediction
top10_underpredicted = (
    company_results
    .sort_values(
        "mean_signed_error",
        ascending=False
    )
    .head(10)
)

# Lowest negative errors = strongest average overprediction
top10_overpredicted = (
    company_results
    .sort_values(
        "mean_signed_error",
        ascending=True
    )
    .head(10)
)

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------

company_results.to_csv(
    f"{OUTPUT_DIR}/step1_4_company_signed_errors.csv",
    index=False
)

top10_underpredicted.to_csv(
    f"{OUTPUT_DIR}/step1_4_top10_underpredicted_companies.csv",
    index=False
)

top10_overpredicted.to_csv(
    f"{OUTPUT_DIR}/step1_4_top10_overpredicted_companies.csv",
    index=False
)

# ------------------------------------------------------------
# 7. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("PART 2: COMPANY-LEVEL SIGNED ERROR ANALYSIS")
print("=" * 65)

print("\nTotal companies:", len(company_results))
print("Observations per company:", company_counts.min(),
      "-", company_counts.max())

print("\nTOP 10 UNDERPREDICTED COMPANIES")
print("(Highest positive mean signed error)")
print(
    top10_underpredicted.to_string(index=False)
)

print("\nTOP 10 OVERPREDICTED COMPANIES")
print("(Lowest negative mean signed error)")
print(
    top10_overpredicted.to_string(index=False)
)

print("\nOverall company-level signed error statistics:")
print(
    company_results["mean_signed_error"].describe()
)

print("\nFiles saved:")
print(
    f"{OUTPUT_DIR}/step1_4_company_signed_errors.csv"
)
print(
    f"{OUTPUT_DIR}/step1_4_top10_underpredicted_companies.csv"
)
print(
    f"{OUTPUT_DIR}/step1_4_top10_overpredicted_companies.csv"
)

print("\nPart 2 completed successfully.")




# ============================================================
# PART 3: REGIONAL COMPANY-LEVEL SIGNED ERROR ANALYSIS
# ============================================================

# Uses company_results generated in Part 2.

# ------------------------------------------------------------
# 1. CLASSIFY EACH COMPANY'S AVERAGE SIGNED ERROR
# ------------------------------------------------------------

company_results["error_direction"] = np.select(
    [
        company_results["mean_signed_error"] > 0,
        company_results["mean_signed_error"] < 0
    ],
    [
        "Underpredicted",
        "Overpredicted"
    ],
    default="Exact"
)

# ------------------------------------------------------------
# 2. CALCULATE REGIONAL STATISTICS
# ------------------------------------------------------------

regional_results = (
    company_results
    .groupby("Region")
    .agg(
        number_of_companies=("CompanyID", "nunique"),
        mean_signed_error=("mean_signed_error", "mean"),
        median_signed_error=("mean_signed_error", "median"),
        std_signed_error=("mean_signed_error", "std"),
        underpredicted_companies=(
            "error_direction",
            lambda x: (x == "Underpredicted").sum()
        ),
        overpredicted_companies=(
            "error_direction",
            lambda x: (x == "Overpredicted").sum()
        ),
        exact_companies=(
            "error_direction",
            lambda x: (x == "Exact").sum()
        )
    )
    .reset_index()
)

# ------------------------------------------------------------
# 3. CALCULATE COMPANY-LEVEL PERCENTAGES
# ------------------------------------------------------------

regional_results["underprediction_pct"] = (
    regional_results["underpredicted_companies"]
    / regional_results["number_of_companies"]
    * 100
)

regional_results["overprediction_pct"] = (
    regional_results["overpredicted_companies"]
    / regional_results["number_of_companies"]
    * 100
)

regional_results["exact_pct"] = (
    regional_results["exact_companies"]
    / regional_results["number_of_companies"]
    * 100
)

# ------------------------------------------------------------
# 4. SORT REGIONS
# ------------------------------------------------------------

regional_results = regional_results.sort_values(
    "mean_signed_error",
    ascending=False
)

# ------------------------------------------------------------
# 5. SAVE RESULTS
# ------------------------------------------------------------

OUTPUT_PATH = (
    "results/tables/"
    "step1_4_regional_company_signed_errors.csv"
)

regional_results.to_csv(
    OUTPUT_PATH,
    index=False
)

# ------------------------------------------------------------
# 6. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PART 3: REGIONAL COMPANY-LEVEL SIGNED ERROR ANALYSIS")
print("=" * 70)

display_columns = [
    "Region",
    "number_of_companies",
    "mean_signed_error",
    "median_signed_error",
    "std_signed_error",
    "underprediction_pct",
    "overprediction_pct"
]

print(
    regional_results[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nRegional company counts:")
print(
    regional_results[
        ["Region", "number_of_companies"]
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT_PATH)

print("\nPart 3 completed successfully.")
