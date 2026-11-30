"""
Real-data validation: is there a North-South gap in real ESG ratings?

Only the OVERALL ESG score is publicly available per company (pillar E/S/G
scores are not), so every test here uses the overall score.

Input : the filled sample sheet (.xlsx with a "Sample" sheet, or .csv).
        Scores can be numbers (0-100) or LSEG letter grades (D- ... A+).
Output: validation/output/real_validation_report.md and CSV tables.

Tests
  1. Raw North - South gap: bootstrap 95% CI, Welch t-test, permutation test.
  2. Gap within industries (the sample is matched 6 + 6 per industry).
  3. Gap controlling for size, profitability and industry (OLS, HC3 SEs).
  4. Blinder-Oaxaca twofold decomposition (pooled coefficients), bootstrap CIs.
  5. Disclosure test (DAES mechanism), only if Data_Availability is filled.

Run from the repository root:
  python validation/real_sample_analysis.py data/processed/real_esg_sample.xlsx
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
SEED, B = 42, 2000
rng = np.random.default_rng(SEED)
out = Path("validation/output")
out.mkdir(parents=True, exist_ok=True)

SCORE_CANDIDATES = ["SP_ESG_Overall", "ESG_Overall", "ESG_Score", "LSEG_ESG_Overall", "Overall"]
GRADES = ["D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
GRADE_TO_SCORE = {g: (i + 0.5) / 12 * 100 for i, g in enumerate(GRADES)}   # LSEG band midpoints
AVAIL_MAP = {"low": 1, "medium": 2, "high": 3, "very high": 4}


def md_table(df, digits=3):
    """Markdown table without the optional 'tabulate' dependency."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def parse_score(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().upper().replace("–", "-").replace("−", "-")
    if s in GRADE_TO_SCORE:
        return GRADE_TO_SCORE[s]
    try:
        x = float(s.replace(",", ""))
        return x if 0 <= x <= 100 else np.nan
    except ValueError:
        return np.nan


def to_num(series):
    return pd.to_numeric(series.astype(str).str.replace(",", "").str.strip(), errors="coerce")


# ------------------------------------------------------------------ load
path = Path(sys.argv[1] if len(sys.argv) > 1 else "validation/real_esg_sample.xlsx")
raw = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path, sheet_name="Sample")
raw.columns = [str(c).strip() for c in raw.columns]
raw = raw[raw.get("ID", pd.Series("", index=raw.index)).astype(str).str.strip() != "EX"]
raw = raw[raw.get("Company", pd.Series("x", index=raw.index)).notna()].copy()

score_col = next((c for c in SCORE_CANDIDATES if c in raw.columns), None)
if score_col is None:
    sys.exit(f"No overall-score column found. Expected one of {SCORE_CANDIDATES}. Columns: {list(raw.columns)}")

raw["score"] = raw[score_col].map(parse_score)
raw["group"] = raw["Group"].astype(str).str.strip().str.lower().map({"north": "North", "south": "South"})
raw["Industry"] = raw["Industry"].astype(str).str.strip()

diag = {
    "rows in sheet": len(raw),
    "missing or unreadable score": int(raw["score"].isna().sum()),
    "Group not 'North'/'South'": int(raw["group"].isna().sum()),
}
d = raw.dropna(subset=["score", "group"]).copy()
d["north"] = (d["group"] == "North").astype(int)
for c in ["Revenue_USD_bn", "MarketCap_USD_bn", "NetIncome_USD_bn"]:
    d[c] = to_num(d[c]) if c in d else np.nan
d["log_rev"] = np.log(d["Revenue_USD_bn"].where(d["Revenue_USD_bn"] > 0))
d["log_mcap"] = np.log(d["MarketCap_USD_bn"].where(d["MarketCap_USD_bn"] > 0))
d["margin"] = d["NetIncome_USD_bn"] / d["Revenue_USD_bn"]
d["avail"] = (d["Data_Availability"].astype(str).str.strip().str.lower().map(AVAIL_MAP)
              if "Data_Availability" in d else np.nan)

nN, nS = int(d.north.sum()), int((1 - d.north).sum())
letter_share = raw[score_col].astype(str).str.strip().str.upper().isin(GRADES).mean()

report = ["# Real-data validation report (overall ESG score)\n",
          f"Source file: `{path.name}` · score column: `{score_col}`"
          + (" (letter grades converted to band midpoints)" if letter_share > 0.5 else ""), "",
          "**Rows used:** " + f"{len(d)} (North {nN}, South {nS})", "",
          "Rows dropped: " + "; ".join(f"{k}: {v}" for k, v in diag.items() if k != "rows in sheet"), ""]
print("\n".join(report))

if nN < 2 or nS < 2:
    sys.exit("Not enough usable rows in one group (need at least 2 each). "
             "Check the score column has numbers or letter grades, and Group says North/South.")
if nN < 15 or nS < 15:
    report.append(f"> **Caution:** small sample (North {nN}, South {nS}). Treat results as indicative.\n")

yN, yS = d.loc[d.north == 1, "score"].to_numpy(), d.loc[d.north == 0, "score"].to_numpy()

# ------------------------------------------------------------------ 1. raw gap
gap = yN.mean() - yS.mean()
boot = np.array([rng.choice(yN, len(yN)).mean() - rng.choice(yS, len(yS)).mean() for _ in range(B)])
t_p = stats.ttest_ind(yN, yS, equal_var=False).pvalue
pooled, n1 = np.concatenate([yN, yS]), len(yN)
perm = np.array([(lambda p: p[:n1].mean() - p[n1:].mean())(rng.permutation(pooled)) for _ in range(B)])
perm_p = (np.abs(perm) >= abs(gap)).mean()
cohen_d = gap / np.sqrt(((len(yN) - 1) * yN.var(ddof=1) + (len(yS) - 1) * yS.var(ddof=1)) / (len(pooled) - 2))
g1 = pd.DataFrame([dict(north_mean=yN.mean(), south_mean=yS.mean(), gap=gap,
                        ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                        welch_p=t_p, permutation_p=perm_p, cohens_d=cohen_d, n_north=nN, n_south=nS)])
g1.to_csv(out / "real_gap.csv", index=False)
report += ["## 1. North − South gap in the overall ESG score\n", md_table(g1), "",
           "Synthetic study for comparison: gap 16.1 points (95% CI 14.4–17.8).\n"]

# ------------------------------------------------------------------ 2. within industry
ind = (d.groupby(["Industry", "group"])["score"].mean().unstack())
ind = ind.dropna(subset=[c for c in ["North", "South"] if c in ind.columns])
if {"North", "South"} <= set(ind.columns) and len(ind):
    counts = d.groupby(["Industry", "group"]).size().unstack().reindex(ind.index)
    ind["gap"] = ind["North"] - ind["South"]
    ind["n_north"], ind["n_south"] = counts["North"].astype(int), counts["South"].astype(int)
    ind = ind.reset_index().sort_values("gap", ascending=False)
    ind.to_csv(out / "real_gap_by_industry.csv", index=False)
    pos = int((ind["gap"] > 0).sum())
    sign_p = stats.binomtest(pos, len(ind), 0.5).pvalue
    report += ["## 2. Gap within each industry\n", md_table(ind, 2), "",
               f"North scores higher in **{pos} of {len(ind)}** industries (sign test p = {sign_p:.3f}).\n"]

# ------------------------------------------------------------------ 3. controlled gap
ctrl = d.dropna(subset=["log_rev", "log_mcap", "margin"])
specs = [("raw", "north", d),
         ("+ industry", "north + C(Industry)", d),
         ("+ size, margin, industry", "north + log_rev + log_mcap + margin + C(Industry)", ctrl)]
reg_rows = []
for label, rhs, data in specs:
    if len(data) < 20 or data["north"].nunique() < 2:
        continue
    m = smf.ols(f"score ~ {rhs}", data=data).fit(cov_type="HC3")
    lo, hi = m.conf_int().loc["north"]
    reg_rows.append(dict(model=label, north_coef=m.params["north"], ci_low=lo, ci_high=hi,
                         p=m.pvalues["north"], r2=m.rsquared, n=int(m.nobs)))
report.append("## 3. Gap after controls (OLS, robust HC3 standard errors)\n")
if reg_rows:
    regs = pd.DataFrame(reg_rows)
    regs.to_csv(out / "real_regressions.csv", index=False)
    report += [md_table(regs), "",
               "If the `north` coefficient stays similar after adding controls, firm size, profitability "
               "and industry do not explain the gap.\n"]
else:
    report.append("Skipped: fewer than 20 usable rows.\n")

# ------------------------------------------------------------------ 4. Oaxaca
def oaxaca(df):
    Xd = pd.get_dummies(df[["log_rev", "log_mcap", "margin", "Industry"]],
                        columns=["Industry"], drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(Xd)), Xd.to_numpy(float)])
    y, gN = df["score"].to_numpy(float), df["north"].to_numpy() == 1
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    total = y[gN].mean() - y[~gN].mean()
    explained = (X[gN].mean(0) - X[~gN].mean(0)) @ beta
    return total, explained, total - explained

report.append("## 4. Blinder–Oaxaca decomposition (pooled coefficients, bootstrap 95% CI)\n")
if len(ctrl) >= 20 and ctrl["north"].nunique() == 2:
    tot, ex, un = oaxaca(ctrl)
    idx = ctrl.index.to_numpy()
    bs = []
    for _ in range(B):
        s = ctrl.loc[rng.choice(idx, len(idx))]
        if s["north"].nunique() == 2:
            bs.append(oaxaca(s))
    ci = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    bo = pd.DataFrame([dict(total=tot, explained=ex, unexplained=un,
                            explained_ci=f"[{ci[0,1]:.2f}, {ci[1,1]:.2f}]",
                            unexplained_ci=f"[{ci[0,2]:.2f}, {ci[1,2]:.2f}]",
                            unexplained_share=un / tot if tot else np.nan, n=len(ctrl))])
    bo.to_csv(out / "real_oaxaca.csv", index=False)
    report += [md_table(bo), "",
               "Synthetic study for comparison: explained −0.30 [−1.44, 0.91], unexplained 16.40 [15.10, 17.72].\n"]
else:
    report.append("Skipped: fewer than 20 rows with revenue, market cap and net income.\n")

# ------------------------------------------------------------------ 5. disclosure
report.append("## 5. Disclosure test (DAES mechanism)\n")
dd = d.dropna(subset=["avail"])
if len(dd) >= 20 and dd["north"].nunique() == 2:
    tab = pd.crosstab(dd["group"], dd["Data_Availability"].astype(str).str.strip()).reset_index()
    mw = stats.mannwhitneyu(dd.loc[dd.north == 1, "avail"], dd.loc[dd.north == 0, "avail"]).pvalue
    m0 = smf.ols("score ~ north", data=dd).fit(cov_type="HC3")
    m1 = smf.ols("score ~ north + avail", data=dd).fit(cov_type="HC3")
    dis = pd.DataFrame([dict(gap_raw=m0.params["north"], gap_with_disclosure=m1.params["north"],
                             share_explained=1 - m1.params["north"] / m0.params["north"],
                             disclosure_coef=m1.params["avail"], disclosure_p=m1.pvalues["avail"],
                             n=int(m1.nobs))])
    dis.to_csv(out / "real_disclosure.csv", index=False)
    report += [md_table(tab), "", f"North vs South data availability, Mann–Whitney p = {mw:.4f}\n",
               md_table(dis), "",
               "DAES's premise predicts lower data availability in the South, a positive disclosure "
               "coefficient, and a gap that shrinks once disclosure is controlled for.\n"]
else:
    report.append("Skipped: fewer than 20 rows with Data_Availability filled.\n")

(out / "real_validation_report.md").write_text("\n".join(report), encoding="utf-8")
print("\n".join(report[7:]))
print(f"\nSaved report and tables to {out}/")
