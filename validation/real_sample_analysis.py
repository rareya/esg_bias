"""
Real-data validation: does the synthetic-study pattern hold on real ESG ratings?

Input : validation/real_esg_sample.xlsx (sheet "Sample"), filled by hand from the
        free S&P Global ESG Scores lookup (see the sheet's Instructions tab).
Output: validation/output/real_validation_report.md and CSV tables.

Tests
  1. North - South gap in the overall score and in each pillar (E, S, G),
     with bootstrap 95% CIs and Welch t-tests.
  2. Gap after controlling for size, profitability and industry (OLS, HC3 SEs).
  3. Blinder-Oaxaca twofold decomposition (pooled coefficients), bootstrap CIs.
  4. Disclosure test (the DAES mechanism): if Data_Availability is filled,
     does it differ by group, and does controlling for it shrink the gap?

Run from the repository root:
  python validation/real_sample_analysis.py validation/real_esg_sample.xlsx
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

SEED = 42
B = 2000
SCORES = {"Overall": "SP_ESG_Overall", "Environmental": "SP_Environmental",
          "Social": "SP_Social", "Governance": "SP_Governance"}
AVAIL_MAP = {"Low": 1, "Medium": 2, "High": 3, "Very high": 4}

path = Path(sys.argv[1] if len(sys.argv) > 1 else "validation/real_esg_sample.xlsx")
out = Path("validation/output")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- load
raw = pd.read_excel(path, sheet_name="Sample")
raw = raw[raw["ID"].astype(str) != "EX"].copy()          # drop example row
n_listed = len(raw)
for c in list(SCORES.values()) + ["Revenue_USD_bn", "MarketCap_USD_bn", "NetIncome_USD_bn", "Employees"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
d = raw.dropna(subset=list(SCORES.values())).copy()
d["north"] = (d["Group"] == "North").astype(int)
d["log_rev"] = np.log(d["Revenue_USD_bn"].where(d["Revenue_USD_bn"] > 0))
d["log_mcap"] = np.log(d["MarketCap_USD_bn"].where(d["MarketCap_USD_bn"] > 0))
d["margin"] = d["NetIncome_USD_bn"] / d["Revenue_USD_bn"]
d["avail"] = d["Data_Availability"].map(AVAIL_MAP)

report = [f"# Real-data validation report\n",
          f"Source file: `{path}`  ",
          f"Firms listed: {n_listed} · with all four scores: {len(d)} "
          f"(North {d.north.sum()}, South {(1 - d.north).sum()})\n"]
if d.north.sum() < 10 or (1 - d.north).sum() < 10:
    report.append("> **Warning:** fewer than 10 complete firms in a group. Results are not meaningful yet.\n")

# ---------------------------------------------------------------- 1. raw gaps
def boot_gap(y, g):
    yn, ys = y[g == 1], y[g == 0]
    bs = [rng.choice(yn, len(yn)).mean() - rng.choice(ys, len(ys)).mean() for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])

rows = []
for name, col in SCORES.items():
    y, g = d[col].to_numpy(float), d["north"].to_numpy()
    gap = y[g == 1].mean() - y[g == 0].mean()
    lo, hi = boot_gap(y, g)
    t, p = stats.ttest_ind(y[g == 1], y[g == 0], equal_var=False)
    rows.append(dict(score=name, north_mean=y[g == 1].mean(), south_mean=y[g == 0].mean(),
                     gap=gap, ci_low=lo, ci_high=hi, welch_p=p))
gaps = pd.DataFrame(rows)
gaps.to_csv(out / "real_gaps.csv", index=False)
report += ["## 1. North − South gap by score\n", gaps.round(3).to_markdown(index=False), "",
           "Synthetic study for comparison: Overall 16.1 · Environmental −0.9 (n.s.) · Social 22.3 · Governance 26.9\n"]

# ---------------------------------------------------------------- 2. controlled gap
ctrl = d.dropna(subset=["log_rev", "log_mcap", "margin"])
reg_rows = []
for name, col in SCORES.items():
    for label, rhs in [("raw", "north"),
                       ("+ size, margin, industry", "north + log_rev + log_mcap + margin + C(Industry)")]:
        if len(ctrl) < 20:
            continue
        m = smf.ols(f"{col} ~ {rhs}", data=ctrl).fit(cov_type="HC3")
        lo, hi = m.conf_int().loc["north"]
        reg_rows.append(dict(score=name, model=label, north_coef=m.params["north"],
                             ci_low=lo, ci_high=hi, p=m.pvalues["north"], n=int(m.nobs)))
if reg_rows:
    regs = pd.DataFrame(reg_rows)
    regs.to_csv(out / "real_regressions.csv", index=False)
    report += ["## 2. Gap controlling for size, profitability and industry (OLS, HC3)\n",
               regs.round(3).to_markdown(index=False), ""]
else:
    report += ["## 2. Controlled gap\n", "Skipped: fewer than 20 firms with revenue, market cap and net income.\n"]

# ---------------------------------------------------------------- 3. Oaxaca
X_COLS = ["log_rev", "log_mcap", "margin"]

def oaxaca(df, col):
    Xd = pd.get_dummies(df[X_COLS + ["Industry"]], columns=["Industry"], drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(Xd)), Xd.to_numpy(float)])
    y = df[col].to_numpy(float)
    gN = df["north"].to_numpy() == 1
    beta = np.linalg.lstsq(X, y, rcond=None)[0]           # pooled (Neumark) reference
    total = y[gN].mean() - y[~gN].mean()
    explained = (X[gN].mean(0) - X[~gN].mean(0)) @ beta
    return total, explained, total - explained

if len(ctrl) >= 20:
    bo_rows = []
    ids = ctrl.index.to_numpy()
    for name, col in SCORES.items():
        tot, ex, un = oaxaca(ctrl, col)
        bs = []
        for _ in range(B):
            s = ctrl.loc[rng.choice(ids, len(ids))]
            if s["north"].nunique() < 2:
                continue
            bs.append(oaxaca(s, col))
        bs = np.array(bs)
        ci = np.percentile(bs, [2.5, 97.5], axis=0)
        bo_rows.append(dict(score=name, total=tot, explained=ex, unexplained=un,
                            explained_ci=f"[{ci[0,1]:.2f}, {ci[1,1]:.2f}]",
                            unexplained_ci=f"[{ci[0,2]:.2f}, {ci[1,2]:.2f}]"))
    bo = pd.DataFrame(bo_rows)
    bo.to_csv(out / "real_oaxaca.csv", index=False)
    report += ["## 3. Blinder–Oaxaca decomposition (pooled coefficients, bootstrap 95% CI)\n",
               bo.round(3).to_markdown(index=False), "",
               "Synthetic study for comparison: explained −0.30 [−1.44, 0.91], unexplained 16.40 [15.10, 17.72]\n"]

# ---------------------------------------------------------------- 4. disclosure (DAES mechanism)
dd = d.dropna(subset=["avail"])
report.append("## 4. Disclosure test (DAES mechanism)\n")
if len(dd) >= 20 and dd["north"].nunique() == 2:
    tab = pd.crosstab(dd["Group"], dd["Data_Availability"])
    report += ["Data availability by group:\n", tab.to_markdown(), ""]
    mw = stats.mannwhitneyu(dd.loc[dd.north == 1, "avail"], dd.loc[dd.north == 0, "avail"])
    report.append(f"Mann–Whitney test, North vs South data availability: p = {mw.pvalue:.4f}\n")
    dis_rows = []
    for name, col in SCORES.items():
        m0 = smf.ols(f"{col} ~ north", data=dd).fit(cov_type="HC3")
        m1 = smf.ols(f"{col} ~ north + avail", data=dd).fit(cov_type="HC3")
        dis_rows.append(dict(score=name, gap_raw=m0.params["north"], gap_with_disclosure=m1.params["north"],
                             share_explained=1 - m1.params["north"] / m0.params["north"] if m0.params["north"] else np.nan,
                             disclosure_coef=m1.params["avail"], disclosure_p=m1.pvalues["avail"], n=int(m1.nobs)))
    dis = pd.DataFrame(dis_rows)
    dis.to_csv(out / "real_disclosure.csv", index=False)
    report += [dis.round(3).to_markdown(index=False), "",
               "If DAES's premise is right, data availability is lower in the South, is positively related to "
               "scores, and controlling for it shrinks the Social and Governance gaps more than the Environmental gap.\n"]
else:
    report.append("Skipped: fewer than 20 firms with Data_Availability filled.\n")

(out / "real_validation_report.md").write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
print(f"\nSaved to {out}/")
