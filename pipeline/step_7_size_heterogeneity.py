"""
step_7_size_heterogeneity.py

Does the North-South ESG gap depend on firm size?

PRE-SPECIFIED (write this down / date it BEFORE running on any new data):
  H1: the North-South gap in ESG_Overall is SMALLER for larger firms
      (South x size interaction > 0, one-sided).
  Primary size measure : log of firm-mean MarketCap (company level).
  Primary North/South  : repo definition (North = Europe, North America, Oceania).
  Primary outcome      : firm-mean ESG_Overall.
  Everything else (revenue as size, pillar scores) is SECONDARY and labelled so.

Usage (from repo root):
  python pipeline/step_7_size_heterogeneity.py --mode synthetic \
      --data data/raw/company_esg_financial_dataset.csv --out results/tables/step7
  python pipeline/step_7_size_heterogeneity.py --mode tpi \
      --data <path>/latest-cp-assessments-*.csv --out results/tables/step7_tpi

Do NOT commit the TPI file: its terms forbid sharing the data. Commit only this script.
Requires: pandas, numpy, statsmodels, matplotlib.
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
NORTH_REGIONS = {"Europe", "North America", "Oceania"}


def one_sided_p(coef, p_two, direction=+1):
    """One-sided p for H1 (coef > 0 if direction=+1)."""
    return p_two / 2 if np.sign(coef) == direction else 1 - p_two / 2


# ----------------------------------------------------------------- synthetic
def company_level(df):
    g = df.groupby("CompanyID").agg(
        Industry=("Industry", "first"), Region=("Region", "first"),
        score=("ESG_Overall", "mean"), env=("ESG_Environmental", "mean"),
        soc=("ESG_Social", "mean"), gov=("ESG_Governance", "mean"),
        mcap=("MarketCap", "mean"), rev=("Revenue", "mean")).reset_index()
    g["south"] = (~g.Region.isin(NORTH_REGIONS)).astype(int)
    g["lsize"] = np.log(g.mcap)
    g["lrev"] = np.log(g.rev)
    g["z"] = (g.lsize - g.lsize.mean()) / g.lsize.std()
    g["zrev"] = (g.lrev - g.lrev.mean()) / g.lrev.std()
    g["tercile"] = pd.qcut(g.mcap, 3, labels=["small", "mid", "large"])
    return g


def interaction(g, y, size="z"):
    m = smf.ols(f"{y} ~ south*{size} + C(Industry)", data=g).fit(cov_type="HC3")
    c, p = m.params[f"south:{size}"], m.pvalues[f"south:{size}"]
    lo, hi = m.conf_int().loc[f"south:{size}"]
    return dict(outcome=y, size=size, n=int(m.nobs), south_main=m.params["south"],
                interaction=c, ci_lo=lo, ci_hi=hi, p_two=p,
                p_one_sided_H1=one_sided_p(c, p, +1))


def tercile_gaps(g, y="score"):
    rows = []
    for t, s in g.groupby("tercile", observed=True):
        m = smf.ols(f"{y} ~ south + C(Industry)", data=s).fit(cov_type="HC1")
        lo, hi = m.conf_int().loc["south"]
        rows.append(dict(tercile=t, n=int(m.nobs), n_south=int(s.south.sum()),
                         south_minus_north=m.params["south"], ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def run_synthetic(path, out):
    df = pd.read_csv(path)
    g = company_level(df)
    os.makedirs(out, exist_ok=True)
    prim = pd.DataFrame([interaction(g, "score", "z")]).assign(tier="PRIMARY")
    sec = pd.DataFrame(
        [interaction(g, "score", "zrev")]
        + [interaction(g, y, "z") for y in ("env", "soc", "gov")]).assign(tier="secondary")
    res = pd.concat([prim, sec])
    ter = tercile_gaps(g)
    res.to_csv(f"{out}/step7_interaction_tests.csv", index=False)
    ter.to_csv(f"{out}/step7_tercile_gaps.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(ter.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(len(ter))
    ax.errorbar(x, ter.south_minus_north,
                yerr=[ter.south_minus_north - ter.ci_lo, ter.ci_hi - ter.south_minus_north],
                fmt="o", capsize=4)
    ax.axhline(0, lw=0.8, color="grey")
    ax.set_xticks(x, ter.tercile)
    ax.set_xlabel("Firm size tercile (mean market cap)")
    ax.set_ylabel("South minus North ESG gap (pts)")
    ax.set_title("Adjusted gap by size (industry FE, 95% CI)")
    fig.tight_layout()
    fig.savefig(f"{out}/step7_gap_by_size.png", dpi=200)


# ----------------------------------------------------------------------- TPI
OECD = {"Australia", "Austria", "Belgium", "Canada", "Chile", "Colombia", "Czechia",
        "Denmark", "Finland", "France", "Germany", "Greece", "Ireland", "Israel", "Italy",
        "Japan", "Republic of Korea", "Mexico", "Netherlands", "New Zealand", "Norway",
        "Poland", "Portugal", "Spain", "Sweden", "Switzerland", "Türkiye",
        "United Kingdom", "United States"}
NORTH_CONT = {"Australia", "New Zealand", "Canada", "United States", "Austria", "Belgium",
              "Czechia", "Denmark", "Finland", "France", "Germany", "Greece", "Ireland",
              "Italy", "Netherlands", "Norway", "Poland", "Portugal", "Spain", "Sweden",
              "Switzerland", "United Kingdom"}


def run_tpi(path, out):
    """Size = LSEG market-cap class RELATIVE to a firm's own market (not absolute size).
    Outcomes: no/unsuitable disclosure (all assessed firms); aligned with Below 2C / 1.5C
    (disclosing firms only). One row per company (first subsector row)."""
    d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    d = d.drop_duplicates("Company ID").copy()
    s = d[d["Large/Medium Classification"].isin(["Small", "Medium", "Large"])].copy()
    s["sz"] = s["Large/Medium Classification"].map({"Small": 0, "Medium": 1, "Large": 2})
    col = "Carbon Performance Alignment 2035"
    s = s[s[col].notna() & (s[col] != "Not Assessed")]
    s["nodisc"] = (s[col] == "No or unsuitable disclosure").astype(int)
    s["aligned"] = s[col].isin(["Below 2 Degrees", "1.5 Degrees"]).astype(int)
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, north in (("continental", NORTH_CONT), ("OECD", OECD)):
        s["south"] = (~s.Geography.isin(north)).astype(int)
        for y, sub in (("nodisc", s), ("aligned", s[s.nodisc == 0])):
            m = smf.logit(f"{y} ~ south*sz + C(Sector)", data=sub).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": sub["Company ID"]})
            rows.append(dict(north_def=name, outcome=y, n=int(m.nobs),
                             south=m.params["south"], p_south=m.pvalues["south"],
                             south_x_size=m.params["south:sz"],
                             p_interaction=m.pvalues["south:sz"],
                             min_cell=int(sub.groupby(["south", "sz"]).size().min())))
    r = pd.DataFrame(rows)
    r.to_csv(f"{out}/step7_tpi_tests.csv", index=False)
    print(r.round(3).to_string(index=False))
    print("EXPLORATORY: 2 North/South definitions x 2 outcomes were tried; "
          "do not report p-values without saying so.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "tpi"], default="synthetic")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/tables/step7")
    a = ap.parse_args()
    (run_synthetic if a.mode == "synthetic" else run_tpi)(a.data, a.out)