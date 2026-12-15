"""
step_8_make_figures.py  --  figures for the paper, built only from files in results/.

Run from the repo root after the pipeline has finished:
    python pipeline/step_8_make_figures.py
    python pipeline/step_8_make_figures.py --tpi "C:\\path\\to\\latest-cp-assessments-....csv"   # adds Fig 9

Writes figures/fig1_*.png (+ .pdf). Figures whose input file is missing are skipped
with a message; nothing is invented. Requires pandas, numpy, matplotlib.

Conventions: North = blue, South = orange (fixed everywhere); neutral grey for single-series
plots; ranges are drawn as a point with a whisker; no dual axes; one panel per measure.
"""
import argparse, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
OUT = "figures"
BLUE, ORANGE, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#7a7a7a", "#191919", "#666666", "#e6e6e6"
SOUTH_REGIONS = {"Asia", "Africa", "Latin America", "Middle East"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def have(*paths):
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        print("  skipped (missing):", ", ".join(miss))
    return not miss


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print("  wrote", f"{OUT}/{name}.png")


def whisker_h(ax, y, est, lo, hi, color=GREY, size=5):
    ax.hlines(y, lo, hi, color=color, lw=1.6, zorder=2)
    ax.plot(est, y, "o", color=color, ms=size, mec="white", mew=1, zorder=3)


# ---------------------------------------------------------------- Fig 1
def fig1_decomposition():
    f = f"{R}/tables/table_bo_bootstrap.csv"
    if not have(f): return
    d = pd.read_csv(f)
    d = d[d.spec == "paper"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.1]})
    comps = ["Total gap", "Explained", "Unexplained", "Interaction"]
    o = d[d.outcome == "ESG_Overall"].set_index("component").loc[comps]
    for i, c in enumerate(comps):
        whisker_h(a, i, o.estimate[c], o.ci_low[c], o.ci_high[c], BLUE if c == "Unexplained" else GREY)
        a.annotate(f"{o.estimate[c]:.1f}", (o.estimate[c], i), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=8, color=INK)
    a.axvline(0, color=MUTED, lw=0.8)
    a.set_yticks(range(len(comps)), comps); a.set_ylim(len(comps) - 0.5, -0.8); a.grid(axis="y", visible=False)
    a.set_xlabel("North minus South, ESG points"); a.set_title("Overall score (95% CI)", loc="left", fontsize=9)
    pill = ["ESG_Environmental", "ESG_Social", "ESG_Governance"]
    p = d[(d.component == "Unexplained") & d.outcome.isin(pill)].set_index("outcome").loc[pill]
    for i, k in enumerate(pill):
        whisker_h(b, i, p.estimate[k], p.ci_low[k], p.ci_high[k], BLUE)
        b.annotate(f"{p.estimate[k]:.1f}", (p.estimate[k], i), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=8, color=INK)
    b.axvline(0, color=MUTED, lw=0.8)
    b.set_yticks(range(3), [k.replace("ESG_", "") for k in pill]); b.set_ylim(2.5, -0.8); b.grid(axis="y", visible=False)
    b.set_xlabel("Unexplained gap, ESG points"); b.set_title("By pillar (95% CI)", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig1_oaxaca_decomposition")


# ---------------------------------------------------------------- Fig 2
def fig2_models():
    f = f"{R}/tables/table_multimodel_folds.csv"
    if not have(f): return
    d = pd.read_csv(f)
    d["model"] = d["model"].replace({"XGBoost(final)": "XGBoost", "RandomForest": "Random forest"})
    order = d.groupby("model").R2.mean().sort_values(ascending=False).index.tolist()
    fig, a = plt.subplots(figsize=(4.6, 2.8))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = d[d.model == m].R2.values
        a.plot(np.full(len(v), i) + rng.uniform(-0.08, 0.08, len(v)), v, "o", color=GREY, alpha=0.55, ms=4)
        a.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=BLUE, lw=2.2)
        a.annotate(f"{v.mean():.3f}", (i + 0.28, v.mean()), va="center", fontsize=8)
    a.set_xticks(range(len(order)), order); a.set_ylabel("Out-of-fold R$^2$ (5 folds)")
    a.set_xlim(-0.5, len(order) - 0.1); a.grid(axis="x", visible=False)
    a.set_title("Model comparison: fold values (dots) and mean (bar)", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig2_model_comparison")


# ---------------------------------------------------------------- Fig 3
def fig3_region_mae():
    f = f"{R}/tables/table_region_bootstrap.csv"
    if not have(f): return
    d = pd.read_csv(f).sort_values("MAE")
    fig, a = plt.subplots(figsize=(4.8, 3.0))
    for i, r in enumerate(d.itertuples()):
        c = ORANGE if r.Region in SOUTH_REGIONS else BLUE
        whisker_h(a, i, r.MAE, r.CI_low, r.CI_high, c, 6)
        a.annotate(f"{r.MAE:.1f}", (r.CI_high, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    a.set_yticks(range(len(d)), d.Region); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xlabel("Out-of-fold MAE (ESG points), 95% CI")
    a.plot([], [], "o", color=BLUE, label="North"); a.plot([], [], "o", color=ORANGE, label="South")
    a.legend(frameon=False, loc="upper right", fontsize=8)
    a.set_title("Prediction error by region (tuned model)", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig3_regional_mae")


# ---------------------------------------------------------------- Fig 4
def fig4_ablation():
    f = f"{R}/tables/table_ablation_models.csv"
    if not have(f): return
    d = pd.read_csv(f)
    names = {"full": "Full", "no_MarketType": "No Market_Type", "region_only": "Region only", "no_geography": "No geography"}
    order = ["full", "no_MarketType", "region_only", "no_geography"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, m in enumerate(order):
        r = d[(d.model == m) & (d.quantity == "R2")].iloc[0]
        whisker_h(a, i, r.estimate, r.ci_low, r.ci_high, GREY, 6)
        a.annotate(f"{r.estimate:.2f}", (r.ci_high, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    a.set_yticks(range(4), [names[m] for m in order]); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xlabel("Out-of-fold R$^2$ (95% CI)"); a.set_xlim(0, 0.75)
    a.set_title("Accuracy", loc="left", fontsize=9)
    for i, m in enumerate(order):
        for off, q, c in ((-0.14, "Bias_North", BLUE), (0.14, "Bias_South", ORANGE)):
            r = d[(d.model == m) & (d.quantity == q)].iloc[0]
            whisker_h(b, i + off, r.estimate, r.ci_low, r.ci_high, c, 5)
    b.axvline(0, color=MUTED, lw=0.8)
    b.set_yticks(range(4), [names[m] for m in order]); b.invert_yaxis(); b.grid(axis="y", visible=False)
    b.set_xlabel("Signed bias: predicted minus actual (ESG points)")
    b.plot([], [], "o", color=BLUE, label="North firms"); b.plot([], [], "o", color=ORANGE, label="South firms")
    b.legend(frameon=False, loc="center right", fontsize=8)
    b.set_title("Bias by group", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig4_geography_ablation")


# ---------------------------------------------------------------- Fig 5
def fig5_shap():
    f = f"{R}/tables/table_shap_grouped.csv"
    if not have(f): return
    d = pd.read_csv(f, index_col=0).sort_values("full", ascending=False).head(8)
    fig, a = plt.subplots(figsize=(5.2, 3.1))
    y = np.arange(len(d))
    a.barh(y - 0.19, d["full"], height=0.34, color=BLUE, label="Full model")
    a.barh(y + 0.19, d["no_MarketType"], height=0.34, color=GREY, label="Without Market_Type")
    for i, (v1, v2) in enumerate(zip(d["full"], d["no_MarketType"])):
        a.annotate(f"{v1:.1f}", (v1, i - 0.19), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5)
        a.annotate(f"{v2:.1f}", (v2, i + 0.19), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5)
    a.set_yticks(y, d.index); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xlabel("Mean |SHAP| (ESG points), out-of-fold")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("Which features drive predictions (top 8 groups)", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig5_shap_grouped")


# ---------------------------------------------------------------- Fig 6
def fig6_daes():
    f1, f2 = f"{R}/tables/table_daes_real.csv", f"{R}/simulations/sim_daes_summary.csv"
    if not have(f1, f2): return
    real = pd.read_csv(f1)
    real = real[real.method.str.startswith("DAES") | (real.method == "uncorrected")].copy()
    real["alpha"] = real.method.map(lambda m: 0.0 if m == "uncorrected" else float(m.split("_")[1]))
    real = real.sort_values("alpha")
    sim = pd.read_csv(f2)
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.8))
    ax[0].plot(real.alpha, real.R2_obs, "-o", color=BLUE, ms=4)
    ax[0].set_xlabel(r"DAES $\alpha$"); ax[0].set_ylabel("R$^2$ on panel")
    ax[0].set_title("Accuracy falls", loc="left", fontsize=9)
    ax[1].plot(real.alpha, real.pred_gap_N_minus_S, "-o", color=BLUE, ms=4)
    ax[1].set_xlabel(r"DAES $\alpha$"); ax[1].set_ylabel("Predicted North\u2013South gap")
    ax[1].set_title("Predicted gap shrinks", loc="left", fontsize=9)
    cols = {0: GREY, 10: BLUE, 16: ORANGE}
    for dlt, c in cols.items():
        s = sim[(sim.delta == dlt) & (sim.method.str.startswith("DAES") | (sim.method == "uncorrected"))].copy()
        s["alpha"] = s.method.map(lambda m: 0.0 if m == "uncorrected" else float(m.split("_")[1]))
        s = s.sort_values("alpha")
        ax[2].plot(s.alpha, s.bias_diff_mean, "-o", color=c, ms=3.5)
        ax[2].annotate(f"planted {dlt}", (s.alpha.iloc[-1], s.bias_diff_mean.iloc[-1]), xytext=(4, 0),
                       textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax[2].axhline(0, color=MUTED, lw=0.8)
    ax[2].set_xlim(0, 0.62); ax[2].set_xlabel(r"DAES $\alpha$"); ax[2].set_ylabel("Signed-bias difference (sim.)")
    ax[2].set_title("Helps only if a bias exists", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig6_daes_tradeoff")


# ---------------------------------------------------------------- Fig 7
def fig7_recovery():
    f = f"{R}/simulations/sim_summary.csv"
    if not have(f): return
    d = pd.read_csv(f)
    fig, a = plt.subplots(figsize=(4.4, 3.4))
    a.plot([0, 17], [0, 17], color=MUTED, lw=0.9, ls="--")
    for col, c, mk, lab in (("BO_unexplained", BLUE, "o", "Oaxaca unexplained"),
                            ("SHAP_geo_gap", ORANGE, "s", "SHAP geography gap"),
                            ("noGeo_bias_diff", GREY, "^", "No-geography bias diff.")):
        a.plot(d.delta, d[col], mk, color=c, ms=5.5, mec="white", mew=0.8, label=lab, alpha=0.9)
    a.set_xlabel("Planted bias \u03b4 (ESG points)"); a.set_ylabel("Recovered by measure")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title("Planted-bias recovery (mean of 5 runs)", loc="left", fontsize=9)
    a.set_aspect("equal"); fig.tight_layout(); save(fig, "fig7_bias_recovery")


# ---------------------------------------------------------------- Fig 8
def fig8_size():
    f1, f2 = f"{R}/tables/step7/step7_tercile_gaps.csv", f"{R}/tables/step7/step7_interaction_tests.csv"
    if not have(f1, f2): return
    t, it = pd.read_csv(f1), pd.read_csv(f2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, r in enumerate(t.itertuples()):
        lo = r.ci_lo if np.isfinite(r.ci_lo) else np.nan
        hi = r.ci_hi if np.isfinite(r.ci_hi) else np.nan
        if np.isfinite(lo) and np.isfinite(hi):
            a.vlines(i, lo, hi, color=GREY, lw=1.6)
        a.plot(i, r.south_minus_north, "o", color=GREY, ms=6, mec="white", mew=1)
        a.annotate(f"{r.south_minus_north:.1f}" + ("" if np.isfinite(lo) else "*"), (i, r.south_minus_north),
                   xytext=(9, 0), textcoords="offset points", va="center", fontsize=8)
    a.set_xticks(range(3), t.tercile); a.set_xlim(-0.5, 2.6); a.grid(axis="x", visible=False)
    a.set_xlabel("Firm-size tercile (mean market cap)"); a.set_ylabel("South minus North gap (points)")
    a.set_title("Adjusted gap by size", loc="left", fontsize=9)
    if (~np.isfinite(t.ci_lo)).any():
        a.text(0.02, 0.03, "* CI not estimable (re-run with HC1)", transform=a.transAxes, fontsize=7, color=MUTED)
    lab = {("score", "z"): "Overall, market cap", ("score", "zrev"): "Overall, revenue",
           ("env", "z"): "Environmental", ("soc", "z"): "Social", ("gov", "z"): "Governance"}
    for i, r in enumerate(it.itertuples()):
        whisker_h(b, i, r.interaction, r.ci_lo, r.ci_hi, BLUE if i == 0 else GREY, 5)
    b.axvline(0, color=MUTED, lw=0.8)
    b.set_yticks(range(len(it)), [lab[(r.outcome, r.size)] for r in it.itertuples()])
    b.invert_yaxis(); b.grid(axis="y", visible=False)
    b.set_xlabel("South \u00d7 size interaction (H1 needs > 0)")
    b.set_title("Does the gap shrink with size? No", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig8_size_heterogeneity")


# ---------------------------------------------------------------- Fig 9 (optional, TPI)
def fig9_tpi(path):
    if not path or not have(path): return
    d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False).drop_duplicates("Company ID")
    north = {"Australia", "New Zealand", "Canada", "United States", "Austria", "Belgium", "Czechia", "Denmark",
             "Finland", "France", "Germany", "Greece", "Ireland", "Italy", "Netherlands", "Norway", "Poland",
             "Portugal", "Spain", "Sweden", "Switzerland", "United Kingdom"}
    s = d[d["Large/Medium Classification"].isin(["Small", "Medium", "Large"])].copy()
    col = "Carbon Performance Alignment 2035"
    s = s[s[col].notna() & (s[col] != "Not Assessed")]
    s["south"] = (~s.Geography.isin(north)).astype(int)
    s["nodisc"] = (s[col] == "No or unsuitable disclosure").astype(int)
    fig, a = plt.subplots(figsize=(4.8, 3.0))
    sizes = ["Small", "Medium", "Large"]
    for off, g, c, lab in ((-0.12, 0, BLUE, "North"), (0.12, 1, ORANGE, "South")):
        xs, ys, lo, hi, ns = [], [], [], [], []
        for i, z in enumerate(sizes):
            x = s[(s.south == g) & (s["Large/Medium Classification"] == z)].nodisc
            n, p = len(x), x.mean()
            se = np.sqrt(p * (1 - p) / n)
            xs.append(i + off); ys.append(p * 100); lo.append(max(p - 1.96 * se, 0) * 100); hi.append(min(p + 1.96 * se, 1) * 100); ns.append(n)
        a.vlines(xs, lo, hi, color=c, lw=1.6)
        a.plot(xs, ys, "o", color=c, ms=6, mec="white", mew=1, label=lab)
        for x, y, n in zip(xs, ys, ns):
            a.annotate(f"n={n}", (x, y), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=7, color=MUTED)
    a.set_xticks(range(3), sizes); a.set_ylabel("Share with no/unsuitable disclosure (%)")
    a.set_xlabel("LSEG size class (relative to home market)"); a.grid(axis="x", visible=False)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    a.set_title("TPI: disclosure gap by size (exploratory, Wald 95% CI)", loc="left", fontsize=9)
    fig.tight_layout(); save(fig, "fig9_tpi_disclosure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpi", default=None, help="path to latest-cp-assessments-*.csv (kept outside the repo)")
    a = ap.parse_args()
    for fn in (fig1_decomposition, fig2_models, fig3_region_mae, fig4_ablation, fig5_shap,
               fig6_daes, fig7_recovery, fig8_size):
        print(fn.__name__); fn()
    print("fig9_tpi"); fig9_tpi(a.tpi)