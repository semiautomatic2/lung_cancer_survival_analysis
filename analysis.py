"""
Case 2: Survival in advanced lung cancer, by sex and performance status.
Kaplan-Meier curves, log-rank test, median survival with 95% CI,
multivariable Cox regression, proportional-hazards check.

Data: survival::lung (NCCTG advanced lung cancer trial), 228 patients, open data.
Run: python analysis.py   (needs internet to download the open dataset)
"""

import matplotlib
matplotlib.use("Agg")


# ---------- 1. Load and prepare data ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import median_survival_times
from pathlib import Path

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.1)

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "master/csv/survival/cancer.csv")
raw = pd.read_csv(URL).drop(columns="rownames")
raw["event"] = (raw["status"] == 2).astype(int)        # in the source: 1 = censored, 2 = dead
raw["sex_lbl"] = raw["sex"].map({1: "Male", 2: "Female"})

# complete cases for the variables used in the model
df = raw.dropna(subset=["age", "sex", "ph.ecog", "time"]).copy()
df["ph.ecog"] = df["ph.ecog"].astype(int)
df["female"] = (df["sex"] == 2).astype(int)

print(f"Patients in dataset: {len(raw)}; complete cases for model: {len(df)} "
      f"(excluded {len(raw) - len(df)} with missing ECOG)")
print(f"Deaths: {df.event.sum()} ({df.event.mean()*100:.0f}%); censored: {(1 - df.event).sum()}")

# median follow-up by the reverse Kaplan-Meier method (censoring treated as the event)
fu = KaplanMeierFitter().fit(df.time, 1 - df.event).median_survival_time_
print(f"Median follow-up (reverse Kaplan-Meier), days: {fu:.0f}")


# ---------- 2. Table 1: group characteristics ----------

m, f = df[df.sex == 1], df[df.sex == 2]
rows = []
for var, lab in [("age", "Age, years"), ("time", "Observation time, days")]:
    p = stats.mannwhitneyu(m[var], f[var]).pvalue
    rows.append([lab + " (median [IQR])",
                 *(f"{g[var].median():.0f} [{g[var].quantile(.25):.0f}; {g[var].quantile(.75):.0f}]" for g in (m, f, df)),
                 fmt_p(p)])
ct = pd.crosstab(df.sex, df["ph.ecog"])
p_ecog = stats.chi2_contingency(ct)[1]
for e in sorted(df["ph.ecog"].unique()):
    rows.append([f"ECOG {e}, n (%)",
                 *(f"{(g['ph.ecog'] == e).sum()} ({(g['ph.ecog'] == e).mean()*100:.1f}%)" for g in (m, f, df)),
                 fmt_p(p_ecog) if e == 0 else ""])
rows.append(["Deaths, n (%)",
             *(f"{g.event.sum()} ({g.event.mean()*100:.1f}%)" for g in (m, f, df)),
             fmt_p(stats.fisher_exact(pd.crosstab(df.sex, df.event))[1])])

t1 = pd.DataFrame(rows, columns=["Characteristic", f"Male (n={len(m)})", f"Female (n={len(f)})",
                                 f"All (n={len(df)})", "p-value"])
t1.to_csv(OUT / "table1.csv", index=False)
(OUT / "table1.md").write_text(t1.to_markdown(index=False))
print(t1.to_string())


# ---------- 3. Kaplan-Meier curves ----------

kms = {}
for lbl, g in df.groupby("sex_lbl"):
    km = KaplanMeierFitter().fit(g.time, g.event, label=lbl)
    kms[lbl] = km
    med = km.median_survival_time_
    ci = median_survival_times(km.confidence_interval_)
    s1y = float(km.predict(365))
    print(f"{lbl}: median survival = {med:.0f} days (95% CI {ci.iloc[0, 0]:.0f}-{ci.iloc[0, 1]:.0f}); "
          f"1-year survival = {s1y*100:.0f}%")

lr = logrank_test(m.time, f.time, m.event, f.event)
print(f"\nLog-rank test (male vs female): chi2 = {lr.test_statistic:.2f}, p = {lr.p_value:.4f}")


# ---------- 4. Cox regression ----------

cph = CoxPHFitter().fit(df[["time", "event", "age", "female", "ph.ecog"]],
                        duration_col="time", event_col="event")
s = cph.summary
res = pd.DataFrame({
    "HR": s["exp(coef)"], "CI_low": s["exp(coef) lower 95%"],
    "CI_high": s["exp(coef) upper 95%"], "p": s["p"]})
res.index = ["Age (per year)", "Female vs male", "ECOG (per point)"]
res.round(3).to_csv(OUT / "cox_hr.csv")
print(res.round(3).to_string())
print(f"Concordance index = {cph.concordance_index_:.2f}")


# ---------- 5. Model assumption checks ----------

ph = proportional_hazard_test(cph, df[["time", "event", "age", "female", "ph.ecog"]], time_transform="rank")
print(ph.summary[["test_statistic", "p"]].round(3).to_string())


# ---------- 6. Figures ----------

fig, ax = plt.subplots(figsize=(7, 5))
for lbl, col in [("Male", "#2e86c1"), ("Female", "#e67e22")]:
    kms[lbl].plot_survival_function(ax=ax, ci_show=True, color=col, show_censors=True,
                                    censor_styles={"ms": 4, "marker": "|"})
ax.set_xlabel("Days since enrolment")
ax.set_ylabel("Survival probability")
ax.set_ylim(0, 1.02)
ax.set_title(f"Kaplan-Meier survival by sex\nlog-rank p = {lr.p_value:.3f}")
ax.legend(title="")
plt.tight_layout()
plt.savefig(OUT / "fig1_kaplan_meier.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 3.5))
y = np.arange(len(res))[::-1]
ax.errorbar(res.HR, y, xerr=[res.HR - res.CI_low, res.CI_high - res.HR], fmt="o",
            color="#2e4053", capsize=3)
ax.axvline(1, color="gray", ls="--")
ax.set_xscale("log")
ax.set_yticks(y)
ax.set_yticklabels(res.index)
ax.set_xlabel("Hazard ratio (log scale), 95% CI")
ax.set_title("Cox model: adjusted hazard ratios")
plt.tight_layout()
plt.savefig(OUT / "fig2_cox_forest.png", dpi=300)
plt.close()


