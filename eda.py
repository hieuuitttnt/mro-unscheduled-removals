"""EDA: how the raw data behaves, and which signals move before a removal. Run: python eda.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import prep

pd.set_option("display.width", 160)
OUT = prep.Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

parts, groups, df, part = prep.dataset(0)
print("split rows / positive %:", {p: (len(y), round(100 * y.mean(), 2)) for p, (_, y) in parts.items()})
rem = pd.read_parquet(prep.DATA / "removals.parquet")
print("\nremovals by type:", rem.removal_type.value_counts().to_dict())

# Only training rows are inspected, so nothing seen here leaks into the test set.
tr = part.eq("train")
X, y = parts["train"]
d = df[tr]

print("\npositive rate % by category")
for c in ["component_type", "vendor", "operator_region", "aircraft_type", "last_shop_finding", "prior_unscheduled_removals"]:
    print(f"  {c}:", (100 * y.groupby(d[c]).mean()).round(2).to_dict())
age = pd.cut(d.cycles_since_install, [-1, 50, 200, 500, 1000, 2000, 1e6])
print("  cycles_since_install:", {str(k): round(100 * v, 2) for k, v in y.groupby(age, observed=True).mean().items()})
print("  fault_30fc:", (100 * y.groupby(X.fault_30fc.clip(upper=4)).mean()).round(2).to_dict())

print("\nmedian sensor shift (robust SD) in positive rows, by component")
sh = [c for c in X if c.endswith("_shift") and c.split("_")[0] in prep.SHORT.values()]
print(X.loc[y == 1, sh].groupby(d.component_type[y == 1]).median().round(1).to_string())

auc = {}
for c in X:
    ok = X[c].notna()
    if X.loc[ok, c].nunique() > 1 and y[ok].nunique() > 1:
        auc[c] = max(a := roc_auc_score(y[ok], X.loc[ok, c]), 1 - a)
print("\nstrongest single features (ROC-AUC, rows where present)")
print(pd.Series(auc).sort_values(ascending=False).head(15).round(3).to_string())

quiet = (X.max_abs_shift < 2) & (X.fault_30fc == 0)
print(f"\npositive rows with no signal (max shift < 2 SD and no fault in 30 FC): {100 * quiet[y == 1].mean():.1f}%")
C = X[["max_abs_shift", "fault_30fc", "pirep_30fc", "cycles_since_install", "cycles_since_new", "hours_since_install"]].corr("spearman")
print("\nSpearman correlation\n", C.round(2).to_string())

# Lead-up curve: mean signal against flight cycles left until an unscheduled removal.
un = rem[rem.removal_type == "unscheduled"].set_index("install_id").aircraft_fc
left = d.install_id.map(un) - d.aircraft_fc
b = (left // 10 * 10).where(left.between(0, 299))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
X.max_abs_shift.groupby(b).mean().plot(ax=ax[0], color="#2a6fbb")
X.fault_30fc.groupby(b).mean().plot(ax=ax[1], color="#c0562f")
for a, t in zip(ax, ["Largest sensor shift (robust SD)", "Fault messages in last 30 FC"]):
    a.set(title=t, xlabel="Flight cycles left before unscheduled removal"); a.invert_xaxis(); a.axvspan(0, 30, alpha=.12, color="grey")
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "leadup.png", dpi=130)
print("\nlead-up mean max_abs_shift:", X.max_abs_shift.groupby(b).mean().iloc[[0, 1, 2, 3, 5, 8, 12, 20, 29]].round(2).to_dict())
