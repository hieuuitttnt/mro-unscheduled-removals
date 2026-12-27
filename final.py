"""Operating-point check for the two finalists: alert budget, daily cap, per-component recall, coefficients.

Run: python final.py run 0 1   (one process per seed pair)   then   python final.py report
"""
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import prep
from experiments import proba, xgb

OUT = prep.Path(__file__).parent / "out"
BUDGETS = (0.035, 0.040, 0.045)


def fit_logreg(parts, groups):
    """The recommended model. Returns (fitted pipeline, its 27 feature names)."""
    X, y = parts["train"]
    lean = [c for g in ("level", "shift", "trend", "sister", "faults") for c in groups[g]]
    steps = SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=500)
    return make_pipeline(*steps).fit(X[lean], y), lean


def run(seed):
    parts, groups, df, part = prep.dataset(seed)
    X, y = parts["train"]
    lr, lean = fit_logreg(parts, groups)
    fits = {"LogReg": proba(lr, lean), "XGBoost": proba(xgb(max_depth=3, n_estimators=400, learning_rate=0.05).fit(X, y))}
    pd.DataFrame({"seed": seed, "feature": lean, "coef": lr[-1].coef_[0]}).to_csv(OUT / f"coef_{seed}.csv", index=False)
    keep = ["snapshot_date", "aircraft_id", "install_id", "component_type", "cycles_since_install"]
    t = df.loc[part == "test", keep].assign(seed=seed, y=parts["test"][1])
    for m, score in fits.items():
        t[m] = score(parts["test"][0])
        sv = score(parts["val"][0])
        for b in BUDGETS:
            t[f"{m}|{b}"] = t[m] > np.quantile(sv, 1 - b)
        # Daily cap: among rows above the 4.5 threshold, keep at most the top 5% of that day's fleet.
        day = t.groupby("snapshot_date")[m]
        t[f"{m}|cap"] = t[f"{m}|0.045"] & (day.rank(ascending=False, method="first") <= np.floor(0.05 * day.transform("size")))
    t.to_parquet(OUT / f"final_{seed}.parquet")


def main():
    if sys.argv[1] == "run":
        for s in map(int, sys.argv[2:]):
            run(s)
    else:
        pd.set_option("display.width", 200)
        t = pd.concat(map(pd.read_parquet, sorted(OUT.glob("final_?.parquet"))))
        rows = []
        for c in [c for c in t if "|" in c]:
            for s, g in t.groupby("seed"):
                pos = g[g.y == 1]
                rows.append({"setup": c, "recall": 100 * pos[c].mean(), "alerts": 100 * g[c].mean(), "precision": 100 * g.y[g[c]].mean(),
                             "removals": 100 * pos.groupby("install_id")[c].max().mean()})
        r = pd.DataFrame(rows)
        a = r.groupby("setup", sort=False).agg(recall=("recall", "mean"), rmin=("recall", "min"), rmax=("recall", "max"), alerts=("alerts", "mean"),
                                               amax=("alerts", "max"), precision=("precision", "mean"), removals=("removals", "mean"))
        a["splits ok"] = ((r.recall >= 80) & (r.alerts <= 5)).groupby(r.setup, sort=False).sum()
        print(a.round(1).to_string())
        p, c = t[t.y == 1], "LogReg|cap"
        print("\nLogReg + cap by component\n", pd.DataFrame({"recall": 100 * p.groupby("component_type")[c].mean(), "alerts": 100 * t.groupby("component_type")[c].mean(), "pos rows": p.groupby("component_type").size()}).round(1).to_string())
        age = [-1, 49, 199, 1e6]
        print("\nby cycles since install\n", p.groupby(pd.cut(p.cycles_since_install, age))[c].agg(["mean", "size"]).round(3).to_string())
        q = pd.cut(t.LogReg, [0, .005, .02, .05, .1, .3, .6, 1])
        print("\ncalibration LogReg\n", t.groupby(q).agg(predicted=("LogReg", "mean"), actual=("y", "mean"), n=("y", "size")).round(3).to_string())
        k = pd.concat(map(pd.read_csv, sorted(OUT.glob("coef_?.csv")))).groupby("feature").coef.agg(["mean", "min", "max"])
        print("\ntop coefficients (per 1 SD)\n", k.reindex(k["mean"].abs().sort_values(ascending=False).index).head(14).round(2).to_string())


if __name__ == "__main__":
    main()
