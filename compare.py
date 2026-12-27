"""Paired comparison of the finalists on 6 aircraft splits, plus a sensor-loss stress test.

Run: python compare.py run 0 1   (one process per seed pair)   then   python compare.py report
"""
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import prep
from experiments import evaluate, proba, xgb

OUT = prep.Path(__file__).parent / "out"


def run(seed):
    parts, groups, df, part = prep.dataset(seed)
    X, y = parts["train"]
    lean = [c for g in ("level", "shift", "trend", "sister", "faults") for c in groups[g]]
    lr = lambda: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    lgb = LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.5, reg_lambda=5, n_jobs=5, verbose=-1, random_state=0)
    shallow = dict(max_depth=3, n_estimators=400, learning_rate=0.05)
    fits = {"XGB depth 5, all": proba(xgb().fit(X, y)), "XGB depth 3, all": proba(xgb(**shallow).fit(X, y)),
            "XGB depth 3, lean": proba(xgb(**shallow).fit(X[lean], y), lean), "LightGBM, all": proba(lgb.fit(X, y)),
            "LogReg, all": proba(lr().fit(X, y)), "LogReg, lean": proba(lr().fit(X[lean], y), lean)}
    a, b = fits["XGB depth 3, all"], fits["LogReg, all"]
    fits["Average XGB d3 + LogReg"] = lambda Z: (a(Z) + b(Z)) / 2

    # Stress: half of all sensor readings disappear in the test period only.
    broken = df.copy()
    lost = np.random.default_rng(seed).random((len(df), 4)) < 0.5
    broken[prep.SENSORS] = broken[prep.SENSORS].mask(lost & part.eq("test").to_numpy()[:, None])
    Xb, _ = prep.features(broken, part.eq("train"))
    stressed = {**parts, "test": (Xb[part == "test"], parts["test"][1])}

    # Removal-level recall: did at least one of the (up to 3) positive rows raise an alert?
    unit, yt = df.install_id[part == "test"], parts["test"][1]
    for name, score in fits.items():
        hit = score(parts["test"][0]) > np.quantile(score(parts["val"][0]), 1 - 0.045)
        s = evaluate(score, stressed)
        yield {"seed": seed, "setup": name, **evaluate(score, parts), "removals caught %": 100 * pd.Series(hit, unit.index)[yt == 1].groupby(unit[yt == 1]).max().mean(),
               "50% loss recall %": s["test recall %"], "50% loss alerts": s["alerts/100"]}


if sys.argv[1] == "run":
    for s in map(int, sys.argv[2:]):
        pd.DataFrame(run(s)).to_csv(OUT / f"compare_{s}.csv", index=False)
else:
    pd.set_option("display.width", 200)
    r = pd.concat(map(pd.read_csv, sorted(OUT.glob("compare_*.csv"))))
    print(f"{r.seed.nunique()} splits, mean")
    print(r.groupby("setup", sort=False).mean().drop(columns="seed").round(3).T.to_string())
    for m in ("val PR-AUC", "test PR-AUC"):
        w = r.pivot(index="seed", columns="setup", values=m)
        diff = w.sub(w["XGB depth 3, all"], axis=0)
        print(f"\n{m}: difference from 'XGB depth 3, all' per split\n" + diff.T.round(3).assign(mean=diff.mean().round(3)).to_string())
    ok = (r["test recall %"] >= 80) & (r["alerts/100"] <= 5)
    print("\nsplits meeting recall >= 80% and alerts <= 5:", ok.groupby(r.setup, sort=False).sum().to_dict())
