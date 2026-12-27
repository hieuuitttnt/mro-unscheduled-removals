"""Compare balancing methods, feature groups and models. Run: python experiments.py balance|features|models

Each result is averaged over 3 different aircraft splits. Decisions use validation; test is only reported.
"""
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as pr_auc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import prep

pd.set_option("display.width", 160)
SEEDS, JOBS, MAX_ALERTS = (0, 1, 2), 5, 0.045  # threshold is set at 4.5 alerts per 100 on validation (limit is 5)


def xgb(**kw):
    return XGBClassifier(**{**dict(n_estimators=350, learning_rate=0.04, max_depth=5, min_child_weight=20, subsample=0.8,
                                   colsample_bytree=0.5, reg_lambda=5, n_jobs=JOBS, random_state=0), **kw})


def evaluate(score, parts):
    """score: X -> number. The threshold comes from validation and is applied unchanged to test."""
    (Xv, yv), (Xt, yt) = parts["val"], parts["test"]
    sv, st = score(Xv), score(Xt)
    hit = st > np.quantile(sv, 1 - MAX_ALERTS)
    return {"val PR-AUC": pr_auc(yv, sv), "test PR-AUC": pr_auc(yt, st), "test recall %": 100 * hit[yt == 1].mean(),
            "alerts/100": 100 * hit.mean(), "precision %": 100 * yt[hit].mean(), "mean score / true rate": st.mean() / yt.mean()}


proba = lambda m, cols=slice(None): lambda X: m.predict_proba(X.loc[:, cols])[:, 1]


def balance(parts, groups):
    X, y = parts["train"]
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    w = len(neg) / len(pos)
    yield "none (natural 2%)", proba(xgb().fit(X, y))
    yield f"class weight 1:{w:.0f}", proba(xgb(scale_pos_weight=w).fit(X, y))
    i = np.r_[pos, rng.choice(neg, 10 * len(pos), replace=False)]
    yield "undersample 10:1", proba(xgb().fit(X.iloc[i], y.iloc[i]))
    i = np.r_[neg, rng.choice(pos, len(neg) // 10)]
    yield "oversample 10:1", proba(xgb().fit(X.iloc[i], y.iloc[i]))
    from imblearn.over_sampling import SMOTE
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
    Xs, ys = SMOTE(sampling_strategy=0.1, random_state=0).fit_resample(imp.transform(X), y)
    m = xgb().fit(Xs, ys)
    yield "SMOTE 10:1 (needs imputation)", lambda Z: m.predict_proba(imp.transform(Z))[:, 1]


def features(parts, groups):
    X, y = parts["train"]
    G = lambda *names: [c for n in names for c in groups[n]]
    every = list(groups)
    sensors = ("level", "shift", "trend", "sister")
    sets = {"usage + context only": ("usage", "context"), "faults only": ("faults",), "raw sensor level only": ("level",),
            "all sensor features": sensors, "sensors + faults": (*sensors, "faults"),
            "sensors + faults + context": (*sensors, "faults", "context"), "ALL": every}
    sets |= {f"ALL minus {g}": [e for e in every if e != g] for g in every}
    for name, use in sets.items():
        cols = G(*use)
        yield f"{name} ({len(cols)})", proba(xgb().fit(X[cols], y), cols)


def models(parts, groups):
    X, y = parts["train"]
    yield "XGBoost", proba(xgb().fit(X, y))
    yield "LightGBM", proba(LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                           subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, n_jobs=JOBS, verbose=-1, random_state=0).fit(X, y))
    rf = RandomForestClassifier(200, min_samples_leaf=10, max_features=0.3, max_samples=0.5, n_jobs=JOBS, random_state=0)
    yield "Random forest", proba(rf.fit(X, y))
    lr = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    yield "Logistic regression", proba(lr.fit(X, y))
    yield "Rule: max sensor shift", lambda Z: Z.max_abs_shift.fillna(0)
    yield "Rule: cycles since install", lambda Z: Z.cycles_since_install


if __name__ == "__main__":
    run, rows = {"balance": balance, "features": features, "models": models}[sys.argv[1]], []
    for seed in SEEDS:
        parts, groups, *_ = prep.dataset(seed)
        for name, score in run(parts, groups):
            rows.append({"seed": seed, "setup": name.split(" 1:")[0], **evaluate(score, parts)})
    r = pd.DataFrame(rows)
    out = r.groupby("setup", sort=False).mean().drop(columns="seed")
    out["val sd"] = r.groupby("setup", sort=False)["val PR-AUC"].std()
    print(out.round(3).to_string())
