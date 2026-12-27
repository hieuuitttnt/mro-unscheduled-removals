"""Example predictions of the recommended model, with reasons. Run: python explain.py   (writes out/examples.csv)

The model is linear, so a score splits exactly into parts: coefficient x (value - training mean) / training SD.
Parts are added up by signal and given in log-odds. Above 0 raises the risk compared with an average training row.
Examples are chosen by a fixed rule, not by hand: the row with the median score in each outcome group of test split 0.
"""
import numpy as np
import pandas as pd

import prep
from final import OUT, fit_logreg

BUDGET = 0.04
SIGNALS = {"vib": "vibration", "temp": "temperature", "pres": "pressure", "curr": "current"}


def contributions(model, X):
    """Log-odds contribution of each signal for each row. Rows add up to log-odds minus the intercept."""
    imputer, scaler, lr = model
    z = scaler.transform(imputer.transform(X))
    parts = pd.DataFrame(z * lr.coef_[0], index=X.index, columns=X.columns)
    return parts.T.groupby([SIGNALS.get(c.split("_")[0], "faults") for c in X.columns]).sum().T


def median_row(score):
    return score.sort_values().index[(len(score) - 1) // 2]


def main():
    parts, groups, df, _ = prep.dataset(0)
    model, lean = fit_logreg(parts, groups)
    score = lambda X: pd.Series(model.predict_proba(X[lean])[:, 1], index=X.index)
    (Xt, y), limit = parts["test"], np.quantile(score(parts["val"][0]), 1 - BUDGET)
    p = score(Xt)
    alert, why = p > limit, contributions(model, Xt[lean])

    rem = pd.read_parquet(prep.DATA / "removals.parquet")
    rem = rem[rem.removal_type == "unscheduled"].set_index("install_id").aircraft_fc
    left = df.install_id.map(rem) - df.aircraft_fc

    outcomes = {"correct alert": alert & y.eq(1), "false alert": alert & y.eq(0), "missed removal": ~alert & y.eq(1), "correct no alert": ~alert & y.eq(0)}
    rows = []
    for name, mask in outcomes.items():
        i = median_row(p[mask])
        rows.append({"outcome": name, "rows in group": int(mask.sum()), "component": df.component_type[i], "install_id": df.install_id[i], "date": df.snapshot_date[i].date(),
                     "score": p[i], "threshold": limit, "FC to unscheduled removal": left[i], **why.loc[i], **Xt.loc[i, [f"{s}_shift" for s in SIGNALS] + ["fault_30fc", "fault_100fc", "severity_100fc"]]})
    ex = pd.DataFrame(rows)
    ex.to_csv(OUT / "examples.csv", index=False)
    print(ex.set_index("outcome").T.to_string())

    print(f"\nmissed rows with no fault in 100 FC: {100 * Xt.fault_100fc[outcomes['missed removal']].eq(0).mean():.1f}%")

    # All six splits, from the scores saved by final.py. Row numbers match prep.load().
    t = pd.concat(map(pd.read_parquet, sorted(OUT.glob("final_?.parquet"))))
    assert t.install_id.eq(df.install_id[t.index]).all()
    false = t["LogReg|0.04"] & t.y.eq(0)
    wait = left[t.index[false]]
    print(f"false alerts, six splits: {len(wait)}")
    for fc in (60, 100):
        print(f"  unit had an unscheduled removal within {fc} FC: {100 * wait.le(fc).mean():.1f}%   (all rows with label 0: {100 * left[t.index[t.y.eq(0)]].le(fc).mean():.1f}%)")
    print("alerts per 100 by split:", (100 * t.groupby("seed")["LogReg|0.04"].mean()).round(2).tolist())


if __name__ == "__main__":
    main()
