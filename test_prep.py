import numpy as np
import pandas as pd
import pytest

import prep


@pytest.fixture(scope="module")
def df():
    d = prep.load()
    return d[d.aircraft_id.isin(sorted(d.aircraft_id.unique())[:12])].reset_index(drop=True)


def test_cleaning(df):
    assert not df.duplicated(["install_id", "aircraft_fc"]).any()
    assert not (df[prep.SENSORS] == -999).any().any()
    assert set(df.vendor.dropna()) <= {f"VENDOR_{c}" for c in "ABCD"}


def test_features_do_not_see_the_future(df):
    """Deleting everything after a cut-off must not change any feature before it."""
    cut = pd.Timestamp("2025-01-01")
    past = df[df.snapshot_date < cut].reset_index(drop=True)
    stats = lambda d: (d.snapshot_date < pd.Timestamp("2024-09-01")) & d.label.notna()
    full, _ = prep.features(df, stats(df))
    only_past, _ = prep.features(past, stats(past))
    np.testing.assert_allclose(full[(df.snapshot_date < cut).values].values, only_past.values, rtol=1e-3, atol=1e-3)


def test_split_is_disjoint():
    d = prep.load()
    p = prep.split(d)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for key in ("aircraft_id", "component_sn"):
            assert not set(d[key][p == a]) & set(d[key][p == b])
        assert d.snapshot_date[p == a].max() < d.snapshot_date[p == b].min()
    assert d.label[p != "unused"].notna().all()


def test_explanation_adds_up_to_the_score(df):
    """The parts shown to an engineer must rebuild the model's own log-odds."""
    import explain
    from final import fit_logreg

    train = (df.snapshot_date < prep.VAL_START) & df.label.notna()
    X, groups = prep.features(df, train)
    model, lean = fit_logreg({"train": (X[train], df.label[train].astype(int))}, groups)
    rows = X.loc[~train, lean].head(500)
    total = explain.contributions(model, rows).sum(axis=1) + model[-1].intercept_[0]
    np.testing.assert_allclose(total, model.decision_function(rows), rtol=1e-6, atol=1e-6)
