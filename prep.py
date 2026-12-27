"""Load, clean, split and build features for the mock MRO dataset.

Rule for every feature: it may only use the current and earlier snapshots.
Rule for every statistic (median, MAD, fault-code rate): it is learned from training rows only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
SENSORS = ["vibration_ips", "temperature", "pressure_psi", "current_a"]
SHORT = {"vibration_ips": "vib", "temperature": "temp", "pressure_psi": "pres", "current_a": "curr"}
HORIZON_FC = 30
VAL_START, TEST_START = pd.Timestamp("2025-04-01"), pd.Timestamp("2025-08-01")


def load(path=DATA / "snapshots.parquet"):
    """Read snapshots and fix the errors that need no learned statistic."""
    df = pd.read_parquet(path).drop_duplicates(["install_id", "aircraft_fc"])
    df[SENSORS] = df[SENSORS].mask(df[SENSORS] == -999)
    is_f = df.temperature_unit.eq("F")
    df.loc[is_f, "temperature"] = (df.loc[is_f, "temperature"] - 32) * 5 / 9
    df["vendor"] = df.vendor.str.strip().str.upper().str.replace(" ", "_")
    return df.sort_values(["install_id", "aircraft_fc"], ignore_index=True)


def split(df, seed=0):
    """Return a Series: train / val / test / unused. Separates time, aircraft AND serial number."""
    ac = np.random.default_rng(seed).permutation(np.sort(df.aircraft_id.unique()))
    group = pd.Series("train", index=ac)
    group.iloc[66:90], group.iloc[90:] = "val", "test"
    g = df.aircraft_id.map(group)

    # Purge rows whose 30 FC label window crosses the next time boundary.
    def ends_before(boundary):
        last = df[df.snapshot_date < boundary].groupby("aircraft_id").aircraft_fc.max()
        return df.aircraft_fc + HORIZON_FC <= df.aircraft_id.map(last)

    known = df.label.notna()
    test = known & g.eq("test") & (df.snapshot_date >= TEST_START)
    val = known & g.eq("val") & (df.snapshot_date >= VAL_START) & ends_before(TEST_START)
    val &= ~df.component_sn.isin(df.component_sn[test])
    train = known & g.eq("train") & ends_before(VAL_START)
    train &= ~df.component_sn.isin(df.component_sn[test | val])
    return pd.Series(np.select([train, val, test], ["train", "val", "test"], "unused"), index=df.index)


def features(df, train):
    """Return (X, groups). `train` is a boolean mask: the only rows statistics are learned from."""
    unit = df.install_id
    by_unit = lambda s: s.groupby(unit, sort=False)
    roll = lambda s, n, how, k=1: getattr(by_unit(s).rolling(n, min_periods=k), how)().droplevel(0).reindex(df.index)
    F, G = {}, {}

    def add(group, name, values):
        F[name] = np.asarray(values, dtype="float32")
        G.setdefault(group, []).append(name)

    # --- sensors: scale by component type, reject spikes, smooth, then compare with the unit itself
    nth = by_unit(df.aircraft_fc).cumcount()
    shifts, rejected = {}, 0
    for col in SENSORS:
        n, t = SHORT[col], df[train].groupby("component_type")[col]
        med = t.median()
        mad = (df.loc[train, col] - df.loc[train, "component_type"].map(med)).abs().groupby(df.component_type[train]).median()
        z = (df[col] - df.component_type.map(med)) / (1.4826 * df.component_type.map(mad))
        spike = z.abs() > 20
        rejected = rejected + spike.astype(int)
        z = z.mask(spike)
        level = roll(z, 3, "median")
        # Baseline = median of the unit's first 5 snapshots; undefined until those 5 exist.
        base = by_unit(z.where(nth < 5)).transform("median").where(nth >= 5)
        shift = shifts[n] = level - base
        add("level", f"{n}_level", level)
        add("shift", f"{n}_shift", shift)
        add("trend", f"{n}_trend50", level - by_unit(level).shift(5))
        add("trend", f"{n}_noise", roll(z, 10, "std", 4))
        key = [df.aircraft_id, df.component_type, df.aircraft_fc]
        pair = level.groupby(key)
        both = pair.transform("count").eq(2)
        add("sister", f"{n}_sister_gap", (2 * level - pair.transform("sum")).where(both))

    # --- faults and pilot reports
    rate = df.label[train].astype(float).mean()
    code = df.label[train].astype(float).groupby(df.fault_code[train]).agg(["sum", "count"])
    risk = df.fault_code.map((code["sum"] + 50 * rate) / (code["count"] + 50)).fillna(rate)
    for n, fc in ((3, 30), (10, 100)):
        add("faults", f"fault_{fc}fc", roll(df.fault_count, n, "sum"))
        add("faults", f"pirep_{fc}fc", roll(df.pilot_report_count, n, "sum"))
        add("faults", f"severity_{fc}fc", roll(df.fault_severity, n, "max"))
    add("faults", "fault_code_risk", roll(risk, 3, "max"))

    # --- explicit combinations
    S = pd.DataFrame(shifts).abs()
    add("combo", "max_abs_shift", S.max(axis=1))
    add("combo", "sum_abs_shift", S.sum(axis=1, min_count=1))
    add("combo", "n_sensors_off", (S > 2).sum(axis=1))
    add("combo", "shift_x_fault", S.max(axis=1) * np.log1p(F["fault_30fc"]))

    # --- usage and history
    for c in ["cycles_since_install", "hours_since_install", "cycles_since_new", "prior_unscheduled_removals", "cycles_since_onwing_work"]:
        add("usage", c, df[c])
    for v in ["confirmed_failure", "no_fault_found", "overhaul"]:
        add("usage", f"shop_{v}", df.last_shop_finding.eq(v))

    # --- context and data quality
    for c in ["component_type", "vendor", "aircraft_type", "operator_region"]:
        for v in sorted(df.loc[train, c].dropna().unique()):
            add("context", f"{c}={v}", df[c].eq(v))
    add("context", "oat_c", df.oat_c)
    fitted = df[SENSORS].notna().groupby(df.component_type).transform("mean") > 0.01
    add("context", "missing_share", (df[SENSORS].isna() & fitted).sum(axis=1) / fitted.sum(axis=1))
    add("context", "rejected", rejected)
    return pd.DataFrame(F, index=df.index), G


def dataset(seed=0):
    """Everything an experiment needs: {part: (X, y)}, feature groups, and the full frame."""
    df = load()
    part = split(df, seed)
    X, groups = features(df, part.eq("train"))
    return {p: (X[part == p], df.label[part == p].astype(int)) for p in ("train", "val", "test")}, groups, df, part
