import numpy as np
import pandas as pd

from stockpredictor.models import engine


def _data(days=80, n=60, seed=0):
    rng = np.random.default_rng(seed)
    d = np.repeat(pd.bdate_range("2024-01-01", periods=days), n)
    x1, x2 = rng.normal(size=len(d)), rng.normal(size=len(d))
    y = 0.6 * x1 + rng.normal(size=len(d))
    df = pd.DataFrame({"date": d, "x1": x1, "x2": x2, "x1_copy": x1 + 0.01 * x2, "y": y})
    df["target"] = df.groupby("date")["y"].rank(pct=True)
    return df


BASE = dict(objective="regression", learning_rate=0.1, num_leaves=7, min_data_in_leaf=50,
            verbose=-1, num_rounds=40, early_stopping=False)


def _ic(model, df, cols):
    p = pd.Series(model.predict(df[cols].astype(np.float32)), index=df.index)
    return df.assign(p=p).groupby("date").apply(
        lambda g: g["p"].rank().corr(g["y"].rank()), include_groups=False).mean()


def test_two_sided_rank_window_ensemble_and_ic_stopping(tmp_path):
    df = _data()
    cols = ["x1", "x2"]
    m = engine.fit(df, cols, {**BASE, "rank_objective": True, "windows": [0, 40]})
    assert len(m.boosters) == 2 and len(m.short) == 2          # best + worst rankers per window
    assert _ic(m, df, cols) > 0.3
    m.save(tmp_path)
    back = engine.Ensemble.load(tmp_path)
    assert len(back.short) == 2
    assert np.allclose(back.predict(df[cols].astype(np.float32)), m.predict(df[cols].astype(np.float32)))
    e = engine.fit(df, cols, {**BASE, "early_stopping": True, "es_metric": "ic"})
    assert _ic(e, df, cols) > 0.3


def test_permutation_selection_keeps_the_signal():
    df = _data()
    keep = engine.select_features_perm(df, ["x2", "x1", "x1_copy"], BASE, None, 2)
    assert "x2" not in keep          # noise dropped; the correlated pair shares importance


def test_regularisation_floor():
    p = engine.regularised({"min_data_in_leaf": 100, "feature_fraction": 0.8})
    assert p["min_data_in_leaf"] == engine.MIN_LEAF and p["feature_fraction"] == 0.5


def test_labels_and_seasonality_have_no_look_ahead():
    from stockpredictor.features import intraday as FI

    days = pd.bdate_range("2024-01-01", periods=30)
    rows = []
    for i, d in enumerate(days):
        for s in "AB":
            rows.append({"symbol": s, "date": d, "c30": 100.0, "px_1230": 101.0 + i,
                         "px_1515": 102.0 + i, "open": 99.0, "close": 102.0 + i, "gap": 0.01})
    s = pd.DataFrame(rows)
    out = FI.add_seasonality(s, "px_1515")
    # the 5-day average on day k uses days k-5..k-1 only
    k = 10
    row = out[(out["symbol"] == "A") & (out["date"] == days[k])].iloc[0]
    expect = np.mean([(102.0 + j) / 100 - 1 for j in range(k - 5, k)])
    assert abs(row["seas_day_5"] - expect) < 1e-12
    assert "seas_day_5" not in FI.feature_columns(out)
    assert "seas_day_5" in FI.feature_columns(out, {"seasonality": True})
