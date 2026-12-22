"""Experiment E-018 (GitHub, research.yml): the model-accuracy report's experiments on the
'until close' intraday model, every variant on the SAME walk-forward days.

Trading rule for scoring: top 3 buys + bottom 3 sells by score, held 9:45 -> 15:15 (the books'
rule), per-position return net of 0.21% round trip (Zerodha). Each variant is compared with
the current settings ("base") by the paired t of the daily net return and of the daily rank IC.
Fixed rule (pre-registered): a variant is worth adopting only if its net mean is above base
with paired t >= 3 (t >= 3 rather than 2: dozens of variants have been tried on this history).

Groups (one GitHub job each; research.yml runs `research_e018_<group>.py`):
  edge     item 2: base over ALL days - gross / net by year and for the last 2 years
  regular  item 4: regularisation box (and the old loose settings for comparison)
  labels   items 3, 5, 6, 10: gauss / zwin / trade(3% stop) labels, two-sided LambdaRank,
           tail weight off
  train    items 7, 8, 9, 11: early stopping on rank IC, window ensemble, same-time-of-day
           features, clustered permutation feature selection
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.models import intraday as MI
from stockpredictor.models import trainer as T
from stockpredictor.paper import engine as E

K = 3
COST = 0.0021
LAST_DAYS = 500

OLD_LOOSE = {"min_data_in_leaf": 100, "feature_fraction": 0.7, "learning_rate": 0.03,
             "lambda_l2": 5.0}
GROUPS = {
    "regular": {
        "old loose (leaf 100, ff 0.7)": OLD_LOOSE,
        "leaf 2000 ff 0.3": {"min_data_in_leaf": 2000, "feature_fraction": 0.3},
        "leaf 5000 ff 0.2": {"min_data_in_leaf": 5000, "feature_fraction": 0.2},
        "leaf 1000 ff 0.2 extra_trees": {"min_data_in_leaf": 1000, "feature_fraction": 0.2,
                                         "extra_trees": True},
        "leaf 2000 ff 0.5 lr 0.01 x1000": {"min_data_in_leaf": 2000, "feature_fraction": 0.5,
                                           "learning_rate": 0.01, "num_rounds": 1000,
                                           "early_stopping": False},
        "leaves 31 leaf 3000 ff 0.3": {"num_leaves": 31, "min_data_in_leaf": 3000,
                                       "feature_fraction": 0.3},
        "leaf 1000 ff 0.1": {"min_data_in_leaf": 1000, "feature_fraction": 0.1},
    },
    "labels": {
        "label gauss": {"label": "gauss"},
        "label zwin": {"label": "zwin"},
        "label trade (3% stop, no target)": {"label": "trade"},
        "two-sided LambdaRank": {"rank_objective": True, "tail_weight": 0.0},
        "tail weight 0": {"tail_weight": 0.0},
        "label gauss + tail 0": {"label": "gauss", "tail_weight": 0.0},
    },
    "train": {
        "early stop on rank IC": {"es_metric": "ic"},
        "window ensemble (all, 750, 250)": {"windows": [0, 750, 250]},
        "same-time-of-day features": {"seasonality": True},
        "permutation top 35": {"top_features": 35, "select": "perm"},
        "gain top 35": {"top_features": 35, "select": "gain"},
    },
}


def tstat(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def daily(scores: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Per day: rank IC, gross and net return per position of the top/bottom K."""
    m = scores.merge(feats[["symbol", "date", "px_1515", "c30"]], on=["symbol", "date"])
    m["r"] = m["px_1515"] / m["c30"] - 1
    m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["score", "r"])
    m = m[m["r"].abs() < 0.25]
    out = []
    for d, g in m.groupby("date"):
        if len(g) < 4 * K:
            continue
        g = g.sort_values("score")
        pos = np.r_[g["r"].iloc[-K:].to_numpy(), -g["r"].iloc[:K].to_numpy()]
        out.append({"date": d, "ic": g["score"].rank().corr(g["r"].rank()),
                    "gross": pos.mean(), "net": pos.mean() - COST,
                    "long": g["r"].iloc[-K:].mean(), "short": -g["r"].iloc[:K].mean()})
    return pd.DataFrame(out).set_index("date")


def line(name: str, d: pd.DataFrame, base: pd.DataFrame | None) -> str:
    s = (f"{name:38s} IC {d['ic'].mean():+.4f} (t {tstat(d['ic']):+5.1f})  "
         f"gross {d['gross'].mean() * 1e4:+6.1f} bp  net {d['net'].mean() * 1e4:+6.1f} bp "
         f"(t {tstat(d['net']):+5.1f})  long {d['long'].mean() * 1e4:+5.1f} short "
         f"{d['short'].mean() * 1e4:+5.1f}  days {len(d)}")
    if base is not None:
        j = d.join(base, rsuffix="_b", how="inner")
        s += (f"  | vs base: net {(j['net'] - j['net_b']).mean() * 1e4:+5.1f} bp "
              f"paired t {tstat(j['net'] - j['net_b']):+5.2f}, IC paired t "
              f"{tstat(j['ic'] - j['ic_b']):+5.2f}")
    return s


def main(group: str) -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
    ctx = E.MarketContext.load(d)
    feats = T.intraday_feats(ctx, d, MI.CLOSE)
    base_params = MI.current_params(MI.CLOSE)
    print(f"E-018 {group}: {feats['date'].nunique()} days, base params {base_params}", flush=True)
    t0 = time.time()
    if group == "edge":
        sc = MI.walk_forward(feats, params=base_params)
        b = daily(sc, feats)
        b["year"] = pd.to_datetime(b.index).year
        print(line("base, all days", b, None))
        for y, g in b.groupby("year"):
            print(line(f"  {y}", g, None))
        last2 = b[b.index >= b.index.max() - pd.Timedelta(days=730)]
        print(line("base, last 2 years", last2, None))
        be = (last2["gross"].mean()) * 1e4
        print(f"break-even round-trip cost, last 2 years: {be:.1f} bp (Zerodha ~21 bp)")
        print(f"done in {time.time() - t0:.0f} s")
        return
    sc = MI.walk_forward(feats, params=base_params, last_days=LAST_DAYS)
    base = daily(sc, feats)
    print(line("base (current settings)", base, None), flush=True)
    for name, change in GROUPS[group].items():
        t1 = time.time()
        try:
            sc = MI.walk_forward(feats, params={**base_params, **change}, last_days=LAST_DAYS)
            print(line(name, daily(sc, feats), base) + f"  [{time.time() - t1:.0f} s]", flush=True)
        except Exception as exc:        # one broken variant must not lose the others
            print(f"{name:38s} FAILED: {exc}", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(Path(sys.argv[0]).stem.replace("research_e018_", "") if "_e018_" in sys.argv[0]
         else (sys.argv[2] if len(sys.argv) > 2 else "edge"))
