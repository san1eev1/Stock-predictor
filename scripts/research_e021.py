"""E-021 (GitHub, research.yml): can the cash intraday books pay after costs by trading only
on strong-signal days, combined with sell-heavy mixes? (E-016 found strong days profitable at
high costs over all years; E-018 found the edge decayed below cash costs in 2025-26.)

Signal strength per day = mean score of the top 3 minus mean score of the bottom 3; a day is
traded only if its strength is above the q-quantile of the PREVIOUS 60 days (no look-ahead).
Reported per mix and cost: average P&L per CALENDAR day per rupee of book (skipped days count
as 0, so skipping is judged fairly), share of days traded, by year and last 2 years, t-stats.
Pre-registered rule: a setting is applied to the cash books only if its last-2-years daily
P&L is positive with t >= 2 AND it beats the current every-day 3+3 with paired t >= 2.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.models import intraday as MI
from stockpredictor.models import trainer as T
from stockpredictor.paper import engine as E

MIXES = [(3, 3), (1, 3), (0, 3), (2, 3)]
QS = [0.0, 0.5, 0.7, 0.8]
COSTS = {"cash 0.21%": 0.0021, "cash 0.13%": 0.0013, "futures 0.10%": 0.0010}

d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
ctx = E.MarketContext.load(d)
feats = T.intraday_feats(ctx, d, MI.CLOSE)
scores = MI.walk_forward(feats, params=MI.current_params(MI.CLOSE))
m = scores.merge(feats[["symbol", "date", "px_1515", "c30"]], on=["symbol", "date"])
m["r"] = m["px_1515"] / m["c30"] - 1
m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["score", "r"])
m = m[m["r"].abs() < 0.25]


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


rows = []
for day, g in m.groupby("date"):
    g = g.sort_values("score")
    rec = {"date": day, "strength": g["score"].iloc[-3:].mean() - g["score"].iloc[:3].mean()}
    for nl, ns in MIXES:
        pos = np.r_[g["r"].iloc[len(g) - nl:].to_numpy() if nl else [],
                    -g["r"].iloc[:ns].to_numpy() if ns else []]
        rec[f"{nl}+{ns}"] = pos.mean()        # gross per position = per rupee of the book
    rows.append(rec)
D = pd.DataFrame(rows).set_index("date").sort_index()
D["year"] = pd.to_datetime(D.index).year
last2 = D.index >= D.index.max() - pd.Timedelta(days=730)
ref = D["strength"].shift(1).rolling(60, min_periods=40)
print(f"days {len(D)}", flush=True)

for cname, c in COSTS.items():
    print(f"\n== {cname}: P&L per calendar day per rupee (bp), share of days traded ==")
    print("setting        " + "  ".join(str(y) for y in sorted(D["year"].unique()))
          + "     last2y (t)        all (t)    traded")
    base = (D["3+3"] - c)
    for nl, ns in MIXES:
        for q in QS:
            on = pd.Series(True, index=D.index) if q == 0 else D["strength"] > ref.quantile(q)
            pnl = ((D[f"{nl}+{ns}"] - c) * on).fillna(0.0)
            by = "  ".join(f"{pnl[D['year'] == y].mean() * 1e4:+5.1f}" for y in sorted(D["year"].unique()))
            diff = pnl - base
            print(f"{nl}+{ns} q{q:.1f}     {by}   {pnl[last2].mean() * 1e4:+5.2f} ({tstat(pnl[last2]):+4.1f})"
                  f"   {pnl.mean() * 1e4:+5.2f} ({tstat(pnl):+4.1f})   {on[last2].mean():.0%}"
                  f"   vs 3+3 daily: last2y paired t {tstat(diff[last2]):+4.1f}")
