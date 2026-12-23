"""E-023 (GitHub, research.yml): does the close model's edge keep going after 15:15? Costs are
paid once per trade, so if the picks keep moving their way overnight, holding longer (as stock
futures, which can be held overnight on margin) spreads the same cost over more edge.

Same walk-forward scores as E-018/E-020 (each month predicted by a model trained only on earlier
months). Picks made at 9:45; exit at 15:15 (today's books), next open, next close, close two
days later. Mixes 3+3 and 0+3 / 1+3. Net of stock futures costs 0.10% a round trip.
Pre-registered rule: a longer hold replaces 15:15 for the futures book only if its net return
per position is higher with paired t >= 3 over all years AND higher over the last 2 years.
(Risk note: overnight holds carry gap risk; the per-day volatility is printed.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.models import intraday as MI
from stockpredictor.models import trainer as T
from stockpredictor.paper import engine as E

COST = 0.0010
d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
ctx = E.MarketContext.load(d)
feats = T.intraday_feats(ctx, d, MI.CLOSE)
scores = MI.walk_forward(feats, params=MI.current_params(MI.CLOSE))
m = scores.merge(feats[["symbol", "date", "px_1515", "c30"]], on=["symbol", "date"])

daily = ctx.daily.sort_values(["symbol", "date"]).copy()
g = daily.groupby("symbol")
daily["next_open"] = g["open"].shift(-1)
daily["next_close"] = g["close"].shift(-1)
daily["close_2d"] = g["close"].shift(-2)
m = m.merge(daily[["symbol", "date", "next_open", "next_close", "close_2d"]],
            on=["symbol", "date"], how="left")
EXITS = {"15:15": "px_1515", "next open": "next_open", "next close": "next_close",
         "close +2d": "close_2d"}
for k, col in EXITS.items():
    m[k] = m[col] / m["c30"] - 1
m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["score", *EXITS])
for k in EXITS:
    m = m[m[k].abs() < 0.4]


def t(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


rows = []
for day, grp in m.groupby("date"):
    grp = grp.sort_values("score")
    rec = {"date": day}
    for nl, ns in ((3, 3), (1, 3), (0, 3)):
        for k in EXITS:
            pos = np.r_[grp[k].iloc[len(grp) - nl:].to_numpy() if nl else [],
                        -grp[k].iloc[:ns].to_numpy()]
            rec[f"{nl}+{ns} {k}"] = pos.mean() - COST
    rows.append(rec)
D = pd.DataFrame(rows).set_index("date")
D.index = pd.to_datetime(D.index)
last2 = D.index >= D.index.max() - pd.Timedelta(days=730)
print(f"days {len(D)}  (net of {COST:.2%} per round trip, per position)\n")
for mix in ("3+3", "1+3", "0+3"):
    base = D[f"{mix} 15:15"]
    for k in EXITS:
        s = D[f"{mix} {k}"]
        by = "  ".join(f"{y}:{v * 1e4:+.0f}" for y, v in s.groupby(s.index.year).mean().items())
        diff = s - base
        print(f"{mix} exit {k:10s} all {s.mean() * 1e4:+6.1f} bp (t {t(s):+5.1f})  last2y "
              f"{s[last2].mean() * 1e4:+6.1f} (t {t(s[last2]):+4.1f})  sd {s.std() * 1e4:5.0f}  "
              f"vs 15:15: all paired t {t(diff):+5.1f}, last2y {diff[last2].mean() * 1e4:+5.1f} bp")
        print(f"      {by}")
