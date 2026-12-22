"""E-020 (GitHub, research.yml): which buy/sell mix and which vehicle can make the intraday
picks pay after costs, given E-018 (the close model's edge fell to +19 bp gross per position
over the last 2 years and +14 bp in 2026, below cash costs of ~21 bp).

On the 'until close' model's walk-forward scores over all days (each month predicted by a model
trained only on earlier months), held 9:45 -> 15:15:
  - mixes (buys, sells): (3,3) (2,3) (1,3) (0,3) (3,2) (3,0) (2,2) (0,2) (0,1)
  - costs: cash 0.21% (Zerodha MIS incl. 0.1% assumed slippage), cash with measured-size
    slippage 0.13%, stock futures 0.10% (STT 0.05%, fees, ~0.02% half-spread each way)
  - market drift: the average stock's 9:45 -> 15:15 move per year (shorts gain when it is
    negative), and the shorts' edge vs that drift (stock picking vs market drift)
Per-position net return, by year and for the last 2 years; t-stats on daily means.
Fixed rule: a mix replaces 3+3 only if its last-2-years daily net P&L per rupee is higher
with paired t >= 3 AND it is also higher over all years.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.models import intraday as MI
from stockpredictor.models import trainer as T
from stockpredictor.paper import engine as E

MIXES = [(3, 3), (2, 3), (1, 3), (0, 3), (3, 2), (3, 0), (2, 2), (0, 2), (0, 1)]
COSTS = {"cash 0.21%": 0.0021, "cash 0.13%": 0.0013, "futures 0.10%": 0.0010}

d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
ctx = E.MarketContext.load(d)
feats = T.intraday_feats(ctx, d, MI.CLOSE)
scores = MI.walk_forward(feats, params=MI.current_params(MI.CLOSE))
m = scores.merge(feats[["symbol", "date", "px_1515", "c30"]], on=["symbol", "date"])
m["r"] = m["px_1515"] / m["c30"] - 1
m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["score", "r"])
m = m[m["r"].abs() < 0.25]
print(f"days {m['date'].nunique()}", flush=True)


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


rows = []
for day, g in m.groupby("date"):
    g = g.sort_values("score")
    rec = {"date": day, "drift": g["r"].mean()}
    for nl, ns in MIXES:
        pos = np.r_[g["r"].iloc[len(g) - nl:].to_numpy() if nl else [],
                    -g["r"].iloc[:ns].to_numpy() if ns else []]
        rec[f"{nl}+{ns}"] = pos.mean()                 # gross per position (equal capital)
    rec["short_vs_drift"] = (-g["r"].iloc[:3]).mean() + g["r"].mean()
    rec["long_vs_drift"] = g["r"].iloc[-3:].mean() - g["r"].mean()
    rows.append(rec)
D = pd.DataFrame(rows).set_index("date")
D["year"] = pd.to_datetime(D.index).year
last2 = D.index >= D.index.max() - pd.Timedelta(days=730)

print("\nMarket drift (average stock 9:45 -> 15:15) and picks vs drift, bp per position:")
for y, g in D.groupby("year"):
    print(f"  {y}: drift {g['drift'].mean() * 1e4:+6.1f}  longs vs drift "
          f"{g['long_vs_drift'].mean() * 1e4:+6.1f}  shorts vs drift {g['short_vs_drift'].mean() * 1e4:+6.1f}")

for cname, c in COSTS.items():
    print(f"\n== Net per position at {cname} (bp, t) ==")
    hdr = "mix    " + "  ".join(f"{y}" for y in sorted(D["year"].unique())) + "   last2y        all"
    print(hdr)
    for nl, ns in MIXES:
        k = f"{nl}+{ns}"
        net = D[k] - c
        by = "  ".join(f"{net[D['year'] == y].mean() * 1e4:+5.0f}" for y in sorted(D["year"].unique()))
        print(f"{k:6s} {by}   {net[last2].mean() * 1e4:+5.1f} ({tstat(net[last2]):+4.1f})  "
              f"{net.mean() * 1e4:+5.1f} ({tstat(net):+4.1f})")
    base = D["3+3"] - c
    for nl, ns in MIXES[1:]:
        k = f"{nl}+{ns}"
        diff = (D[k] - c) - base
        print(f"  {k} vs 3+3: last2y {diff[last2].mean() * 1e4:+5.1f} bp (paired t "
              f"{tstat(diff[last2]):+4.1f}), all {diff.mean() * 1e4:+5.1f} (t {tstat(diff):+4.1f})")
