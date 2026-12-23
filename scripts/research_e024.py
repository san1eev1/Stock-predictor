"""E-024 (GitHub, research.yml): a rule for the NiftyBees intraday book. Decide at 9:45, hold to
15:15, long or short. The market is the average stock of the universe (9:45 and 15:15 prices for
~10 years; index minute bars are not in the store). Cost 0.12% a round trip (MIS brokerage 0.03%
x2, STT, fees, ETF spread).
Rule: net t >= 2 over all days AND positive over the last 2 years. The five signals are each tried
both ways (10 tries), so the best one also needs t >= sqrt(2 ln 10) = 2.1."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.models import intraday as MI
from stockpredictor.models import trainer as T
from stockpredictor.paper import engine as E

COST = 0.0012
d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
ctx = E.MarketContext.load(d)
f = T.intraday_feats(ctx, d, MI.CLOSE)
# Score first: any extra column in the frame becomes a model input (a first run added "r"
# before this line, so the model was given the answer: t = 43).
scores = MI.walk_forward(f, params=MI.current_params(MI.CLOSE))
f["r"] = f["px_1515"] / f["c30"] - 1
f = f[f["r"].abs() < 0.25]
day = f.groupby("date").agg(r=("r", "mean"), gap=("mkt_gap", "first"), r30=("mkt_r30", "first"),
                            breadth=("breadth30", "first"))
day["breadth"] -= 0.5
day["yesterday"] = day["r"].shift(1)
# do the model's scores lean one way today? (mean score vs its last 60 days)
m = scores.groupby("date")["score"].mean()
day["model_lean"] = m - m.shift(1).rolling(60, min_periods=40).mean()


def t(x):
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


last2 = day.index >= day.index.max() - pd.Timedelta(days=730)
print(f"days {len(day)}; market 9:45->15:15 mean {day.r.mean() * 1e4:+.1f} bp, sd {day.r.std() * 1e4:.0f} bp")
for name in ("gap", "r30", "breadth", "yesterday", "model_lean"):
    for q in (0.0, 0.5):                       # every day / only the stronger half of signals
        s = day[name]
        on = s.abs() >= s.abs().shift(1).rolling(250, min_periods=60).quantile(q)
        for way, sign in (("follow", 1), ("fade", -1)):
            gross = (sign * np.sign(s) * day["r"]).where(on & s.notna())
            net = gross - COST
            ok = "PASS" if t(net) >= 2.1 and net[last2].mean() > 0 else ""
            print(f"{name:10s} {way:6s} q{q}: gross {gross.mean() * 1e4:+5.1f} bp  net "
                  f"{net.mean() * 1e4:+6.1f} (t {t(net):+5.1f})  last2y net {net[last2].mean() * 1e4:+6.1f}"
                  f" (t {t(net[last2]):+4.1f})  days {net.count()} {ok}")
