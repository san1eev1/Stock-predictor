"""E-022 (GitHub, research.yml): new strategies that could pay after costs in cheap vehicles
(index / stock futures), from daily open-high-low-close only. Pre-registered rule: a strategy
earns a paper book only if its net daily return has t >= 3 over all years AND is positive over
the last 2 years. Survivorship caveat: stocks are today's universe (biases long-only results up;
market-neutral ones much less).

Costs per round trip: Nifty futures 0.07% (STT 0.05% on sell, fees, ~1 tick); stock futures
0.10% (STT, fees, ~0.02% half-spread each way).

  A  Nifty overnight vs intraday: close -> next open and open -> close, by year; long Nifty
     futures overnight every day, and only after a down day (Indian evidence: returns arrive
     overnight, the day session drifts down).
  B  Nifty gap fade: when the Nifty opens > 0.5% away from yesterday's close, trade towards the
     close (open -> close), and the gap-continuation alternative.
  C  Overnight cross-sectional reversal (stocks): at the close, buy the 5 biggest open->close
     losers and short the 5 biggest gainers; exit at the next open (and the momentum mirror).
  D  Weekly reversal, market-neutral (stock futures): every 5 days buy the 10 worst 5-day
     performers, short the 10 best, hold 5 days; plus the industry-relative version (each stock
     vs its industry's median), which removes sector moves (a light form of pairs trading).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.paper import engine as E

NIFTY_COST, STOCK_COST = 0.0007, 0.0010
d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
ctx = E.MarketContext.load(d)
daily = ctx.daily.sort_values(["symbol", "date"])
ix = ctx.indices[ctx.indices["symbol"] == "NIFTY50"].set_index("date").sort_index()
last2 = lambda s: s[s.index >= s.index.max() - pd.Timedelta(days=730)]  # noqa: E731


def t(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


def report(name, s, per_year=True):
    s = s.dropna()
    s.index = pd.to_datetime(s.index)
    l2 = last2(s)
    verdict = "PASS" if t(s) >= 3 and l2.mean() > 0 else "fail"
    print(f"{name:52s} all {s.mean() * 1e4:+6.1f} bp (t {t(s):+5.1f})  last2y {l2.mean() * 1e4:+6.1f}"
          f" (t {t(l2):+4.1f})  n {len(s)}  {verdict}", flush=True)
    if per_year:
        by = s.groupby(s.index.year).mean() * 1e4
        print("      " + "  ".join(f"{y}:{v:+.0f}" for y, v in by.items()))


print(f"Nifty days {len(ix)}, stocks {daily['symbol'].nunique()}, "
      f"{daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d}\n")

# --- A. Nifty overnight vs intraday ---------------------------------------------------------
on = ix["open"] / ix["close"].shift(1) - 1
day = ix["close"] / ix["open"] - 1
print("A. Nifty overnight vs intraday (gross, then strategies net of 0.07%)")
report("  overnight return (gross)", on)
report("  open -> close return (gross)", day)
report("  long Nifty futures overnight, every day (net)", on - NIFTY_COST)
report("  ... only after a down day session (net)", (on - NIFTY_COST).where(day.shift(1) < 0))
report("  short Nifty futures open -> close, every day (net)", -day - NIFTY_COST)

# --- B. Nifty gap fade ---------------------------------------------------------------------
print("\nB. Nifty gap > 0.5%: open -> close (net 0.07%)")
gap = on
fade = (-np.sign(gap) * day - NIFTY_COST).where(gap.abs() > 0.005)
report("  fade the gap", fade)
report("  follow the gap", (np.sign(gap) * day - NIFTY_COST).where(gap.abs() > 0.005))

# --- C. Overnight cross-sectional reversal (stocks) -------------------------------------------
print("\nC. Stocks overnight: rank by today's open->close, hold close -> next open (net 0.10%)")
p = daily.pivot_table(index="date", columns="symbol", values=["open", "close"])
o, c = p["open"], p["close"]
intra = c / o - 1
nxt_on = o.shift(-1) / c - 1
rows_rev, rows_mom = {}, {}
for dt in intra.index[:-1]:
    r, n = intra.loc[dt].dropna(), nxt_on.loc[dt]
    r = r[r.index.isin(n.dropna().index)]
    if len(r) < 50:
        continue
    lo, hi = r.nsmallest(5).index, r.nlargest(5).index
    rev = np.r_[n[lo].to_numpy(), -n[hi].to_numpy()]
    rev = rev[np.abs(rev) < 0.25]
    rows_rev[dt] = rev.mean() - STOCK_COST
    rows_mom[dt] = -rev.mean() - STOCK_COST
report("  reversal: buy losers, short gainers (net)", pd.Series(rows_rev))
report("  momentum: buy gainers, short losers (net)", pd.Series(rows_mom))

# --- D. Weekly reversal, market-neutral --------------------------------------------------------
print("\nD. Weekly reversal, 10 + 10, hold 5 days, market-neutral (net 0.10% a round trip)")
ind = dict(zip(ctx.universe["symbol"], ctx.universe["industry"]))
r5 = c / c.shift(5) - 1
f5 = c.shift(-5) / c - 1
plain, rel = {}, {}
for dt in r5.index[5:-5:5]:
    past, fut = r5.loc[dt].dropna(), f5.loc[dt]
    past = past[past.index.isin(fut.dropna().index)]
    if len(past) < 50:
        continue
    lo, hi = past.nsmallest(10).index, past.nlargest(10).index
    x = np.r_[fut[lo].to_numpy(), -fut[hi].to_numpy()]
    plain[dt] = x[np.abs(x) < 0.5].mean() - STOCK_COST
    grp = pd.Series({s: ind.get(s, "other") for s in past.index})
    adj = past - past.groupby(grp).transform("median")
    lo, hi = adj.nsmallest(10).index, adj.nlargest(10).index
    x = np.r_[fut[lo].to_numpy(), -fut[hi].to_numpy()]
    rel[dt] = x[np.abs(x) < 0.5].mean() - STOCK_COST
report("  plain weekly reversal (per 5-day holding, net)", pd.Series(plain))
report("  industry-relative weekly reversal (net)", pd.Series(rel))
