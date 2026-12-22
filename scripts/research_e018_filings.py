"""E-018 item 12 (GitHub, research.yml): what each kind of NSE filing did to the price.

Every NSE corporate announcement for the universe over the last ~3 years, sorted into event
types (taxonomy below), point-in-time: a filing before 9:15 belongs to that day, one during
market hours also to that day (its day-0 move then includes the pre-filing part), one after
15:30 to the next trading day. For each type: the abnormal return vs the Nifty on day 0
(previous close -> event-day close) and the drift that could still be traded AFTER the event
day (event-day close -> 5 trading days later), mean, t-stat and count; split by the filing's
tone words (data/announcements.prior_tone) and fresh vs repeat (same stock and type in the
previous 5 trading days).

A type is a candidate long-term feature or buy veto only if its post-event drift is
significant (|t| >= 3) and larger than a round trip (~0.3% delivery).
"""
from __future__ import annotations

import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from stockpredictor.data import announcements as A
from stockpredictor.data import ipo as IPO
from stockpredictor.paper import engine as E

TAXONOMY = [   # (type, regex on category + summary), first match wins
    ("results", r"financial result|outcome of board meeting.*result|quarterly result|audited"),
    ("order_win", r"\border\b|contract|letter of award|\bLoA\b|bagged|secured"),
    ("rating_down", r"downgrad|rating.*(revised|lowered).*(negative|down)|watch.*negative"),
    ("rating_up", r"upgrad|rating.*(revised|raised).*(positive|up)|outlook.*positive"),
    ("rating_other", r"credit rating"),
    ("acquisition", r"acqui|amalgamation|merger|takeover|scheme of arrangement"),
    ("fund_raise", r"\bQIP\b|preferential|rights issue|fund rais|allotment of (equity|warrant)"),
    ("buyback", r"buy ?back"),
    ("dividend_bonus_split", r"dividend|bonus|sub-division|split"),
    ("pledge", r"pledge|encumbrance"),
    ("regulatory", r"\bSEBI\b|penalt|show cause|adjudicat|tax demand|GST|income tax|search|raid"),
    ("management", r"resign|appointment|cessation|managing director|\bCEO\b|\bCFO\b"),
    ("capacity_launch", r"commission|capacity|plant|launch|expansion|new product"),
    ("litigation", r"litigation|court|tribunal|NCLT|arbitration|insolvency"),
]


def classify(category: str, summary: str) -> str:
    text = f"{category} {summary}"
    for name, rx in TAXONOMY:
        if re.search(rx, text, re.I):
            return name
    return "other"


def tstat(x) -> float:
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "market-data")
    ctx = E.MarketContext.load(d)
    universe = set(ctx.universe["symbol"])
    close = ctx.daily.pivot_table(index="date", columns="symbol", values="close").sort_index()
    nifty = ctx.indices[ctx.indices["symbol"] == "NIFTY50"].set_index("date")["close"].sort_index()
    days = close.index
    s = IPO.session()
    end = date.today() - timedelta(days=7)
    start = end - timedelta(days=3 * 365)
    parts, day, t0 = [], start, time.time()
    while day <= end:                        # one week per request
        stop = min(day + timedelta(days=6), end)
        for attempt in range(3):
            try:
                f = A.fetch(s, day, stop)
                parts.append(f[f["symbol"].isin(universe)])
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"{day}: {exc}", flush=True)
                time.sleep(3)
                s = IPO.session()
        day = stop + timedelta(days=1)
        time.sleep(0.6)
    f = pd.concat(parts, ignore_index=True).drop_duplicates()
    print(f"{len(f):,} filings for {f['symbol'].nunique()} stocks in {time.time() - t0:.0f} s",
          flush=True)
    f["type"] = [classify(c, x) for c, x in zip(f["category"], f["summary"])]
    f["tone"] = [A.prior_tone(c, x) for c, x in zip(f["category"], f["summary"])]
    t = pd.to_datetime(f["time"])
    after = t.dt.hour * 60 + t.dt.minute > 15 * 60 + 30
    cal = t.dt.normalize() + pd.to_timedelta(after.astype(int), unit="D")
    pos = np.searchsorted(days.values, cal.values.astype("datetime64[ns]"))
    f["d0"] = pos
    f = f[(f["d0"] > 0) & (f["d0"] < len(days) - 6)]
    f = f.sort_values("time")
    # fresh vs repeat: same stock and type in the previous 5 trading days
    f["repeat"] = f.groupby(["symbol", "type"])["d0"].diff().le(5)
    lr = np.log(close).diff()
    ln = np.log(nifty.reindex(days)).diff()
    ab = lr.sub(ln, axis=0)
    cum = ab.cumsum()

    def car(row, a, b):
        sym = row.symbol
        if sym not in cum:
            return np.nan
        c = cum[sym].to_numpy()
        return c[row.d0 + b] - c[row.d0 + a - 1] if row.d0 + a - 1 >= 0 else np.nan
    f["day0"] = [car(r, 0, 0) for r in f.itertuples()]
    f["post5"] = [car(r, 1, 5) for r in f.itertuples()]
    f = f.replace([np.inf, -np.inf], np.nan).dropna(subset=["day0", "post5"])
    f = f[(f["day0"].abs() < 0.5) & (f["post5"].abs() < 0.5)]

    def table(g: pd.DataFrame, label: str) -> None:
        print(f"{label:34s} n {len(g):6d}  day0 {g['day0'].mean() * 100:+6.2f}% "
              f"(t {tstat(g['day0']):+5.1f})  post 1-5d {g['post5'].mean() * 100:+6.2f}% "
              f"(t {tstat(g['post5']):+5.1f})")

    print("\nBy type (abnormal vs Nifty):")
    for name, g in f.groupby("type"):
        table(g, name)
    print("\nBy type and tone words:")
    for (name, tone), g in f.groupby(["type", np.sign(f["tone"])]):
        if len(g) >= 30:
            table(g, f"{name} tone {int(tone):+d}")
    print("\nFresh vs repeat:")
    for (name, rep), g in f.groupby(["type", "repeat"]):
        if len(g) >= 30:
            table(g, f"{name} {'repeat' if rep else 'fresh'}")
    print("\nBy timing:")
    mins = pd.to_datetime(f["time"]).dt.hour * 60 + pd.to_datetime(f["time"]).dt.minute
    for lab, m in (("before 9:15", mins < 555), ("market hours", (mins >= 555) & (mins <= 930)),
                   ("after 15:30", mins > 930)):
        table(f[m], lab)


if __name__ == "__main__":
    main()
