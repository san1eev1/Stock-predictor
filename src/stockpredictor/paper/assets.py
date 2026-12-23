"""Gold and silver paper book, through their NSE ETFs (GoldBees, SilverBees): two strategies
side by side with ₹1 lakh each. (NiftyBees is traded intraday, in its own book: paper/lab.py.)

  hold   half of the money in each ETF, bought on the first day and never sold
  trend  each half is invested only while the ETF closed above its 200-day average the day
         before (Faber 2007, "A Quantitative Approach to Tactical Asset Allocation": the same
         long-run return with much smaller drawdowns); otherwise that half waits in cash

Fills: the day's close, on the previous close's signal (no look-ahead), whole units, delivery
costs at Zerodha's rates (no brokerage, no STT on metal ETFs; stamp duty, exchange fee, DP
charge, 0.05% slippage). The book is a pure function of daily closes from its start
date, so it is rebuilt from prices every time: right whether or not the Mac was on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from stockpredictor.config import DATA_DIR
from stockpredictor.costs import DeliveryCosts

log = logging.getLogger(__name__)

ASSETS = {"GOLDBEES": "Gold (GoldBees)", "SILVERBEES": "Silver (SilverBees)"}
START = date(2026, 12, 23)                # the paper book's first day
CAPITAL = 100_000.0
SMA_DAYS = 200
SPLIT_FACTORS = (4, 5, 10, 20, 25, 50, 100)
STRATEGIES = {"hold": "Buy and hold", "trend": "Trend filter (200-day average)"}
COSTS = DeliveryCosts(stt_pct=0.0)        # gold / silver ETFs: no STT


@dataclass
class Book:
    equity: pd.Series          # daily value of the whole book
    trades: pd.DataFrame       # date, asset, side, units, price, costs
    units: dict[str, int]      # held now
    cash: float
    signal: dict[str, bool]    # trend: in the market tomorrow? (hold: always True)


def adjust_splits(close: pd.Series, jump: float = 3.0) -> pd.Series:
    """Yahoo's closes for these ETFs are broken around GoldBees' Dec 2019 1:100 unit split:
    three days divided by the factor a second time. Any one-day jump
    beyond `jump`x either way is treated as a split, and every earlier price is rescaled by the
    nearest standard factor, which repairs both bad stretches and unadjusted splits. No ETF
    moves 3x in a day."""
    import math

    s = close.dropna().astype(float).copy()
    ratio = s / s.shift(1)
    for d in ratio.index[(ratio < 1 / jump) | (ratio > jump)][::-1]:
        r = ratio.at[d]
        # the nearest standard split factor (that day's own price move blurs the ratio)
        f = min(SPLIT_FACTORS, key=lambda x: abs(math.log(x) - abs(math.log(r))))
        k = f if r < 1 else 1 / f
        s.loc[s.index < d] = s.loc[s.index < d] / k
    return s.reindex(close.index)


def prices(start: str = "2008-01-01") -> pd.DataFrame:
    """Daily closes of the ETFs, from Yahoo."""
    import yfinance as yf

    df = yf.download([f"{a}.NS" for a in ASSETS], start=start, interval="1d", progress=False, auto_adjust=True,
                     group_by="ticker", threads=True)
    raw = {}
    for a in ASSETS:
        try:
            raw[a] = df[f"{a}.NS"]["Close"]
        except KeyError:
            pass
    p = pd.DataFrame(raw)
    p.index = pd.to_datetime(p.index).tz_localize(None).normalize()
    return fill_gaps(p).apply(adjust_splits).dropna(how="all")


def fill_gaps(px: pd.DataFrame, today: date | None = None, fetch=None,
              path: Path = DATA_DIR / "cache" / "metal_gaps.csv") -> pd.DataFrame:
    """Yahoo drops whole days for these ETFs, sometimes days it had before. The last two weeks'
    missing weekdays come from NSE's official file and are kept on disk, so a later Yahoo gap
    cannot change the book's history."""
    if fetch is None:
        from stockpredictor.data.bhav import fetch
    today = pd.Timestamp(today or date.today())
    if path.exists():
        px = px.combine_first(pd.read_csv(path, index_col=0, parse_dates=True))
    found = {}
    for d in pd.bdate_range(today - pd.Timedelta(days=14), today - pd.Timedelta(days=1)):
        if d in px.index and px.loc[d].notna().all():
            continue
        try:
            day = fetch(d.date())                       # None: holiday
        except Exception as exc:
            log.warning("NSE daily file for %s failed: %s", d.date(), exc)
            continue
        if day is not None:
            found[d] = day.set_index("symbol")["close"].reindex(list(ASSETS))
    if found:
        new = pd.DataFrame(found).T
        old = pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else new.iloc[:0]
        path.parent.mkdir(parents=True, exist_ok=True)
        new.combine_first(old).to_csv(path)
        px = px.combine_first(new)
    return px.sort_index()


def _signals(px: pd.DataFrame, assets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per ETF on its own trading days (one may lack a day the other has): the 200-day
    average and whether the PREVIOUS trading day closed above it."""
    above, sma = {}, {}
    for a in assets:
        s = px[a].dropna()
        m = s.rolling(SMA_DAYS, min_periods=SMA_DAYS).mean()
        sma[a] = m.reindex(px.index).ffill()
        above[a] = (s > m).where(m.notna(), False).shift(1).reindex(px.index).ffill()
    return pd.DataFrame(above), pd.DataFrame(sma)


def _last_above(close: pd.Series, sma: pd.Series) -> bool:
    c = close.dropna()
    return bool(len(c) and pd.notna(sma.get(c.index[-1])) and c.iloc[-1] > sma[c.index[-1]])


def simulate(px: pd.DataFrame, strategy: str, start, capital: float = CAPITAL) -> Book:
    """Replay a strategy on daily closes from `start`. Each ETF has its own half of the
    capital (an ETF without prices yet keeps its half in cash until it lists)."""
    assets = [a for a in ASSETS if a in px]
    above, sma = _signals(px, assets)
    slot_cash = {a: capital / len(ASSETS) for a in ASSETS}
    units = {a: 0 for a in ASSETS}
    trades, curve = [], {}
    days = px.index[px.index >= pd.Timestamp(start)]
    for d in days:
        for a in assets:
            p = px.at[d, a]
            if pd.isna(p) or p <= 0:
                continue
            want = True if strategy == "hold" else bool(above.at[d, a] is True or above.at[d, a] == 1)
            c = COSTS
            if want and units[a] == 0:
                n = int(slot_cash[a] // (p * (1 + c.slippage_pct + c.stamp_buy_pct + c.stt_pct + 0.0002)))
                if n > 0:
                    fee = c.cost("buy", n * p)
                    slot_cash[a] -= n * p + fee
                    units[a] = n
                    trades.append((d, a, "buy", n, p, fee))
            elif not want and units[a] > 0:
                n = units[a]
                fee = c.cost("sell", n * p)
                slot_cash[a] += n * p - fee
                units[a] = 0
                trades.append((d, a, "sell", n, p, fee))
        last = px.loc[:d, assets].ffill().iloc[-1]
        curve[d] = sum(slot_cash.values()) + sum(units[a] * float(last[a]) for a in assets
                                                 if pd.notna(last[a]))
    sig = {}
    if len(px):
        sig = {a: True if strategy == "hold" else bool(_last_above(px[a], sma[a]))
               for a in assets}
    return Book(pd.Series(curve, dtype=float),
                pd.DataFrame(trades, columns=["date", "asset", "side", "units", "price", "costs"]),
                units, sum(slot_cash.values()), sig)


def stats(equity: pd.Series) -> dict:
    """Total return, yearly return (CAGR) and the worst fall from a peak."""
    if len(equity) < 2:
        return {"total": 0.0, "cagr": 0.0, "max_dd": 0.0}
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    return {"total": total, "cagr": (1 + total) ** (1 / years) - 1 if years >= 1 else total,
            "max_dd": float((equity / equity.cummax() - 1).min())}
