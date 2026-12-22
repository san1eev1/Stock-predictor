"""Live prices: Angel One real-time when configured, Yahoo Finance as fallback."""

from __future__ import annotations

import logging
import time
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

from stockpredictor.config import Settings

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN, MARKET_CLOSE = time(9, 15), time(15, 30)


def now_ist() -> datetime:
    return datetime.now(IST)


def in_market_hours(ts: datetime | None = None) -> bool:
    ts = ts or now_ist()
    return ts.weekday() < 5 and MARKET_OPEN <= ts.time() <= MARKET_CLOSE


def yahoo_prices(symbols: list[str]) -> tuple[dict[str, float], datetime | None]:
    """Latest 1-minute prices (may lag a few minutes) and the newest bar time."""
    import yfinance as yf

    tickers = [f"{s}.NS" for s in symbols]
    df = yf.download(tickers, period="1d", interval="1m", progress=False,
                     group_by="ticker", auto_adjust=False, threads=True)
    out, newest = {}, None
    for s, t in zip(symbols, tickers):
        try:
            closes = (df[t] if len(tickers) > 1 else df)["Close"].dropna()
        except KeyError:
            continue
        if not closes.empty:
            out[s] = float(closes.iloc[-1])
            ts = closes.index[-1].to_pydatetime()
            newest = ts if newest is None or ts > newest else newest
    return out, newest


NIFTY_TOKEN = "99926000"      # Angel One token of the Nifty 50 index


class LivePrices:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._angel = None
        self._tokens: dict[str, str] | None = None
        self.source = "yahoo"
        self.last_error: str | None = None

    def _angel_client(self):
        if self._angel is None and self.settings.angel.is_complete:
            from stockpredictor.data.angelone import AngelDataClient, fetch_nse_equity_tokens

            self._angel = AngelDataClient(self.settings.angel)
            self._angel.login()
            self._tokens = fetch_nse_equity_tokens()
        return self._angel

    def get(self, symbols: list[str]) -> dict[str, float]:
        symbols = sorted(set(symbols))
        if not symbols:
            return {}
        # Angel One first; a network blip (SSL/DNS) gets one fresh login and retry 2 s later,
        # so the books stay on Angel One; only then Yahoo.
        for attempt in (1, 2):
            try:
                client = self._angel_client()
                if client is None:
                    break
                prices = client.ltp_many({s: self._tokens[s] for s in symbols if s in self._tokens})
                self.source, self.last_error = "angelone", None
                return prices
            except Exception as exc:
                self.last_error = f"Angel One: {exc}"
                self._angel = None
                if attempt == 1:
                    time.sleep(2)
                    continue
                log.warning("Angel One live prices failed twice, using Yahoo: %s", exc)
        prices, _ = yahoo_prices(symbols)
        self.source = "yahoo"
        return prices

    def half_spreads(self, symbols: list[str], conn=None, stamp: str = "") -> dict[str, float]:
        """Measured cost of crossing the spread: half the best bid-ask gap as a share of the
        mid price, per stock (clipped to 0.01%-0.5%). Saved to `quotes` when `conn` is given.
        {} if Angel One cannot answer: callers then use the default slippage."""
        try:
            client = self._angel_client()
            if client is None:
                return {}
            q = client.quotes({s: self._tokens[s] for s in set(symbols) if s in self._tokens})
        except Exception as exc:
            log.warning("bid/ask quotes unavailable (%s): default slippage", exc)
            return {}
        if conn is not None and q:
            conn.executemany("INSERT OR REPLACE INTO quotes VALUES (?, ?, ?, ?, ?)",
                             [(stamp, s, b, a, l) for s, (b, a, l) in q.items()])
            conn.commit()
        return {s: min(0.005, max(0.0001, (a - b) / 2 / ((a + b) / 2)))
                for s, (b, a, _) in q.items()}

    def market_is_live(self) -> bool | None:
        """True if NSE traded today, False on a holiday, None if we can't tell yet
        (e.g. a failed request) - callers treat None as open and ask again later."""
        if not in_market_hours():
            return False
        now = now_ist()
        # Angel One first: today's Nifty 5-minute candles (a holiday answers with none).
        if now.time() >= time(9, 30):
            try:
                client = self._angel_client()
                if client is not None:
                    start = now.replace(hour=9, minute=15, second=0, microsecond=0, tzinfo=None)
                    bars = client.candles(NIFTY_TOKEN, "FIVE_MINUTE", start,
                                          now.replace(tzinfo=None), waits=(0, 2))
                    return len(bars) > 0
            except Exception:
                pass
        try:
            _, newest = yahoo_prices(["RELIANCE"])
        except Exception:
            return None
        if newest is None:
            return None
        return newest.astimezone(IST).date() == now.date()
