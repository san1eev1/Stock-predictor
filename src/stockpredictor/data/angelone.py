"""Angel One SmartAPI client — MARKET DATA ONLY.

This module deliberately exposes no order placement, modification or
cancellation. It only logs in and reads prices / candles.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime

import pyotp
import requests

from stockpredictor.config import AngelCredentials

SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

INTERVALS = {
    "ONE_MINUTE", "THREE_MINUTE", "FIVE_MINUTE", "TEN_MINUTE",
    "FIFTEEN_MINUTE", "THIRTY_MINUTE", "ONE_HOUR", "ONE_DAY",
}

# SmartAPI historical data allows a limited number of days per request.
MAX_DAYS_PER_REQUEST = {
    "ONE_MINUTE": 30, "THREE_MINUTE": 60, "FIVE_MINUTE": 100, "TEN_MINUTE": 100,
    "FIFTEEN_MINUTE": 200, "THIRTY_MINUTE": 200, "ONE_HOUR": 400, "ONE_DAY": 2000,
}


def _quiet_smartapi() -> None:
    """SmartAPI logs every failed request with its headers (API key, session token) to the
    terminal and to logs/<date>/app.log. Turn that off; our own code reports errors."""
    import logging

    import logzero

    logzero.logfile(None)
    logzero.loglevel(logging.CRITICAL)


class AngelOneError(RuntimeError):
    pass


TOKEN_CACHE_DAYS = 7


def download_scrip_master(deadline_s: float = 90.0) -> list[dict]:
    """The full scrip master, with a hard wall-clock limit: the file is large and its server
    sometimes trickles (30 Nov 2026: hours), which used to freeze the live monitor."""
    import json as _json

    start = time.monotonic()
    with requests.get(SCRIP_MASTER_URL, timeout=(10, 20), stream=True) as resp:
        resp.raise_for_status()
        chunks = []
        for chunk in resp.iter_content(1 << 20):
            chunks.append(chunk)
            if time.monotonic() - start > deadline_s:
                raise TimeoutError(f"scrip master download over {deadline_s:.0f}s")
    return _json.loads(b"".join(chunks))


def equity_tokens(rows: list[dict]) -> dict[str, str]:
    return {item["symbol"][:-3]: item["token"] for item in rows
            if item.get("exch_seg") == "NSE" and str(item.get("symbol", "")).endswith("-EQ")}


def _token_cache():
    from stockpredictor.config import DATA_DIR

    return DATA_DIR / "cache" / "nse_equity_tokens.json"


def save_equity_tokens(tokens: dict[str, str]) -> None:
    import json as _json

    p = _token_cache()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_json.dumps(tokens))


def fetch_nse_equity_tokens() -> dict[str, str]:
    """Map NSE cash symbols (e.g. RELIANCE) to Angel One instrument tokens. Tokens rarely
    change: a copy on disk is used for TOKEN_CACHE_DAYS; a failed or slow download falls
    back to the last copy, so logging in never waits on the scrip master server."""
    import json as _json

    p = _token_cache()
    cached = None
    if p.exists():
        try:
            cached = _json.loads(p.read_text())
        except ValueError:
            cached = None
        if cached and time.time() - p.stat().st_mtime < TOKEN_CACHE_DAYS * 86400:
            return cached
    try:
        tokens = equity_tokens(download_scrip_master())
        if tokens:
            save_equity_tokens(tokens)
            return tokens
    except Exception:
        if cached:
            return cached
        raise
    return cached or {}


def save_tokens(conn: sqlite3.Connection, tokens: dict[str, str]) -> int:
    cur = conn.executemany(
        "UPDATE stocks SET angel_token = ? WHERE symbol = ?",
        [(tok, sym) for sym, tok in tokens.items()],
    )
    conn.commit()
    return cur.rowcount


class AngelDataClient:
    def __init__(self, creds: AngelCredentials):
        if not creds.is_complete:
            raise AngelOneError(
                "Angel One credentials missing — fill ANGEL_* values in your .env file.")
        self._creds = creds
        self._api = None

    def login(self) -> None:
        from SmartApi import SmartConnect  # imported lazily: optional until keys exist

        api = SmartConnect(api_key=self._creds.api_key)
        _quiet_smartapi()
        totp = pyotp.TOTP(self._creds.totp_secret).now()
        resp = api.generateSession(self._creds.client_code, self._creds.pin, totp)
        if not resp or not resp.get("status"):
            raise AngelOneError(f"Login failed: {resp and resp.get('message')}")
        self._api = api

    def _require_login(self):
        if self._api is None:
            self.login()
        return self._api

    def ltp(self, symbol: str, token: str) -> float:
        resp = self._require_login().ltpData("NSE", f"{symbol}-EQ", token)
        if not resp or not resp.get("status"):
            raise AngelOneError(f"LTP failed for {symbol}: {resp and resp.get('message')}")
        return float(resp["data"]["ltp"])

    def ltp_many(self, tokens: dict[str, str]) -> dict[str, float]:
        """Live prices for many stocks: {symbol: token} -> {symbol: ltp} (50 per request)."""
        by_token = {t: s for s, t in tokens.items()}
        out = {}
        items = list(by_token)
        for i in range(0, len(items), 50):
            resp = self._require_login().getMarketData("LTP", {"NSE": items[i:i + 50]})
            if not resp or not resp.get("status"):
                raise AngelOneError(f"Market data failed: {resp and resp.get('message')}")
            for row in resp["data"].get("fetched", []):
                sym = by_token.get(str(row.get("symbolToken")))
                if sym and row.get("ltp"):
                    out[sym] = float(row["ltp"])
            time.sleep(0.4)
        return out

    def quotes(self, tokens: dict[str, str]) -> dict[str, tuple[float, float, float]]:
        """Best bid, best ask and last price: {symbol: token} -> {symbol: (bid, ask, ltp)}
        (FULL market data, 50 per request)."""
        by_token = {t: s for s, t in tokens.items()}
        out, items = {}, list(by_token)
        for i in range(0, len(items), 50):
            resp = self._require_login().getMarketData("FULL", {"NSE": items[i:i + 50]})
            if not resp or not resp.get("status"):
                raise AngelOneError(f"Quotes failed: {resp and resp.get('message')}")
            for row in resp["data"].get("fetched", []):
                sym = by_token.get(str(row.get("symbolToken")))
                depth = row.get("depth") or {}
                try:
                    bid = float(depth["buy"][0]["price"])
                    ask = float(depth["sell"][0]["price"])
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                if sym and bid > 0 and ask >= bid:
                    out[sym] = (bid, ask, float(row.get("ltp") or 0))
            time.sleep(0.4)
        return out

    def candles(self, token: str, interval: str,
                start: datetime, end: datetime, waits=(0, 2, 6, 15)) -> list[tuple]:
        """Return [(ts, open, high, low, close, volume), ...] for one request window."""
        if interval not in INTERVALS:
            raise ValueError(f"Unknown interval {interval}")
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": interval,
            "fromdate": start.strftime("%Y-%m-%d %H:%M"),
            "todate": end.strftime("%Y-%m-%d %H:%M"),
        }
        # Angel One throttles bursts (answers with an unparsable page): back off and retry.
        for wait in waits:
            time.sleep(wait)
            try:
                resp = self._require_login().getCandleData(params)
            except Exception as exc:
                resp, err = None, exc
            else:
                err = None
            time.sleep(0.5)  # stay under SmartAPI rate limits
            if resp and resp.get("status"):
                return [tuple(row) for row in (resp.get("data") or [])]
        raise AngelOneError(f"Candle fetch failed: {err or (resp and resp.get('message'))}")
