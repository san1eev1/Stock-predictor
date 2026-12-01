"""Today's first 30 minutes (9:15-9:45) for many stocks: Angel One or Yahoo."""

from __future__ import annotations

import logging
from datetime import date, datetime

from stockpredictor.data import intraday as I

log = logging.getLogger(__name__)
ANGEL_BUDGET = 90          # seconds of Angel One candle requests before Yahoo takes over


def first30(prices_client, symbols: list[str], today: date,
            angel: bool = True) -> dict[str, dict]:
    """{symbol: {open, h30, l30, c30, v30, vwap30, fine features}}: Angel One 1-minute bars,
    Yahoo for what's missing. angel=False: Yahoo 1-minute bars only (keeps Angel One's
    request limit for the main books)."""
    out: dict[str, dict] = {}
    client = None
    if angel:
        try:
            client = prices_client._angel_client()
        except Exception as exc:
            log.warning("Angel One unavailable (%s); using Yahoo", exc)
    if client is not None:
        start = datetime(today.year, today.month, today.day, 9, 15)
        end = datetime(today.year, today.month, today.day, 9, 45)
        import time as _time

        # Two passes: stocks Angel One refuses (rate limit) get a second try after a pause;
        # whatever is still missing comes from Yahoo (without the 1-minute fine features).
        # Hard budget: Angel One throttles candle requests on some days (30 Nov 2026: the
        # picks crawled for hours). After ANGEL_BUDGET seconds, Yahoo serves the rest.
        deadline = _time.monotonic() + ANGEL_BUDGET
        got: dict[str, dict] = {}

        def angel_phase():
            todo = list(symbols)
            for pass_ in (1, 2):
                if pass_ == 2:
                    todo = [s for s in symbols if s not in got]
                    if not todo or _time.monotonic() > deadline - 15:
                        break
                    _time.sleep(10)
                _first30_pass(client, prices_client, todo, today, start, end, got, deadline)

        # In a thread with a hard join: a single Angel One request has hung for 18 minutes
        # (1 Dec 2026); the picks never wait more than ANGEL_BUDGET + 5 s for Angel One.
        import threading

        worker = threading.Thread(target=angel_phase, daemon=True, name="first30-angel")
        worker.start()
        worker.join(ANGEL_BUDGET + 5)
        if worker.is_alive():
            log.warning("first30: Angel One too slow; Yahoo for the remaining stocks")
        out.update(dict(got))
    missing = [s for s in symbols if s not in out]
    if missing:
        from stockpredictor.data.fine import summarize_fine

        for s, bars in I.yahoo_bars(missing, period="1d", interval="1m").items():
            bars = bars[bars["ts"].dt.date == today]
            first = bars[bars["ts"].dt.time < I.ENTRY_TIME]
            summ = I.summarize_first30(first)
            if summ:
                out[s] = {**summ, **(summarize_fine(first) or {})}
    return out


def _first30_pass(client, prices_client, symbols, today, start, end, out,
                  deadline: float | None = None) -> None:
    """One pass over `symbols` (Angel One 1-minute bars); stops after 5 refusals in a row,
    after 10 refusals in all, or at `deadline` (time.monotonic())."""
    import time as _time

    refused = failed = 0
    for s in symbols:
        if refused >= 5 or failed >= 10:     # Angel One is throttling us: Yahoo for the rest
            log.warning("first30: Angel One refusing requests; Yahoo for the remaining stocks")
            break
        if deadline is not None and _time.monotonic() > deadline:
            log.warning("first30: Angel One time budget used; Yahoo for the remaining stocks")
            break
        token = prices_client._tokens.get(s)
        if not token:
            continue
        try:
            # 1-minute bars: the same opening summary plus the fine 1/3-minute features
            # live picks can't wait: one quick retry, then Yahoo fills the gaps
            bars = I.angel_bars(client, token, today, today, interval="ONE_MINUTE",
                                waits=(0, 1.5))
            bars = bars[(bars["ts"] >= start) & (bars["ts"] < end)]
            summ = I.summarize_first30(bars)
            if summ:
                from stockpredictor.data.fine import summarize_fine

                out[s] = {**summ, **(summarize_fine(bars) or {})}
            refused = 0
        except Exception as exc:
            refused += 1
            failed += 1
            log.warning("first30 %s: %s", s, exc)
