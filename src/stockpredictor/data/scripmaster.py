"""Angel One's scrip master (every contract), downloaded ONCE a day in the background.

The file is large; downloading it inline froze the live monitor for 27 minutes on
30 Nov 2026 (read timeout), so no picks or option trades happened on time. Now:
  - one download a day, shared by the F&O book (stock futures / options) and the Nifty
    books (index options / futures), written to two small filtered caches;
  - started in a background thread (8:30 or on first use); callers never wait for it;
  - until today's copy is ready, callers get the last cached copy (contracts that have
    not expired yet are still valid), or nothing (that minute is skipped).
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import date
from pathlib import Path

log = logging.getLogger(__name__)

STOCKS = "nfo_instruments.json"        # FUTSTK / OPTSTK (paper/fno.py)
NIFTY = "nifty_options.json"           # NIFTY OPTIDX / FUTIDX (paper/optsell.py, lab.py)
_lock = threading.Lock()
_thread: threading.Thread | None = None
_failed_day: str | None = None


def _dir() -> Path:
    from stockpredictor.config import DATA_DIR

    return DATA_DIR / "cache"


def _read(name: str) -> dict | None:
    p = _dir() / name
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def _download(today: date) -> None:
    global _failed_day
    from stockpredictor.data import angelone

    try:
        rows = angelone.download_scrip_master(deadline_s=180)
        tokens = angelone.equity_tokens(rows)
        if tokens:
            angelone.save_equity_tokens(tokens)        # login uses these (no second download)
        keys = ("token", "symbol", "name", "expiry", "strike", "lotsize", "instrumenttype")
        stocks = [{k: r.get(k) for k in keys} for r in rows if r.get("exch_seg") == "NFO"
                  and r.get("instrumenttype") in ("FUTSTK", "OPTSTK")]
        nifty = [{k: r.get(k) for k in keys} for r in rows if r.get("exch_seg") == "NFO"
                 and r.get("instrumenttype") in ("OPTIDX", "FUTIDX") and r.get("name") == "NIFTY"]
        _dir().mkdir(parents=True, exist_ok=True)
        for name, items in ((STOCKS, stocks), (NIFTY, nifty)):
            (_dir() / name).write_text(json.dumps({"day": f"{today}", "v": 2, "items": items}))
        log.info("Scrip master: %d stock F&O and %d Nifty contracts cached", len(stocks), len(nifty))
    except Exception as exc:
        _failed_day = f"{today}"
        log.warning("Scrip master download failed (%s); using the last cached copy", exc)


def refresh(today: date) -> None:
    """Start today's download in the background unless it is cached or already running."""
    global _thread
    with _lock:
        fresh = all((c := _read(n)) and c.get("day") == f"{today}" and c.get("v") == 2
                    for n in (STOCKS, NIFTY))
        if fresh or (_thread is not None and _thread.is_alive()) or _failed_day == f"{today}":
            return
        _thread = threading.Thread(target=_download, args=(today,), daemon=True,
                                   name="scrip-master")
        _thread.start()


def items(name: str, today: date, wait: float = 0.0) -> list[dict]:
    """Cached contracts (today's if ready, else the last copy); never blocks for long.
    `wait` > 0 (tests, one-off scripts): wait that many seconds for today's download."""
    refresh(today)
    if wait and _thread is not None:
        _thread.join(wait)
    c = _read(name)
    return c["items"] if c else []
