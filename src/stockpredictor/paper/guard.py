"""Kill rule for experiment books: a paper book whose own record is significantly losing
stops opening trades, so the experiments that research and live results have both shown to
lose stop costing money while the evidence-backed books keep trading.

A book is paused when, since its current rules began (RULE_START), it has traded on at least
MIN_DAYS days and its daily P&L after costs has a t-statistic <= KILL_T. The pause is stored
(app_settings "paused_<book>") with the reason and shown on the dashboard; it lasts until it
is cleared there (after a fix or a new research result), never silently.

Not guarded: the main model books (intraday 12:30 / close) and the stock futures book, whose
edge is backed by ~10 years of walk-forward research (E-014/E-016); a short losing streak there
is judged against that record, not by a few weeks of live trading.
"""
from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np
import pandas as pd

MIN_DAYS = 8
KILL_T = -2.0
COSTS_FIXED = "2026-11-28"        # Zerodha cost model from this day (earlier costs overstated)
RULE_START = {"fno_options": "2026-12-16", "fno_futures": "2026-12-16"}
GUARDED = ("intraday_candle", "lab_news", "lab_fade", "lab_inplay", "lab_reversal", "niftybees",
           "lab_mim",
           "fno_options", "os_fly_920", "os_fly_1100", "os_condor", "os_condor_vrp",
           "os_fly_expiry")


def record(conn: sqlite3.Connection, book: str) -> pd.Series:
    """Daily P&L after costs (closed trades) since the book's current rules began."""
    since = RULE_START.get(book, COSTS_FIXED)
    row = conn.execute("SELECT value FROM app_settings WHERE key = ?",
                       (f"resumed_{book}",)).fetchone()
    if row and row[0] and row[0] > since:          # a resumed book starts a fresh record
        since = row[0]
    d = pd.read_sql("SELECT substr(entry_time, 1, 10) AS day, SUM(pnl) AS pnl FROM paper_trades "
                    "WHERE horizon = ? AND status = 'closed' AND entry_time >= ? GROUP BY 1",
                    conn, params=(book, since))
    return d.set_index("day")["pnl"] if not d.empty else pd.Series(dtype=float)


def tstat(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def paused(conn: sqlite3.Connection, book: str, today: date | None = None) -> str | None:
    """The reason this book must not open trades today, or None. Checks the stored pause,
    then the kill rule (which stores a new pause when it fires)."""
    row = conn.execute("SELECT value FROM app_settings WHERE key = ?",
                       (f"paused_{book}",)).fetchone()
    if row and row[0]:
        return row[0]
    if book not in GUARDED:
        return None
    r = record(conn, book)
    t = tstat(r)
    if len(r) >= MIN_DAYS and t == t and t <= KILL_T:
        why = (f"paused {today or date.today():%d %b %Y}: lost Rs {-r.sum():,.0f} over "
               f"{len(r)} trading days (Rs {r.mean():+,.0f} a day, t {t:+.1f})")
        conn.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)",
                     (f"paused_{book}", why))
        conn.commit()
        return why
    return None


def pause(conn: sqlite3.Connection, book: str, why: str) -> None:
    conn.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)",
                 (f"paused_{book}", why))
    conn.commit()


def resume(conn: sqlite3.Connection, book: str, today: date | None = None) -> None:
    """Trading again, judged only on trades from today on."""
    conn.execute("DELETE FROM app_settings WHERE key = ?", (f"paused_{book}",))
    conn.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)",
                 (f"resumed_{book}", f"{today or date.today():%Y-%m-%d}"))
    conn.commit()


def all_paused(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT key, value FROM app_settings WHERE key LIKE 'paused_%' "
                        "AND value != ''").fetchall()
    return {k[len("paused_"):]: v for k, v in rows}
