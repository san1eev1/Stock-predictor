"""F&O paper trading (intraday): the 'until close' intraday model's top picks traded as
stock futures and as bought options, each book starting every day with its capital
(futures ₹5 lakh of margin, options ₹1 lakh of premium).

- Futures book: near-month stock future, long for buy picks, short for sell picks. Margin
  ~MARGIN_RATE of the contract value is blocked from the book's cash; one lot per pick, best
  picks first, while the margin fits the book's capital (futures ₹5 lakh: usually 3-5).
- Options book: buy the at-the-money call for buy picks and the at-the-money put for sell
  picks (near-month expiry); the premium is paid from cash, so the loss is limited to it.
Both square off at 15:15 with the cash 'until close' book. Prices: Angel One (NFO).
Paper only - nothing here places real orders.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import requests

from stockpredictor.paper import engine as E

log = logging.getLogger(__name__)

FUT_BOOK = "fno_futures"
OPT_BOOK = "fno_options"
BOOKS = (FUT_BOOK, OPT_BOOK)
N_EACH_SIDE = 10         # the "until close" book's 10 buy and 10 sell picks, best first
MARGIN_RATE = 0.20       # SPAN + exposure margin, roughly, for stock futures
SKIP_EXPIRY_WITHIN = 7   # calendar days (~5 trading days): roll to next month in the last
                         # week, when theta, gamma and spreads as a share of premium jump
FUT_SAFETY_STOP = 0.03   # futures: exit only if the price moves 3% against the position
STT_FUT = 0.0005         # STT on the sell side since 1 Apr 2026 (was 0.02%)
STT_OPT = 0.0015         # of the option premium, sell side (was 0.10%)
BAN_URL = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"


# --- Instruments ---------------------------------------------------------------------

@dataclass(frozen=True)
class Contract:
    name: str            # underlying, e.g. RELIANCE
    symbol: str          # tradingsymbol, e.g. RELIANCE27OCT26FUT
    token: str
    lot: int
    expiry: date
    kind: str            # FUT / CE / PE
    strike: float = 0.0


def _cache_path() -> Path:
    from stockpredictor.config import DATA_DIR

    return DATA_DIR / "cache" / "nfo_instruments.json"


def instruments(today: date) -> list[dict]:
    """Stock futures and options from Angel One's scrip master (data/scripmaster.py: one
    background download a day; never blocks the live monitor)."""
    from stockpredictor.data import scripmaster

    return scripmaster.items(scripmaster.STOCKS, today)


def _expiry(s: str) -> date:
    return datetime.strptime(s, "%d%b%Y").date()


def _near_expiry(rows: list[dict], today: date) -> date | None:
    days = sorted({_expiry(r["expiry"]) for r in rows})
    days = [d for d in days if (d - today).days >= SKIP_EXPIRY_WITHIN]
    return days[0] if days else None


def future(items: list[dict], name: str, today: date) -> Contract | None:
    rows = [r for r in items if r["name"] == name and r["instrumenttype"] == "FUTSTK"]
    exp = _near_expiry(rows, today)
    r = next((r for r in rows if exp and _expiry(r["expiry"]) == exp), None)
    return None if r is None else Contract(name, r["symbol"], r["token"], int(float(r["lotsize"])),
                                           exp, "FUT")


def atm_option(items: list[dict], name: str, spot: float, kind: str,
               today: date) -> Contract | None:
    """The strike nearest to `spot` (Angel One strikes are in paise: /100)."""
    rows = [r for r in items if r["name"] == name and r["instrumenttype"] == "OPTSTK"
            and r["symbol"].endswith(kind)]
    exp = _near_expiry(rows, today)
    rows = [r for r in rows if exp and _expiry(r["expiry"]) == exp]
    if not rows:
        return None
    r = min(rows, key=lambda r: abs(float(r["strike"]) / 100 - spot))
    return Contract(name, r["symbol"], r["token"], int(float(r["lotsize"])), exp, kind,
                    float(r["strike"]) / 100)


def parse_ban(text: str) -> set[str]:
    """NSE's fo_secban.csv: a title line, then 'n,SYMBOL' rows."""
    out = set()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1]:
            out.add(parts[1].upper())
    return out


def banned(today: date) -> set[str]:
    """Stocks in NSE's F&O ban period today (market-wide position limit above 95%): new
    positions are not allowed, so the books skip them. Cached for the day; on any failure
    (10 s cap) the last copy, or nothing, so the 9:45 entry never waits on it."""
    from stockpredictor.config import DATA_DIR

    path = DATA_DIR / "cache" / "fo_secban.json"
    try:
        old = json.loads(path.read_text())
        if old.get("day") == today.isoformat():
            return set(old["symbols"])
    except (OSError, ValueError, KeyError):
        old = {}
    try:
        r = requests.get(BAN_URL, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        syms = parse_ban(r.text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"day": today.isoformat(), "symbols": sorted(syms)}))
        return syms
    except Exception as e:  # noqa: BLE001 - never block the entry on this list
        log.warning("F&O ban list unavailable (%s); using the last copy", e)
        return set(old.get("symbols", []))


# --- Costs (Indian F&O, discount broker) ---------------------------------------------------

def cost(kind: str, side: str, turnover: float) -> float:
    """One order's charges. STT on the sell side, at the rates in force since 1 Apr 2026
    (Budget 2026): futures 0.05%, options 0.15% of the premium; exchange fees, stamp duty
    on buy, SEBI fee, Rs 20 brokerage, 18% GST."""
    fut = kind == "FUT"
    stt = turnover * (STT_FUT if fut else STT_OPT) if side == "sell" else 0.0
    exch = turnover * (0.0000173 if fut else 0.0003503)
    stamp = turnover * (0.00002 if fut else 0.00003) if side == "buy" else 0.0
    sebi = turnover * 0.000001
    brokerage = min(20.0, turnover * 0.0003) if fut else 20.0
    return stt + exch + stamp + sebi + (brokerage + exch + sebi) * 0.18 + brokerage


def fill(price: float, kind: str, action: str) -> float:
    """Paper fill price: crossing half the bid-ask spread. Stock options trade in Rs 0.05
    ticks with wide spreads (at least 1 tick or 1% of the premium); futures ~0.02%."""
    half = max(0.05, 0.01 * price) if kind != "FUT" else max(0.05, 0.0002 * price)
    return price + half if action == "buy" else max(0.05, price - half)


# --- Prices ----------------------------------------------------------------------------

def ltp(client, tokens: dict[str, str]) -> dict[str, float]:
    """{tradingsymbol: token} -> {tradingsymbol: last price} (NFO, 50 per request)."""
    import time

    by_token = {t: s for s, t in tokens.items()}
    out, items = {}, list(by_token)
    for i in range(0, len(items), 50):
        resp = client._require_login().getMarketData("LTP", {"NFO": items[i:i + 50]})
        for row in ((resp or {}).get("data") or {}).get("fetched", []):
            s = by_token.get(str(row.get("symbolToken")))
            if s and row.get("ltp"):
                out[s] = float(row["ltp"])
        time.sleep(0.4)
    return out


# --- Books -----------------------------------------------------------------------------

def _start_day(conn: sqlite3.Connection, capital: float, book: str) -> None:
    E.ensure_account(conn, capital, book)
    if not open_trades(conn, book):
        conn.execute("UPDATE paper_accounts SET capital = ?, cash = ? WHERE horizon = ?",
                     (capital, capital, book))


def open_trades(conn: sqlite3.Connection, book: str) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM paper_trades WHERE horizon = ? AND status = 'open'",
                        (book,)).fetchall()


def _blocked(t) -> float:
    """Cash a position holds: margin for futures, the premium paid for options."""
    return t["qty"] * t["entry_price"] * (MARGIN_RATE if t["horizon"] == FUT_BOOK else 1.0)


def _insert(conn, book, c: Contract, side, lots, price, stamp, reason) -> str:
    qty = lots * c.lot
    price = fill(price, c.kind, "buy" if side == "long" else "sell")
    fee = cost(c.kind, "buy" if side == "long" else "sell", qty * price)
    blocked = qty * price * (MARGIN_RATE if book == FUT_BOOK else 1.0)
    conn.execute(
        "INSERT INTO paper_trades (horizon, symbol, side, qty, entry_time, entry_price, costs, "
        "status, reason) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)",
        (book, c.symbol, side, qty, stamp, price, fee, reason))
    conn.execute("UPDATE paper_accounts SET cash = cash - ? WHERE horizon = ?",
                 (blocked + fee, book))
    conn.execute("INSERT OR REPLACE INTO fno_contracts VALUES (?, ?, ?, ?)",
                 (c.symbol, c.token, c.name, c.lot))
    return f"{side.upper():5} {c.symbol} {lots} lot(s) x {c.lot} @ {price:.2f}"


def open_books(conn: sqlite3.Connection, client, picks: list[tuple[str, str]],
               spot: dict[str, float], today: date, stamp: str,
               capital: float | dict[str, float] = 100_000) -> list[str]:
    """`picks`: [(symbol, 'long'|'short')] best first. Opens the futures and options books;
    `capital`: one amount for both, or {book: amount}."""
    items = instruments(today)
    caps = capital if isinstance(capital, dict) else {b: capital for b in BOOKS}
    for b in BOOKS:
        _start_day(conn, caps[b], b)
    ban = banned(today)
    from stockpredictor.paper import guard

    opt_paused = guard.paused(conn, OPT_BOOK, today)
    plans = []
    for sym, side in picks:
        if sym not in spot or sym in ban:
            continue
        f = future(items, sym, today)
        if f:
            plans.append((FUT_BOOK, f, side))
        o = None if opt_paused else atm_option(items, sym, spot[sym],
                                                "CE" if side == "long" else "PE", today)
        if o:
            plans.append((OPT_BOOK, o, "long"))          # options are always bought
    prices = ltp(client, {c.symbol: c.token for _, c, _ in plans}) if plans else {}
    opened = []
    if plans and not prices:
        raise RuntimeError("Angel One returned no F&O prices")
    # One lot's futures margin is Rs 90k-160k and an option lot's premium Rs 5k-20k, so a
    # fixed share per pick fits almost nothing: the best picks take one lot each while the
    # book's capital lasts (futures ₹5 lakh: ~3-5 positions; options ₹1 lakh: ~5-8).
    free = dict(caps)
    for book, c, side in plans:
        p = prices.get(c.symbol)
        if not p:
            continue
        kind = "FUT" if book == FUT_BOOK else "OPT"
        per_lot = c.lot * p * (MARGIN_RATE if book == FUT_BOOK else 1.0)
        lots = 1 if per_lot + cost(kind, "buy", c.lot * p) <= free[book] else 0
        if lots <= 0:
            continue
        free[book] -= per_lot
        opened.append(f"[{book}] " + _insert(conn, book, c, side, lots, p, stamp,
                                             f"9:45 pick ({c.name} {side})"))
    conn.commit()
    return opened


def close_trade(conn, t, price: float, reason: str, stamp: str) -> str:
    kind = "FUT" if t["horizon"] == FUT_BOOK else "OPT"
    sign = 1 if t["side"] == "long" else -1
    price = fill(price, kind, "sell" if sign > 0 else "buy")
    fee = cost(kind, "sell" if sign > 0 else "buy", t["qty"] * price)
    gross = sign * (price - t["entry_price"]) * t["qty"]
    pnl = gross - t["costs"] - fee
    conn.execute("UPDATE paper_trades SET exit_time = ?, exit_price = ?, costs = costs + ?, "
                 "pnl = ?, status = 'closed', exit_reason = ? WHERE id = ?",
                 (stamp, price, fee, pnl, reason, t["id"]))
    conn.execute("UPDATE paper_accounts SET cash = cash + ? WHERE horizon = ?",
                 (_blocked(t) + gross - fee, t["horizon"]))
    return f"{t['side']} {t['symbol']} closed @ {price:.2f} ({reason}), P&L {pnl:+.0f}"


def tokens_for_open(conn) -> dict[str, str]:
    syms = [t["symbol"] for b in BOOKS for t in open_trades(conn, b)]
    if not syms:
        return {}
    q = ",".join("?" * len(syms))
    return dict(conn.execute(f"SELECT symbol, token FROM fno_contracts WHERE symbol IN ({q})",
                             syms).fetchall())


def check_exits(conn, prices: dict[str, float], stamp: str) -> list[str]:
    """Hold to the 15:15 square-off. E-015 (2,441 days): cutting a trade as soon as it
    slipped below entry lost 35 bp a position (6% winners), so the only intraday exit is a
    wide safety stop on futures (FUT_SAFETY_STOP against the position). Bought options keep
    no stop: the premium paid is already the most they can lose."""
    out = []
    for t in open_trades(conn, FUT_BOOK):
        p = prices.get(t["symbol"])
        if p is not None and (p / t["entry_price"] - 1) * (1 if t["side"] == "long" else -1) \
                <= -FUT_SAFETY_STOP:
            out.append(close_trade(conn, t, p, "safety stop", stamp))
    conn.commit()
    return out


def square_off(conn, prices: dict[str, float], stamp: str) -> list[str]:
    out = [close_trade(conn, t, prices.get(t["symbol"], t["entry_price"]), "15:15 square-off",
                       stamp) for b in BOOKS for t in open_trades(conn, b)]
    conn.commit()
    return out


def value(conn, prices: dict[str, float], book: str) -> dict:
    acct = conn.execute("SELECT capital, cash FROM paper_accounts WHERE horizon = ?",
                        (book,)).fetchone()
    if acct is None:
        return {"capital": 0, "cash": 0, "equity": 0, "pnl": 0, "positions": 0}
    trades = open_trades(conn, book)
    held = sum(_blocked(t) + (1 if t["side"] == "long" else -1)
               * (prices.get(t["symbol"], t["entry_price"]) - t["entry_price"]) * t["qty"]
               for t in trades)
    eq = acct["cash"] + held
    return {"capital": acct["capital"], "cash": acct["cash"], "equity": eq,
            "pnl": eq - acct["capital"], "positions": len(trades)}
