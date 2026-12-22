"""SQLite database: schema and connection helper."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
-- Stock universe (Nifty LargeMidcap 250)
CREATE TABLE IF NOT EXISTS stocks (
    symbol        TEXT PRIMARY KEY,          -- NSE symbol, e.g. RELIANCE
    name          TEXT,
    industry      TEXT,
    isin          TEXT,
    angel_token   TEXT,                      -- Angel One instrument token
    active        INTEGER NOT NULL DEFAULT 1,
    updated_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Daily OHLCV candles
CREATE TABLE IF NOT EXISTS daily_prices (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,                   -- YYYY-MM-DD
    open    REAL, high REAL, low REAL, close REAL,
    adj_close REAL,                          -- also dividend-adjusted
    volume  INTEGER,
    source  TEXT,
    PRIMARY KEY (symbol, date)
);

-- Daily candles for market context indices (NIFTY50, INDIAVIX, sectors)
CREATE TABLE IF NOT EXISTS index_prices (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,
    open    REAL, high REAL, low REAL, close REAL,
    adj_close REAL,
    volume  INTEGER,
    source  TEXT,
    PRIMARY KEY (symbol, date)
);

-- Splits / bonuses (value = share multiplier, e.g. 2.0 for 1:1 bonus) and dividends
CREATE TABLE IF NOT EXISTS corporate_actions (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,
    kind    TEXT NOT NULL CHECK (kind IN ('split', 'dividend')),
    value   REAL NOT NULL,
    PRIMARY KEY (symbol, date, kind)
);

-- Intraday OHLCV candles (1-min / 5-min ...)
CREATE TABLE IF NOT EXISTS intraday_prices (
    symbol    TEXT NOT NULL,
    ts        TEXT NOT NULL,                 -- ISO timestamp, IST
    interval  TEXT NOT NULL,                 -- e.g. ONE_MINUTE
    open      REAL, high REAL, low REAL, close REAL,
    volume    INTEGER,
    PRIMARY KEY (symbol, interval, ts)
);

-- Company news with sentiment
CREATE TABLE IF NOT EXISTS news (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol        TEXT,
    published_at  TEXT NOT NULL,
    source        TEXT,
    title         TEXT NOT NULL,
    url           TEXT UNIQUE,
    sentiment     REAL,                      -- -1 (negative) .. +1 (positive)
    fetched_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Model predictions (intraday and long-term)
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon         TEXT NOT NULL,           -- longterm, intraday (12:30), intraday_close
    date            TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    direction       TEXT NOT NULL CHECK (direction IN ('up', 'down')),
    confidence      REAL,
    rank            INTEGER,
    entry_price     REAL,
    stop_loss       REAL,
    target          REAL,
    reasons         TEXT,                    -- JSON list of top signals
    model_version   TEXT,
    actual_exit     REAL,
    actual_return   REAL,
    correct         INTEGER,                 -- 1 / 0, filled after evaluation
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (horizon, date, symbol)
);

-- Paper trades generated from predictions (horizon: longterm, longterm_short, intraday)
CREATE TABLE IF NOT EXISTS quotes (           -- best bid/ask when intraday trades are placed
    stamp TEXT NOT NULL,
    symbol TEXT NOT NULL,
    bid REAL, ask REAL, ltp REAL,
    PRIMARY KEY (stamp, symbol)
);

CREATE TABLE IF NOT EXISTS paper_trades (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon        TEXT NOT NULL,
    prediction_id  INTEGER REFERENCES predictions(id),
    symbol         TEXT NOT NULL,
    side           TEXT NOT NULL CHECK (side IN ('long', 'short')),
    qty            INTEGER NOT NULL,
    entry_time     TEXT NOT NULL,
    entry_price    REAL NOT NULL,
    exit_time      TEXT,
    exit_price     REAL,
    costs          REAL,
    pnl            REAL,
    status         TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed'))
);
-- A long-term stock is held at most once (two app copies once filled the same order twice).
CREATE UNIQUE INDEX IF NOT EXISTS one_open_longterm ON paper_trades(symbol)
    WHERE horizon = 'longterm' AND status = 'open';

-- F&O paper trading (paper/fno.py): contract tokens for live NFO prices
CREATE TABLE IF NOT EXISTS fno_contracts (
    symbol TEXT PRIMARY KEY,
    token  TEXT NOT NULL,
    name   TEXT NOT NULL,
    lot    INTEGER NOT NULL
);

-- Real trades entered manually (from Groww)
CREATE TABLE IF NOT EXISTS portfolio_trades (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon      TEXT NOT NULL CHECK (horizon IN ('intraday', 'longterm')),
    symbol       TEXT NOT NULL,
    side         TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    qty          INTEGER NOT NULL,
    price        REAL NOT NULL,
    charges      REAL NOT NULL DEFAULT 0,
    trade_date   TEXT NOT NULL,
    notes        TEXT,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Model training runs
CREATE TABLE IF NOT EXISTS model_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon     TEXT NOT NULL,
    version     TEXT NOT NULL,
    trained_at  TEXT NOT NULL DEFAULT (datetime('now')),
    train_from  TEXT,
    train_to    TEXT,
    metrics     TEXT                         -- JSON
);

-- Paper trading accounts (one per horizon)
CREATE TABLE IF NOT EXISTS paper_accounts (
    horizon     TEXT PRIMARY KEY,
    capital     REAL NOT NULL,
    cash        REAL NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Orders decided by the model, filled at the next available price
CREATE TABLE IF NOT EXISTS paper_orders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon     TEXT NOT NULL,
    created     TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    side        TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    reason      TEXT,
    status      TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'filled', 'cancelled')),
    fill_time   TEXT,
    fill_price  REAL
);

-- Daily paper portfolio value
CREATE TABLE IF NOT EXISTS paper_equity (
    horizon   TEXT NOT NULL,
    date      TEXT NOT NULL,
    cash      REAL NOT NULL,
    holdings  REAL NOT NULL,
    equity    REAL NOT NULL,
    PRIMARY KEY (horizon, date)
);

-- Alerts from the live monitor (stop-loss, news, ...)
CREATE TABLE IF NOT EXISTS alerts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL DEFAULT (datetime('now')),
    source    TEXT NOT NULL,             -- paper-longterm / portfolio / ...
    kind      TEXT NOT NULL,             -- stop-loss / target / negative-news / info
    symbol    TEXT,
    message   TEXT NOT NULL,
    sent      INTEGER NOT NULL DEFAULT 0,
    UNIQUE (source, kind, symbol, message)
);

-- Shadow predictions of strategy variants, judged like real ones (live strategy race)
CREATE TABLE IF NOT EXISTS shadow_predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    variant       TEXT NOT NULL,
    date          TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    direction     TEXT NOT NULL,
    entry_price   REAL,
    nifty_entry   REAL,
    actual_exit   REAL,
    actual_return REAL,
    correct       INTEGER,
    base_rate     REAL,
    evaluated_at  TEXT,
    UNIQUE (variant, date, symbol)
);

-- Latest long-term trading score and rank per stock (for "sell now" signals)
CREATE TABLE IF NOT EXISTS lt_scores (
    date    TEXT NOT NULL,
    symbol  TEXT PRIMARY KEY,
    score   REAL,
    rank    INTEGER
);

-- Latest live prices seen by the monitor
CREATE TABLE IF NOT EXISTS live_prices (
    symbol  TEXT PRIMARY KEY,
    price   REAL NOT NULL,
    ts      TEXT NOT NULL,
    source  TEXT
);

-- Provisional intraday re-scoring of the long-term model
CREATE TABLE IF NOT EXISTS live_scores (
    symbol         TEXT PRIMARY KEY,
    ts             TEXT NOT NULL,
    score          REAL,
    rank           INTEGER,
    official_rank  INTEGER,
    price          REAL
);

-- 9:45 prices of every stock (random-pick baseline for intraday accuracy)
CREATE TABLE IF NOT EXISTS intraday_open (
    date    TEXT NOT NULL,
    symbol  TEXT NOT NULL,
    c30     REAL NOT NULL,
    PRIMARY KEY (date, symbol)
);

-- App settings editable from the UI
CREATE TABLE IF NOT EXISTS app_settings (
    key    TEXT PRIMARY KEY,
    value  TEXT
);

CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_prices(date);
CREATE INDEX IF NOT EXISTS idx_news_symbol_time ON news(symbol, published_at);
-- Historical paper-trading replays of the intraday models (rounds of learning after the close)
-- Paper-trading check after every background tuning round (settings in use afterwards)
CREATE TABLE IF NOT EXISTS tune_checks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at        TEXT NOT NULL,
    horizon       TEXT NOT NULL,
    period        TEXT,
    days          INTEGER,
    avg_day_pnl   REAL,
    win_days      REAL,
    accuracy      REAL,
    random        REAL,
    ic            REAL,
    adopted       INTEGER
);

CREATE TABLE IF NOT EXISTS replay_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at        TEXT NOT NULL,
    horizon       TEXT NOT NULL,
    round         INTEGER NOT NULL,
    period        TEXT,
    days          INTEGER,
    avg_day_pnl   REAL,
    win_days      REAL,
    accuracy      REAL,
    random        REAL,
    ic            REAL,
    adopted       INTEGER
);

CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(horizon, date);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # The dashboard refreshes parts of pages from other threads; each part opens its own
    # connection, and check_same_thread=False keeps a shared one from crashing the page.
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


# Columns added after a table was first released: (table, column, type).
MIGRATIONS = [
    ("paper_trades", "slip", "REAL"),          # measured half-spread per order (intraday)
    ("daily_prices", "adj_close", "REAL"),
    ("stocks", "tradable", "INTEGER NOT NULL DEFAULT 1"),
    ("predictions", "nifty_entry", "REAL"),
    ("predictions", "base_rate", "REAL"),
    ("predictions", "evaluated_at", "TEXT"),
    ("predictions", "horizon_days", "INTEGER"),
    ("shadow_predictions", "horizon_days", "INTEGER"),
    ("paper_trades", "reason", "TEXT"),
    ("paper_trades", "exit_reason", "TEXT"),
    ("paper_trades", "stop_loss", "REAL"),
    ("paper_trades", "target", "REAL"),
]


def _relax_horizon(conn: sqlite3.Connection, table: str) -> None:
    """Older databases limited `horizon` to a fixed list (e.g. no second paper book, no
    9:45 -> close model); rebuild the table without that limit, keeping every row."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()
    if row is None or "CHECK (horizon IN" not in row[0]:
        return
    cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]
    # legacy rename: don't rewrite other tables' references (paper_trades -> predictions)
    # to point at the temporary {table}_old, which is dropped below.
    conn.execute("PRAGMA legacy_alter_table = ON")
    conn.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
    conn.execute("PRAGMA legacy_alter_table = OFF")
    create = SCHEMA[SCHEMA.index(f"CREATE TABLE IF NOT EXISTS {table} "):]
    conn.execute(create[:create.index(");") + 2])
    for t, col, typ in MIGRATIONS:
        if t == table and col not in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    names = ", ".join(cols)
    conn.execute(f"INSERT INTO {table} ({names}) SELECT {names} FROM {table}_old")
    conn.execute(f"DROP TABLE {table}_old")
    conn.executescript(SCHEMA)          # re-create the table's indexes


def _migrate(conn: sqlite3.Connection) -> None:
    _relax_horizon(conn, "paper_trades")
    _relax_horizon(conn, "predictions")
    for table, column, col_type in MIGRATIONS:
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


def init_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
