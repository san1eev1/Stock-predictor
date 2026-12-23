"""Stock Predictor dashboard.  Start with:  python -m stockpredictor app"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from stockpredictor import config, db, store
from stockpredictor.app import charts as C
from stockpredictor.config import SHARED_MODELS_DIR, load_settings
from stockpredictor.data import fundamentals as FUND
from stockpredictor.data import news as N
from stockpredictor.features.labels import reason_text
from stockpredictor.live.prices import in_market_hours, now_ist
from stockpredictor.models import longterm as M
from stockpredictor.models import trainer as T
from stockpredictor.paper import daily as D
from stockpredictor.backtest import intraday as BI
from stockpredictor.models import intraday as MI
from stockpredictor.paper import engine as E
from stockpredictor.paper import fno as FO
from stockpredictor.paper import intraday as PI
from stockpredictor.paper import scoreboard as SB
from stockpredictor.portfolio import real as R
from stockpredictor.app import ui as UI

st.set_page_config(page_title="Stock Predictor", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

SETTINGS = load_settings()
STORE = store.DEFAULT_STORE_DIR
MARKET_CLOSE = dtime(15, 30)
MODEL_NAMES = {"longterm": "Long-term", "intraday": "Intraday 12:30",
               "intraday_close": "Intraday close"}
REFRESH = "60s"   # always: a page opened before 9:15 must still go live


# --- Shared data ------------------------------------------------------------------

def conn():
    db.init_db(SETTINGS.db_path)
    return db.connect(SETTINGS.db_path)



def _store_version() -> float:
    """Newest price input. News is left out: it changes several times a day and each change
    would reload all market data (~7 s freeze); news has its own cache (news())."""
    files = [f for f in STORE.glob("*/*.csv") if f.parent.name != "news"]
    return max((f.stat().st_mtime for f in files), default=0)


# One copy only (max_entries=1): each data update replaces the old copy instead of adding
# another. One year only (the monitor keeps 3 for scoring): a third of the memory.
@st.cache_resource(show_spinner="Loading market data…", max_entries=1)
def market(version: float) -> E.MarketContext | None:
    try:
        return E.MarketContext.load(STORE, years=1 if config.LIVE_CONTEXT_YEARS else None)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False, max_entries=1)
def _news(version: float) -> pd.DataFrame:
    from stockpredictor.nlp import relevance as REL

    df = N.load_news(STORE)
    if "published" in df and not df.empty:
        df = df[df["published"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)]
    return REL.add_relevance(df, store.load_universe(STORE))


def news() -> pd.DataFrame:
    return _news(max((f.stat().st_mtime for f in STORE.glob("news/*.csv")), default=0))


def ctx() -> E.MarketContext | None:
    return market(_store_version())


def live_prices(c) -> dict[str, float]:
    return {r["symbol"]: r["price"] for r in c.execute("SELECT symbol, price FROM live_prices")}


def current_prices(c) -> dict[str, float]:
    """Live prices where the monitor has them, otherwise latest close."""
    m = ctx()
    base = m.closes_on(m.daily["date"].max()) if m else {}
    return {**base, **live_prices(c)}


@st.cache_data(show_spinner=False, max_entries=2)
def _prev_closes(version: float, day: str) -> dict[str, float]:
    m = market(version)
    if m is None:
        return {}
    d = m.daily[m.daily["date"] < pd.Timestamp(day)].sort_values("date")
    return d.groupby("symbol")["close"].last().to_dict()


def prev_closes() -> dict[str, float]:
    """Yesterday's close per stock (the base for today's % up/down)."""
    return _prev_closes(_store_version(), f"{now_ist():%Y-%m-%d}")


def closing_prices(day: str) -> dict[str, float]:
    """Market close (15:30) on `day`: the official close once the evening data is in; before
    that, on the day itself after 15:30, the last live price."""
    m, now = ctx(), now_ist()
    out = {}
    if m is not None:
        d = m.daily[m.daily["date"] == pd.Timestamp(day)]
        out = dict(zip(d["symbol"], d["close"]))
    if not out and day == f"{now:%Y-%m-%d}" and now.time() >= MARKET_CLOSE:
        out = live_prices(conn())
    return out


def pct(new: pd.Series, base: pd.Series) -> pd.Series:
    return pd.to_numeric(new, errors="coerce") / pd.to_numeric(base, errors="coerce") - 1


PCT = st.column_config.NumberColumn(format="%+.2f%%")
_st_dataframe = st.dataframe


def _clean_table(data):
    """Columns of numbers stored as objects (with None) show 'None'; as floats they show blank."""
    if isinstance(data, pd.DataFrame):
        data = data.copy()
        for col in data.columns:
            if data[col].dtype == object:
                vals = data[col].dropna()
                if len(vals) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                     for v in vals):
                    data[col] = pd.to_numeric(data[col], errors="coerce")
                elif vals.empty:
                    data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def _dataframe(data=None, *args, **kwargs):
    return _st_dataframe(_clean_table(data), *args, **kwargs)


st.dataframe = _dataframe


def as_pct(x: pd.Series) -> pd.Series:
    return (x * 100).round(2)


def setting(c, key, default):
    row = c.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def put(c, key, value):
    c.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)", (key, str(value)))
    c.commit()


def dash(values, fmt: str) -> list[str]:
    """Format numbers for display, with '—' where there is no value yet."""
    return ["—" if v is None or pd.isna(v) else fmt.format(v) for v in values]


def rupees(v: float) -> str:
    return f"₹{v:,.0f}"


def need_data() -> bool:
    if ctx() is None:
        st.warning("No market data yet. In the terminal run: `python -m stockpredictor sync-data`")
        return True
    return False


# --- Sidebar -----------------------------------------------------------------------

def health_banner():
    """Problems that need attention, on every page: failed GitHub runs, stale or broken data,
    old models, active kill-switches, model decay, paper vs simulation differences."""
    from stockpredictor.live import safety as S

    try:
        m = ctx()
        items = S.health(conn(), now_ist(), m.daily["date"].max() if m is not None else None)
    except Exception:
        return
    for i in items[:6]:
        (st.error if i["level"] == "error" else st.warning)(i["text"], icon="⚠️")


ALERT_ICON = {"stop-loss": ":material/trending_down:", "target": ":material/flag:",
              "fill": ":material/swap_horiz:", "filing": ":material/description:",
              "negative-news": ":material/feedback:", "decision": ":material/checklist:",
              "info": ":material/info:"}


def _alert_line(r) -> str:
    t = pd.Timestamp(r["ts"]).tz_localize("UTC").tz_convert("Asia/Kolkata") if r["ts"] else None
    msg = str(r["message"])
    msg = msg.split(" ", 2)[-1] if msg[:4].isdigit() and msg.count(" ") >= 2 else msg
    return (f"{ALERT_ICON.get(r['kind'], ':material/notifications:')} "
            f"**{t:%H:%M}** {msg}" if t is not None else msg)


@st.fragment(run_every=REFRESH)
def top_bar():
    """Fixed at the top right of every page (stays while scrolling): today's alerts in a
    panel, My portfolio, Settings."""
    c = conn()
    since = (now_ist().replace(hour=0, minute=0, second=0, microsecond=0)
             .astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%d %H:%M:%S"))
    rows = c.execute("SELECT ts, kind, symbol, message FROM alerts WHERE ts >= ? "
                     "ORDER BY id DESC LIMIT 200", (since,)).fetchall()
    with st.container(key="topbar", horizontal=True, gap="small"):
        with st.popover(f"Alerts · {len(rows)}" if rows else "Alerts",
                        icon=":material/notifications:"):
            if rows:
                st.markdown(f"**Today, {len(rows)} alert{'s' if len(rows) != 1 else ''}**")
                st.markdown("  \n".join(_alert_line(r) for r in rows[:60]))
            else:
                st.caption("No alerts today.")
            older = c.execute("SELECT ts, kind, symbol, message FROM alerts WHERE ts < ? "
                              "ORDER BY id DESC LIMIT 15", (since,)).fetchall()
            if older:
                st.caption("Earlier")
                st.markdown("  \n".join(_alert_line(r) for r in older))
        st.page_link(PORTFOLIO_PAGE, label="My portfolio", icon=":material/account_balance_wallet:")
        st.page_link(SETTINGS_PAGE, label="Settings", icon=":material/settings:")


def sidebar():
    c = conn()
    with st.sidebar:
        m = ctx()
        hb = setting(c, "monitor_heartbeat", None)
        live = "not started"
        if hb:
            age = (now_ist() - datetime.fromisoformat(hb)).total_seconds() / 60
            live = (f"live, prices from {setting(c, 'live_source', '—')}" if age < 3
                    else f"last seen {age:.0f} min ago")
        st.caption(f"Data to **{m.daily['date'].max():%d %b}** · monitor {live}"
                   if m is not None else f"Monitor {live}")
        accuracy_now_sidebar()


@st.fragment(run_every=REFRESH)
def accuracy_now_sidebar():
    sb = SB.compute(conn(), now_ist().replace(tzinfo=None))
    it, ij, lj = sb["intraday_today"], sb["intraday_judged"], sb["longterm_judged"]
    lines = []
    if it["buy_n"] + it["sell_n"]:
        lines.append(f"Intraday today **{it['right']:.0%}** right"
                     + (f" ({(it['right'] - (it['random'] or 0)) * 100:+.0f} vs random)"
                        if it["random"] is not None else ""))
    if ij["n"]:
        lines.append(f"Intraday overall **{ij['accuracy']:.0%}** of {ij['n']}")
    if lj["n"]:
        lines.append(f"Long-term overall **{lj['accuracy']:.0%}** of {lj['n']}")
    if lines:
        st.caption("  \n".join(lines))


# --- Money in each paper book ---------------------------------------------------------

def book_trades(c, book: str, live: dict, fno: bool = False, days: int = 30) -> pd.DataFrame:
    """The book's trades of the last `days` days with the money put in and the gain/loss now
    (closed: final after costs; open: at the live price, after costs)."""
    since = f"{now_ist() - timedelta(days=days):%Y-%m-%d}"
    t = pd.read_sql("SELECT * FROM paper_trades WHERE horizon = ? AND entry_time >= ? "
                    "ORDER BY entry_time DESC, id", c, params=(book, since))
    if t.empty:
        return t
    sign = t["side"].map({"long": 1, "short": -1})
    now_p = t["symbol"].map(live).fillna(t["entry_price"])
    t["now"] = now_p.where(t["status"] == "open", t["exit_price"])
    t["gain"] = t["pnl"].where(t["status"] == "closed",
                               sign * (now_p - t["entry_price"]) * t["qty"] - t["costs"])
    t["invested"] = [FO._blocked(r) for r in t.to_dict("records")] if fno \
        else t["qty"] * t["entry_price"]
    t["Day"] = t["entry_time"].str[:10]
    return t


def money_panel(t: pd.DataFrame, capital: float, what: str = "shares") -> None:
    """Today: money in trades and the live gain/loss in rupees; then each day's result."""
    today = f"{now_ist():%Y-%m-%d}"
    d = t[t["Day"] == today] if not t.empty else t
    g = float(d["gain"].sum()) if not d.empty else 0.0
    inv = float(d["invested"].sum()) if not d.empty else 0.0
    n_open = int((d["status"] == "open").sum()) if not d.empty else 0
    month = float(t["gain"].sum()) if not t.empty else 0.0
    month_inv = float(t["invested"].sum()) if not t.empty else 0.0
    UI.cards([UI.gain_card("Gain / loss today", g, inv or capital, label_base="invested"),
              UI.share_card(f"Money in {what}", min(inv, capital), capital, rupees(inv),
                            f"of ₹{capital:,.0f} capital"),
              UI.share_card("Open now", n_open, max(1, len(d)), f"{n_open} of {len(d)}",
                            "positions still running"),
              UI.gain_card("Last 30 days", month, month_inv or capital, scale=0.05,
                           label_base="invested")])
    if t.empty:
        return
    days = t.groupby("Day").agg(Invested=("invested", "sum"), Gain=("gain", "sum"),
                                Trades=("id", "count")).sort_index(ascending=False)
    days["% on invested"] = days["Gain"] / days["Invested"].where(days["Invested"] > 0) * 100
    bars = days.reset_index().sort_values("Day")
    st.altair_chart(alt.Chart(bars).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("Day:N", title=None, sort=None), y=alt.Y("Gain:Q", title="Gain / loss (₹)"),
        color=alt.condition(alt.datum.Gain >= 0, alt.value(UI.UP), alt.value(UI.DOWN)),
        tooltip=["Day", alt.Tooltip("Gain:Q", format="+,.0f"), "Trades"]).properties(height=200),
        width="stretch")
    st.dataframe(UI.pnl_colors(days.reset_index(), ["Gain", "% on invested"]), hide_index=True,
                 width="stretch", column_config={
        "Invested": st.column_config.NumberColumn(f"Money in {what}", format="₹%,.0f"),
        "Gain": st.column_config.NumberColumn("Gain / loss (after costs)", format="₹%+,.0f"),
        "% on invested": st.column_config.NumberColumn(format="%+.2f%%")})


# --- IPO analysis --------------------------------------------------------------------

@st.cache_data(ttl=900, show_spinner="Getting IPOs from NSE…")
def _ipos_now(day: str) -> tuple[pd.DataFrame, str]:
    """Open and coming IPOs with their terms (lot, fresh / offer for sale) and the live bid
    table by investor type."""
    from stockpredictor.data import ipo as IPO

    try:
        s = IPO.session()
        issues = IPO.open_issues(s)
    except Exception as exc:
        return pd.DataFrame(), str(exc)
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        extra = {}
        try:
            extra = IPO.detail(s, r["symbol"], "SME" if r["segment"] == "sme" else "EQ")
        except Exception:
            pass
        try:                         # the category table updates during the day; prefer it
            js = IPO._get(s, f"ipo-active-category?symbol={r['symbol']}")
            live = IPO.bid_table(js.get("dataList"))
            if not live.empty and live["offered"].fillna(0).sum() > 0:
                extra["bids"] = live
        except Exception:
            pass
        return {**r.to_dict(), **extra}

    with ThreadPoolExecutor(max_workers=6) as pool:      # all IPOs at once, not one by one
        rows = list(pool.map(one, [r for _, r in issues.iterrows()]))
    return pd.DataFrame(rows), ""


def page_ipo():
    from stockpredictor.app import ipo_page
    from stockpredictor.config import SHARED_MODELS_DIR
    from stockpredictor.models import ipo as MIPO

    today = pd.Timestamp(now_ist().date())
    issues, err = _ipos_now(f"{today:%Y-%m-%d}")
    m = ctx()
    ipo_page.render(issues, err, MIPO.IPOModel.load(SHARED_MODELS_DIR / "ipo"),
                    m.indices if m is not None else None, today)


# --- Overview ------------------------------------------------------------------------

def page_overview():
    overview_cards()


SCHEDULE = [("09:15", "Market opens; live prices every minute"),
            ("09:20", "Option selling: first iron fly; others at 9:30, 9:45, 11:00"),
            ("09:46", "Picks: 25 + 25 shortlisted, the strongest 3–5 a side traded"),
            ("12:30", "First intraday book closes"),
            ("15:15", "Close book, candle experiment, F&O and option selling close"),
            ("15:40", "Day's paper results go to GitHub"),
            ("18:37", "GitHub: market data, then training on today's results")]


@st.fragment(run_every=REFRESH)
def overview_cards():
    c = conn()
    live = live_prices(c)
    now = now_ist()
    today = f"{now:%Y-%m-%d}"
    books = [("Until 12:30", PI.HORIZON, False), ("Until the close", PI.CLOSE_HORIZON, False),
             ("Candle experiment", PI.CANDLE_HORIZON, False), ("Futures", FO.FUT_BOOK, True),
             ("Options", FO.OPT_BOOK, True)]
    items, total, month, total_inv, month_inv = [], 0.0, 0.0, 0.0, 0.0
    for name, book, fno in books:
        cap = {FO.FUT_BOOK: config.FUT_CAPITAL, FO.OPT_BOOK: config.OPT_CAPITAL}.get(
            book, SETTINGS.paper_capital_intraday)
        t = book_trades(c, book, live, fno=fno)
        d = t[t["Day"] == today] if not t.empty else t
        g = float(d["gain"].sum()) if not d.empty else 0.0
        inv = float(d["invested"].sum()) if not d.empty else 0.0
        total += g
        total_inv += inv
        month += float(t["gain"].sum()) if not t.empty else 0.0
        month_inv += float(t["invested"].sum()) if not t.empty else 0.0
        note = f"{len(d)} trades on {rupees(inv)}" if len(d) else "No trades today"
        items.append(UI.card(name, UI.money(g), note, abs(g / inv) / 0.03 if inv else 0.0,
                             "up" if g > 0 else "down" if g < 0 else "neutral"))
    weekday = now.weekday() < 5
    hhmm = f"{now:%H:%M}"
    UI.hero(f"{now:%A %d %B, %H:%M}" + ("" if weekday else " — weekend, market closed"),
            total,
            (f"Today's gain or loss across the intraday and F&O books, on {rupees(total_inv)} "
             "invested." if total_inv else "No intraday or F&O trades yet today.")
            + f" Each cash book starts the day with {rupees(SETTINGS.paper_capital_intraday)}; "
              f"futures {rupees(config.FUT_CAPITAL)}, options {rupees(config.OPT_CAPITAL)}.",
            [(t, w, weekday and hhmm >= t) for t, w in SCHEDULE])
    st.subheader("Books today")
    UI.cards(items)
    from stockpredictor.paper import optsell as OS
    os_pnl = [OS.value(c, stg.book, live, today)["pnl"] for stg in OS.STRATEGIES]
    if any(os_pnl):
        st.subheader("Option selling today")
        UI.cards([UI.card(stg.label, UI.money(v), "", abs(v) / (0.02 * config.OPTSELL_CAPITAL),
                          "up" if v > 0 else "down" if v < 0 else "neutral")
                  for stg, v in zip(OS.STRATEGIES, os_pnl)])
    E.ensure_account(c, SETTINGS.paper_capital_longterm)
    lt = E.value(c, live)
    longterm = []
    if lt.get("capital"):
        longterm = [UI.gain_card("Long-term since start", lt["equity"] - lt["capital"],
                                 lt["capital"], 0.2),
                    UI.share_card("Long-term invested", lt["equity"] - lt["cash"], lt["equity"],
                                  rupees(lt["equity"] - lt["cash"]),
                                  f"{lt.get('positions', 0)} holdings")]
    st.subheader("Longer view")
    st.caption("Each paper book on its own: gain or loss over the last 30 days after costs, "
               "as a share of the book's capital.")
    from stockpredictor.paper import lab as LAB

    labels, caps = _all_books()
    h = LAB.history(c, tuple(labels))
    h = h[h["day"] >= f"{now - timedelta(days=30):%Y-%m-%d}"]
    per = h.groupby("book").agg(pnl=("pnl", "sum"), days=("day", "nunique"))
    book_cards = []
    for book, label in labels.items():
        if book not in per.index:
            continue
        g, n = float(per.loc[book, "pnl"]), int(per.loc[book, "days"])
        book_cards.append(UI.card(label, UI.money(g), f"{g / caps[book]:+.2%} of {rupees(caps[book])} "
                                  f"over {n} day{'s' if n != 1 else ''}",
                                  abs(g / caps[book]) / 0.05,
                                  "up" if g > 0 else "down" if g < 0 else "neutral"))
    UI.cards([*longterm, *book_cards] or
             [UI.card("No closed paper trades in 30 days", "₹0", "", 0.0)])


# --- US stocks (S&P 500): runs on GitHub (us-daily.yml); shown from its published state ---

@st.cache_data(ttl=900, show_spinner="Getting the US book from GitHub…")
def _us_state(slot: int) -> str | None:
    """Download paper-state-us/state.db (public branch) to data/us_state.db."""
    import shutil
    import urllib.request

    repo = store.default_remote().rstrip("/").removesuffix(".git").split("github.com/")[-1]
    url = f"https://raw.githubusercontent.com/{repo}/paper-state-us/state.db"
    dest = config.DATA_DIR / "us_state.db"
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dest.with_suffix(".part"), "wb") as f:
            shutil.copyfileobj(r, f)
        dest.with_suffix(".part").replace(dest)
    except Exception:
        if not dest.exists():
            return None
    _us_fix_splits(dest, repo)
    return str(dest)


@st.cache_data(ttl=86400, show_spinner=False)
def _us_actions(day: str, repo: str) -> pd.DataFrame:
    """US corporate actions (splits), downloaded once a day."""
    import io
    import urllib.request

    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/market-data-us/"
                                "corporate_actions.csv", timeout=60) as r:
        return pd.read_csv(io.BytesIO(r.read()))


def _us_fix_splits(db_path, repo: str) -> None:
    """Splits / bonus issues on the downloaded copy (the same once-only repair GitHub's run
    applies), so a split never shows as a loss while the next run is pending."""
    import io
    import sqlite3
    import urllib.request

    from stockpredictor.paper import splits as SP

    try:
        acts = _us_actions(f"{datetime.now():%Y-%m-%d}", repo)
        c = sqlite3.connect(db_path)
        c.row_factory = sqlite3.Row
        today = f"{pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d}"
        SP.repair(c, acts, fractional=True)
        SP.adjust_open(c, acts, today, fractional=True)
        c.close()
    except Exception:
        pass


def _us_conn():
    import sqlite3

    path = _us_state(int(datetime.now().timestamp() // 900))
    if path is None:
        st.info("The US book appears after its first GitHub run (us-daily.yml, after each US close).")
        return None
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    return c


def _us_prices(c) -> dict[str, float]:
    last = pd.read_sql("SELECT symbol, close, MAX(date) AS date FROM daily_prices GROUP BY symbol", c)
    return dict(zip(last["symbol"], last["close"]))


@st.cache_data(ttl=86400, show_spinner=False)
def _us_quotes(symbols: tuple[str, ...], slot: str) -> dict[str, float]:
    """Latest Yahoo prices for US symbols (BRK.B -> BRK-B). `slot` sets how often: a
    5-minute bucket for holdings, the date for sold stocks (once a day)."""
    from concurrent.futures import ThreadPoolExecutor

    import yfinance as yf

    def one(sym):
        try:
            p = yf.Ticker(sym.replace(".", "-")).fast_info["last_price"]
            return sym, float(p) if p and p == p else None
        except Exception:
            return sym, None
    with ThreadPoolExecutor(max_workers=8) as pool:      # all at once, not one by one
        return {k: v for k, v in pool.map(one, symbols) if v is not None}


def page_niftybees():
    from stockpredictor.paper import guard
    from stockpredictor.paper import lab as LAB

    st.title("NiftyBees intraday")
    st.caption(f"The Nifty 50 ETF, bought or sold short at about 9:46 and closed at 15:15 the same "
               f"day, with ₹{LAB.NIFTYBEES_CAPITAL:,.0f}. It follows the market's first 30 "
               f"minutes, and only trades when at least {0.5 + LAB.NIFTYBEES_MIN:.1%} of stocks "
               f"moved the same way. Best of ten rules tested on 10 years, but none beat costs: "
               f"about +8.5 bp a trade before costs of about 10 bp. Paper only.")
    c = conn()
    why = guard.all_paused(c).get(LAB.NIFTYBEES_BOOK)
    if why:
        st.warning(why)
    money_panel(book_trades(c, LAB.NIFTYBEES_BOOK, live_prices(c)), LAB.NIFTYBEES_CAPITAL,
                "NiftyBees")


@st.cache_data(ttl=3600, show_spinner=False)
def _asset_prices(hour: str) -> pd.DataFrame:
    from stockpredictor.paper import assets as A

    return A.prices()


def page_assets():
    from stockpredictor.paper import assets as A

    st.title("Gold & silver")
    if st.button("Refresh prices", icon=":material/refresh:", help="Get the latest closes now"):
        _asset_prices.clear()
    st.caption(f"Gold and silver through their NSE ETFs (GoldBees, SilverBees), held for the "
               f"long run. Two books with ₹{A.CAPITAL:,.0f} each, half per ETF: **buy and "
               f"hold**, and a **trend filter** that holds an ETF only while it closed above its "
               f"200-day average the day before, otherwise that half waits in cash. Trades at the "
               f"close, whole units, Zerodha delivery costs. Started {A.START:%d %b %Y}; rebuilt "
               f"from daily closes, so it is right even when the Mac was off. Paper only.")
    try:
        px = _asset_prices(f"{now_ist():%Y-%m-%d %H}")
    except Exception as exc:
        st.warning(f"Prices unavailable ({str(exc)[:100]}). Try again shortly.")
        return
    if px.empty:
        st.warning("No prices from Yahoo right now.")
        return
    last = {a: px[a].dropna() for a in A.ASSETS if a in px}
    started = px.index[-1] >= pd.Timestamp(A.START)
    for key, label in A.STRATEGIES.items():
        b = A.simulate(px, key, A.START)
        st.subheader(label)
        if not started or b.equity.empty:
            plan = [A.ASSETS[a].split(" (")[0] for a, on in b.signal.items() if on]
            st.caption(f"Starts {A.START:%d %b}: first buys at that close: "
                       f"{', '.join(plan) or 'none (every ETF is below its 200-day average)'}.")
            continue
        eq = float(b.equity.iloc[-1])
        inv = sum(b.units[a] * float(last[a].iloc[-1]) for a in last)
        UI.cards([UI.gain_card("Book gain since start", eq - A.CAPITAL, A.CAPITAL, scale=0.1),
                  UI.share_card("Invested", inv, eq, f"₹{inv:,.0f}",
                                f"{sum(1 for u in b.units.values() if u)} of {len(A.ASSETS)} ETFs"),
                  UI.card("Cash", f"₹{b.cash:,.0f}", "waiting", b.cash / eq if eq else 0, "neutral",
                          f"{b.cash / eq:.0%}" if eq else "")])
        rows = []
        for a, name in A.ASSETS.items():
            if a not in last:
                continue
            p = float(last[a].iloc[-1])
            s = last[a].rolling(A.SMA_DAYS).mean().iloc[-1]
            rows.append({"ETF": name, "Units": b.units[a], "Price (₹)": round(p, 2),
                         "Value (₹)": round(b.units[a] * p),
                         "vs 200-day avg": f"{p / s - 1:+.1%}" if pd.notna(s) else "",
                         "Tomorrow": ("hold" if b.units[a] else "buy") if b.signal.get(a)
                         else ("sell" if b.units[a] else "stay in cash")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if not b.trades.empty:
            with st.expander(f"Trades ({len(b.trades)})"):
                t = b.trades.sort_values("date", ascending=False).copy()
                t["date"] = t["date"].dt.strftime("%d %b %Y")
                t["asset"] = t["asset"].map(A.ASSETS)
                st.dataframe(t.round(2), hide_index=True, use_container_width=True)
    with st.expander("History: how both rules did since 2010", expanded=not started):
        st.caption("The same rules replayed on past closes (silver's half waits in cash until "
                   "SilverBees listed in Feb 2022). Past results, not a forecast.")
        curves, rows = {}, []
        for key, label in A.STRATEGIES.items():
            e = A.simulate(px, key, "2010-01-01").equity
            curves[label] = e
            s = A.stats(e)
            rows.append({"Rule": label, "Yearly return": f"{s['cagr']:.1%}",
                         "Worst fall": f"{s['max_dd']:.0%}", "₹1 lakh became": f"₹{e.iloc[-1]:,.0f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.line_chart(pd.DataFrame(curves).ffill(), height=280)


def page_us_paper():
    st.title("US stocks paper book")
    if st.button("Refresh prices", icon=":material/refresh:",
                 help="Get the latest prices and the latest book from GitHub now"):
        _us_quotes.clear()
        _us_state.clear()
    us_paper_body()


def us_paper_body():
    st.caption("The S&P 500 long-term book, run on GitHub after each US close: it buys the "
               "top-ranked stocks (fractional shares, no commission) and sells a holding when it "
               "drops out of the top ranks, hits its stop-loss or gets strongly negative news. "
               "Orders decided after a close are filled at the next close.")
    c = _us_conn()
    if c is None:
        return
    px = _us_prices(c)
    acct = c.execute("SELECT capital, cash FROM paper_accounts WHERE horizon = 'longterm'").fetchone()
    held = pd.read_sql("SELECT symbol, qty, entry_price, entry_time FROM paper_trades "
                       "WHERE horizon = 'longterm' AND status = 'open'", c)
    if acct is None:
        st.info("No paper account yet.")
        return
    now_ny = pd.Timestamp.now(tz="America/New_York")
    live = _us_quotes(tuple(sorted(held["symbol"])), f"{now_ny:%Y-%m-%d}")
    held["close"] = held["symbol"].map(px)
    held["price"] = held["symbol"].map(live).fillna(held["close"])
    held["value"] = held["qty"] * held["price"].fillna(held["entry_price"])
    held["gain"] = held["value"] - held["qty"] * held["entry_price"]
    inv = float(held["value"].sum())
    cash, cap = float(acct["cash"]), float(acct["capital"])
    equity = cash + inv
    closed = pd.read_sql("SELECT symbol, qty, entry_time, entry_price, exit_time, exit_price, pnl, "
                         "exit_reason FROM paper_trades WHERE horizon = 'longterm' AND status = 'closed' "
                         "ORDER BY exit_time DESC", c)
    UI.cards([UI.gain_card("Book gain since start", equity - cap, cap, scale=0.2, cur="$"),
              UI.share_card("Invested", inv, equity, f"${inv:,.2f}", f"{len(held)} holdings"),
              UI.card("Cash", f"${cash:,.2f}", "for the next buys", cash / equity if equity else 0,
                      "neutral", f"{cash / equity:.0%}" if equity else ""),
              UI.gain_card("Closed trades", float(closed["pnl"].sum()) if not closed.empty else 0.0,
                           cap, scale=0.1, cur="$")])
    pend = pd.read_sql("SELECT created, side, symbol, reason FROM paper_orders "
                       "WHERE horizon = 'longterm' AND status = 'pending' ORDER BY side DESC, symbol", c)
    if not pend.empty:
        buys = ", ".join(pend.loc[pend["side"] == "buy", "symbol"]) or "none"
        sells = ", ".join(pend.loc[pend["side"] == "sell", "symbol"]) or "none"
        st.info(f"**Next US close** — buy: {buys} · sell: {sells}")
    st.subheader("Holdings")
    open_ = 9.5 <= now_ny.hour + now_ny.minute / 60 < 16 and now_ny.weekday() < 5
    st.caption(f"Prices from Yahoo, fetched once a day; press **Refresh prices** for the latest "
               f"({'market open' if open_ else 'market closed: last trade'}). Book decisions "
               "still use the official close.")
    if held.empty:
        st.caption("Nothing held yet.")
    else:
        held["day"] = held["price"] / held["close"] - 1
        st.dataframe(UI.pnl_colors(held[["symbol", "qty", "entry_price", "close", "price", "day",
                                         "value", "gain"]]
                                   .rename(columns={"symbol": "Stock", "qty": "Shares",
                                                    "entry_price": "Bought at", "close": "Last close",
                                                    "price": "Now", "day": "Today",
                                                    "value": "Value", "gain": "Gain / loss"}),
                                   ["Gain / loss", "Today"]), hide_index=True, width="stretch", column_config={
            k: st.column_config.NumberColumn(format="$%.2f")
            for k in ("Bought at", "Last close", "Now", "Value", "Gain / loss")}
            | {"Shares": st.column_config.NumberColumn(format="%.4f"),
               "Today": st.column_config.NumberColumn(format="percent")})
    st.subheader("Sold")
    if closed.empty:
        st.caption("No sells yet.")
    else:
        closed["Return"] = closed["exit_price"] / closed["entry_price"] - 1
        today_px = _us_quotes(tuple(sorted(set(closed["symbol"]))), f"{now_ny:%Y-%m-%d}")
        closed["Price today"] = closed["symbol"].map(today_px)
        closed["Since sold"] = closed["Price today"] / closed["exit_price"] - 1
        st.dataframe(UI.pnl_colors(closed.rename(columns={
            "symbol": "Stock", "qty": "Shares", "entry_time": "Bought", "entry_price": "Bought at",
            "exit_time": "Sold", "exit_price": "Sold at", "pnl": "Gain / loss",
            "exit_reason": "Why sold"}), ["Gain / loss", "Return"]), hide_index=True,
            width="stretch", column_config={k: st.column_config.NumberColumn(format="$%.2f")
                                            for k in ("Bought at", "Sold at", "Gain / loss", "Price today")}
            | {"Return": st.column_config.NumberColumn(format="percent"),
               "Since sold": st.column_config.NumberColumn(format="percent"),
               "Shares": st.column_config.NumberColumn(format="%.4f")})
    us_news_section(list(held["symbol"]) + list(pend["symbol"]) if not pend.empty
                    else list(held["symbol"]), "News on the book's stocks")
    eq = pd.read_sql("SELECT date, equity FROM paper_equity WHERE horizon = 'longterm' ORDER BY date", c)
    if len(eq) > 1:
        st.subheader("Book value")
        st.altair_chart(alt.Chart(eq).mark_area(line={"color": UI.NEUTRAL}, color=UI.NEUTRAL,
                                                opacity=0.15).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("equity:Q", title="Book value ($)", scale=alt.Scale(zero=False))), width="stretch")


@st.cache_data(ttl=1800, show_spinner="Getting US news from GitHub…")
def _us_news(slot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The US data branch's last two months of scored headlines and its universe."""
    import io
    import urllib.request

    repo = store.default_remote().rstrip("/").removesuffix(".git").split("github.com/")[-1]
    base = f"https://raw.githubusercontent.com/{repo}/market-data-us/"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return pd.read_csv(io.BytesIO(r.read()))
    try:
        uni = get("universe.csv")
    except Exception:
        return pd.DataFrame(columns=N.NEWS_COLS), pd.DataFrame(columns=["symbol", "name"])
    now = pd.Timestamp.now(tz="UTC")
    parts = []
    for m in {f"{now:%Y-%m}", f"{now - pd.Timedelta(days=28):%Y-%m}"}:
        try:
            parts.append(get(f"news/{m}.csv"))
        except Exception:
            pass
    if not parts:
        return pd.DataFrame(columns=N.NEWS_COLS), uni
    df = pd.concat(parts, ignore_index=True)
    df["published"] = pd.to_datetime(df["published"], utc=True)
    keep = [not N.is_noise(t, s_) for t, s_ in zip(df["title"], df.get("source", "").fillna(""))]
    return df[keep].reset_index(drop=True), uni


def us_news_section(symbols: list[str], title: str) -> None:
    """Company news for the US book: the stocks in `symbols` first, then the strongest
    headlines across the S&P 500 (last 3 days)."""
    from stockpredictor.paper import lab as LAB

    df, uni = _us_news(int(datetime.now().timestamp() // 1800))
    st.subheader(title)
    if df.empty:
        st.caption("No US news yet: GitHub fetches it after each US close.")
        return
    recent = df[(df["published"] > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3))
                & df["sentiment"].notna()].copy()
    recent = recent[~recent["title"].astype(str).str.contains(N.PRICE_MOVE)]
    if not recent.empty and "name" in uni:
        recent = recent[LAB.about_company(recent, uni)]
    if recent.empty:
        st.caption("No company news in the last 3 days.")
        return
    recent["When"] = recent["published"].dt.tz_convert("America/New_York").dt.strftime("%d %b %H:%M")
    recent["Tone"] = recent["sentiment"].map(lambda v: f"{v:+.2f}")
    mine = recent[recent["symbol"].isin(symbols)].sort_values("published", ascending=False)
    other = recent[~recent["symbol"].isin(symbols)]
    other = other.loc[other["sentiment"].abs().sort_values(ascending=False).index].head(40)
    cols = {"When": "When (New York)", "symbol": "Stock", "title": "Headline", "Tone": "Tone",
            "url": "Link"}
    cfg = {"Link": st.column_config.LinkColumn(display_text="open")}
    st.markdown("**Your stocks**")
    if mine.empty:
        st.caption("No news on these stocks in the last 3 days.")
    else:
        st.dataframe(mine[list(cols)].rename(columns=cols), hide_index=True, width="stretch",
                     column_config=cfg)
    st.markdown("**Strongest company news in the S&P 500**")
    st.dataframe(other[list(cols)].rename(columns=cols), hide_index=True, width="stretch",
                 column_config=cfg)
    st.caption("Only company events (results, guidance, deals, approvals, lawsuits, management). "
               "Predictions, ratings, \"stocks to buy\" lists and opinion pieces are left out. "
               "Tone from FinBERT: −1 very negative, +1 very positive. A holding with strongly "
               "negative news is sold at the next close.")


@st.cache_data(ttl=3600, show_spinner=False)
def _us_backtest(slot: int) -> dict | None:
    import urllib.request

    repo = store.default_remote().rstrip("/").removesuffix(".git").split("github.com/")[-1]
    try:
        with urllib.request.urlopen(
                f"https://raw.githubusercontent.com/{repo}/models-us/longterm_us/backtest.json",
                timeout=30) as r:
            return json.load(r)
    except Exception:
        return None


def page_us_research():
    st.title("US stocks research")
    st.caption("The same long-term model as India, trained on GitHub on S&P 500 prices since "
               "2005 (and US news for the bad-news filter). Picks are judged after one week "
               "against the S&P 500.")
    c = _us_conn()
    if c is None:
        return
    px = _us_prices(c)
    picks = pd.read_sql("SELECT date, rank, symbol, confidence FROM predictions WHERE horizon = "
                        "'longterm' AND direction = 'up' AND date = (SELECT MAX(date) FROM "
                        "predictions WHERE horizon = 'longterm') ORDER BY rank LIMIT 15", c)
    judged = pd.read_sql("SELECT correct FROM predictions WHERE horizon = 'longterm' "
                         "AND correct IS NOT NULL", c)
    bt_ = _us_backtest(int(datetime.now().timestamp() // 3600)) or {}
    s = (bt_.get("strategies") or {}).get("daily") or {}
    items = []
    if bt_.get("ic_mean") is not None:
        items.append(UI.card("Ranking skill (IC)", f"{bt_['ic_mean']:.3f}", "weekly, out of sample",
                             min(1.0, bt_["ic_mean"] / 0.08), "up", f"{bt_['ic_mean']:.3f}"))
    if s:
        items.append(UI.card("Backtest return", f"{s['cagr']:.1%} a year", f"Sharpe {s['sharpe']:.2f}",
                             min(1.0, s["cagr"] / 0.4), "up" if s["cagr"] > 0 else "down", f"{s['cagr']:.0%}"))
        items.append(UI.card("Worst fall", f"{s['max_drawdown']:.0%}", "backtest", abs(s["max_drawdown"]),
                             "down", f"{s['max_drawdown']:.0%}"))
    if len(judged):
        acc = float(judged["correct"].mean())
        items.append(UI.card("Live picks right", f"{acc:.0%}", f"{len(judged)} judged", acc, "up" if acc > 0.5 else "down",
                             f"{acc:.0%}"))
    if items:
        UI.cards(items)
        st.caption("Backtest uses today's S&P 500 list, so it is flattered by survivorship bias.")
    st.subheader("Latest picks")
    if picks.empty:
        st.caption("No picks yet.")
    else:
        st.caption(f"After the US close of {picks['date'].iloc[0]}.")
        picks["Last close"] = picks["symbol"].map(px)
        st.dataframe(picks[["rank", "symbol", "confidence", "Last close"]].rename(columns={
            "rank": "#", "symbol": "Stock", "confidence": "Confidence"}), hide_index=True,
            width="stretch", column_config={"Confidence": st.column_config.ProgressColumn(
                format="percent", min_value=0, max_value=1),
                "Last close": st.column_config.NumberColumn(format="$%.2f")})
    us_news_section(list(picks["symbol"]), "News on the picks")

# --- Option selling lab ------------------------------------------------------------------

def page_optsell():
    from stockpredictor.paper import optsell as OS

    st.title("Option selling")
    st.caption("Five hedged Nifty weekly strategies run side by side on paper, each with its own "
               f"{rupees(config.OPTSELL_CAPITAL)}, so the live results show which idea earns. All sell "
               "time value (index options are usually priced for more movement than arrives) and buy "
               "wings that cap the worst day. Prices from Angel One; everything closes at 15:15.")
    optsell_board(OS)


@st.fragment(run_every=REFRESH)
def optsell_board(OS):
    c = conn()
    live = live_prices(c)
    day = f"{now_ist():%Y-%m-%d}"
    hist = OS.history(c)
    items, rows = [], []
    for stg in OS.STRATEGIES:
        v = OS.value(c, stg.book, live, day)
        skip = setting(c, f"os_skip_{stg.book}_{day}", None)
        note = (f"{v['open']} of {v['legs']} legs open" if v["legs"] else
                f"No trade today: {skip}" if skip else f"Enters at {stg.entry:%H:%M}")
        items.append(UI.card(stg.label, UI.money(v["pnl"]), note,
                             abs(v["pnl"]) / (0.02 * config.OPTSELL_CAPITAL),
                             "up" if v["pnl"] > 0 else "down" if v["pnl"] < 0 else "neutral"))
        h = hist[hist["book"] == stg.book]["pnl"]
        eq = h.cumsum()
        rows.append({"Strategy": stg.label, "Days traded": len(h), "Total": h.sum(),
                     "Average day": h.mean() if len(h) else None,
                     "Winning days": (h > 0).mean() if len(h) else None,
                     "Worst day": h.min() if len(h) else None,
                     "Deepest fall": (eq - eq.cummax()).min() if len(h) else None,
                     "On capital": h.sum() / config.OPTSELL_CAPITAL})
    st.subheader("Today")
    UI.cards(items)
    st.subheader("Leaderboard")
    board = pd.DataFrame(rows).sort_values("Total", ascending=False)
    money_cols = ("Total", "Average day", "Worst day", "Deepest fall")
    if not board["Days traded"].any():
        when = {s.label: f"{s.entry:%H:%M}" + (", expiry day only" if s.expiry_only else "")
                + (", only when VIX > realized" if s.vrp_filter else "") for s in OS.STRATEGIES}
        board = board[["Strategy", "Days traded"]].assign(Entry=board["Strategy"].map(when))
    st.dataframe(UI.pnl_colors(board, list(money_cols) + ["On capital"]), hide_index=True,
                 width="stretch", column_config={
                     **{k: st.column_config.NumberColumn(format="₹%,.0f") for k in money_cols},
                     "Winning days": st.column_config.NumberColumn(format="percent"),
                     "On capital": st.column_config.NumberColumn(format="percent")})
    st.subheader("What the results lean towards")
    traded = board[board["Days traded"] >= 20]
    if len(traded) < 2:
        st.caption("Each strategy needs about 20 trading days before the comparison means much; "
                   f"the most so far is {int(board['Days traded'].max() or 0)}. The questions it will "
                   "answer: does entering later beat 9:20? does managing to a 50% profit beat holding "
                   "to 15:15? does the VIX-above-realized filter skip the bad days? is expiry day "
                   "where the edge is?")
    else:
        best = traded.iloc[0]
        st.caption(f"Best so far: **{best['Strategy']}**, {UI.money(best['Total'])} over "
                   f"{best['Days traded']} days ({best['Winning days']:.0%} winning days). "
                   "Treat differences of a few hundred rupees as noise until each has 60+ days.")
    for stg in OS.STRATEGIES:
        legs = pd.read_sql("SELECT entry_time, symbol, side, qty, entry_price, stop_loss, "
                           "exit_price, pnl, status, exit_reason FROM paper_trades WHERE horizon = ? "
                           "ORDER BY id DESC LIMIT 40", c, params=(stg.book,))
        with st.expander(f"{stg.label}: legs"):
            if legs.empty:
                st.caption("No trades yet.")
            else:
                legs["now"] = legs["symbol"].map(live)
                st.dataframe(UI.pnl_colors(legs, ["pnl"]), hide_index=True, width="stretch")


# --- Strategy lab: every paper book side by side --------------------------------------------

def _all_books() -> tuple[dict[str, str], dict[str, float]]:
    from stockpredictor.paper import lab as LAB
    from stockpredictor.paper import optsell as OS

    cash = SETTINGS.paper_capital_intraday
    labels = {PI.HORIZON: "Model, until 12:30", PI.CLOSE_HORIZON: "Model, until the close",
              PI.CANDLE_HORIZON: "Model + morning candles",
              **{s.book: s.label for s in LAB.CASH},
              FO.FUT_BOOK: "Model picks as stock futures", FO.OPT_BOOK: "Model picks as options",
              LAB.MIM_BOOK: LAB.FUTURES.label,
              **{s.book: f"Option selling: {s.label}" for s in OS.STRATEGIES}}
    caps = {**{b: cash for b in (*PI.BOOKS, *LAB.CASH_BOOKS)}, LAB.NIFTYBEES_BOOK: LAB.NIFTYBEES_CAPITAL,
            FO.FUT_BOOK: config.FUT_CAPITAL,
            FO.OPT_BOOK: config.OPT_CAPITAL, LAB.MIM_BOOK: LAB.MIM_CAPITAL,
            **{s.book: config.OPTSELL_CAPITAL for s in OS.STRATEGIES}}
    return labels, caps


def page_lab():
    from stockpredictor.paper import lab as LAB

    st.title("Strategy lab")
    st.caption("Every paper book on one board: the model's books, rule-based strategies from the "
               "research literature, F&O and option selling. Each trades its own capital on the "
               "same live prices with the same costs, so over time the board shows which ideas "
               "earn. Judge a strategy by its t-stat and worst day as well as its total; under "
               "about 20 days each, differences are mostly luck.")
    lab_board(LAB)


@st.fragment(run_every=REFRESH)
def lab_board(LAB):
    c = conn()
    labels, caps = _all_books()
    hist = LAB.history(c, tuple(labels))
    since = st.segmented_control("Period", ["Last 30 days", "Since the start"],
                                 default="Since the start", label_visibility="collapsed")
    if since == "Last 30 days" and not hist.empty:
        hist = hist[hist["day"] >= f"{now_ist() - timedelta(days=30):%Y-%m-%d}"]
    board = LAB.leaderboard(hist, caps, labels)
    board["Capital"] = [caps[b] for b in (next(k for k, v in labels.items() if v == s)
                                          for s in board["Strategy"])]
    money_cols = ["Total", "Average day", "Worst day", "Deepest fall", "Capital"]
    show = board.copy()
    for col in money_cols:
        show[col] = show[col].map(lambda v: "" if pd.isna(v) else UI.money(v) if col != "Capital"
                                  else rupees(v))
    show["Winning days"] = board["Winning days"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
    show["t-stat"] = board["t-stat"].map(lambda v: "" if pd.isna(v) else f"{v:+.1f}")
    show["On capital"] = board["On capital"].map(lambda v: f"{v:+.2%}")
    st.dataframe(show[["Strategy", "Days traded", "Total", "On capital", "Average day",
                       "Winning days", "Worst day", "Deepest fall", "t-stat", "Capital"]],
                 hide_index=True, width="stretch")
    traded = board[board["Days traded"] >= 20]
    if len(traded):
        lead = traded.sort_values("On capital", ascending=False).iloc[0]
        st.caption(f"Leaning towards **{lead['Strategy']}**: {lead['On capital']:+.2%} on its capital "
                   f"over {lead['Days traded']} days (t-stat {lead['t-stat'] or 0:+.1f}). A t-stat "
                   "above 2 is the bar this project uses before trusting an edge.")
    else:
        st.caption("No book has 20 traded days yet; the board starts to mean something after that.")
    if not hist.empty:
        h = hist.assign(Strategy=hist["book"].map(labels),
                        ret=hist["pnl"] / hist["book"].map(caps))
        h = h.sort_values("day")
        h["Cumulative return"] = h.groupby("book")["ret"].cumsum()
        h["day"] = pd.to_datetime(h["day"])
        st.altair_chart(alt.Chart(h).mark_line(point=True).encode(
            x=alt.X("day:T", title=None), y=alt.Y("Cumulative return:Q", axis=alt.Axis(format="%")),
            color=alt.Color("Strategy:N", legend=alt.Legend(orient="bottom", columns=3),
                            scale=alt.Scale(range=UI.CATEGORIES)),
            tooltip=["Strategy", alt.Tooltip("day:T"), alt.Tooltip("Cumulative return:Q", format="+.2%")]
        ).properties(height=320), width="stretch")

    st.subheader("Where the money went")
    try:
        from stockpredictor.data import intraday as I

        cash = {b: l for b, l in labels.items() if b in (*PI.BOOKS, *LAB.CASH_BOOKS)}
        x = ctx()
        att = LAB.attribution(c, I.load_summaries(STORE), x.universe if x is not None
                              else store.load_universe(STORE), cash)
    except Exception:
        att = pd.DataFrame()
    if att.empty:
        st.caption("Appears once the stock books have closed trades.")
    else:
        money = ["Market's move", "Sector's move", "Stock picking", "Costs", "Net"]
        show = att.copy()
        for col in money:
            show[col] = show[col].map(UI.money)
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Last 60 days of the stock books, split into what the whole market did "
                   "while the trades were open, what the stock's sector did beyond that, the "
                   "stock picking itself (the rest), and costs. A long-short book should earn "
                   "from stock picking; if picking is positive but the net is negative, costs "
                   "or the market's direction are the problem, not the picks.")

    st.subheader("Today in the lab")
    day = f"{now_ist():%Y-%m-%d}"
    live = live_prices(c)
    for stg in (*LAB.CASH, LAB.FUTURES):
        t = book_trades(c, stg.book, live, fno=stg.book == LAB.MIM_BOOK, days=1)
        t = t[t["entry_time"].str.startswith(day)] if not t.empty else t
        g = float(t["gain"].sum()) if not t.empty else 0.0
        skip = setting(c, f"os_skip_{stg.book}_{day}", None)
        with st.expander(f"{stg.label}: {UI.money(g)}" + (f" ({len(t)} trades)" if len(t) else
                                                          f" ({skip})" if skip else "")):
            st.caption(stg.idea + ".")
            if t.empty:
                st.caption("No trades today.")
            else:
                st.dataframe(t[["symbol", "side", "qty", "entry_price", "now", "gain", "status",
                                "reason"]].rename(columns={"reason": "why"}),
                             hide_index=True, width="stretch")


# --- News that moves stocks -----------------------------------------------------------------

def page_news():
    from stockpredictor.paper import lab as LAB

    from stockpredictor.data import announcements as A

    st.title("Stock news")
    st.caption("News that can still matter for the price. First the companies' own filings on NSE "
               "(they must tell the exchange before anyone else; media stories follow minutes to "
               "hours later), then what is scheduled ahead, then company and sector news. Reports "
               "written after the price moved (\"shares rise 2%\"), tips, predictions and "
               "market commentary are left out.")
    df = A.merge_news(news(), A.load_live(config.DATA_DIR / "cache"))
    x = ctx()
    filings_live(x)
    coming_up(x)
    if df.empty or x is None:
        st.info("No news yet: GitHub fetches it at 8:30, 10:00, 12:00, 14:00 and 17:00 on weekdays.")
        return
    hours = st.segmented_control("Since", ["Last close", "24 hours", "3 days", "7 days"],
                                 default="Last close", label_visibility="collapsed")
    until = pd.Timestamp.now(tz="UTC")
    since = (LAB.last_close_utc(x, pd.Timestamp(now_ist().date())) if hours == "Last close"
             else until - pd.Timedelta(hours={"24 hours": 24, "3 days": 72, "7 days": 168}[hours]))
    w = df[(df["published"] > since) & df["sentiment"].notna()].copy()
    is_filing = w["source"].astype(str).eq(A.SOURCE) if "source" in w else False
    w = w[is_filing | ~w["title"].astype(str).str.contains(N.PRICE_MOVE)]
    themes = w[w["symbol"].astype(str).str.startswith(N.THEME_PREFIX)]
    comp = w[~w.index.isin(themes.index)]
    if len(comp):
        comp = comp[LAB.about_company(comp, x.universe) | comp["source"].astype(str).eq(A.SOURCE)]
    comp = comp.assign(weight=comp["sentiment"] * comp.get("relevance", 1.0))
    ns = LAB.news_scores(df, x.universe, since, until)
    top = ns[ns["n"] > 0].sort_values("score")
    left, right = st.columns(2)
    for col, part, title in ((left, top.tail(8).iloc[::-1], "Best news"),
                             (right, top.head(8), "Worst news")):
        with col:
            st.subheader(title)
            part = part[(part["score"] > 0) if title == "Best news" else (part["score"] < 0)]
            if part.empty:
                st.caption("Nothing strong.")
            for r in part.itertuples():
                st.markdown(f"**{r.symbol}** · tone {r.score:+.2f} · {int(r.n)} headline"
                            f"{'s' if r.n != 1 else ''}  \n{html_escape(str(r.headline or ''))}")
    st.subheader("Sector and policy news")
    tone = N.sector_tone(w, x.universe)
    if themes.empty:
        st.caption("No sector news in this window.")
    else:
        rows = []
        for key, (_, inds) in N.THEMES.items():
            t = themes[themes["symbol"] == N.THEME_PREFIX + key]
            if t.empty:
                continue
            best = t.loc[t["sentiment"].abs().idxmax()]
            rows.append({"Theme": key, "Affects": ", ".join(inds), "Headlines": len(t),
                         "Tone": f"{t['sentiment'].mean():+.2f}", "Strongest": best["title"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("All company headlines")
    show = comp.sort_values("weight", key=abs, ascending=False)
    show = show.assign(When=show["published"].dt.tz_convert("Asia/Kolkata").dt.strftime("%d %b %H:%M"),
                       Tone=show["sentiment"].map(lambda v: f"{v:+.2f}"),
                       Weight=show.get("relevance", pd.Series(1.0, show.index)).map(lambda v: f"{v:.1f}"))
    st.dataframe(show[["When", "symbol", "title", "Tone", "Weight", "url"]].rename(
        columns={"symbol": "Stock", "title": "Headline", "url": "Link"}).head(300),
        hide_index=True, width="stretch",
        column_config={"Link": st.column_config.LinkColumn(display_text="open")})


@st.fragment(run_every=REFRESH)
def filings_live(x) -> None:
    """Today's material NSE filings for our stocks, newest first (the Mac polls every 3 min)."""
    from stockpredictor.data import announcements as A

    st.subheader("Company filings today")
    live = A.load_live(config.DATA_DIR / "cache")
    if live.empty:
        st.caption("None yet today. The Mac checks NSE every 3 minutes from 8:30 to 15:35.")
        return
    today = pd.Timestamp(now_ist().date()).tz_localize("Asia/Kolkata").tz_convert("UTC")
    t = live[live["published"] >= today - pd.Timedelta(hours=17)].sort_values("published", ascending=False)
    if t.empty:
        st.caption("No material filings since yesterday's close.")
        return
    held = set()
    try:
        c = conn()
        held = {r[0] for r in c.execute("SELECT DISTINCT symbol FROM paper_trades WHERE status = 'open'")}
    except Exception:
        pass
    t = t.assign(When=t["published"].dt.tz_convert("Asia/Kolkata").dt.strftime("%d %b %H:%M"),
                 Held=t["symbol"].map(lambda s: "yes" if s in held else ""),
                 Tone=t["sentiment"].map(lambda v: f"{v:+.1f}" if pd.notna(v) else ""))
    st.dataframe(t[["When", "symbol", "title", "Tone", "Held", "url"]].rename(columns={
        "symbol": "Stock", "title": "What the company filed", "url": "Document"}),
        hide_index=True, width="stretch", height=min(36 * (len(t) + 1), 420),
        column_config={"Document": st.column_config.LinkColumn(display_text="pdf"),
                       "What the company filed": st.column_config.TextColumn(width="large")})
    st.caption("Tone here is a quick rule by filing type (orders up, penalties and resignations "
               "down); GitHub replaces it with FinBERT's reading at its next news run.")


@st.cache_data(ttl=3600, show_spinner=False)
def _coming(day: str) -> pd.DataFrame:
    from datetime import date as _d

    from stockpredictor.data import announcements as A
    from stockpredictor.data import ipo as IPO

    try:
        return A.coming_events(IPO.session(), _d.fromisoformat(day), 14)
    except Exception:
        return pd.DataFrame()


def coming_up(x) -> None:
    """Known in advance: board meetings and ex-dates for our stocks in the next two weeks."""
    st.subheader("Coming up")
    ev = _coming(f"{now_ist():%Y-%m-%d}")
    if x is not None and not ev.empty:
        ev = ev[ev["symbol"].isin(set(x.universe["symbol"]))]
    if ev.empty:
        st.caption("No board meetings or ex-dates for our stocks in the next two weeks.")
        return
    ev = ev.drop_duplicates(["symbol", "date", "what"])
    st.dataframe(ev.assign(Date=ev["date"].dt.strftime("%a %d %b"))[["Date", "symbol", "kind", "what"]]
                 .rename(columns={"symbol": "Stock", "kind": "Event", "what": "Purpose"}),
                 hide_index=True, width="stretch")
    st.caption("Results and other board decisions are announced after these meetings, usually "
               "after 15:30 or during the day; the stock moves on the surprise. The intraday "
               "rules can skip stocks reporting that day. On an ex-date the price drops by the "
               "dividend; splits and bonuses are adjusted in the paper books.")


def html_escape(s: str) -> str:
    return s.replace("*", "\\*").replace("_", "\\_").replace("[", "\\[")


# --- Learn --------------------------------------------------------------------------------

def page_learn():
    from stockpredictor.app import learn

    learn.render()


# --- Pages -------------------------------------------------------------------------

def page_picks():
    st.title("Long-term picks")
    if need_data():
        return
    c, m = conn(), ctx()
    last = ensure_longterm_picks(c, m)
    accuracy_now_panel("longterm")
    preds = pd.read_sql("SELECT * FROM predictions WHERE horizon = 'longterm' AND date = ? "
                        "AND horizon_days = ?", c, params=(last, M.HORIZON))
    summary = N.news_summary(news(), pd.Timestamp(now_ist())).set_index("symbol")
    fund = FUND.load_latest(STORE).set_index("symbol")
    st.caption(f"Predictions for the **next week** (5 trading days), made after the close of "
               f"**{pd.Timestamp(last):%d %b %Y}**. Each is judged after one week against Nifty 50. "
               f"Live price, Today % and Since pick % update every minute.")
    picks_tables(preds, summary, fund)
    sell_now(c, preds)
    live_block()

    st.subheader("📰 Latest headlines for picks")
    picks = preds.loc[preds["direction"] == "up", "symbol"].tolist()
    heads = news()[news()["symbol"].isin(picks)].sort_values("published", ascending=False).head(15)
    if heads.empty:
        st.caption("No news collected yet — the news job runs 4 times per trading day.")
    for h in heads.itertuples():
        mood = "🟢" if h.sentiment > 0.2 else "🔴" if h.sentiment < -0.2 else "⚪"
        st.markdown(f"{mood} **{h.symbol}** — [{h.title}]({h.url}) "
                    f"<span style='opacity:.6'>· {h.source} · {h.published:%d %b %H:%M}</span>",
                    unsafe_allow_html=True)


@st.fragment(run_every=REFRESH)
def picks_tables(preds: pd.DataFrame, summary: pd.DataFrame, fund: pd.DataFrame):
    c = conn()
    live, prev = current_prices(c), prev_closes()

    def table(direction):
        p = preds[preds["direction"] == direction].sort_values("confidence", ascending=False)
        rows = []
        for r in p.itertuples():
            sent = summary["sent_mean_7d"].get(r.symbol)
            now = live.get(r.symbol)
            rows.append({
                "Stock": r.symbol,
                "Confidence": r.confidence, "Pick price": r.entry_price,
                "Live price": now,
                "Today %": as_pct(pct(pd.Series([now]), pd.Series([prev.get(r.symbol)])))[0],
                "Since pick %": as_pct(pct(pd.Series([now]), pd.Series([r.entry_price])))[0],
                "Why": reason_text(json.loads(r.reasons or "[]")),
                "News (7d)": "—" if pd.isna(sent) else
                ("🟢 positive" if sent > 0.2 else "🔴 negative" if sent < -0.2 else "⚪ neutral"),
                "P/E": fund["pe"].get(r.symbol), "ROE": fund["roe"].get(r.symbol),
            })
        df = pd.DataFrame(rows).rename(columns={"Why": "Signals (↑ raised score, ↓ lowered it)"})
        df["P/E"] = dash(pd.to_numeric(df["P/E"], errors="coerce"), "{:.1f}")
        df["ROE"] = dash(pd.to_numeric(df["ROE"], errors="coerce"), "{:.1%}")
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "Confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Pick price": st.column_config.NumberColumn(format="₹%.2f"),
            "Live price": st.column_config.NumberColumn(format="₹%.2f"),
            "Today %": PCT, "Since pick %": PCT,
            "Signals (↑ raised score, ↓ lowered it)": st.column_config.TextColumn(width="large")})

    st.subheader("Buy candidates: expected to beat Nifty next week")
    table("up")


def ensure_longterm_picks(c, m) -> str:
    """Make sure 1-week predictions exist for the latest data day (runs the model if not)."""
    latest = f"{m.feats['date'].max():%Y-%m-%d}"
    have = c.execute("SELECT COUNT(*) FROM predictions WHERE horizon = 'longterm' AND date = ? "
                     "AND horizon_days = ?", (latest, M.HORIZON)).fetchone()[0]
    if not have:
        with st.spinner("Making this week's predictions (first time after an update can take "
                        "~30 s while the model trains)…"):
            E.ensure_account(c, SETTINGS.paper_capital_longterm)
            model = D.load_or_train(m)
            rules, mode = D.get_rules(c)
            E.run_decision(c, m, model, pd.Timestamp(latest), rules, mode)
    return latest


def sell_now(c, preds: pd.DataFrame):
    """Holdings (paper and yours) that the model now expects to fall."""
    st.subheader("Sell now: holdings the model expects to fall")
    ranks = dict(c.execute("SELECT symbol, rank FROM lt_scores").fetchall())
    n = len(ranks) or 100
    rules, _ = D.get_rules(c)
    rows = []
    held = [("Paper", s) for s in E.holdings(c)]
    real = R.holdings(c, "longterm")
    if not real.empty:
        held += [("My portfolio", s) for s in real.loc[real["qty"] > 0, "symbol"]]
    for who, sym in held:
        r = ranks.get(sym)
        reasons = []
        if r is not None and r > rules.exit_rank:
            reasons.append(f"trading rank {r} of {n} (below {rules.exit_rank})")
        if reasons:
            rows.append({"Where": who, "Stock": sym, "Why": "; ".join(reasons)})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("None of your paper or real long-term holdings is flagged — nothing to sell.")


@st.fragment(run_every=REFRESH)
def live_block():
    # Fragments re-run in another thread: always open a fresh connection here.
    c = conn()
    live = pd.read_sql("SELECT * FROM live_scores ORDER BY rank", c)
    if live.empty:
        return
    st.subheader("⚡ Live ranking (provisional)")
    st.caption(f"Re-scored at {live['ts'].iloc[0]} with live prices. Official decisions are made "
               "after the close; ↑/↓ shows movement vs the last official ranking.")
    live["Move"] = [("—" if pd.isna(o) else f"↑ {int(o - r)}" if o > r else
                     f"↓ {int(r - o)}" if o < r else "=") for r, o in
                    zip(live["rank"], live["official_rank"])]
    st.dataframe(live.head(15)[["rank", "symbol", "Move", "price", "official_rank"]].rename(
        columns={"rank": "Live rank", "symbol": "Stock", "price": "Live price",
                 "official_rank": "Official rank"}), hide_index=True, width="stretch",
        column_config={"Live price": st.column_config.NumberColumn(format="₹%.2f")})


def page_paper_longterm():
    st.title("Long-term paper book")
    rules, _ = D.get_rules(conn())
    st.caption(f"Buy-only virtual portfolio (results shown on ₹{SETTINGS.paper_capital_longterm:,.0f} a day). It holds the top {rules.n_hold} stocks "
               "with the strongest sustained buy signal (the Long-term picks page lists the top "
               "10) and sells a holding when the model expects it to fall (rank drops below the "
               "exit rank), on a stop-loss, or on severe bad news. Decisions after the close, "
               "orders filled at the next market price.")
    if need_data():
        return
    accuracy_now_panel("longterm")
    paper_longterm()


def page_paper_intraday():
    st.title("Intraday paper trading")
    cap = rupees(SETTINGS.paper_capital_intraday)
    st.caption(f"Every book starts each day with its own {cap} (no margin: {cap} is all that "
               "is invested). At 9:46 each model shortlists its 25 best buys and 25 best sells (50 "
               "stocks, all judged and learned from) and trades only the 3-5 strongest of each "
               "(the number the nightly tuning chose), held all day with the learned stop-loss "
               "and target. Book 1 closes at 12:30, book 2 at 15:15; the candle "
               "experiment re-ranks the same shortlist by its morning candles.")

    tab1, tab2, tab5, tab3, tab4 = st.tabs(["Until 12:30", "Until close (15:15)",
                                            "🕯️ Candle experiment", "🏆 Competition",
                                            "🔁 Historical replays"])
    with tab5:
        candle_section()
    with tab1:
        accuracy_now_panel(PI.HORIZON)
        paper_intraday(PI.HORIZON)
    with tab2:
        accuracy_now_panel(PI.CLOSE_HORIZON)
        paper_intraday(PI.CLOSE_HORIZON)
    with tab3:
        competition()
    with tab4:
        replay_history()


def candle_section():
    st.caption(f"Its own {rupees(SETTINGS.paper_capital_intraday)} book, separate from the main "
               "books. At 9:46 the 'until close' model's 25 best buys and 25 best sells (50 "
               "stocks) are checked on their 9:15-9:45 one-minute candles (closed up/down, where "
               "it closed in its range, vs VWAP, 15-minute breakout, share of green candles). "
               "Model rank counts three quarters and candles one quarter; the best 3-5 buys and "
               "sells are traded and held to 15:15, with a 3% safety stop. Research over 2,441 "
               "days (E-015) found the morning candle tends to reverse and that cutting trades "
               "at their entry price caused this book's early losses, so both were changed on "
               "28 Nov. Candle data from Yahoo, so Angel One stays free for the main books.")
    paper_intraday(PI.CANDLE_HORIZON)


def page_paper_fno():
    st.title("F&O paper trading")
    cap = {FO.FUT_BOOK: config.FUT_CAPITAL, FO.OPT_BOOK: config.OPT_CAPITAL}
    st.caption(f"The 'until close' model's best buy and sell picks, traded at about 9:46 as "
               f"near-month stock futures (long / short, ~20% margin) and as bought at-the-money "
               f"options (call for buys, put for sells). Each book starts every day with "
               f"its own capital (futures ₹{cap[FO.FUT_BOOK]:,.0f}, options ₹{cap[FO.OPT_BOOK]:,.0f}); "
               f"whole lots only, best pick first while the money lasts; stocks in NSE's F&O "
               f"ban are skipped and contracts roll to next month in the last week. Positions "
               f"are held to 15:15 (futures exit early only on a 3% move against them). "
               f"Prices from Angel One. Paper only.")
    paper_fno_books(cap)


@st.fragment(run_every=REFRESH)
def paper_fno_books(caps: dict):
    c = conn()
    live = live_prices(c)
    for tab, book in zip(st.tabs(["Futures", "Options"]), FO.BOOKS):
        with tab:
            cap = caps[book]
            t = book_trades(c, book, live, fno=True)
            money_panel(t, cap, "margin" if book == FO.FUT_BOOK else "premium")
            if t.empty:
                st.caption("No trades yet — they open with the 9:46 picks (one lot must fit "
                           f"the ₹{cap:,.0f}).")
                continue
            st.dataframe(UI.pnl_colors(t[["Day", "symbol", "side", "qty", "entry_price", "now",
                                          "invested", "gain", "status", "exit_reason"]].rename(columns={
                "symbol": "Contract", "qty": "Qty", "entry_price": "Entry", "now": "Now / exit",
                "invested": "Money in", "gain": "Gain / loss"}), ["Gain / loss"]),
                hide_index=True, width="stretch",
                column_config={k: st.column_config.NumberColumn(format="₹%.2f")
                               for k in ("Entry", "Now / exit", "Money in", "Gain / loss")})


def replay_history():
    """After each close: 3 rounds of paper trading on past days, each learning from the last."""
    c = conn()
    st.subheader("🔁 Historical paper-trading replays")
    st.caption(f"After every close each intraday model paper-trades the last {T.REPLAY_DAYS} days "
               f"again in {T.REPLAY_ROUNDS} rounds (₹1 lakh a day, same rules and costs). Every "
               "day is traded by a model trained only on earlier days; each round learns from "
               "the previous round's judged buy and sell picks (wrong 2×, right 1.5×). If the "
               "last round beats the first, that learning is kept for the live model.")
    tuning_checks(c)
    runs = history_table(c, "replay_runs")
    if runs.empty:
        st.caption("The first replay runs after today's close (or now, at the weekend).")
        return
    last = runs[runs["run_at"] == runs["run_at"].max()]
    st.caption(f"Latest run {last['run_at'].iloc[0][:16].replace('T', ' ')} · "
               f"{last['period'].iloc[0]}")
    for h, g in last.groupby("horizon", sort=False):
        kept = bool(g["adopted"].max())
        st.markdown(f"**{MODEL_NAMES.get(h, h)}** — "
                    + ("✅ learning kept (last round beat the first)" if kept
                       else "➖ no improvement over the rounds, not used"))
        st.dataframe(pd.DataFrame({
            "Round": g["round"], "Days": g["days"], "Avg P&L per day": g["avg_day_pnl"],
            "Profitable days": g["win_days"], "Picks right": g["accuracy"],
            "Random picks": g["random"], "IC": g["ic"]}), hide_index=True, width="stretch",
            column_config={"Avg P&L per day": st.column_config.NumberColumn(format="₹%.0f"),
                           "Profitable days": st.column_config.NumberColumn(format="percent"),
                           "Picks right": st.column_config.NumberColumn(format="percent"),
                           "Random picks": st.column_config.NumberColumn(format="percent"),
                           "IC": st.column_config.NumberColumn(format="%.3f")})
    daily = runs[runs["round"] == runs.groupby("run_at")["round"].transform("max")]
    if daily["run_at"].nunique() >= 2:
        st.caption("Final-round accuracy of each daily replay")
        d = daily.assign(date=pd.to_datetime(daily["run_at"]),
                         series=daily["horizon"].map(MODEL_NAMES), value=daily["accuracy"])
        st.altair_chart(C.lines(d[["date", "series", "value"]], "date", "value", "series", ".0%"),
                        width="stretch")


def history_table(c, table: str) -> pd.DataFrame:
    """Results kept on this Mac plus those published by the GitHub training runs."""
    local = pd.read_sql(f"SELECT * FROM {table}", c).drop(columns="id")
    path = SHARED_MODELS_DIR / "history" / f"{table}.csv"
    cloud = pd.read_csv(path) if path.exists() else local.iloc[:0]
    return pd.concat([local, cloud], ignore_index=True).sort_values("run_at", kind="stable") \
        .reset_index(drop=True)


def tuning_checks(c):
    """The paper-trading check run after every background tuning round."""
    st.subheader("🧪 Paper-trading check after each tuning round")
    st.caption(f"After every tuning round the settings in use are paper-traded on the last "
               f"{T.REPLAY_DAYS} days (live rules: top buys + sells, ₹1 lakh a day, costs; each "
               "day predicted by a model trained only on earlier days). New settings are kept "
               "only if they also paper-trade at least as well (P&L per day and picks right).")
    t = history_table(c, "tune_checks").iloc[::-1].head(40)
    if t.empty:
        st.caption("Appears after the next GitHub training run (18:30 and 21:00 IST).")
        return
    st.dataframe(pd.DataFrame({
        "Time": t["run_at"].str[5:16].str.replace("T", " "),
        "Model": t["horizon"].map(MODEL_NAMES), "Days": t["days"],
        "Avg P&L per day": t["avg_day_pnl"], "Profitable days": t["win_days"],
        "Picks right": t["accuracy"], "Random picks": t["random"], "IC": t["ic"],
        "Settings": ["✅ new adopted" if a else "kept" for a in t["adopted"]]}),
        hide_index=True, width="stretch", column_config={
            "Avg P&L per day": st.column_config.NumberColumn(format="₹%.0f"),
            "Profitable days": st.column_config.NumberColumn(format="percent"),
            "Picks right": st.column_config.NumberColumn(format="percent"),
            "Random picks": st.column_config.NumberColumn(format="percent"),
            "IC": st.column_config.NumberColumn(format="%.3f")})


def competition():
    """Day by day: which book did better, and the running score."""
    c = conn()
    cap = SETTINGS.paper_capital_intraday
    a = PI.daily_results(c, cap, PI.HORIZON)
    b = PI.daily_results(c, cap, PI.CLOSE_HORIZON)
    st.subheader("🏆 12:30 vs close — who wins each day?")
    if a.empty or b.empty:
        st.caption("The competition starts on the first trading day both books trade "
                   "(results after 15:15).")
        return
    m = a.merge(b, on="date", suffixes=("_1230", "_close"))
    m = m[(m["open_1230"] == 0) & (m["open_close"] == 0)]
    if m.empty:
        st.caption("Today's result appears after 15:15.")
        return
    m["Winner"] = ["12:30" if x > y else "Close" if y > x else "Tie"
                   for x, y in zip(m["pnl_1230"], m["pnl_close"])]
    wins = m["Winner"].value_counts()
    k = st.columns(4)
    k[0].metric("Days compared", len(m))
    k[1].metric("12:30 book won", int(wins.get("12:30", 0)))
    k[2].metric("Close book won", int(wins.get("Close", 0)))
    lead = m["pnl_1230"].sum() - m["pnl_close"].sum()
    k[3].metric("P&L difference (12:30 − close)", C.money(lead))
    t = m.iloc[::-1]
    st.dataframe(pd.DataFrame({
        "Day": t["date"], "Winner": t["Winner"],
        "12:30 P&L": t["pnl_1230"], "Close P&L": t["pnl_close"],
        "12:30 picks right": (t["accuracy_1230"] * 100).round(0),
        "Close picks right": (t["accuracy_close"] * 100).round(0)}),
        hide_index=True, width="stretch", column_config={
            "12:30 P&L": st.column_config.NumberColumn(format="₹%.0f"),
            "Close P&L": st.column_config.NumberColumn(format="₹%.0f"),
            "12:30 picks right": st.column_config.NumberColumn(format="%.0f%%"),
            "Close picks right": st.column_config.NumberColumn(format="%.0f%%")})
    st.caption("How they learn from each other: each model's self-tuning may blend in the other "
               "model's ranking when that makes it more accurate on days it hasn't seen — the "
               "blend is kept only if it wins. Both retrain on each day's full session after the "
               "close.")
    exit_comparison()


@st.fragment(run_every=REFRESH)
def paper_longterm():
    c = conn()
    E.ensure_account(c, SETTINGS.paper_capital_longterm)
    prices = current_prices(c)
    v = E.value(c, prices)
    k = st.columns(4)
    k[0].metric("Capital", rupees(v["capital"]))
    k[1].metric("Current value", rupees(v["equity"]), C.money(v["pnl"]))
    k[2].metric("Cash", rupees(v["cash"]))
    k[3].metric("Holdings", f"{v['positions']}")
    with st.expander("Why can these differ from this week's 10 buy candidates?"):
        st.write("The buy candidates are the model's best guesses for **next week**. Trading on "
                 "them directly would change most holdings every week, and in the backtest the "
                 "charges ate all the profit. The paper portfolio therefore buys the stocks whose "
                 "12-month momentum is strongest, with the model's 20-day average prediction as "
                 "a tie-breaker (90% momentum, 10% model), and holds them until they fall out "
                 "of the top half. In the 2015-2026 backtest (5 holdings) this earned ~22.6% a "
                 "year after costs vs ~9% for Nifty 50, with falls of up to ~50% along the way.")
    stress_scenario(c, prices)
    paper_book(c, E.HORIZON, "Holdings", prices)
    eq = pd.read_sql("SELECT date, equity FROM paper_equity WHERE horizon = ? ORDER BY date",
                     c, params=(E.HORIZON,))
    if len(eq) >= 2:
        st.subheader("Value over time vs Nifty 50")
        m = ctx()
        eq["date"] = pd.to_datetime(eq["date"])
        nifty = m.indices[m.indices["symbol"] == "NIFTY50"].set_index("date")["close"]
        n = nifty.reindex(eq["date"]).ffill().bfill().values
        df = pd.concat([eq.assign(series="Buy book", value=eq["equity"]),
                        eq.assign(series="Nifty 50", value=n / n[0] * eq["equity"].iloc[0])])
        st.altair_chart(C.lines(df[["date", "series", "value"]], "date", "value", "series",
                                ",.0f", "Value (₹)"), width="stretch")
    if len(eq):
        # Each day as if it started fresh with the paper capital: the day's return on it
        # (holdings are kept - selling and rebuying daily would cost ~0.6% a day).
        fresh = SETTINGS.paper_capital_longterm
        st.subheader(f"Each day on a fresh ₹{fresh:,.0f}")
        capital = E.value(c, prices)["capital"]
        prev = eq["equity"].shift(1).fillna(capital)
        daily = pd.DataFrame({"date": pd.to_datetime(eq["date"]).dt.strftime("%d %b %Y"),
                              "start": float(fresh),
                              "end": fresh * eq["equity"] / prev})
        daily["P&L"] = daily["end"] - daily["start"]
        st.dataframe(daily.iloc[::-1].style.format({"start": "₹{:,.0f}", "end": "₹{:,.0f}",
                                                   "P&L": "₹{:+,.0f}"}),
                     hide_index=True, width="stretch")


def stress_scenario(c, prices: dict[str, float], fall: float = 0.10):
    """What a sudden market fall would do to the paper portfolio (each holding's beta)."""
    m = ctx()
    held = E.holdings(c)
    if m is None or not held:
        return
    latest = m.feats[m.feats["date"] == m.feats["date"].max()].set_index("symbol")
    loss, value = 0.0, 0.0
    for sym, pos in held.items():
        v = pos.qty * prices.get(sym, pos.entry_price)
        beta = latest["beta_252"].get(sym, 1.0) if "beta_252" in latest else 1.0
        beta = 1.0 if beta != beta else float(beta)
        loss += v * beta * fall
        value += v
    eq = E.value(c, prices)["equity"]
    st.caption(f"🧯 Stress test: if Nifty 50 fell {fall:.0%} in a day, the holdings would lose "
               f"about **{rupees(loss)}** ({loss / eq:.1%} of the portfolio), based on how much "
               "each stock has moved with the market over the last year (beta). Real crashes "
               "can be worse: stocks tend to fall together.")


def paper_book(c, h: str, title: str, prices: dict[str, float]):
    """Two tables: what the paper account is buying (holdings + queued buys) and what it is
    selling (queued sells + stocks already sold)."""
    rules, _ = D.get_rules(c)
    sign = E.book_sign(h)
    buy_word, sell_word = ("Buying", "Selling") if sign > 0 else ("Shorting", "Covering")
    pending = pd.read_sql("SELECT created, symbol, side, reason FROM paper_orders "
                          "WHERE horizon = ? AND status = 'pending'", c, params=(h,))
    pending["Live price"] = pending["symbol"].map(prices)
    pending["Today %"] = as_pct(pct(pending["Live price"], pending["symbol"].map(prev_closes())))
    order_cols = {"created": "Decided", "symbol": "Stock", "reason": "Why"}
    order_cfg = {"Live price": st.column_config.NumberColumn(format="₹%.2f"), "Today %": PCT}

    st.subheader(f"{buy_word}: {title.lower()}")
    pos = pd.read_sql("SELECT * FROM paper_trades WHERE horizon = ? AND status = 'open'", c, params=(h,))
    if pos.empty:
        st.caption("No open positions yet — orders fill at the next market price after a decision.")
    else:
        pos["Live price"] = pos["symbol"].map(prices).fillna(pos["entry_price"])
        pos["Invested"] = pos["qty"] * pos["entry_price"]
        pos["Value now"] = pos["qty"] * pos["Live price"]
        pos["P&L"] = sign * (pos["Live price"] - pos["entry_price"]) * pos["qty"] - pos["costs"]
        pos["P&L %"] = sign * (pos["Live price"] / pos["entry_price"] - 1)
        pos["Today %"] = as_pct(pct(pos["Live price"], pos["symbol"].map(prev_closes())))
        pos["Since entry %"] = as_pct(pct(pos["Live price"], pos["entry_price"]))
        pos["Stop-loss"] = pos["entry_price"] * (1 - sign * rules.stop_loss)
        pos["Since"] = pd.to_datetime(pos["entry_time"]).dt.strftime("%d %b %Y")
        entry = "Buy price" if sign > 0 else "Short price"
        st.dataframe(pos[["symbol", "Since", "qty", "entry_price", "Invested", "Live price",
                          "Value now", "Today %", "P&L", "P&L %", "Stop-loss"]].rename(
            columns={"symbol": "Stock", "Since": "Held since", "qty": "Qty", "entry_price": entry,
                     "Live price": "Price now / close", "P&L": "P&L since bought (after costs)"}),
            hide_index=True, width="stretch", column_config={
                c_: st.column_config.NumberColumn(format="₹%.2f")
                for c_ in [entry, "Invested", "Price now / close", "Value now",
                           "P&L since bought (after costs)", "Stop-loss"]} | {
                "P&L %": st.column_config.NumberColumn(format="percent"),
                "Today %": PCT})
        t = pos[["Invested", "Value now", "P&L"]].sum()
        st.caption(f"Total invested ₹{t['Invested']:,.0f} · value now ₹{t['Value now']:,.0f} · "
                   f"P&L since bought ₹{t['P&L']:+,.0f}")
    buys = pending[pending["side"] == "buy"]
    if not buys.empty:
        st.caption(f"Queued {buy_word.lower()} orders (fill at the next market price):")
        st.dataframe(buys[["created", "symbol", "Live price", "Today %", "reason"]].rename(
            columns=order_cols), hide_index=True, width="stretch", column_config=order_cfg)

    st.subheader(f"▼ {sell_word}")
    sells = pending[pending["side"] == "sell"]
    if sells.empty:
        st.caption(f"No {sell_word.lower()} orders queued.")
    else:
        st.caption(f"Queued {sell_word.lower()} orders (fill at the next market price):")
        st.dataframe(sells[["created", "symbol", "Live price", "Today %", "reason"]].rename(
            columns=order_cols), hide_index=True, width="stretch", column_config=order_cfg)
    closed = pd.read_sql("SELECT * FROM paper_trades WHERE horizon = ? AND status = 'closed' "
                         "ORDER BY exit_time DESC", c, params=(h,))
    st.caption(f"{'Sold' if sign > 0 else 'Covered'} ({len(closed)})"
               + (f" · won {(closed['pnl'] > 0).mean():.0%} · total P&L "
                  f"{C.money(closed['pnl'].sum())}" if len(closed) else " — none yet"))
    if not closed.empty:
        closed["Return"] = sign * (closed["exit_price"] / closed["entry_price"] - 1)
        closed["Result"] = ["✅ profit" if p > 0 else "❌ loss" for p in closed["pnl"]]
        st.dataframe(closed[["symbol", "entry_time", "entry_price", "exit_time", "exit_price",
                             "Return", "pnl", "exit_reason", "Result"]].rename(columns={
            "symbol": "Stock", "entry_time": "Bought", "entry_price": "Buy price",
            "exit_time": "Sold", "exit_price": "Sell price", "pnl": "P&L (after costs)",
            "exit_reason": "Why sold"}), hide_index=True, width="stretch", column_config={
                "Return": st.column_config.NumberColumn(format="percent"),
                "P&L (after costs)": st.column_config.NumberColumn(format="₹%.0f")})


def page_intraday_1230():
    page_intraday(MI.TRADE)


def page_intraday_close():
    page_intraday(MI.CLOSE)
    st.divider()
    exit_comparison()


def page_intraday(target: MI.Target):
    first = target == MI.TRADE
    st.title("Intraday picks until 12:30" if first else "Intraday picks until the close")
    accuracy_now_panel(target.horizon)
    c = conn()
    rules, enabled = PI.get_rules(c, target.horizon)
    exit_at = "12:30" if first else "15:15 (close)"
    st.caption(f"At 9:45 this model ranks all Nifty 250 stocks on the first 30 minutes and "
               f"predicts the move until {exit_at}. Stop-loss {rules.stop_loss}%, target "
               f"{rules.target or 'none'}%, squared off at {exit_at}. It shortlists 25 buy and 25 "
               f"sell candidates, all judged and learned from; 🧪 marks the {rules.n_long} + "
               f"{rules.n_short} strongest, paper-traded on this book's own "
               f"{rupees(SETTINGS.paper_capital_intraday)} on days with a strong enough signal.")
    if not enabled:
        st.warning("Intraday is switched off in Settings.")
    last = c.execute("SELECT MAX(date) FROM predictions WHERE horizon = ?",
                     (target.horizon,)).fetchone()[0]
    if last:
        intraday_live(last, target)
    elif first:
        intraday_preview()
    else:
        st.caption("Its first picks appear at 9:46 on the next trading day.")


def exit_comparison():
    """Which is the better time to exit: 12:30 or the close?"""
    st.header("⚖️ Exit at 12:30 or at the close?")
    c, m = conn(), ctx()
    path = T.COMPARE_PATH
    if path.exists():
        r = json.loads(path.read_text())
        a, b = r[MI.TRADE.horizon], r[MI.CLOSE.horizon]
        st.subheader("History (walk-forward backtest, same days, costs included)")
        rows = [{"Model": "Until 12:30", **a}, {"Model": "Until the close", **b}]
        t = pd.DataFrame(rows)
        st.dataframe(pd.DataFrame({
            "Model": t["Model"], "Days": t["days"], "Avg P&L per day (₹1 lakh)": t["avg_day_pnl"],
            "Profitable days": t["win_days"], "Picks right": t["direction_accuracy"],
            "Random picks": t["random_baseline"], "Prediction quality (IC)": t["ic"]}),
            hide_index=True, width="stretch", column_config={
                "Avg P&L per day (₹1 lakh)": st.column_config.NumberColumn(format="₹%.0f"),
                "Profitable days": st.column_config.NumberColumn(format="percent"),
                "Picks right": st.column_config.NumberColumn(format="percent"),
                "Random picks": st.column_config.NumberColumn(format="percent"),
                "Prediction quality (IC)": st.column_config.NumberColumn(format="%.3f")})
        best, other = (a, b) if a["avg_day_pnl"] >= b["avg_day_pnl"] else (b, a)
        name = "12:30" if best is a else "the close"
        st.caption(f"{r['period']} ({a['days']} days, each predicted by a model trained only on "
                   f"earlier days; same stop-loss/target rules). So far exiting at **{name}** "
                   f"earned more: {C.money(best['avg_day_pnl'])} vs "
                   f"{C.money(other['avg_day_pnl'])} per day. Updated "
                   f"{r['updated'][:16].replace('T', ' ')}, refreshed after every close.")
    else:
        st.caption("The historical comparison is computed in the background (needs the 12:30 "
                   "prices in the intraday history; a few minutes after start).")
    if m is not None:
        live = PI.exit_comparison(c, m.daily[["symbol", "date", "close"]])
        st.subheader("Live (judged days)")
        if live.empty:
            st.caption("Appears after the first trading day with both models.")
        else:
            st.dataframe(live, hide_index=True, width="stretch", column_config={
                "Accuracy": st.column_config.NumberColumn(format="percent"),
                "Random": st.column_config.NumberColumn(format="percent"),
                "Avg move in our favour": st.column_config.NumberColumn(format="percent")})
            st.caption("'Same picks held to the close' uses the official close once the evening "
                       "data is in. A few days prove little — trust the comparison after "
                       "several weeks.")


def intraday_preview():
    m = ctx()
    if m is None:
        return
    with st.spinner("Preparing a preview from the latest trading day…"):
        res = PI.preview(m, STORE)
    if res is None:
        st.info("Not enough intraday history yet (needs 40 trading days). Run the task "
                "'Angel One: download intraday history (one-time)'.")
        return
    picks, day = res
    st.info(f"Live picks appear at **9:46 AM** on trading days while the program runs. Meanwhile, "
            f"this is what the model would have picked on **{day:%d %b %Y}** (trained only on earlier "
            f"days) and how it turned out.")
    for side, title in (("long", "▲ 10 Buy — expected to rise 9:45 → 12:30"),
                        ("short", "▼ 10 Sell — expected to fall 9:45 → 12:30")):
        p = picks[picks["side"] == side].copy()
        right = (p["move"] > 0).mean()
        st.markdown(f"**{title}** · {right:.0%} moved the predicted way "
                    f"(random picks that day: {p['baseline'].iloc[0]:.0%})")
        p["Result"] = ["✅" if x > 0 else "❌" for x in p["move"]]
        p["Why"] = [reason_text(r) for r in p["reasons"]]
        st.dataframe(p[["symbol", "confidence", "c30", "px_1230", "move", "Result", "Why"]].rename(
            columns={"symbol": "Stock", "confidence": "Confidence", "c30": "Price 9:45",
                     "px_1230": "Price 12:30", "move": "Move (in our favour)",
                     "Why": "Signals (↑ raised score, ↓ lowered it)"}),
            hide_index=True, width="stretch", column_config={
                "Confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Price 9:45": st.column_config.NumberColumn(format="₹%.2f"),
                "Price 12:30": st.column_config.NumberColumn(format="₹%.2f"),
                "Move (in our favour)": st.column_config.NumberColumn(format="percent")})


@st.fragment(run_every=REFRESH)
def intraday_live(day: str, target: MI.Target = MI.TRADE):
    c = conn()
    traded_model = target == MI.TRADE
    until = "12:30" if traded_model else "close"
    exit_col = "Exit 12:30" if traded_model else "Exit 15:15"
    preds = pd.read_sql("SELECT * FROM predictions WHERE horizon = ? AND date = ?",
                        c, params=(target.horizon, day))
    live = live_prices(c)
    closes = closing_prices(day)
    st.subheader(f"Picks for {pd.Timestamp(day):%d %b %Y}")
    st.caption(f"{exit_col} = price at this model's square-off (judged here) · Live = now · "
               "Close 15:30 = market close (appears after 15:30).")
    traded = {(r[0], r[1]) for r in c.execute(
        "SELECT symbol, side FROM paper_trades WHERE horizon = ? AND entry_time LIKE ?",
        (target.horizon, f"{day}%"))}
    for direction, title in (("up", f"▲ 10 Buy candidates (expected to rise 9:45 → {until})"),
                             ("down", f"▼ 10 Sell candidates (expected to fall 9:45 → {until})")):
        p = preds[preds["direction"] == direction].sort_values("rank").copy()
        if p.empty:
            continue
        sign = 1 if direction == "up" else -1
        live_px = p["symbol"].map(live).astype(float)
        # Exit price at 12:30 once squared off; the live price until then.
        now_px = p["actual_exit"].astype(float).fillna(live_px)
        p[exit_col] = p["actual_exit"].astype(float)
        p["Live"] = live_px
        p["Close 15:30"] = p["symbol"].map(closes).astype(float)
        p["Move"] = dash(sign * (now_px / p["entry_price"] - 1), "{:+.2%}")
        p["Today %"] = as_pct(pct(live_px, p["symbol"].map(prev_closes())))
        p["Share since 9:45"] = as_pct(pct(now_px, p["entry_price"]))
        p["target"] = dash(p["target"], "₹{:,.2f}")
        p["Result"] = ["⏳" if pd.isna(x) else "✅" if x else "❌" for x in p["correct"]]
        p["Why"] = [reason_text(json.loads(r or "[]")) for r in p["reasons"]]
        side = "long" if direction == "up" else "short"
        p["Paper"] = ["🧪" if (s_, side) in traded else "" for s_ in p["symbol"]]
        st.markdown(f"**{title}**")
        cols = ["symbol", "Paper", "confidence", "entry_price", "stop_loss", "target",
                exit_col, "Live", "Close 15:30", "Today %", "Share since 9:45", "Move",
                "Result", "Why"]
        st.dataframe(p[cols].rename(columns={
            "symbol": "Stock", "confidence": "Confidence", "entry_price": "Entry 9:45",
            "stop_loss": "Stop-loss", "target": "Target", "Move": "Move (in our favour)",
            "Why": "Signals (↑ raised score, ↓ lowered it)"}), hide_index=True, width="stretch",
            column_config={"Confidence": st.column_config.ProgressColumn(
                format="percent", min_value=0, max_value=1),
                "Today %": PCT, "Share since 9:45": PCT,
                **{k_: st.column_config.NumberColumn(format="₹%.2f")
                   for k_ in ["Entry 9:45", "Stop-loss", exit_col, "Live", "Close 15:30"]}})


@st.fragment(run_every=REFRESH)
def paper_intraday(horizon: str = PI.HORIZON):
    c = conn()
    cap = SETTINGS.paper_capital_intraday
    E.ensure_account(c, cap, horizon)
    live = live_prices(c)
    exit_name = {PI.HORIZON: "Exit (12:30 or stop/target)"}.get(horizon, "Exit (15:15 or cut/target)")
    trades = book_trades(c, horizon, live)
    money_panel(trades, cap)
    if trades.empty:
        st.caption("No intraday paper trades yet — they open at 9:46 on trading days.")
        return
    trades["Day"] = trades["entry_time"].str[:10]
    trades["sign"] = trades["side"].map({"long": 1, "short": -1})
    for side, title in (("long", "▲ Buy trades"), ("short", "▼ Sell trades (short)")):
        t = trades[trades["side"] == side].copy()
        st.subheader(title)
        if t.empty:
            st.caption("None yet.")
            continue
        t["Live/Exit"] = [live.get(s_, e) if st_ == "open" else x
                          for s_, e, x, st_ in zip(t["symbol"], t["entry_price"], t["exit_price"], t["status"])]
        today = f"{now_ist():%Y-%m-%d}"
        t["Exit"] = t["exit_price"].where(t["status"] == "closed")
        t["Live"] = [live.get(s_) if d_ == today else None for s_, d_ in zip(t["symbol"], t["Day"])]
        close_by_day = {d_: closing_prices(d_) for d_ in t["Day"].unique()}
        t["Close 15:30"] = [close_by_day[d_].get(s_) for s_, d_ in zip(t["symbol"], t["Day"])]
        t["P&L"] = [p if st_ == "closed" else sg * (lv - e) * q - cst
                    for p, st_, sg, lv, e, q, cst in zip(t["pnl"], t["status"], t["sign"], t["Live/Exit"],
                                                        t["entry_price"], t["qty"], t["costs"])]
        t["Share move %"] = as_pct(pct(t["Live/Exit"], t["entry_price"]))
        t["Today %"] = [as_pct(pct(pd.Series([lv]), pd.Series([prev_closes().get(s_)])))[0]
                        if st_ == "open" else None
                        for s_, lv, st_ in zip(t["symbol"], t["Live/Exit"], t["status"])]
        t["Status"] = ["⏳ open" if x == "open" else ("✅ " if p > 0 else "❌ ") + (r or "")
                       for x, p, r in zip(t["status"], t["P&L"], t["exit_reason"])]
        st.dataframe(UI.pnl_colors(t[["Day", "symbol", "qty", "entry_price", "Exit", "Live",
                                      "Close 15:30", "Share move %", "Today %", "stop_loss",
                                      "target", "P&L", "Status"]].rename(columns={
            "symbol": "Stock", "qty": "Qty", "entry_price": "Entry 9:45",
            "Exit": exit_name, "stop_loss": "Stop-loss",
            "target": "Target", "P&L": "P&L (after costs)"}),
            ["P&L (after costs)", "Share move %", "Today %"]), hide_index=True, width="stretch",
            column_config={k_: st.column_config.NumberColumn(format="₹%.2f")
                           for k_ in ["Entry 9:45", exit_name, "Live",
                                      "Close 15:30", "Stop-loss", "Target", "P&L (after costs)"]}
            | {"Share move %": PCT, "Today %": PCT})


def intraday_days(c, horizon: str = PI.HORIZON):
    """Every day's result on a fresh book (its daily capital), compared day by day."""
    cap = SETTINGS.paper_capital_intraday
    d = PI.daily_results(c, cap, horizon)
    st.subheader(f"Day by day (each day starts with {rupees(cap)})")
    if d.empty:
        st.caption("The first day's result appears after "
                   f"{'12:30' if horizon == PI.HORIZON else '15:15'}.")
        return
    done = d[d["open"] == 0]
    if len(done) >= 2:
        k = st.columns(4)
        k[0].metric("Days traded", len(done))
        k[1].metric("Profitable days", f"{(done['pnl'] > 0).mean():.0%}")
        k[2].metric("Average day", C.money(done["pnl"].mean()),
                    f"{done['pnl_pct'].mean():+.2%}")
        acc = done.dropna(subset=["accuracy"])
        if len(acc):
            k[3].metric("Pick accuracy", f"{acc['accuracy'].mean():.0%}",
                        f"{(acc['accuracy'] - acc['random']).mean() * 100:+.0f} pts vs random"
                        if acc["random"].notna().any() else None)
    if len(done) >= 10:        # is training making it better? recent days vs the ones before
        n = min(10, len(done) // 2)
        recent, before = done.tail(n), done.iloc[-2 * n:-n]
        st.caption(f"Last {n} days vs the {n} before: average P&L "
                   f"{C.money(recent['pnl'].mean())} vs {C.money(before['pnl'].mean())}, "
                   f"pick accuracy {recent['accuracy'].mean():.0%} vs {before['accuracy'].mean():.0%}.")
    t = d.iloc[::-1].copy()
    t["Status"] = ["⏳ trading" if o else ("✅ profit" if p > 0 else "❌ loss")
                   for o, p in zip(t["open"], t["pnl"])]
    t["Buys right"] = [f"{r}/{n}" if n else "—" for r, n in zip(t["buy_right"], t["buy_n"])]
    t["Sells right"] = [f"{r}/{n}" if n else "—" for r, n in zip(t["sell_right"], t["sell_n"])]
    t["Won"] = [f"{w}/{n}" for w, n in zip(t["won"], t["trades"])]
    t["P&L %"] = as_pct(t["pnl_pct"])
    for k_ in ("accuracy", "random"):
        t[k_] = (pd.to_numeric(t[k_]) * 100).round(0)
    st.dataframe(t[["date", "Status", "end_value", "pnl", "P&L %", "Won", "Buys right",
                    "Sells right", "accuracy", "random"]].rename(columns={
        "date": "Day", "end_value": "Ended with", "pnl": "P&L (after costs)",
        "accuracy": "Pick accuracy", "random": "Random picks"}), hide_index=True,
        width="stretch", column_config={
            "Ended with": st.column_config.NumberColumn(format="₹%.0f"),
            "P&L (after costs)": st.column_config.NumberColumn(format="₹%.0f"),
            "P&L %": PCT, "Pick accuracy": st.column_config.NumberColumn(format="%.0f%%"),
            "Random picks": st.column_config.NumberColumn(format="%.0f%%")})
    if len(done) >= 2:
        st.altair_chart(C.bars(done.assign(Day=done["date"].str[5:]), "Day", "pnl", ",.0f",
                               "P&L per day (₹)", ref=0), width="stretch")
        acc = done.dropna(subset=["accuracy"])
        if len(acc) >= 2:
            a = pd.concat([acc.assign(series="Model picks", value=acc["accuracy"]),
                           acc.assign(series="Random picks", value=acc["random"])])
            a["date"] = pd.to_datetime(a["date"])
            st.altair_chart(C.lines(a[["date", "series", "value"]].dropna(), "date", "value",
                                    "series", ".0%", "Picks right"), width="stretch")
    st.caption("Each day's picks and trades are kept. After the square-off they are judged and fed "
               "back into training — buy and sell picks, wrong calls weighted more — so later "
               "days can be compared with earlier ones.")


def page_portfolio():
    st.title("My portfolio")
    st.caption("Your real Groww trades, entered by hand. Prices update live while the monitor runs.")
    for tab, h in zip(st.tabs(["Long-term", "Intraday"]), R.HORIZONS):
        with tab:
            portfolio_tab(h)


def portfolio_tab(h: str):
    c = conn()
    with st.expander("➕ Add a trade", expanded=R.trades(c, h).empty):
        with st.form(f"add_{h}", clear_on_submit=True):
            cols = st.columns(6)
            m = ctx()
            options = sorted(m.universe["symbol"]) if m is not None else []
            sym = cols[0].selectbox("Stock", options, index=None, accept_new_options=True,
                                    placeholder="e.g. RELIANCE")
            side = cols[1].selectbox("Side", ["buy", "sell"])
            qty = cols[2].number_input("Quantity", min_value=1, step=1)
            price = cols[3].number_input("Price ₹", min_value=0.01, step=0.05, format="%.2f")
            charges = cols[4].number_input("Charges ₹", min_value=0.0, step=1.0)
            day = cols[5].date_input("Date", value=date.today())
            notes = st.text_input("Notes (optional)")
            if st.form_submit_button("Save trade", type="primary"):
                try:
                    R.add_trade(c, h, sym or "", side, int(qty), float(price), f"{day:%Y-%m-%d}",
                                float(charges), notes)
                    st.success("Saved.")
                except ValueError as exc:
                    st.error(str(exc))
    portfolio_live(h)
    t = R.trades(c, h)
    if not t.empty:
        with st.expander("All trades"):
            st.dataframe(t[["id", "trade_date", "symbol", "side", "qty", "price", "charges", "notes"]],
                         hide_index=True, width="stretch")
            tid = st.number_input("Trade id to delete", min_value=0, step=1, key=f"del_{h}")
            if st.button("Delete trade", key=f"delb_{h}") and tid:
                R.delete_trade(c, int(tid))
                st.rerun()


@st.fragment(run_every=REFRESH)
def portfolio_live(h: str):
    c = conn()
    s = R.summary(c, h, current_prices(c))
    k = st.columns(4)
    k[0].metric("Invested", rupees(s.invested))
    k[1].metric("Current value", rupees(s.value),
                C.money(s.unrealized) if s.invested else None)
    k[2].metric("Unrealized P&L", C.money(s.unrealized))
    k[3].metric("Realized P&L", C.money(s.realized))
    if s.table.empty:
        st.caption("No holdings.")
        return
    t = s.table
    t["Alert"] = ["🛑 below stop-loss" if p <= sl else "" for p, sl in zip(t["price"], t["stop_loss"])]
    t["Today %"] = as_pct(pct(t["price"], t["symbol"].map(prev_closes())))
    st.dataframe(t[["symbol", "qty", "avg_cost", "price", "Today %", "value", "unrealized", "unrealized_pct",
                    "stop_loss", "Alert"]].rename(columns={
        "symbol": "Stock", "qty": "Qty", "avg_cost": "Avg cost", "price": "Price",
        "value": "Value", "unrealized": "P&L", "unrealized_pct": "P&L %", "stop_loss": "Stop-loss"}),
        hide_index=True, width="stretch", column_config={
            k_: st.column_config.NumberColumn(format="₹%.2f")
            for k_ in ["Avg cost", "Price", "Value", "P&L", "Stop-loss"]} | {
            "P&L %": st.column_config.NumberColumn(format="percent"), "Today %": PCT})
    st.caption("Allocation")
    st.altair_chart(C.hbars(t.assign(w=t["weight"]), "symbol", "w", ".0%"),
                    width="stretch")


def page_accuracy():
    st.title("Accuracy")
    tab_lt, tab_id, tab_cl = st.tabs(["Long-term", "Intraday until 12:30", "Intraday until close"])
    with tab_lt:
        accuracy_now_panel("longterm")
        accuracy_tab("longterm")
        strategy_race()
    with tab_id:
        accuracy_now_panel("intraday")
        accuracy_tab("intraday")
    with tab_cl:
        accuracy_now_panel("intraday_close")
        accuracy_tab("intraday_close")


@st.fragment(run_every=REFRESH)
def accuracy_now_panel(horizon: str):
    """This model's accuracy, predicted-UP and predicted-DOWN picks in separate tables."""
    now = now_ist().replace(tzinfo=None)
    name = {"longterm": "Long-term", "intraday": "Intraday until 12:30",
            "intraday_close": "Intraday until close (15:15)"}[horizon]
    st.subheader(f"How {name.lower()} picks are doing, at {now:%H:%M}")
    c = conn()
    acc = SB.by_direction(c, horizon, now, live_prices(c), prev_closes())
    sides = (("up", "▲ Predicted UP (buy picks)"),) if horizon == "longterm" else \
        (("up", "▲ Predicted UP (buy picks)"), ("down", "▼ Predicted DOWN (sell picks)"))
    cols = st.columns(2)
    for col, (d, title) in zip(cols, sides):
        df = pd.DataFrame(acc[d])
        gap = (pd.to_numeric(df["Accuracy"]) - pd.to_numeric(df["Random"])) * 100
        df["vs random"] = [f"{g:+.0f} pts" if pd.notna(g) else "—" for g in gap]
        for k_ in ("Accuracy", "Random"):
            df[k_] = [f"{v * 100:.0f}%" if pd.notna(v) else "—" for v in pd.to_numeric(df[k_])]
        with col:
            st.markdown(f"**{title}**")
            st.dataframe(df, hide_index=True, width="stretch")
    st.caption(("Judged after 1 week: a buy pick is right if it beat Nifty 50 (long-term predicts "
                "only UP). 'Today' uses live prices vs yesterday's close." if horizon == "longterm"
                else "Judged at 12:30: a buy pick is right if it rose from 9:45, a sell pick if it "
                "fell." if horizon == "intraday"
                else "Judged at 15:15 (the close square-off): a buy pick is right if it rose from "
                "9:45, a sell pick if it fell.") + " 'Random' = picking stocks at random on the same days. "
               "Updates every minute.")


ACCURACY_TEXT = {
    "longterm": ("A long-term prediction is judged after 1 week: a buy pick is ✅ if it beat "
                 "Nifty 50 (long-term makes buy predictions only).",
                 "First results appear one week after the first prediction.", "vs Nifty"),
    "intraday": ("An intraday pick is judged at 12:30 the same day: a long is ✅ if the price rose "
                 "from 9:45, a short is ✅ if it fell. Random baseline = share of all Nifty 250 "
                 "stocks that moved that way.", "Results appear after the first trading day.",
                 "9:45 → 12:30"),
    "intraday_close": ("An until-close pick is judged at the 15:15 square-off: a buy is ✅ if the "
                       "price rose from 9:45, a sell is ✅ if it fell.",
                       "Results appear after the first trading day's close.", "9:45 → 15:15"),
}


def accuracy_tab(h: str):
    c = conn()
    a = E.accuracy(c, h)
    intro, waiting, ret_label = ACCURACY_TEXT[h]
    st.caption(intro)
    k = st.columns(4)
    k[0].metric("Predictions made", a["total"])
    k[1].metric("Judged so far", a["matured"])
    if a["matured"]:
        k[2].metric("Accuracy", f"{a['accuracy']:.0%}",
                    f"{(a['accuracy'] - a['random_baseline']) * 100:+.0f} pts vs random")
        k[3].metric("Random-pick baseline", f"{a['random_baseline']:.0%}")
        cols = st.columns(2)
        with cols[0]:
            st.caption("Accuracy by pick strength (dashed line = random picks)")
            bc = pd.DataFrame({"bucket": list(a["by_confidence"]),
                               "accuracy": list(a["by_confidence"].values())})
            st.altair_chart(C.bars(bc, "bucket", "accuracy", ref=a["random_baseline"],
                                   sort=list(a["by_confidence"])), width="stretch")
        with cols[1]:
            st.caption("Rolling accuracy (30 prediction days)")
            roll = a["rolling"].reset_index().rename(columns={"correct": "value"})
            roll["date"] = pd.to_datetime(roll["date"])
            st.altair_chart(C.lines(roll.assign(series="Model"), "date", "value", "series",
                                    ".0%"), width="stretch")
        up_name, down_name = ("Longs", "Shorts") if h.startswith("intraday") \
            else ("Up picks", "Weakest picks")
        down = f" · {down_name}: {a['accuracy_down']:.0%}" if pd.notna(a["accuracy_down"]) else ""
        st.caption(f"{up_name}: {a['accuracy_up']:.0%}{down}"
                   + (f" · Paper trades profitable: {a['profitable_trades']:.0%} of "
                      f"{a['closed_trades']}" if a.get("closed_trades") else ""))
    else:
        k[2].metric("Accuracy", "—")
        st.info(waiting)
    predictions_table(h, ret_label)


@st.fragment(run_every=REFRESH)
def predictions_table(h: str, ret_label: str):
    """Prediction vs reality; open predictions show the live price (latest close after hours)."""
    c = conn()
    preds = pd.read_sql("SELECT * FROM predictions WHERE horizon = ? "
                        "ORDER BY date DESC, direction DESC, rank", c, params=(h,))
    if preds.empty:
        return
    now = preds["symbol"].map(current_prices(c)).astype(float)
    judged = preds["correct"].notna()
    preds["Price now/at end"] = preds["actual_exit"].astype(float).where(judged, now)
    preds["Share %"] = as_pct(pct(preds["Price now/at end"], preds["entry_price"]))
    preds["Result"] = ["⏳ open" if pd.isna(x) else "✅" if x else "❌" for x in preds["correct"]]
    if h.startswith("intraday"):
        preds["direction"] = preds["direction"].map({"up": "long ▲", "down": "short ▼"})
    st.subheader("Prediction vs reality")
    st.caption(f"Open predictions: live price, updated every minute (after 15:30 the last "
               f"price of the day) · {now_ist():%H:%M}")
    st.dataframe(preds[["date", "symbol", "direction", "confidence", "entry_price",
                        "Price now/at end", "Share %", "actual_return", "Result"]].rename(columns={
        "date": "Date", "symbol": "Stock", "direction": "Predicted", "confidence": "Confidence",
        "entry_price": "Price then", "actual_return": ret_label}), hide_index=True,
        width="stretch",
        column_config={"Confidence": st.column_config.NumberColumn(format="percent"),
                       ret_label: st.column_config.NumberColumn(format="percent"),
                       "Share %": PCT,
                       "Price then": st.column_config.NumberColumn(format="₹%.2f"),
                       "Price now/at end": st.column_config.NumberColumn(format="₹%.2f")})


def page_model():
    st.title("Model")
    path = M.MODEL_DIR / "meta.json"
    if path.exists():
        meta = json.loads(path.read_text())
        st.caption(f"Trained {meta['trained_at'][:16].replace('T', ' ')} on every week since "
                   f"2005 whose 1-week outcome is known (up to {meta['train_to']}); today's picks "
                   "use today's data.")
        status = M.MODEL_DIR.parent / "status.json"
        if config.CLOUD_TRAINING and status.exists():
            s_ = json.loads(status.read_text())
            st.info(f"☁️ Trained on GitHub each evening on all history (data to {s_['data_to']}). "
                    f"Last run {s_['updated'][:16].replace('T', ' ')} UTC: {s_['tuning_rounds']} "
                    f"self-tuning rounds, {s_['adopted']} improvement(s) adopted. "
                    "The Mac downloads new models automatically.")
        model = M.LongTermModel.load(M.MODEL_DIR)
        from stockpredictor.features.labels import label
        imp = model.importance().head(15)
        imp = (imp / imp.sum()).rename("share").reset_index().rename(columns={"index": "feature"})
        imp["feature"] = imp["feature"].map(label)
        st.subheader("What the model relies on most")
        st.altair_chart(C.hbars(imp, "feature", "share", ".0%"), width="stretch")
    else:
        st.info("No model trained yet.")
    if not config.CLOUD_TRAINING and st.button("Retrain now") and not need_data():
        from stockpredictor.features import longterm as F
        with st.spinner("Training…"):
            m = ctx()
            M.LongTermModel.train(M.add_labels(F.weekly_snapshots(m.feats), m.daily, m.indices)) \
                .save(M.MODEL_DIR)
        st.rerun()

    bt = M.MODEL_DIR / "backtest.json"
    st.subheader("Backtest (walk-forward, costs included)")
    if not bt.exists():
        st.caption("Run `python -m stockpredictor backtest` in the terminal (takes a few minutes).")
        model_intraday()
        training_history()
        return
    r = json.loads(bt.read_text())
    st.caption(f"{r['period']} · out-of-sample: each year predicted by a model trained only on "
               "earlier data. ⚠️ Uses today's Nifty 250 members for the whole period "
               "(survivorship bias), so absolute returns are overstated — compare against the "
               "equal-weight line, which has the same bias.")
    rows = {**{("Model (" + k + ")" if not k.startswith("momentum") else "Momentum only"): v
               for k, v in r["strategies"].items()},
            "Nifty 50": r["benchmarks"]["nifty50"],
            "Equal-weight Nifty 250": r["benchmarks"]["equal_weight_nifty100"]}
    st.dataframe(pd.DataFrame([{"Strategy": k, "Yearly return": v["cagr"], "Volatility": v["volatility"],
                                "Sharpe": v["sharpe"], "Worst fall": v["max_drawdown"]}
                               for k, v in rows.items()]), hide_index=True, width="stretch",
                 column_config={c_: st.column_config.NumberColumn(format="percent")
                                for c_ in ["Yearly return", "Volatility", "Worst fall"]} |
                 {"Sharpe": st.column_config.NumberColumn(format="%.2f")})
    k = st.columns(3)
    k[0].metric("Top-10 picks beat Nifty (3 mo)", f"{r['hit_rate_top10']:.0%}",
                f"{(r['hit_rate_top10'] - r['base_rate_all']) * 100:+.0f} pts vs all stocks")
    k[1].metric("Prediction quality (IC)", f"{r['ic_mean']:.3f}")
    k[2].metric("Weeks with positive IC", f"{r['ic_positive_share']:.0%}")
    curves = bt.with_suffix(".curves.csv")
    if curves.exists():
        cv = pd.read_csv(curves, index_col=0, parse_dates=True)
        names = {"model_weekly": "Model", "nifty50": "Nifty 50",
                 "equal_weight_nifty100": "Equal-weight Nifty 250", "momentum_only": "Momentum only"}
        cv = cv[[c_ for c_ in names if c_ in cv]].rename(columns=names)
        long = cv.reset_index(names="date").melt("date", var_name="series", value_name="value").dropna()
        st.altair_chart(C.lines(long, "date", "value", "series", ",.0f", "₹ (from ₹1 lakh)"),
                        width="stretch")
        with st.expander("Table view"):
            st.dataframe(cv.resample("YE").last().style.format("₹{:,.0f}"), width="stretch")
    model_intraday()
    training_history()


def training_history():
    """Continuous-training log: every retrain and weekly self-tuning result."""
    c = conn()
    runs = T.load_runs(c)
    st.divider()
    st.header("Continuous training")
    st.caption("Models retrain after every close on all history plus judged paper-trading "
               "predictions (wrong ones weigh more). Each weekend they self-tune: "
               "several settings are scored out-of-sample (each period predicted by a model "
               "trained only on earlier data) and new settings are adopted only if they beat the "
               "current ones. Prediction quality (IC) above 0 means better than random; "
               "0.03–0.08 is typical for real market prediction.")
    if runs.empty:
        st.caption("No training runs logged yet — they start with the live monitor, or run "
                   "`python -m stockpredictor improve --tune`.")
        return
    runs["m"] = runs["metrics"].map(json.loads)
    tunes = runs[runs["kind"] == "tune"].copy()
    if not tunes.empty:
        tunes["date"] = pd.to_datetime(tunes["version"])
        tunes["value"] = tunes["m"].map(lambda m: m.get("ic"))
        tunes["series"] = tunes["horizon"].map(MODEL_NAMES)
        if len(tunes) >= 2:
            st.caption("Prediction quality (IC) at each weekly tuning")
            st.altair_chart(C.lines(tunes[["date", "series", "value"]], "date", "value", "series",
                                    ".3f", "IC"), width="stretch")
        table = pd.DataFrame([{
            "When": r.version[:16].replace("T", " "), "Model": r.series,
            "IC": r.m.get("ic"), "Before": r.m.get("previous_ic"),
            "Result": "✅ new settings adopted" if r.m.get("adopted") else "kept current settings",
            "Momentum blend": r.m.get("params", {}).get("mom_weight")} for r in tunes.itertuples()])
        table["Momentum blend"] = pd.to_numeric(table["Momentum blend"], errors="coerce")
        st.dataframe(table.iloc[::-1], hide_index=True, width="stretch", column_config={
            "IC": st.column_config.NumberColumn(format="%.3f"),
            "Before": st.column_config.NumberColumn(format="%.3f"),
            "Momentum blend": st.column_config.NumberColumn(format="percent")})
    retrains = runs[runs["kind"] == "retrain"]
    if not retrains.empty:
        last = retrains.groupby("horizon").tail(1)
        st.caption("Last retrain: " + " · ".join(
            f"{MODEL_NAMES.get(r.horizon, r.horizon)} "
            f"{r.version[:16].replace('T', ' ')} (data to {r.train_to})" for r in last.itertuples()))


def strategy_race():
    st.subheader("Live strategy race")
    st.caption("Every day three variants also make paper predictions: the model, a 50/50 "
               "blend with plain momentum, and momentum only. Each is judged after 1 week like "
               "the real picks. Once every variant has 20+ judged days, the system switches to "
               "the one with the best live accuracy if it leads by 5+ points.")
    c = conn()
    race = E.strategy_race(c)
    current_w = M.current_params().get("mom_weight", 0.0)
    now_using = min(E.SHADOW_VARIANTS, key=lambda k: abs(E.SHADOW_VARIANTS[k] - current_w))
    started = c.execute("SELECT MIN(date), COUNT(DISTINCT date) FROM shadow_predictions").fetchone()
    if race.empty:
        msg = (f"Race started {started[0]}; {started[1]} prediction days so far. "
               if started[0] else "The race starts with the first daily decision. ")
        st.info(msg + f"First results one week later. Currently using: **{now_using.replace('AI model', 'Model')}**.")
        return
    race["Using now"] = ["✅" if v == now_using else "" for v in race["variant"]]
    race["variant"] = race["variant"].replace({"AI model": "Model"})
    st.dataframe(race.rename(columns={
        "variant": "Strategy", "days": "Judged days", "predictions": "Predictions",
        "accuracy": "Live accuracy", "random": "Random picks",
        "avg_excess_up": "Top picks vs Nifty"}), hide_index=True, width="stretch",
        column_config={k_: st.column_config.NumberColumn(format="percent")
                       for k_ in ["Live accuracy", "Random picks", "Top picks vs Nifty"]})


def model_intraday():
    st.divider()
    st.header("Intraday model")
    where = MI.model_path(MI.TRADE)
    if where is None:
        st.info("Not trained yet: it is trained on GitHub after the close and downloaded "
                "automatically.")
        return
    path = where / "meta.json"
    meta = json.loads(path.read_text())
    st.caption(f"Trained {meta['trained_at'][:16].replace('T', ' ')} on {meta.get('train_days', '?')} "
               f"days up to {meta['train_to']}. Retrains daily, self-tunes weekly.")
    from stockpredictor.features.labels import label
    imp = MI.IntradayModel.load(where).importance().head(12)
    imp = (imp / imp.sum()).rename("share").reset_index().rename(columns={"index": "feature"})
    imp["feature"] = imp["feature"].map(label)
    st.altair_chart(C.hbars(imp, "feature", "share", ".0%"), width="stretch")
    bt = MI.MODEL_DIR / "backtest.json"
    if not bt.exists():
        st.caption("Run `python -m stockpredictor backtest-intraday` for backtest results.")
        return
    r = json.loads(bt.read_text())
    st.subheader("Intraday backtest (walk-forward, costs included)")
    st.caption(f"{r['period']} · IC {r['ic_mean']:.3f}, positive on {r['ic_positive_share']:.0%} of days")
    rows = [{"Strategy": k, "Days": m.get("trading_days", 0), "Return": m.get("return_pct"),
             "Sharpe": m.get("sharpe"), "Profitable days": m.get("win_days"),
             "Direction accuracy": m.get("direction_accuracy"), "Random": m.get("random_baseline")}
            for k, m in r["strategies"].items() if m.get("trading_days")]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        k_: st.column_config.NumberColumn(format="percent")
        for k_ in ["Return", "Profitable days", "Direction accuracy", "Random"]} | {
        "Sharpe": st.column_config.NumberColumn(format="%.2f")})


def page_settings():
    st.title("Settings")
    c = conn()
    rules, mode = D.get_rules(c)
    st.subheader("Long-term paper trading rules")
    with st.form("rules"):
        cols = st.columns(3)
        n_hold = cols[0].number_input("Stocks to hold", 3, 30, rules.n_hold)
        exit_rank = cols[1].number_input("Sell when rank falls below", 5, 100, rules.exit_rank)
        sl = cols[2].number_input("Stop-loss %", 3.0, 50.0, rules.stop_loss * 100, step=1.0)
        cols = st.columns(2)
        reb = cols[0].selectbox("Rank rebalancing", ["weekly", "daily"],
                                index=0 if mode == "weekly" else 1,
                                help="Backtest: weekly had better risk-adjusted returns and "
                                     "~1/3 lower costs. Stop-loss and news exits are always daily.")
        news_exit = cols[1].checkbox(
            "Sell on severe negative news", rules.news_exit,
            help="Bad news (2+ negative headlines in 3 days) always blocks buying. Severe news "
                 "(3+ very negative headlines) also sells a paper holding. Headlines that only "
                 "report price moves are ignored - the model already sees prices.")
        if st.form_submit_button("Save rules", type="primary"):
            for k_, v_ in {"lt_n_hold": n_hold, "lt_exit_rank": exit_rank, "lt_stop_loss": sl / 100,
                           "lt_rebalance": reb, "lt_news_exit": int(news_exit)}.items():
                put(c, k_, v_)
            st.success("Saved.")

    st.subheader("Intraday paper trading rules")
    irules, ienabled = PI.get_rules(c)
    with st.form("irules"):
        cols = st.columns(3)
        on = cols[0].checkbox("Intraday picks enabled", ienabled)
        nl = cols[1].number_input("Buy trades per day", 0, 10, irules.n_long)
        ns = cols[2].number_input("Sell (short) trades per day", 0, 10, irules.n_short)
        cols = st.columns(3)
        levels = list(BI.I.LEVELS)
        isl = cols[0].selectbox("Stop-loss %", levels, index=levels.index(BI.snap(irules.stop_loss)))
        itp = 0.0                               # no profit target in any paper book
        cols[1].markdown("**Target**  \nNone: winners run to the square-off")
        skip = cols[2].selectbox("Skip weak days", [0.0, 0.3, 0.5], index=[0.0, 0.3, 0.5].index(
            irules.skip_quantile) if irules.skip_quantile in (0.0, 0.3, 0.5) else 0,
            help="Skip days whose signal is weaker than this share of the last 60 days")
        st.caption(f"Each book trades 3–5 buys and 3–5 sells on its "
                   f"{rupees(SETTINGS.paper_capital_intraday)} (no margin). Costs are Zerodha's: "
                   "0.03% or ₹20 an order, whichever is lower, plus STT, charges and 0.05% "
                   "slippage, about 0.21% a round trip. The nightly training picks the count and "
                   "which weak days to skip; these values are the maximums.")
        if st.form_submit_button("Save intraday rules", type="primary"):
            for k_, v_ in {"id_enabled": int(on), "id_n_long": nl, "id_n_short": ns,
                           "id_stop_loss": isl, "id_target": itp, "id_skip_q": skip}.items():
                put(c, k_, v_)
            st.success("Saved.")

    st.subheader("Paused books")
    from stockpredictor.paper import guard

    gone = guard.all_paused(c)
    st.caption(f"An experiment book that loses significantly (at least {guard.MIN_DAYS} trading "
               f"days, daily P&L t ≤ {guard.KILL_T:g}) stops opening trades; its picks are still "
               "made and judged. The main model books and stock futures are never paused this way.")
    if not gone:
        st.caption("None: every book is trading.")
    for book, why in gone.items():
        cols = st.columns([5, 1])
        cols[0].markdown(f"**{book}**: {why}")
        if cols[1].button("Resume", key=f"resume_{book}"):
            guard.resume(c, book)
            st.rerun()

    st.subheader("My portfolio stop-loss")
    with st.form("pf_sl"):
        cols = st.columns(2)
        lt = cols[0].number_input("Long-term default stop-loss %", 1.0, 50.0,
                                  R.stop_loss_pct(c, "longterm", "") * 100, step=1.0)
        it = cols[1].number_input("Intraday default stop-loss %", 0.2, 20.0,
                                  R.stop_loss_pct(c, "intraday", "") * 100, step=0.1)
        if st.form_submit_button("Save"):
            R.set_stop_loss(c, "longterm", None, lt / 100)
            R.set_stop_loss(c, "intraday", None, it / 100)
            st.success("Saved.")

    st.subheader("Paper account")
    cap = st.number_input("Starting capital ₹", 10_000, 10_000_000,
                          int(SETTINGS.paper_capital_longterm), step=10_000)
    which = st.selectbox("Account", ["longterm", "intraday"],
                         format_func={"longterm": "Long-term (buy-only)", "intraday": "Intraday"}.get)
    if st.button("Reset paper account", help="Deletes this account's paper trades and starts again"):
        for t in ("paper_trades", "paper_orders", "paper_equity", "paper_accounts"):
            c.execute(f"DELETE FROM {t} WHERE horizon = ?", (which,))
        c.execute("DELETE FROM app_settings WHERE key IN ('lt_last_rebalance')")
        c.commit()
        E.ensure_account(c, cap, which)
        st.success(f"Paper account reset to {rupees(cap)}.")

    st.subheader("Connections")
    st.write(f"Angel One keys: {'✅ set' if SETTINGS.angel.is_complete else '— not set (Yahoo used for live prices)'}")


# Reached from the top-right bar, not listed in the sidebar.
PORTFOLIO_PAGE = st.Page(page_portfolio, url_path="portfolio", title="My portfolio",
                         icon=":material/account_balance_wallet:", visibility="hidden")
SETTINGS_PAGE = st.Page(page_settings, url_path="settings", title="Settings",
                        icon=":material/settings:", visibility="hidden")
pages = {
    "Today": [st.Page(page_overview, title="Overview", icon=":material/space_dashboard:", default=True)],
    "Trading desk": [
        st.Page(page_paper_intraday, url_path="paper_intraday", title="Intraday book", icon=":material/bolt:"),
        st.Page(page_lab, url_path="lab", title="Strategy lab", icon=":material/science:"),
        st.Page(page_optsell, url_path="option_selling", title="Option selling", icon=":material/hourglass_bottom:"),
        st.Page(page_paper_fno, url_path="paper_fno", title="F&O", icon=":material/candlestick_chart:"),
        st.Page(page_paper_longterm, url_path="paper_longterm", title="Long-term book", icon=":material/park:"),
        st.Page(page_niftybees, url_path="niftybees", title="NiftyBees intraday", icon=":material/show_chart:"),
        st.Page(page_assets, url_path="gold_silver", title="Gold & silver", icon=":material/savings:"),
        st.Page(page_us_paper, url_path="paper_us", title="US book ($1,000)", icon=":material/public:")],
    "Picks & research": [
        st.Page(page_picks, url_path="longterm_picks", title="Long-term picks", icon=":material/trending_up:"),
        st.Page(page_intraday_1230, url_path="intraday_1230", title="Intraday until 12:30", icon=":material/schedule:"),
        st.Page(page_intraday_close, url_path="intraday_close", title="Intraday until the close", icon=":material/alarm:"),
        st.Page(page_us_research, url_path="us", title="US picks (S&P 500)", icon=":material/travel_explore:"),
        st.Page(page_news, url_path="news", title="Stock news", icon=":material/newspaper:"),
        st.Page(page_ipo, url_path="ipo", title="IPO analysis", icon=":material/rocket_launch:"),
        st.Page(page_accuracy, url_path="accuracy", title="Accuracy", icon=":material/target:"),
        st.Page(page_model, url_path="model", title="Model", icon=":material/neurology:")],
    "Learn": [st.Page(page_learn, url_path="learn", title="IPOs, algos, options", icon=":material/school:")],
    "": [PORTFOLIO_PAGE, SETTINGS_PAGE],
}
UI.setup()
sidebar()
health_banner()
def angel_status() -> None:
    """Red banner when, during market hours, live prices are not coming from Angel One."""
    from stockpredictor.live.prices import in_market_hours

    try:
        c = conn()
        src, stamp = (c.execute("SELECT source, MAX(ts) FROM live_prices").fetchone()
                      or (None, None))
    except Exception:
        return
    now = now_ist()
    if not in_market_hours(now):
        return
    stale = not stamp or (datetime.strptime(stamp, "%Y-%m-%d %H:%M")
                          < now.replace(tzinfo=None) - timedelta(minutes=5))
    if stale or src != "angelone":
        st.sidebar.error(f"Angel One not connected: live prices {'stopped' if stale else 'from ' + str(src)}"
                         f" (last {stamp or 'never'}). Check the Mac's internet / DNS.")


angel_status()
_nav = st.navigation(pages, expanded=True)
top_bar()
_nav.run()
