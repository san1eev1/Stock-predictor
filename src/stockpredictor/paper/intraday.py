"""Intraday paper trading: 9:45 picks, stop-loss/target exits, 12:30 square-off.

Uses the same rules (backtest.intraday) as the backtest. Long and short
positions each block their full value from the paper account's cash. Every day
starts fresh with the full capital (PAPER_CAPITAL, ₹50,000); each day's result is kept and
compared day by day (daily_results), and the judged picks feed back into training.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from stockpredictor.backtest import intraday as B
from stockpredictor.costs import DEFAULT_INTRADAY_COSTS, IntradayCosts
from stockpredictor.data import intraday as I
from stockpredictor.data import news as N
from stockpredictor.features import intraday as FI
from stockpredictor.models import intraday as MI
from stockpredictor.paper import engine as E

HORIZON = "intraday"                 # 9:45 -> 12:30 book
CLOSE_HORIZON = MI.CLOSE.horizon     # 9:45 -> 15:15 book ("until the close")
CANDLE_HORIZON = "intraday_candle"   # experiment: model shortlist re-ranked by candles
BOOKS = (HORIZON, CLOSE_HORIZON, CANDLE_HORIZON)
N_CANDIDATES = 25        # every intraday book: the model's best 25 buys + 25 sells (50 stocks)
                         # are saved and judged each day (all of them feed the learning) ...
TRADED_MIN, TRADED_MAX = 0, 3   # ... and at most the 3 strongest of each side are traded:
                                # E-014 (2,442 days) found 3 a side earned more per position
                                # than 5 or 10. E-020: sells beat buys in 9 of 10 years
                                # (1 buy + 3 sells +7.5 bp a position over 3+3, t 5.9 over all
                                # years, t 1.4 in the last 2), so the nightly rule tuning may
                                # choose fewer buys (or none) when its holdout and shadow agree
QUALITY_MIN = 3                 # the news/sector checks only re-order picks; they never cut
                                # below 3 (not validated by research); only the tuned rules
                                # (holdout + shadow) can trade fewer on a side
HOLD_STOP = 3.0                 # % : the safety stop of every intraday book (E-015)
LATEST_ENTRY = (10, 30)         # no new intraday trades after 10:30: the 9:45 signal is stale
MIN_EFFICIENT_TRADE = 5_000     # ₹: below this the ₹5 minimum brokerage dominates the costs
SHORTLIST = N_CANDIDATES  # candle book: those 25 + 25 re-ranked by their 9:15-9:45 candles
CANDLE_WEIGHT = 0.25     # E-015: candles alone point the wrong way (the morning move tends
                         # to reverse); a light weight did best. final order = (1 - w) x model rank in the shortlist + w x candle score
HISTORY_DAYS = 45        # recent summaries needed for relative-volume features


def learned_rules(horizon: str = HORIZON) -> dict | None:
    """Trading rules chosen by profit on GitHub for this book (trainer.tune_rules)."""
    t = next((t for t in MI.TARGETS if t.horizon == horizon), None)
    path = t.model_dir / "rules.json" if t is not None else None
    try:
        return json.loads(path.read_text()) if path is not None and path.exists() else None
    except (OSError, ValueError):
        return None


def get_rules(conn: sqlite3.Connection, horizon: str = HORIZON,
              capital: float | None = None) -> tuple[B.IntradayRules, bool]:
    """Settings page values; the numbers of buys/sells there are the MAXIMUM. Rules learned
    by profit on GitHub (fewer trades, skipping weak days, stop/target) apply within them."""
    s = dict(conn.execute("SELECT key, value FROM app_settings").fetchall())
    d = B.IntradayRules()
    rules = B.IntradayRules(
        n_long=int(s.get("id_n_long", d.n_long)), n_short=int(s.get("id_n_short", d.n_short)),
        stop_loss=float(s.get("id_stop_loss", d.stop_loss)),
        target=float(s.get("id_target", d.target)),
        skip_quantile=float(s.get("id_skip_q", d.skip_quantile)))
    learned = (learned_rules(CLOSE_HORIZON if horizon == CANDLE_HORIZON else horizon)
               or {}).get("rules")
    if learned and s.get("id_learned_rules", "1") == "1":
        rules = B.IntradayRules(
            n_long=min(rules.n_long, int(learned["n_long"])),
            n_short=min(rules.n_short, int(learned["n_short"])),
            stop_loss=float(learned["stop_loss"]), target=float(learned["target"]),
            skip_quantile=float(learned["skip_quantile"]),
            min_prob=float(learned.get("min_prob", 0.0)),
            unusual=str(learned.get("unusual", "off")),
            max_gap=float(learned.get("max_gap", 0.0)),
            skip_friday=bool(learned.get("skip_friday", False)),
            avoid_results=bool(learned.get("avoid_results", False)),
            avoid_expiry=bool(learned.get("avoid_expiry", False)))
    # Cash books skip weak-signal days when the nightly rule tuning says so (E-021: at cash
    # costs, every-day trading lost -1.7 bp a day over the last 2 years; the strongest days
    # stayed positive). Picks are still saved and judged on skipped days, so the learning
    # continues. id_every_day = "1" (Settings) forces trading every day again.
    if s.get("id_every_day", "0") == "1":
        from dataclasses import replace

        rules = replace(rules, skip_quantile=0.0, unusual="off", skip_friday=False)
    from dataclasses import replace

    # Brokerage has a ₹5 minimum per order: below ~₹5,000 a trade, every extra position adds
    # cost (₹10,000 / 10 trades = 1.32% round trip each, / 6 trades = 0.84%). So as many trades
    # as the capital carries at ≥ ₹5,000 each, kept within 3-5 a side and the tuning's number.
    carry = int(capital // (2 * MIN_EFFICIENT_TRADE)) if capital else TRADED_MAX
    rules = replace(rules,
                    n_long=min(max(min(rules.n_long, carry), TRADED_MIN), TRADED_MAX),
                    n_short=min(max(min(rules.n_short, carry), TRADED_MIN), TRADED_MAX))
    if horizon == CANDLE_HORIZON:
        # Candle experiment, after E-015 (2,441 days): cutting a trade as soon as it slipped
        # below entry lost 35 bp a position (6% winners) and tight stops lost too; holding to
        # 15:15 was best. So: no cut at entry, a wide 3% safety stop, no target.
        rules = replace(rules, breakeven=False, stop_loss=3.0, target=0.0)
    # No profit target in any paper book: winners run to the square-off. And no tight stop:
    # E-015 (2,441 days) found cutting early lost and holding to the exit was best, so the
    # stop is a wide safety stop (at least HOLD_STOP %).
    rules = replace(rules, target=0.0, breakeven=False,
                    stop_loss=max(float(rules.stop_loss or 0), HOLD_STOP))
    return rules, s.get("id_enabled", "1") == "1"


def todays_features(ctx: E.MarketContext, first30: dict[str, dict], today: pd.Timestamp,
                    store_dir: Path) -> pd.DataFrame:
    """9:45 features for today from live first-30-minute data + recent history."""
    hist = I.load_summaries(store_dir)
    hist = hist[hist["date"] >= today - pd.Timedelta(days=HISTORY_DAYS * 1.6)]
    rows = [{"symbol": s, "date": today, **v, "source": "live"} for s, v in first30.items()]
    summ = pd.concat([hist[hist["date"] < today], pd.DataFrame(rows)], ignore_index=True)
    try:                           # today's pre-open auction (NSE shows the current day)
        from stockpredictor.data import preopen

        live_po = preopen.fetch()
        live_po = live_po[live_po["date"] == today]
    except Exception:
        live_po = None
    feats = FI.build_for(summ, ctx, store_dir, daily=ctx.daily[ctx.daily["date"] < today],
                         live_preopen=live_po)
    return feats[feats["date"] == today]


def ctx_actions(store_dir: Path) -> pd.DataFrame:
    from stockpredictor import store

    return store.load_actions(store_dir)


def recent_strengths(model: MI.IntradayModel, store_dir: Path, ctx: E.MarketContext,
                     rules: B.IntradayRules, days: int = 60) -> pd.Series:
    hist = I.load_summaries(store_dir)
    hist = hist[hist["date"] >= hist["date"].max() - pd.Timedelta(days=days * 1.6)]
    if hist.empty:
        return pd.Series(dtype=float)
    f = FI.build_for(hist, ctx, store_dir)
    if f.empty:                    # no usable recent days: no skipping decision possible
        return pd.Series(dtype=float)
    f = f.assign(score=model.score(f))
    return f.groupby("date")["score"].apply(lambda s: B.signal_strength(s, rules)).tail(days)


CANDLE_CHECKS = ("30-minute candle closed up", "closed in the top half of its range",
                 "above VWAP", "broke out of the first 15 minutes' range",
                 "most 1-minute candles green")


def candle_points(row, side: str) -> int:
    """How many of the 9:15-9:45 candle checks agree with the trade's direction (0-5);
    for a sell each check is mirrored (closed down, bottom half, below VWAP, ...)."""
    def num(k):
        v = row.get(k) if hasattr(row, "get") else None
        return float(v) if v is not None and pd.notna(v) else None

    o, h, l, c, vw = (num(k) for k in ("open", "h30", "l30", "c30", "vwap30"))
    orb, green = num("orb15"), num("up1_share")
    up = 1 if side == "long" else -1
    checks = [
        o is not None and c is not None and up * (c - o) > 0,
        None not in (h, l, c) and h > l and up * ((c - l) / (h - l) - 0.5) > 0,
        vw is not None and c is not None and up * (c - vw) > 0,
        orb is not None and up * orb > 0,
        green is not None and up * (green - 0.5) > 0,
    ]
    return int(sum(bool(x) for x in checks))


def shortlist_by_candles(short: pd.DataFrame, side: str) -> pd.DataFrame:
    """`short`: the model's shortlist for one side, best first. Re-ordered by model rank and
    the morning candles together; adds model_rank, candle and side."""
    if short.empty:
        return short.assign(side=side, model_rank=[], candle=[])
    out = short.assign(side=side, model_rank=range(1, len(short) + 1))
    out["candle"] = [candle_points(r, side) for _, r in out.iterrows()]
    model_part = 1 - (out["model_rank"] - 1) / max(1, len(out) - 1)
    out["final"] = (1 - CANDLE_WEIGHT) * model_part + CANDLE_WEIGHT * out["candle"] / len(CANDLE_CHECKS)
    return out.sort_values(["final", "model_rank"], ascending=[False, True])


def pick_quality(side_df: pd.DataFrame, day: pd.DataFrame, side: str,
                 news_tone: dict[str, float] | None) -> tuple[pd.DataFrame, int, list[str]]:
    """Of one side's 25 candidates (best first), which are worth trading today: 3-5 of them.
    A candidate is left out when its news goes against the trade or it is moving sideways
    (its first-30-minute range is in the narrowest quarter of today's stocks); it earns
    points for news, its sector and the market moving its way, and a top-10 model rank.
    Returns the candidates re-ordered (traded first), how many to trade, and notes."""
    if side_df.empty:
        return side_df, 0, []
    sign = 1 if side == "long" else -1
    tone = news_tone or {}
    rng = pd.to_numeric(day.get("range30_atr"), errors="coerce") if "range30_atr" in day else None
    narrow = float(rng.quantile(0.25)) if rng is not None and rng.notna().sum() > 20 else None
    rows = []
    for i, (_, r) in enumerate(side_df.iterrows()):
        t = tone.get(r["symbol"], 0.0)
        r_rng = pd.to_numeric(r.get("range30_atr"), errors="coerce")
        sideways = narrow is not None and pd.notna(r_rng) and r_rng < narrow
        against = sign * t <= -0.3
        pts = int(i < 10) + int(sign * t >= 0.3)
        for col in ("sec_r30", "mkt_r30"):
            v = pd.to_numeric(r.get(col), errors="coerce")
            pts += int(pd.notna(v) and sign * v > 0)
        note = ("news against" if against else "moving sideways" if sideways else
                f"{pts} of 4 checks agree" + (f" (news {t:+.2f})" if t else ""))
        rows.append((not (against or sideways), pts, i, note))
    q = pd.DataFrame(rows, columns=["ok", "pts", "order", "note"], index=side_df.index)
    good = int((q["ok"] & (q["pts"] >= 2)).sum())
    n = min(TRADED_MAX, max(QUALITY_MIN, good))
    order = q.sort_values(["ok", "pts", "order"], ascending=[False, False, True])
    return side_df.loc[order.index], n, list(q.loc[order.index, "note"])


def run_picks(conn: sqlite3.Connection, feats_today: pd.DataFrame, model: MI.IntradayModel,
              prices: dict[str, float], today: pd.Timestamp, rules: B.IntradayRules,
              capital: float, negative_news: set[str] = frozenset(),
              strengths: pd.Series | None = None,
              costs: IntradayCosts = DEFAULT_INTRADAY_COSTS, horizon: str = HORIZON,
              candles: bool = False, at: str = "09:45",
              news_tone: dict[str, float] | None = None,
              slips: dict[str, float] | None = None) -> dict:
    """Score, pick, save predictions and open paper trades at live prices (in `horizon`'s
    own book, fresh each day)."""
    E.ensure_account(conn, capital, horizon)
    start_day(conn, capital, horizon)
    stamp = f"{today:%Y-%m-%d}"
    conn.executemany("INSERT OR REPLACE INTO intraday_open VALUES (?, ?, ?)",
                     [(stamp, r.symbol, float(r.c30)) for r in feats_today.itertuples()])
    day = feats_today.assign(score=model.score(feats_today).values)
    strength = B.signal_strength(day["score"], rules)
    # Weak day: no trades, but the candidates are still saved and judged (the models learn).
    skipped = bool(rules.skip_quantile > 0 and strengths is not None and len(strengths) >= 20
                   and strength < strengths.quantile(rules.skip_quantile))

    # 10 buy and 10 sell candidates are saved and judged; paper trades are opened for the
    # strongest n_long / n_short of them (fewer, larger positions keep costs down).
    ranked = day.sort_values("score", ascending=False)
    half = max(1, len(day) // 2)           # never more candidates a side than half the stocks
    n_buy = min(max(N_CANDIDATES, rules.n_long), half)
    n_sell = min(max(N_CANDIDATES, rules.n_short), half)
    clean = ranked[~ranked["symbol"].isin(negative_news)]
    if candles:     # 50-stock shortlist re-ranked by the 9:15-9:45 one-minute candles
        longs = shortlist_by_candles(clean.head(min(SHORTLIST, half)), "long").head(n_buy)
        shorts = shortlist_by_candles(ranked.tail(min(SHORTLIST, half)).iloc[::-1], "short")
    else:
        longs = clean.head(n_buy).assign(side="long")
        shorts = ranked.tail(n_sell).iloc[::-1].assign(side="short")
    shorts = shorts[~shorts["symbol"].isin(longs["symbol"])].head(n_sell)
    notes: dict = {}
    if news_tone is not None:      # live: 3-5 a side by how many are good (pick_quality)
        from dataclasses import replace

        longs, n_l, nl = pick_quality(longs, day, "long", news_tone)
        shorts, n_s, ns_ = pick_quality(shorts, day, "short", news_tone)
        notes = {**dict(zip(longs.index, nl)), **dict(zip(shorts.index, ns_))}
        # a book stopped for the day (kill switch: n = 0) stays stopped
        rules = replace(rules, n_long=min(n_l, rules.n_long),
                        n_short=min(n_s, rules.n_short))
    longs = longs.assign(rank=range(1, len(longs) + 1))
    shorts = shorts.assign(rank=range(1, len(shorts) + 1))
    picks = pd.concat([longs, shorts])
    pct = day["score"].rank(pct=True)
    picks["confidence"] = pct.loc[picks.index].where(picks["side"] == "long",
                                                     1 - pct.loc[picks.index])
    reasons = [why if side == "long" else
               [x for x in why if x.startswith("-")] + [x for x in why if x.startswith("+")]
               for why, side in zip(model.explain(picks), picks["side"])]
    if candles:
        reasons = [w + [f"model #{int(m)} of {SHORTLIST}, candles {int(c)}/{len(CANDLE_CHECKS)}"]
                   for w, m, c in zip(reasons, picks["model_rank"], picks["candle"])]
    if notes:
        reasons = [w + [notes[i]] if i in notes else w for w, i in zip(reasons, picks.index)]
    take = take_probs(day, feats_today, horizon) if rules.min_prob > 0 else {}
    slot = capital / max(1, rules.n_long + rules.n_short)     # no margin: capital is the limit
    budget = capital
    sl, tp = B.snap(rules.stop_loss), B.snap(rules.target)
    opened = []
    for (_, p), why in zip(picks.iterrows(), reasons):
        rank = int(p["rank"])
        entry = prices.get(p["symbol"], p["c30"])
        sign = 1 if p["side"] == "long" else -1
        stop = entry if rules.breakeven else entry * (1 - sign * sl / 100)
        target = entry * (1 + sign * tp / 100) if tp else None
        conn.execute(
            "INSERT OR REPLACE INTO predictions (horizon, date, symbol, direction, confidence, rank, "
            "entry_price, stop_loss, target, reasons, model_version) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (horizon, stamp, p["symbol"], "up" if sign > 0 else "down", float(p["confidence"]),
             rank, entry, stop, target, json.dumps(why), model.train_to))
        limit = 0 if skipped else rules.n_long if sign > 0 else rules.n_short
        # 'take this trade?' filter: skip picks unlikely to make money after costs
        prob = take.get((p["symbol"], p["side"]))
        taken = rules.min_prob <= 0 or (prob is not None and prob >= rules.min_prob)
        trap = B.is_trap(p, rules)          # results day / F&O expiry day: judged, not traded
        odd = B.odd_day(p, rules)           # unusual morning (rules.unusual)
        eligible = rank <= limit and taken and not trap and not (odd and rules.unusual == "skip")
        qty = B.position_qty(slot, entry, rules, capital, p.get("v30")) if eligible else 0
        if eligible and qty == 0 and entry <= 2 * slot:
            qty = 1                 # a pricey stock: one share, if it costs at most two slots
        if odd and rules.unusual == "half":
            qty //= 2
        qty = min(qty, int(budget // entry)) if entry > 0 else 0    # never above the capital
        if qty <= 0:
            continue
        budget -= qty * entry
        slip = (slips or {}).get(p["symbol"])    # measured half-spread, else the default
        c = costs.cost("buy" if sign > 0 else "sell", qty * entry, slip)
        conn.execute(
            "INSERT INTO paper_trades (horizon, symbol, side, qty, entry_time, entry_price, costs, "
            "status, reason, stop_loss, target, slip) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)",
            (horizon, p["symbol"], p["side"], qty, f"{stamp} {at}", entry, c, f"{at} pick", stop,
             target, slip))
        conn.execute("UPDATE paper_accounts SET cash = cash - ? WHERE horizon = ?",
                     (qty * entry + c, horizon))
        opened.append(f"{p['side'].upper():5} {p['symbol']} {qty} @ {entry:.2f}")
    conn.commit()
    return {"skipped": skipped, "strength": strength, "picks": opened}


def take_probs(day: pd.DataFrame, feats_today: pd.DataFrame, horizon: str) -> dict:
    """{(symbol, side): chance the trade makes money after costs} from the book's
    'take this trade?' model (trained on GitHub); {} if there is none."""
    from stockpredictor.models import take as K

    t = next((t for t in MI.TARGETS if t.horizon == horizon), None)
    loaded = K.load(t.model_dir) if t is not None else None
    if loaded is None:
        return {}
    c = K.candidates(day[["symbol", "date", "score"]], feats_today)
    return dict(zip(zip(c["symbol"], c["side"]), K.predict(*loaded, c)))


def exit_comparison(conn: sqlite3.Connection, closes: pd.DataFrame) -> pd.DataFrame:
    """Live, judged days only: the traded picks at 12:30 vs the same picks held to the close,
    and the close model's own picks at the close. `closes`: daily symbol/date/close."""
    q = ("SELECT date, symbol, direction, entry_price, actual_return, correct, base_rate "
         "FROM predictions WHERE horizon = ? AND correct IS NOT NULL")
    trade = pd.read_sql(q, conn, params=(HORIZON,))
    close_model = pd.read_sql(q, conn, params=(MI.CLOSE.horizon,))
    rows = []

    def add(name, df, ret, right, base):
        if df.empty:
            return
        sign = df["direction"].map({"up": 1, "down": -1})
        rows.append({"How": name, "Days": df["date"].nunique(), "Picks": len(df),
                     "Accuracy": float(right.mean()),
                     "Random": None if base is None else float(base.mean()),
                     "Avg move in our favour": float((sign * ret).mean())})

    if not trade.empty:
        add("12:30 model, exit at 12:30 (traded)", trade, trade["actual_return"],
            trade["correct"], trade["base_rate"])
        c = closes.assign(date=closes["date"].dt.strftime("%Y-%m-%d"))
        held = trade.merge(c[["symbol", "date", "close"]], on=["symbol", "date"])
        if not held.empty:
            ret = held["close"] / held["entry_price"] - 1
            right = ((ret > 0) & (held["direction"] == "up")) | ((ret < 0) & (held["direction"] == "down"))
            add("12:30 model, same picks held to the close", held, ret, right.astype(int),
                None)                        # no random baseline stored for the close here
    if not close_model.empty:
        add("Close model, exit at the close", close_model, close_model["actual_return"],
            close_model["correct"], close_model["base_rate"])
    return pd.DataFrame(rows)


def start_day(conn: sqlite3.Connection, capital: float, horizon: str = HORIZON) -> bool:
    """A new day starts with the full capital again (only when nothing is still open)."""
    if open_trades(conn, horizon):
        return False
    conn.execute("UPDATE paper_accounts SET capital = ?, cash = ? WHERE horizon = ?",
                 (capital, capital, horizon))
    conn.commit()
    return True


def daily_results(conn: sqlite3.Connection, capital: float = 100_000,
                  horizon: str = HORIZON) -> pd.DataFrame:
    """One row per trading day: paper result on a fresh `capital` and how the day's 10 buy /
    10 sell picks did (9:45 -> 12:30), next to picking stocks at random."""
    trades = pd.read_sql("SELECT substr(entry_time, 1, 10) AS date, side, pnl, status "
                         "FROM paper_trades WHERE horizon = ?", conn, params=(horizon,))
    preds = pd.read_sql("SELECT date, direction, correct, base_rate FROM predictions "
                        "WHERE horizon = ? AND correct IS NOT NULL", conn, params=(horizon,))
    days = sorted(set(trades["date"]) | set(preds["date"]))
    rows = []
    for d in days:
        t = trades[(trades["date"] == d) & (trades["status"] == "closed")]
        p = preds[preds["date"] == d]
        up, dn = p[p["direction"] == "up"], p[p["direction"] == "down"]
        pnl = float(t["pnl"].sum()) if len(t) else 0.0
        rows.append({
            "date": d, "trades": len(t), "won": int((t["pnl"] > 0).sum()), "pnl": pnl,
            "pnl_pct": pnl / capital, "end_value": capital + pnl,
            "buy_right": int(up["correct"].sum()), "buy_n": len(up),
            "sell_right": int(dn["correct"].sum()), "sell_n": len(dn),
            "accuracy": float(p["correct"].mean()) if len(p) else None,
            "random": float(p["base_rate"].mean()) if len(p) and p["base_rate"].notna().any()
            else None,
            "open": int((trades[(trades["date"] == d)]["status"] == "open").sum())})
    return pd.DataFrame(rows)


def open_trades(conn: sqlite3.Connection, horizon: str = HORIZON) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM paper_trades WHERE horizon = ? AND status = 'open'",
                        (horizon,)).fetchall()


def close_trade(conn, t, price: float, reason: str, stamp: str,
                costs: IntradayCosts = DEFAULT_INTRADAY_COSTS) -> str:
    sign = 1 if t["side"] == "long" else -1
    slip = t["slip"] if "slip" in t.keys() else None     # the spread measured at entry
    c = costs.cost("sell" if sign > 0 else "buy", t["qty"] * price, slip)
    gross = sign * (price - t["entry_price"]) * t["qty"]
    conn.execute("UPDATE paper_trades SET exit_time = ?, exit_price = ?, costs = costs + ?, pnl = ?, "
                 "status = 'closed', exit_reason = ? WHERE id = ?",
                 (stamp, price, c, gross - t["costs"] - c, reason, t["id"]))
    conn.execute("UPDATE paper_accounts SET cash = cash + ? WHERE horizon = ?",
                 (t["qty"] * t["entry_price"] + gross - c, t["horizon"]))
    return f"{t['side']} {t['symbol']} closed @ {price:.2f} ({reason}), P&L {gross - t['costs'] - c:+.0f}"


DAILY_LOSS_LIMIT = 0.015   # a book that is down 1.5% of its capital today stops for the day


def check_exits(conn, prices: dict[str, float], stamp: str,
                books: tuple[str, ...] = BOOKS) -> list[str]:
    log = []
    for t in [t for h in books for t in open_trades(conn, h)]:
        p = prices.get(t["symbol"])
        if p is None:
            continue
        long_ = t["side"] == "long"
        if (long_ and p < t["stop_loss"]) or (not long_ and p > t["stop_loss"]):
            at_entry = abs(t["stop_loss"] - t["entry_price"]) < 1e-9
            log.append(close_trade(conn, t, p, "below entry - cut" if at_entry else "stop-loss",
                                   stamp))
        elif t["target"] and ((long_ and p >= t["target"]) or (not long_ and p <= t["target"])):
            log.append(close_trade(conn, t, p, "target", stamp))
    # Daily loss limit: close everything left in a book once its day's loss reaches the limit.
    for h in books:
        v = value(conn, prices, h)
        if v["positions"] and v["capital"] and v["pnl"] <= -DAILY_LOSS_LIMIT * v["capital"]:
            for t in open_trades(conn, h):
                log.append(close_trade(conn, t, prices.get(t["symbol"], t["entry_price"]),
                                       "daily loss limit", stamp))
    conn.commit()
    return log


def square_off(conn, prices: dict[str, float], stamp: str, horizon: str = HORIZON) -> list[str]:
    label = "12:30 square-off" if horizon == HORIZON else "15:15 square-off"
    log = [close_trade(conn, t, prices.get(t["symbol"], t["entry_price"]), label, stamp)
           for t in open_trades(conn, horizon)]
    conn.commit()
    return log


def evaluate_day(conn, day: str, exit_prices: dict[str, float],
                 horizon: str = HORIZON) -> int:
    """Judge `horizon`'s picks by the move from 9:45 to its square-off (12:30 or 15:15) at
    `exit_prices`, and store the random baseline."""
    opens = dict(conn.execute("SELECT symbol, c30 FROM intraday_open WHERE date = ?", (day,)).fetchall())
    moves = {s: exit_prices[s] / c - 1 for s, c in opens.items() if s in exit_prices}
    up_share = sum(m > 0 for m in moves.values()) / len(moves) if moves else None
    n = 0
    for p in conn.execute("SELECT * FROM predictions WHERE horizon = ? AND date = ?",
                          (horizon, day)).fetchall():
        px = exit_prices.get(p["symbol"])
        if px is None:
            continue
        ret = px / p["entry_price"] - 1
        up = p["direction"] == "up"
        conn.execute("UPDATE predictions SET actual_exit = ?, actual_return = ?, correct = ?, "
                     "base_rate = ?, evaluated_at = datetime('now') WHERE id = ?",
                     (px, ret, int(ret > 0 if up else ret < 0),
                      None if up_share is None else (up_share if up else 1 - up_share), p["id"]))
        n += 1
    if horizon in BOOKS:                     # book the paper result too
        v = value(conn, exit_prices, horizon)
        conn.execute("INSERT OR REPLACE INTO paper_equity VALUES (?, ?, ?, ?, ?)",
                     (horizon, day, v["cash"], v["holdings"], v["equity"]))
    conn.commit()
    return n


def value(conn, prices: dict[str, float], horizon: str = HORIZON) -> dict:
    """Account value with open longs and shorts marked to `prices`. Each day starts fresh:
    before the day's first trade the account is back at its full capital."""
    today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
    if not conn.execute("SELECT 1 FROM paper_trades WHERE horizon = ? AND "
                        "(status = 'open' OR substr(entry_time, 1, 10) = ?) LIMIT 1",
                        (horizon, today)).fetchone():
        row = conn.execute("SELECT capital FROM paper_accounts WHERE horizon = ?",
                           (horizon,)).fetchone()
        if row is not None:
            start_day(conn, row[0], horizon)
    acct = conn.execute("SELECT capital, cash FROM paper_accounts WHERE horizon = ?",
                        (horizon,)).fetchone()
    if acct is None:
        return {"capital": 0, "cash": 0, "holdings": 0, "equity": 0, "pnl": 0, "positions": 0}
    held = 0.0
    trades = open_trades(conn, horizon)
    for t in trades:
        sign = 1 if t["side"] == "long" else -1
        p = prices.get(t["symbol"], t["entry_price"])
        held += t["qty"] * t["entry_price"] + sign * (p - t["entry_price"]) * t["qty"]
    eq = acct["cash"] + held
    return {"capital": acct["capital"], "cash": acct["cash"], "holdings": held, "equity": eq,
            "pnl": eq - acct["capital"], "positions": len(trades)}


def preview(ctx: E.MarketContext, store_dir: Path) -> tuple[pd.DataFrame, pd.Timestamp] | None:
    """The 10 buy / 10 sell picks the model would have made on the latest completed day,
    with how they actually did (9:45 -> 12:30). Trains a model first if there is none."""
    from stockpredictor import store
    from stockpredictor.models import trainer as T

    feats = T.intraday_feats(ctx, store_dir)
    if feats.empty or feats["date"].nunique() < MI.MIN_TRAIN_DAYS:
        return None
    day = feats["date"].max()
    # Honest preview: a model trained only on days before the preview day.
    model = MI.IntradayModel.train(feats[feats["date"] < day], {**MI.current_params(), "n_seeds": 1})
    if MI.model_path(MI.TRADE) is None:
        MI.IntradayModel.train(feats).save()          # first real model for live picks
    t = feats[(feats["date"] == day) & feats["symbol"].isin(store.tradable(ctx.universe))].copy()
    t["score"] = model.score(t).values
    t = t.sort_values("score", ascending=False)
    pct = t["score"].rank(pct=True)
    longs = t.head(N_CANDIDATES).assign(side="long", confidence=pct)
    shorts = t.tail(N_CANDIDATES).iloc[::-1].assign(side="short", confidence=1 - pct)
    picks = pd.concat([longs, shorts])
    why = model.explain(picks)
    picks["reasons"] = [w if side == "long" else
                        [x for x in w if x.startswith("-")] + [x for x in w if x.startswith("+")]
                        for w, side in zip(why, picks["side"])]
    sign = picks["side"].map({"long": 1, "short": -1})
    picks["move"] = sign * (picks[I.EXIT_COL] / picks["c30"] - 1)
    up_share = float((t[I.EXIT_COL] > t["c30"]).mean())      # random-pick baseline for the day
    picks["baseline"] = picks["side"].map({"long": up_share, "short": 1 - up_share})
    return picks[["symbol", "side", "confidence", "c30", I.EXIT_COL, "move", "reasons",
                  "baseline"]], day
