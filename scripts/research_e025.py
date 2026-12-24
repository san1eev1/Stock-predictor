"""E-025 (GitHub, research.yml): can the candle book pay? Candle rules not tried in E-015 / E-016,
at cash costs (0.21%) and as stock futures (0.10%, only stocks with futures that year).

'Until close' model, walk-forward; its 25 best buys and 25 best sells each day, held 9:45 -> 15:15,
up to 3 a side. "Points" = the book's five 9:15-9:45 candle checks that agree with the trade.
  model     the model's top 3, candles ignored
  live      the current candle book: 3/4 model rank + 1/4 points
  against   candles point the other way (points <= 1): buy the dip, sell the pop
  with      candles agree (points >= 4)
  wick      rejection: the wick on the losing side is at least half the 30-minute range
  gaptrap   gapped >= 0.5% against the trade's direction, and the candle is already reversing it
  stretch   candle against the trade and the range is in the day's widest third (vs the stock's ATR)
  volume    candle against the trade on more than its usual first-30-minute volume
Each also only on strong-signal days (top 30% of the previous 60 days; rule name + "*").
P&L per calendar day per rupee of the book: unfilled slots and skipped days earn 0.
Pre-registered: the book changes only to a rule with net t >= 3 over all years, net t >= 2 over the
last 2 years, and paired t >= 2 vs "live" at the same cost (16 rules x 2 costs: t of 2 alone is luck).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIDE = 3
SHORTLIST = 25
COLS = ["open", "h30", "l30", "c30", "vwap30", "orb15", "up1_share", "gap", "range30_atr", "vol30_rel"]


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


def shortlist(m: pd.DataFrame) -> pd.DataFrame:
    """Both sides' 25 candidates per day: sign (+1 buy, -1 sell), rank (0 = best), points, ret."""
    m = m.assign(wide=m.groupby("date")["range30_atr"].rank(pct=True) > 2 / 3)
    out = []
    for sign in (1, -1):
        rank = (sign * m["score"]).groupby(m["date"]).rank(ascending=False, method="first") - 1
        g = m[rank < SHORTLIST].assign(sign=sign, rank=rank[rank < SHORTLIST])
        rng = (g["h30"] - g["l30"]).where(g["h30"] > g["l30"])
        g["points"] = ((sign * (g["c30"] - g["open"]) > 0).astype(int)
                       + (sign * ((g["c30"] - g["l30"]) / rng - 0.5) > 0)
                       + (sign * (g["c30"] - g["vwap30"]) > 0)
                       + (sign * g["orb15"] > 0) + (sign * (g["up1_share"] - 0.5) > 0))
        body_low, body_high = g[["open", "c30"]].min(axis=1), g[["open", "c30"]].max(axis=1)
        g["wick"] = ((body_low - g["l30"]) if sign > 0 else (g["h30"] - body_high)) / rng
        g["body"] = sign * (g["c30"] - g["open"])          # > 0: candle agrees with the trade
        g["pnl"] = sign * g["r"]
        out.append(g)
    return pd.concat(out)


def rules(s: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """name -> (who may be traded, order: smallest first)."""
    everyone, rank = pd.Series(True, s.index), s["rank"]
    against = s["points"] <= 1
    live = -(0.75 * (1 - rank / (SHORTLIST - 1)) + 0.25 * s["points"] / 5) + rank * 1e-9
    return {"model": (everyone, rank), "live": (everyone, live), "against": (against, rank),
            "with": (s["points"] >= 4, rank), "wick": (s["wick"] >= 0.5, rank),
            "gaptrap": ((s["sign"] * s["gap"] <= -0.005) & (s["body"] > 0), rank),
            "stretch": (against & s["wide"], rank),
            "volume": (against & (s["vol30_rel"] > 1), rank)}


def day_pnl(s: pd.DataFrame, ok: pd.Series, order: pd.Series, days, cost: float):
    """(net P&L per calendar day per rupee, gross per trade, trades per day)"""
    g = s[ok].assign(order=order[ok]).sort_values("order").groupby(["date", "sign"]).head(SIDE)
    net = (g["pnl"] - cost).groupby(g["date"]).sum() / (2 * SIDE)
    return net.reindex(days, fill_value=0.0), g["pnl"].mean(), len(g) / len(days)


def main(d: Path) -> None:
    from stockpredictor.models import intraday as MI
    from stockpredictor.models import trainer as T
    from stockpredictor.paper import engine as E

    ctx = E.MarketContext.load(d)
    feats = T.intraday_feats(ctx, d, MI.CLOSE)
    scores = MI.walk_forward(feats, params=MI.current_params(MI.CLOSE))     # before any return column
    for c in COLS:
        if c not in feats:
            print("MISSING column", c)
            feats[c] = np.nan
    m = scores[["symbol", "date", "score"]].merge(feats[["symbol", "date", "px_1515", *COLS]],
                                                  on=["symbol", "date"])
    m["r"] = m["px_1515"] / m["c30"] - 1
    m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["score", "r"])
    m = m[m["r"].abs() < 0.25].reset_index(drop=True)
    print("share of rows with each column:", m[COLS].notna().mean().round(2).to_dict(), flush=True)

    fo = {int(f.stem): set(pd.read_parquet(f, columns=["symbol"])["symbol"])
          for f in (d / "fobhav").glob("*.parquet")}
    yr = m["date"].dt.year
    has_fut = pd.Series(False, m.index)
    for y in yr.unique():                 # years before the F&O files: the earliest list we have
        has_fut |= (yr == y) & m["symbol"].isin(fo.get(int(y), fo[min(fo)]))
    print(f"F&O files {min(fo)}-{max(fo)}; futures stocks a day {has_fut.groupby(m['date']).sum().mean():.0f}")

    for name, cost, part in (("CASH 0.21%, all stocks", 0.0021, m),
                             ("FUTURES 0.10%, stocks with futures", 0.0010, m[has_fut])):
        part = part.reset_index(drop=True)
        s = shortlist(part).reset_index(drop=True)
        days = pd.DatetimeIndex(sorted(s["date"].unique()))
        last2 = days >= days.max() - pd.Timedelta(days=730)
        top = s[s["rank"] < SIDE].groupby(["date", "sign"])["score"].mean().unstack()
        strength = (top[1] - top[-1]).reindex(days)
        strong = strength > strength.shift(1).rolling(60, min_periods=40).quantile(0.7)
        R = rules(s)
        live = day_pnl(s, *R["live"], days, cost)[0]
        years = sorted(set(days.year))
        print(f"\n== {name}: {len(days)} days, {last2.sum()} in the last 2 years; net bp a day ==")
        print("rule       " + " ".join(f"{y:>6}" for y in years)
              + "     all (t)       last2y (t)    vs live all/2y  gross/trade  trades/day")
        for k, (ok, order) in R.items():
            net, gross, n = day_pnl(s, ok, order, days, cost)
            for star in ("", "*"):
                p = net.where(strong, 0.0) if star else net
                a, b, v, v2 = tstat(p), tstat(p[last2]), tstat(p - live), tstat((p - live)[last2])
                print(f"{k + star:10} " + " ".join(f"{p[days.year == y].mean() * 1e4:+6.1f}" for y in years)
                      + f"  {p.mean() * 1e4:+6.1f} ({a:+5.1f})  {p[last2].mean() * 1e4:+6.1f} ({b:+5.1f})"
                        f"  {v:+5.1f} / {v2:+5.1f}"
                      + (f"  {gross * 1e4:+8.1f}  {n:6.1f}" if not star else "")
                      + ("  <- PASS" if a >= 3 and b >= 2 and v >= 2 else ""), flush=True)


def selfcheck() -> None:
    n = 60
    m = pd.DataFrame({"symbol": [f"S{i}" for i in range(n)], "date": pd.Timestamp("2026-01-01"),
                      "score": np.arange(n, dtype=float), "open": 100.0, "h30": 102.0, "l30": 98.0,
                      "c30": 101.0, "vwap30": 100.0, "orb15": 1.0, "up1_share": 0.6, "gap": -0.01,
                      "range30_atr": 1.0, "vol30_rel": 2.0, "r": 0.01})
    s = shortlist(m).reset_index(drop=True)
    assert len(s) == 50 and set(s[s["sign"] == 1]["points"]) == {5} and set(s[s["sign"] == -1]["points"]) == {0}
    assert s.loc[(s["sign"] == 1) & (s["rank"] == 0), "symbol"].item() == "S59"
    R, days = rules(s), pd.DatetimeIndex([m["date"][0]])
    # up candles, every stock rises 1%: "with" fills only buys, "against" only sells
    assert abs(day_pnl(s, *R["with"], days, 0.0)[0].iloc[0] - 0.005) < 1e-12
    assert abs(day_pnl(s, *R["against"], days, 0.0)[0].iloc[0] + 0.005) < 1e-12
    assert set(s[R["gaptrap"][0]]["sign"]) == {1}


if __name__ == "__main__":
    selfcheck()
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "market-data"))
