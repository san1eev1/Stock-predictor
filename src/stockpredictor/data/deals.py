"""NSE bulk deals, block deals and promoter pledges, collected daily into the git store so a
history builds up (NSE's archives only publish the latest day; the history API refuses).

Research report "Improving model accuracy and labelling", item 14: bulk / block deal flags
relative to average volume, and pledge level and change, as long-term features or crash
filters. Indian evidence: most of a bulk deal's move happens before disclosure and block
purchases tend to reverse; high or rising pledges flag crash risk rather than alpha. Test
once ~1 year has been collected.

  deals/bulk.csv, deals/block.csv   date, symbol, client, side, qty, price
  deals/pledge.csv                  date, company (NSE gives names, not symbols), promoter
                                    holding %, pledged % of promoter / total shares, disclosed
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

ARCHIVE = "https://nsearchives.nseindia.com/content/equities/{}.csv"
DEAL_COLS = ["date", "symbol", "client", "side", "qty", "price"]
PLEDGE_COLS = ["date", "company", "promoter_holding_pct", "pledged_of_promoter_pct",
               "pledged_of_total_pct", "disclosed"]


def parse_deals(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip() for c in df.columns]
    if df.empty or "Symbol" not in df or str(df.iloc[0, 0]).upper().startswith("NO RECORDS"):
        return pd.DataFrame(columns=DEAL_COLS)
    price = next(c for c in df.columns if c.startswith("Trade Price"))
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], format="%d-%b-%Y", errors="coerce"),
        "symbol": df["Symbol"].astype(str).str.strip(),
        "client": df["Client Name"].astype(str).str.strip(),
        "side": df["Buy/Sell"].astype(str).str.strip().str.lower(),
        "qty": pd.to_numeric(df["Quantity Traded"], errors="coerce"),
        "price": pd.to_numeric(df[price], errors="coerce")})
    return out.dropna(subset=["date", "qty"])


def parse_pledge(rows: list[dict], day) -> pd.DataFrame:
    out = []
    for r in rows or []:
        name = (r.get("comName") or "").strip()
        if not name:
            continue
        num = lambda k: pd.to_numeric(str(r.get(k) or "").strip(), errors="coerce")  # noqa: E731
        out.append({"date": pd.Timestamp(day), "company": name,
                    "promoter_holding_pct": num("percPromoterHolding"),
                    "pledged_of_promoter_pct": num("percPromoterShares"),
                    "pledged_of_total_pct": num("percTotShares"),
                    "disclosed": (r.get("broadcastDt") or "").strip()})
    return pd.DataFrame(out, columns=PLEDGE_COLS)


def _append(path: Path, new: pd.DataFrame, key: list[str]) -> int:
    if new.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else new.iloc[:0]
    allr = pd.concat([old, new], ignore_index=True).drop_duplicates(key, keep="last")
    allr.sort_values(key).to_csv(path, index=False, date_format="%Y-%m-%d")
    return len(allr) - len(old)


def update(store_dir: Path) -> dict:
    out = {}
    for kind in ("bulk", "block"):
        try:
            r = requests.get(ARCHIVE.format(kind), timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            out[kind] = _append(Path(store_dir) / "deals" / f"{kind}.csv", parse_deals(r.text),
                                ["date", "symbol", "client", "side", "qty"])
        except Exception as exc:  # noqa: BLE001
            out[kind] = f"failed: {exc}"
    try:
        from stockpredictor.data import ipo as IPO

        js = IPO._get(IPO.session(), "corporate-pledgedata?index=equities")
        rows = js.get("data", []) if isinstance(js, dict) else js
        out["pledge"] = _append(Path(store_dir) / "deals" / "pledge.csv",
                                parse_pledge(rows, pd.Timestamp.today().normalize()),
                                ["date", "company"])
    except Exception as exc:  # noqa: BLE001
        out["pledge"] = f"failed: {exc}"
    return out
