import numpy as np
import pandas as pd

from stockpredictor.data import ipo as IPO
from stockpredictor.paper import assets as A


def _px(n=400):
    d = pd.bdate_range("2020-01-01", periods=n)
    up = np.linspace(100, 200, n)
    down = np.r_[np.linspace(100, 150, n // 2), np.linspace(150, 60, n - n // 2)]
    return pd.DataFrame({"GOLDBEES": down, "SILVERBEES": up}, index=d)


def test_split_adjustment():
    s = pd.Series([3000.0, 3030.0, 30.5, 31.0], index=pd.bdate_range("2019-01-01", periods=4))
    out = A.adjust_splits(s)
    assert np.allclose(out.values, [30.0, 30.3, 30.5, 31.0])


def test_hold_buys_once_and_trend_follows_the_average():
    px = _px()
    hold = A.simulate(px, "hold", px.index[0])
    assert len(hold.trades) == 2
    unlisted = A.simulate(px.assign(SILVERBEES=np.nan), "hold", px.index[0])
    assert unlisted.units["SILVERBEES"] == 0 and unlisted.cash > A.CAPITAL / 2 - 1   # its half waits
    trend = A.simulate(px, "trend", px.index[0])
    t = trend.trades
    # Nothing before 200 days of history; the rising ETF is bought, the falling one sold.
    assert t["date"].min() > px.index[A.SMA_DAYS - 1]
    assert trend.units["SILVERBEES"] > 0 and trend.units["GOLDBEES"] == 0
    assert set(t.loc[t["asset"] == "GOLDBEES", "side"]) == {"buy", "sell"}
    assert trend.signal == {"GOLDBEES": False, "SILVERBEES": True}
    # Book value: cash plus holdings, never more than the rising ETF alone could give.
    assert 0 < trend.equity.iloc[-1] < A.CAPITAL * 2


def test_no_look_ahead():
    px = _px()
    a = A.simulate(px, "trend", px.index[0]).trades
    b = A.simulate(px.iloc[:300], "trend", px.index[0]).trades
    assert a[a["date"] <= px.index[299]].reset_index(drop=True).equals(b)


def test_days_yahoo_drops_come_from_nse_and_stay(tmp_path):
    from datetime import date

    px = pd.DataFrame({"GOLDBEES": [103.0, 101.0], "SILVERBEES": [142.0, 137.0]},
                      index=pd.to_datetime(["2026-12-17", "2026-12-23"]))
    nse = pd.DataFrame({"symbol": ["GOLDBEES", "SILVERBEES"], "close": [102.4, 140.9]})
    asked = []

    def fetch(day):
        asked.append(day)
        return nse if day == date(2026, 12, 21) else None

    f = tmp_path / "gaps.csv"
    out = A.fill_gaps(px, date(2026, 12, 23), fetch, f)
    assert out.loc["2026-12-21", "GOLDBEES"] == 102.4 and len(out) == 3
    assert date(2026, 12, 17) not in asked and date(2026, 12, 23) not in asked
    later = A.fill_gaps(px, date(2027, 2, 1), lambda d: None, f)      # long past the window
    assert later.loc["2026-12-21", "SILVERBEES"] == 140.9


def test_bse_issues_parse_and_dedupe():
    rows = [{"Scrip_Name": "Krishna Buildspace Limited", "IR_flag": "IPO", "Price_Band": "71.00 - 75.00",
             "Start_Dt": "2026-12-22T00:00:00", "End_Dt": "2026-12-24T00:00:00",
             "eXCHANGE_PLATFORM": "SME", "IssueSize": 1796800, "Face_Val": 10.0, "Scrip_cd": 5007},
            {"Scrip_Name": "Anjali Labtech Limited", "IR_flag": "IPO", "Price_Band": "512.00 - 539.00",
             "Start_Dt": "2026-12-18T00:00:00", "End_Dt": "2026-12-22T00:00:00",
             "eXCHANGE_PLATFORM": "MainBoard", "IssueSize": 15039062, "Scrip_cd": 5001},
            {"Scrip_Name": "ALLDIGI TECH LTD", "IR_flag": "OTB", "Price_Band": "1000.00"}]
    b = IPO.parse_bse_issues(rows)
    assert list(b["company"]) == ["Krishna Buildspace Limited", "Anjali Labtech Limited"]
    assert b.loc[0, "platform"] == "sme" and b.loc[1, "price_high"] == 539
    nse = pd.DataFrame({"company": ["Anjali Labtech Ltd"]})
    assert list(IPO.bse_only(b, nse)["company"]) == ["Krishna Buildspace Limited"]


def test_deal_and_pledge_parsing():
    from stockpredictor.data import deals as D

    text = ("Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,"
            "Trade Price / Wght. Avg. Price,Remarks\n21-DEC-2026,ACOL,Aditya,YASH PATEL,BUY,102000,98.08,-\n")
    d = D.parse_deals(text)
    assert d.iloc[0][["symbol", "side", "qty"]].tolist() == ["ACOL", "buy", 102000]
    assert D.parse_deals("Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,"
                         "Trade Price / Wght. Avg. Price\nNO RECORDS,,,,,,\n").empty
    p = D.parse_pledge([{"comName": "X Ltd", "percPromoterHolding": " 45.0", "percPromoterShares": "10",
                         "percTotShares": "4.5", "broadcastDt": "21-Dec-2026"}], "2026-12-22")
    assert p.iloc[0]["pledged_of_promoter_pct"] == 10
