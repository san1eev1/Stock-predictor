import json
import subprocess
from datetime import date

import pandas as pd

from stockpredictor import db, store
from stockpredictor.data import news as N
from stockpredictor.models import trainer as T
from stockpredictor.nlp import relevance as R


def test_mac_keeps_only_recent_price_files():
    p = store._sparse_patterns(4, date(2026, 9, 25))
    assert "/daily/2023.csv" in p and "/daily/2026.csv" in p and "/daily/2022.csv" not in p
    assert "/indices/2023.csv" in p and "/news/" in p and "/universe.csv" in p


def test_feedback_branch_roundtrip(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    judged = pd.DataFrame({"symbol": ["A", "B"], "date": ["2026-09-01", "2026-09-02"],
                           "correct": [1, 0]})
    store.push_feedback(judged, remote=str(remote))
    store.push_feedback(judged.head(1), remote=str(remote))      # replaced, not appended
    out = tmp_path / "fb"
    assert store._branch_checkout(out, store.FEEDBACK_BRANCH, remote=str(remote))
    back = store.load_feedback(out)
    assert back["symbol"].tolist() == ["A"]
    log = subprocess.run(["git", "--git-dir", str(remote), "rev-list", "--count",
                          store.FEEDBACK_BRANCH], capture_output=True, text=True, check=True)
    assert log.stdout.strip() == "1"                             # branch never grows
    assert not store._branch_checkout(tmp_path / "x", "no-such-branch", remote=str(remote))


def test_training_history_merges_cloud_runs(tmp_path):
    db.init_db(tmp_path / "t.db")
    c = db.connect(tmp_path / "t.db")
    T.log_run(c, "intraday", "retrain", "2026-09-24", {"days": 400})
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps({"horizon": "longterm", "version": "2026-09-25T12:00:00",
                                "kind": "tune", "train_to": "2026-09-18",
                                "metrics": {"ic": 0.05, "adopted": True}}) + "\n")
    out = T.load_runs(c, runs)
    assert set(out["horizon"]) == {"intraday", "longterm"}
    assert json.loads(out.loc[out["horizon"] == "longterm", "metrics"].iloc[0])["ic"] == 0.05


def test_tip_headlines_are_ignored():
    tips = ["Buy Jindal Steel; target of Rs 1290: Motilal Oswal", "Stocks to watch: RVNL, Wipro",
            "Top Gainers & Losers, September 18", "Is it a stock to buy, sell or hold after Q3?",
            "NTPC Stock 12-Month Price Target Raised to INR 437"]
    news = ["Tata Power shares fall 4%: arbitration lost", "Adani Ports handles record cargo",
            "PNB Q1 profit jumps over 200%"]
    assert all(N.TIPS.search(t) for t in tips)
    assert not any(N.TIPS.search(t) for t in news)


def test_relevance_weights_news_signals(tmp_path):
    now = pd.Timestamp("2026-09-25 06:00", tz="UTC")
    news = pd.DataFrame({
        "symbol": ["A", "A", "A"], "title": ["A wins big order", "A in list of 10", "A plant fire"],
        "published": [now - pd.Timedelta(hours=h) for h in (1, 2, 3)],
        "sentiment": [0.8, -0.9, -0.9], "relevance": [2.0, 0.1, 0.5]})
    s = N.news_summary(news, now).set_index("symbol").loc["A"]
    assert s["sent_mean_7d"] > 0.4          # the relevant good news dominates the noisy bad ones
    assert s["bad_news_3d"] == 0            # bad headlines below the relevance bar don't count
    uni = pd.DataFrame({"symbol": ["A"], "name": ["A Ltd"]})
    assert (R.add_relevance(news.drop(columns="relevance"), uni, tmp_path)["relevance"] == 1).all()


def test_linear_blend_mixes_a_ridge_model(tmp_path):
    import numpy as np
    import pandas as pd

    from stockpredictor.models import engine

    rng = np.random.default_rng(1)
    n = 3000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                       "date": pd.to_datetime("2024-01-01") + pd.to_timedelta(np.arange(n) // 30, "D")})
    df["target"] = (df["a"] * 0.5 + rng.normal(size=n) * 0.5).rank(pct=True)
    m = engine.fit(df, ["a", "b"], {"objective": "regression", "verbose": -1, "num_rounds": 50,
                                   "early_stopping": False, "linear_blend": 0.4})
    assert m.linear and abs(m.linear["coef"][0]) > abs(m.linear["coef"][1])
    p = m.predict(df[["a", "b"]])
    assert np.corrcoef(p, df["a"])[0, 1] > 0.8
    m.save(tmp_path)
    assert np.allclose(engine.Ensemble.load(tmp_path).predict(df[["a", "b"]]), p)


def _paper_state_imports():
    import subprocess

    from stockpredictor import cloud, db, store
    return subprocess, cloud, db, store


def test_state_round_trip_without_private_portfolio(tmp_path, monkeypatch):
    subprocess, cloud, db, store = _paper_state_imports()
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    monkeypatch.setattr(store, "default_remote", lambda: str(bare))
    src = tmp_path / "live.db"
    db.init_db(src)
    c = db.connect(src)
    c.execute("INSERT INTO paper_accounts (horizon, capital, cash) VALUES ('intraday', 10000, 10000)")
    c.execute("INSERT INTO portfolio_trades (horizon, symbol, side, qty, price, trade_date) "
              "VALUES ('longterm', 'TCS', 'buy', 1, 2400, '2026-11-11')")
    c.commit()
    cloud.publish_state(src)
    out = tmp_path / "copy.db"
    assert cloud.fetch_state(out)
    d = db.connect(out)
    assert d.execute("SELECT capital FROM paper_accounts").fetchone()[0] == 10000
    assert d.execute("SELECT COUNT(*) FROM portfolio_trades").fetchone()[0] == 0   # never published


def test_mac_takes_over_newer_state_but_keeps_portfolio_and_todays_trading(tmp_path, monkeypatch):
    subprocess, cloud, db, store = _paper_state_imports()
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    monkeypatch.setattr(store, "default_remote", lambda: str(bare))
    gh = tmp_path / "github.db"                       # GitHub's evening state
    db.init_db(gh)
    g = db.connect(gh)
    g.execute("INSERT INTO paper_accounts (horizon, capital, cash) VALUES ('longterm', 10000, 7000)")
    g.commit()
    cloud.publish_state(gh)
    mac = tmp_path / "mac.db"
    db.init_db(mac)
    m = db.connect(mac)
    m.execute("INSERT INTO portfolio_trades (horizon, symbol, side, qty, price, trade_date) "
              "VALUES ('longterm', 'TCS', 'buy', 1, 2400, '2026-11-11')")
    # paused / resumed / a rule saved on the Mac after the upload: all survive GitHub's older copy
    g.executemany("INSERT INTO app_settings (key, value) VALUES (?, ?)",
                  [("paused_lab_news", "old"), ("id_n_long", "3"), ("lt_last_decision", "2026-11-13")])
    g.commit()
    cloud.publish_state(gh)
    m.executemany("INSERT INTO app_settings (key, value) VALUES (?, ?)",
                  [("paused_fno_options", "why"), ("resumed_lab_news", "2026-11-13"),
                   ("id_n_long", "5")])
    m.commit()
    assert cloud.pull_state(m, "2026-11-16")
    kept = dict(m.execute("SELECT key, value FROM app_settings").fetchall())
    assert kept["paused_fno_options"] == "why" and "paused_lab_news" not in kept
    assert kept["id_n_long"] == "5" and kept["lt_last_decision"] == "2026-11-13"
    assert m.execute("SELECT cash FROM paper_accounts WHERE horizon='longterm'").fetchone()[0] == 7000
    assert m.execute("SELECT COUNT(*) FROM portfolio_trades").fetchone()[0] == 1     # kept
    assert not cloud.pull_state(m, "2026-11-16")      # nothing newer
    m.execute("INSERT INTO predictions (horizon, date, symbol, direction, confidence, rank) "
              "VALUES ('intraday', '2026-11-17', 'TCS', 'up', 0.9, 1)")
    m.commit()
    cloud.publish_state(gh)
    assert not cloud.pull_state(m, "2026-11-17")      # today's trading started: never replace


def test_incomplete_piece_upload_is_never_used(tmp_path, monkeypatch):
    subprocess, cloud, db, store = _paper_state_imports()
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    monkeypatch.setattr(store, "default_remote", lambda: str(bare))
    src = tmp_path / "mac.db"
    db.init_db(src)
    c = db.connect(src)
    c.execute("INSERT INTO paper_accounts (horizon, capital, cash) VALUES ('longterm', 10000, 9000)")
    c.commit()
    assert cloud.upload_pieces(src, piece_kb=1) >= 1
    assert cloud.fetch_state(tmp_path / "ok.db")                    # complete: used
    real_git = store._git
    calls = {"n": 0}

    def flaky(*a, **k):                                             # network drops mid-upload
        if a[0] == "push":
            calls["n"] += 1
            if calls["n"] > 1:
                raise RuntimeError("network")
        return real_git(*a, **k)
    monkeypatch.setattr(store, "_git", flaky)
    monkeypatch.setattr(cloud._time, "sleep", lambda s: None)
    try:
        cloud.upload_pieces(src, piece_kb=1)
    except RuntimeError:
        pass
    monkeypatch.setattr(store, "_git", real_git)
    assert not cloud.fetch_state(tmp_path / "bad.db")               # partial: ignored


def test_state_upload_is_marked_done_only_when_it_arrived(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from stockpredictor import cloud, config
    from stockpredictor.live import monitor as MON

    path = tmp_path / "t.db"
    db.init_db(path)
    monkeypatch.setattr(config, "load_settings", lambda: SimpleNamespace(db_path=path))
    monkeypatch.setattr(threading, "Thread",
                        lambda target, daemon: SimpleNamespace(start=target))    # run at once
    conn = db.connect(path)
    mon = MON.Monitor(conn, tmp_path, None, 100_000)

    def broken(_):
        assert MON._setting(conn, "state_uploaded_day") != "2026-12-23"   # not done yet
        raise RuntimeError("network")

    monkeypatch.setattr(cloud, "upload_pieces", broken)
    mon.upload_state("2026-12-23")
    assert MON._setting(conn, "state_uploaded_day") != "2026-12-23" and not mon._uploading
    monkeypatch.setattr(cloud, "upload_pieces", lambda _: 3)
    mon.upload_state("2026-12-23")
    assert MON._setting(conn, "state_uploaded_day") == "2026-12-23"
