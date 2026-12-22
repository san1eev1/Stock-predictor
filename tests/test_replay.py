import numpy as np
from datetime import datetime

import pandas as pd

from stockpredictor import db
from stockpredictor.live import background as BG
from stockpredictor.models import intraday as MI
from stockpredictor.models import trainer as T


def test_replay_rounds_learn_from_previous_round(tmp_path, monkeypatch):
    targets = tuple(MI.Target(t.horizon, t.exit_col, tmp_path / t.horizon, t.label)
                    for t in MI.TARGETS)
    monkeypatch.setattr(MI, "TARGETS", targets)
    days = pd.bdate_range("2026-01-01", periods=80)
    feats = pd.DataFrame({"symbol": "A", "date": days, "target": 0.5})
    monkeypatch.setattr(T, "intraday_feats", lambda ctx, d, target: feats)
    seen, pnl = [], iter([100, 150, 180, -50, -60, -70])

    def fake_round(f, target, rules, capital, last_days=T.REPLAY_DAYS):
        seen.append("fb_weight" in f)                       # rounds 2 and 3 get feedback
        judged = pd.DataFrame({"symbol": ["A"], "date": [days[-1]], "correct": [0]})
        return ({"period": "p", "days": 60, "avg_day_pnl": next(pnl), "win_days": 0.5,
                 "accuracy": 0.52, "random": 0.5, "ic": 0.01}, judged)

    monkeypatch.setattr(T, "replay_round", fake_round)
    db.init_db(tmp_path / "t.db")
    conn = db.connect(tmp_path / "t.db")
    out = T.replay_training("ctx", tmp_path, conn)
    assert seen == [False, True, True] * 2
    assert out[targets[0].horizon]["adopted"] and not out[targets[1].horizon]["adopted"]
    assert T.replay_file(targets[0]).exists() and not T.replay_file(targets[1]).exists()
    rows = conn.execute("SELECT horizon, round, adopted FROM replay_runs ORDER BY id").fetchall()
    assert [tuple(r) for r in rows][:3] == [(targets[0].horizon, 1, 0), (targets[0].horizon, 2, 0),
                                           (targets[0].horizon, 3, 1)]
    # the kept replay feedback is used by the live model's training
    fb = T.intraday_feedback(None, feats, targets[0].horizon)
    assert fb["fb_weight"].notna().sum() == 1


def test_replay_runs_once_a_day_after_the_close(tmp_path):
    db.init_db(tmp_path / "t.db")
    conn = db.connect(tmp_path / "t.db")
    bg = BG.BackgroundTrainer(tmp_path / "t.db", tmp_path)
    assert not bg._replay_due(conn, datetime(2026, 9, 25, 14, 0))    # market still open
    assert bg._replay_due(conn, datetime(2026, 9, 25, 15, 45))
    conn.execute("INSERT INTO app_settings (key, value) VALUES ('replay_day', '2026-09-25')")
    assert not bg._replay_due(conn, datetime(2026, 9, 25, 18, 0))    # already done today
    assert bg._replay_due(conn, datetime(2026, 9, 26, 10, 0))        # Saturday


def test_tuning_round_is_checked_by_paper_trading(tmp_path, monkeypatch):
    target = MI.Target("intraday", "px_1230", tmp_path / "m", "until 12:30")
    days = pd.bdate_range("2026-01-01", periods=MI.MIN_TRAIN_DAYS + 20)
    monkeypatch.setattr(T, "intraday_feats", lambda ctx, d, t: pd.DataFrame({"date": days}))
    monkeypatch.setattr(T, "peer_walk_forward", lambda *a: None)
    monkeypatch.setattr(T, "candidates", lambda cur, n, seed, grid: [{"a": 1}, {"a": 2}])
    monkeypatch.setattr(T, "evaluate_intraday", lambda f, p, *a, **k: {"ic": 0.01 * p["a"]})
    saved = []
    monkeypatch.setattr(T, "_save_params", lambda d, p: saved.append(p))
    monkeypatch.setattr(MI.IntradayModel, "train", lambda *a, **k: type("M", (), {"save": lambda s, d: None})())
    paper = {1: 200, 2: 100}          # the new settings (a=2) paper-trade worse

    noise = np.random.default_rng(0).normal(0, 20, 120)

    def check(f, t, params, rules=None):     # daily P&L series: the gate is a paired t-test
        v = paper[params["a"]]
        return {"period": "p", "days": 120, "avg_day_pnl": v, "win_days": 0.5,
                "accuracy": 0.55, "random": 0.5, "ic": 0.01,
                "_daily": pd.Series(v + noise, index=pd.bdate_range("2026-01-01", periods=120))}

    monkeypatch.setattr(T, "paper_check", check)
    db.init_db(tmp_path / "t.db")
    conn = db.connect(tmp_path / "t.db")
    r = T.tune_intraday("ctx", tmp_path, conn, log_all=False, target=target, check_days=10**6)
    assert not r["adopted"] and not saved and r["paper"]["avg_day_pnl"] == 200
    paper[2] = 300                    # now they paper-trade better: adopted
    r = T.tune_intraday("ctx", tmp_path, conn, log_all=False, target=target, check_days=10**6)
    assert r["adopted"] and saved == [{"a": 2}]
    rows = conn.execute("SELECT avg_day_pnl, adopted FROM tune_checks ORDER BY id").fetchall()
    assert [tuple(x) for x in rows] == [(200, 0), (300, 1)]


def test_rules_tuned_by_profit(tmp_path, monkeypatch):
    from stockpredictor.backtest import intraday as B

    target = MI.Target("intraday", "px_1230", tmp_path / "m", "until 12:30")
    days = pd.bdate_range("2026-01-01", periods=120)
    scores = pd.DataFrame({"symbol": "A", "date": days, "score": 1.0})
    monkeypatch.setattr(MI, "walk_forward", lambda f, params, last_days: scores)
    from stockpredictor.data import intraday as I
    feats = pd.DataFrame(columns=["symbol", "date", "c30", "px_1230", *I.LEVEL_COLS])

    def fake_sim(sc, summ, r, capital, exit_col, exit_minutes):
        # 2 buys, no sells, skipping weak days earns most; everything else loses costs
        pnl = 100.0 if (r.n_long, r.n_short, r.skip_quantile) == (2, 0, 0.5) else -300.0
        t = pd.DataFrame({"date": days}) if pnl > 0 else pd.DataFrame({"date": days[:5]})
        return {"days": pd.DataFrame({"date": days, "pnl": pnl}), "trades": t}

    monkeypatch.setattr(B, "simulate", fake_sim)
    rep = T.tune_rules(feats, target, B.IntradayRules(), max_n=5)
    # passed every test, but first goes into the shadow period: live rules unchanged
    assert rep["adopted"] and rep["candidate"]["n_long"] == 2 and rep["rules"]["n_long"] == 5
    cand = target.model_dir / T.CANDIDATE_FILE
    assert cand.exists()
    # 5+ new trading days later it still wins on them -> promoted to live
    import json
    c = json.loads(cand.read_text())
    c["since"] = f"{days[-7]:%Y-%m-%d}"
    cand.write_text(json.dumps(c))
    rep = T.tune_rules(feats, target, B.IntradayRules(), max_n=5)
    assert rep["shadow"]["promoted"] and rep["rules"]["n_long"] == 2
    assert rep["rules"]["skip_quantile"] == 0.5 and not cand.exists()
    # the learned rules apply, capped by the Settings maximum
    r = T.rules_for(target, B.IntradayRules(n_long=1, n_short=5))
    assert (r.n_long, r.n_short, r.skip_quantile) == (1, 0, 0.5)


def test_fresher_model_wins(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(MI, "LOCAL_MODELS_DIR", tmp_path / "mac")
    target = MI.Target("intraday", "px_1230", tmp_path / "github" / "intraday", "until 12:30")
    assert MI.model_path(target) is None
    for where, to in ((target.model_dir, "2026-09-24"), (tmp_path / "mac" / "intraday", "2026-09-25")):
        where.mkdir(parents=True)
        (where / "model.txt").write_text("x")
        (where / "meta.json").write_text(json.dumps({"train_to": to, "trained_at": to}))
    assert MI.model_path(target) == tmp_path / "mac" / "intraday"   # the Mac's is newer
    (target.model_dir / "meta.json").write_text(json.dumps({"train_to": "2026-09-26",
                                                            "trained_at": "x"}))
    assert MI.model_path(target) == target.model_dir                  # now GitHub's is


def test_github_evening_model_beats_mac_afternoon_model(tmp_path, monkeypatch):
    import json
    import os
    import time as _t

    monkeypatch.setenv("TZ", "Asia/Kolkata")
    _t.tzset()
    try:
        monkeypatch.setattr(MI, "LOCAL_MODELS_DIR", tmp_path / "mac")
        target = MI.Target("intraday", "px_1230", tmp_path / "github" / "intraday", "12:30")
        for where, at in ((target.model_dir, "2026-09-25T15:30:00"),      # 21:00 IST, UTC
                          (tmp_path / "mac" / "intraday", "2026-09-25T16:00:00")):  # IST
            where.mkdir(parents=True)
            (where / "model.txt").write_text("x")
            (where / "meta.json").write_text(json.dumps({"train_to": "2026-09-25",
                                                         "trained_at": at}))
        assert MI.model_path(target) == target.model_dir
    finally:
        os.environ.pop("TZ", None)
        _t.tzset()


def test_rules_must_also_win_on_untouched_recent_days(tmp_path, monkeypatch):
    from stockpredictor.backtest import intraday as B
    from stockpredictor.data import intraday as I

    target = MI.Target("intraday", "px_1230", tmp_path / "m", "until 12:30")
    days = pd.bdate_range("2026-01-01", periods=200)
    scores = pd.DataFrame({"symbol": "A", "date": days, "score": 1.0})
    monkeypatch.setattr(MI, "walk_forward", lambda f, params, last_days: scores)
    feats = pd.DataFrame(columns=["symbol", "date", "c30", "px_1230", *I.LEVEL_COLS])
    hold = set(days[-T.HOLDOUT_DAYS:])

    def fake_sim(sc, summ, r, capital, exit_col, exit_minutes):
        # 2 buys + skip 0.5 looks great on the tuning days but loses on the newest days
        special = (r.n_long, r.n_short, r.skip_quantile) == (2, 0, 0.5)
        pnl = [(-500.0 if d in hold else 100.0) if special else -50.0 for d in days]
        return {"days": pd.DataFrame({"date": days, "pnl": pnl}),
                "trades": pd.DataFrame({"date": days})}

    monkeypatch.setattr(B, "simulate", fake_sim)
    rep = T.tune_rules(feats, target, B.IntradayRules(), max_n=5)
    assert not rep["adopted"] and rep["holdout_days"] == T.HOLDOUT_DAYS
