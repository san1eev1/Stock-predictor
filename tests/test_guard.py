from stockpredictor import db
from stockpredictor.paper import guard


def _trade(conn, book, day, pnl):
    conn.execute("INSERT INTO paper_trades (horizon, symbol, side, qty, entry_time, entry_price, "
                 "costs, status, pnl) VALUES (?, 'X', 'long', 1, ?, 100, 1, 'closed', ?)",
                 (book, f"{day} 09:46", pnl))


def test_kill_rule_pauses_a_losing_experiment_only(tmp_path):
    db.init_db(tmp_path / "t.db")
    conn = db.connect(tmp_path / "t.db")
    for i in range(10):
        day = f"2026-12-{i + 1:02d}"
        _trade(conn, "lab_news", day, -200 - 10 * (i % 3))      # steady losses
        _trade(conn, "intraday_close", day, -200 - 10 * (i % 3))   # main book: never paused
        _trade(conn, "lab_fade", day, (-1) ** i * 300)             # noise
    why = guard.paused(conn, "lab_news")
    assert why and "lost Rs" in why
    assert guard.paused(conn, "intraday_close") is None
    assert guard.paused(conn, "lab_fade") is None
    assert "lab_news" in guard.all_paused(conn)
    from datetime import date

    guard.resume(conn, "lab_news", date(2026, 12, 20))
    assert "lab_news" not in guard.all_paused(conn)
    assert guard.paused(conn, "lab_news") is None          # fresh record after resuming
