from datetime import date, datetime, timedelta
from unittest.mock import Mock, patch

import pytest

from stocklab.services import close_data as data
from stocklab.services.close_report import comment, parse_comment
from stocklab.services.close_strategies import Strategy, registry, simulate


def bars(n=50):
    return [
        {
            "date": str(date(2025, 1, 1) + timedelta(days=i)),
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.0,
            "volume": 1000,
            "amount": 10000,
        }
        for i in range(n)
    ]


def test_cutoff_before_and_after_close():
    for hour, target in [(14, 24), (16, 25)]:
        d = datetime(2026, 12, 25, hour, 33, tzinfo=data.TZ)
        assert data.cutoff(d).day == target


def test_drops_incomplete_session_and_rejects_conflicts():
    row = {
        "date_ms": 1798128000000,
        "open_price": 10,
        "high_price": 11,
        "low_price": 9,
        "close_price": 10,
        "volume": 100,
    }
    assert not data.candles([row], date(2026, 12, 24))
    with pytest.raises(ValueError):
        data.candles([row, dict(row, close_price=11)], date(2026, 12, 25))
    with pytest.raises(ValueError):
        data.candles([dict(row, open_price=float("inf"))], date(2026, 12, 25))


@pytest.mark.parametrize(
    "code,path",
    [("300033", "a-share/prices/historical"), ("588170", "fund/market/historical")],
)
def test_routing(code, path):
    with patch.object(data, "fetch", return_value={"item": []}) as get:
        with pytest.raises(ValueError):
            data.history(code, date(2026, 12, 25))
        assert get.call_args.args[0] == path
        assert get.call_args.args[1]["interval"] == "1d"


def test_profile():
    assert data.volume_profile(bars())["volume_pct"] == 100
    assert data.volume_profile([dict(bars()[0], volume=0)]) is None


def test_etf_indirect_news():
    def news(code, fund=False):
        if fund:
            return []
        return [{"subject": code, "title": "company", "url": "https://example.org"}]

    with (
        patch.object(data, "history", return_value=bars()),
        patch.object(data, "market", return_value={}),
        patch.object(data, "articles", side_effect=news),
        patch.object(data, "fund_profile", return_value={}),
        patch.object(
            data,
            "holdings",
            return_value=[
                {"code": "300033", "published": "2024-01-01"},
                {"code": "600519", "published": "2027-01-01"},
            ],
        ),
    ):
        d = data.evidence("588170", date(2026, 12, 25))
        assert [n["subject"] for n in d["news"]] == ["300033"]
        assert not d["financials"]


def test_protected_loader(tmp_path):
    (tmp_path / "bad.py").write_text("invalid syntax")
    (tmp_path / "good.py").write_text(
        "NAME='sample'\nPARAMS={}\ndef signal(bars, params):return 0"
    )
    with patch("stocklab.services.close_strategies.FOLDER", tmp_path):
        entries, errors = registry()
        assert list(entries) == ["good"] and len(errors) == 1


def trade_rule():
    return Strategy("test", "test", {}, lambda b, p: 1 if len(b) == 1 else -1, "1")


def test_next_open_costs_and_t_plus_one():
    result = simulate(bars(3), "300033", trade_rule(), capital=10000, slip_bp=0)
    buy, sell = result["trades"]
    assert buy["signal_date"] == "2025-01-01" and buy["date"] == "2025-01-02"
    assert sell["date"] == "2025-01-03" and buy["quantity"] == 900
    assert buy["fees"] == 5 and sell["fees"] == 9.5
    assert result["curve"][-1]["equity"] == 9985.5
    assert (
        simulate(bars(3), "588170", trade_rule(), capital=10000, slip_bp=0)["trades"][
            -1
        ]["fees"]
        == 5
    )


def test_board_limit_and_suspension():
    rows = bars(3)
    rows[1]["open"] = 11
    assert simulate(rows, "600519", trade_rule())["blocked"] == 1
    assert simulate(rows, "300033", trade_rule())["blocked"] == 0
    rows[1]["volume"] = 0
    assert not simulate(rows, "300033", trade_rule())["trades"]


@pytest.mark.parametrize("key", ["dual_ma", "breakout", "macd", "volume"])
def test_future_rows_do_not_change_prior_results(key):
    entry = registry()[0][key]
    rows = bars()
    for i, b in enumerate(rows):
        b["close"] += 0.02 * i
    before = simulate(rows[:40], "300033", entry)
    rows[42]["close"] = 1
    after = simulate(rows, "300033", entry, end=rows[39]["date"])
    assert before == after


def test_model_invalid_output_retry():
    model = Mock()
    model._call_litellm.side_effect = [
        ("invalid", "test", {}),
        ('{"summary":"s","risk":"r","outlook":"o","score":51}', "test", {}),
    ]
    assert comment(model, {}, "sample")[1] == "test"
    with pytest.raises(ValueError):
        parse_comment('{"summary":"s"}')


def test_no_model_fabrication():
    model = Mock()
    model._call_litellm.side_effect = RuntimeError("401")
    assert comment(model, {}, "sample") == (None, None)
    assert model._call_litellm.call_count == 1


def test_portfolio_common_window_and_accounting():
    from stocklab.services.close_strategies import simulate_portfolio

    rows = bars(8)
    # The stock has two warm-up bars before both sleeves start trading.
    shared_rule = Strategy(
        "test",
        "test",
        {},
        lambda b, p: 1 if b[-1]["date"] == rows[2]["date"] else -1,
        "1",
    )
    q = simulate_portfolio(
        {"300033": rows, "588170": rows[2:]}, shared_rule, capital=20000, slip_bp=0
    )
    assert q["start"] == rows[2]["date"]
    assert len(q["trades"]) == 4
    assert q["curve"][-1]["equity"] == 19975.5
    assert q["positions"] == {"300033": 0, "588170": 0}


def test_standalone_app_and_symbol_normalizer():
    from fastapi.testclient import TestClient

    from app import app
    from stocklab.client import is_etf_code, normalize_symbol

    assert normalize_symbol("002439") == "002439.SZ"
    assert normalize_symbol("688111") == "688111.SH"
    assert normalize_symbol("920001") == "920001.BJ"
    assert normalize_symbol("588170") == "588170.SH" and is_etf_code("588170")
    with pytest.raises(ValueError):
        normalize_symbol("AAPL")

    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    home = client.get("/")
    assert home.status_code == 200 and "StockLab" in home.text and "AI 工作台" not in home.text
    assert client.get("/close.js").status_code == 200
    news = client.get("/news.html")
    assert news.status_code == 200 and "/api/v1/close-lab/news/" in news.text
    assert client.get("/api/v1/close-lab/strategies").status_code == 200


def test_docker_hygiene_and_dummy_env_isolation(tmp_path, monkeypatch):
    import fnmatch
    import re

    from stocklab.config import ROOT, get_config

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore_lines = [
        ln.strip()
        for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]

    # Defense 1: Dockerfile must never use broad `COPY .` or `ADD .`, and must drop root privileges.
    for raw in dockerfile.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert not re.match(r"^(COPY|ADD)\s+(--\S+\s+)*\.\s", line), f"Unsafe broad copy in Dockerfile: {line}"
    assert "USER appuser" in dockerfile

    # Defense 2: .dockerignore must block .env variants, data/, parquet dumps, and journals.
    def is_ignored(rel_path: str) -> bool:
        for pat in dockerignore_lines:
            clean = pat.rstrip("/")
            if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(rel_path, clean) or rel_path.startswith(clean + "/"):
                return True
        return False

    for sensitive in (".env", ".env.local", ".env.production", "data/close_cache/account_journal.json", "daily_k.parquet"):
        assert is_ignored(sensitive), f"{sensitive} must be ignored by .dockerignore"

    # Defense 3: Verify dummy credentials load cleanly via runtime ENV_FILE without touching repo files.
    dummy_env = tmp_path / ".env.dummy"
    dummy_env.write_text(
        "HITHINK_FINANCE_API_KEY=dummy_hithink_verify_000000\nLLM_API_KEY=dummy_llm_verify_000000\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENV_FILE", str(dummy_env))
    monkeypatch.delenv("HITHINK_FINANCE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    cfg = get_config()
    assert cfg.hithink_finance_api_key == "dummy_hithink_verify_000000"
    assert cfg.llm_api_key == "dummy_llm_verify_000000"
