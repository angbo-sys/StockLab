from datetime import date, datetime, timedelta
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from stocklab.client import DataFetchError
from stocklab.services import close_market as cm
from stocklab.services import close_sentiment as cs

TZ = ZoneInfo("Asia/Shanghai")


def ms(d):
    return int(datetime(d.year, d.month, d.day, tzinfo=TZ).timestamp() * 1000)


def dump(path, days=14):
    """A: three boards then +3%; B: touches 20% and closes +15%; C: limit-down; fund excluded."""
    rows = []
    sessions = [date(2026, 1, 5) + timedelta(days=i) for i in range(days)]
    for code in ["600001.SH", "300001.SZ", "000002.SZ", "510300.SH"]:
        c = 10.0
        for i, d in enumerate(sessions):
            pc = c
            o = h = low = c = pc
            if code == "600001.SH" and i in (7, 8, 9):
                c = round(pc * 1.1, 2)
                o, h, low = pc * 1.02, c, pc
            elif code == "300001.SZ" and i == 8:
                c, o, h, low = round(pc * 1.15, 2), pc, round(pc * 1.2, 2), pc
            elif code == "000002.SZ" and i == 10:
                c, o, h, low = round(pc * 0.9, 2), pc, pc, round(pc * 0.9, 2)
            elif code == "600001.SH" and i == 10:
                o = c = round(pc * 1.03, 2)
                h, low = c, pc
            rows.append(dict(thscode=code, date_ms=ms(d), open_price=o, high_price=max(h, o, c),
                             low_price=min(low, o, c), close_price=c, volume=1000, turnover=1e5))
    pd.DataFrame(rows).to_parquet(path)
    return sessions


def test_indicators_from_dump(tmp_path):
    path = tmp_path / "k.parquet"
    dump(path)
    f = cm.indicators(path).set_index("date")
    assert f["n"].max() == 3  # fund code excluded
    assert f.loc[date(2026, 1, 13), "zb"] == 1
    assert f.loc[date(2026, 1, 14), "max_board"] == 3
    assert f.loc[date(2026, 1, 13), "p1n"] == 1 and f.loc[date(2026, 1, 13), "p1h"] == 1
    assert f.loc[date(2026, 1, 15), "dt"] == 1
    day = f.loc[date(2026, 1, 15)]
    assert day["fb_close"] == pytest.approx(3, abs=0.1)
    assert day["lb_fail"] == pytest.approx(3, abs=0.1)  # C5: yesterday's 3-board failed today
    assert day["core_ret"] == pytest.approx(3, abs=0.1)
    assert f.loc[date(2026, 1, 13), "big_up"] == 2  # 20cm stock needs +10%, main board +5%


def test_events_patterns_and_exits(tmp_path):
    path = tmp_path / "k.parquet"
    dump(path)
    ev = cm.events(path).set_index(["date", "thscode"])
    first = ev.loc[(date(2026, 1, 12), "600001.SH")]
    assert first["family"] == "P1" and first["tradable"] and first["filled"]
    assert ev.loc[(date(2026, 1, 13), "600001.SH"), "family"] == "P2"
    assert ev.loc[(date(2026, 1, 13), "300001.SZ"), "family"] == "P5"
    assert {"x1", "x2", "x3", "locked"} <= set(ev.columns)
    base = cm.baseline(path)
    assert {"x1", "x2", "x3", "events"} <= set(base.columns) and len(base)


def test_pct_rank_ignores_future_values():
    values = [1.0] * 70 + [5.0, 0.0]
    out = cs.pct_rank(values)
    assert np.isnan(out[10])
    assert out[70] == 100
    assert out[71] == 0


def frame(rows):
    base = {"max_board": 3, "b4_5": 3, "dF3": 0, "pct_break_rate": 50, "pct_promo1": 50, "core_ret": 1}
    return pd.DataFrame([dict(base, date=date(2026, 1, 1) + timedelta(days=i), **r) for i, r in enumerate(rows)])


def test_classify_spec_rules():
    out = cs.classify(frame([
        {"heat": 50, "feedback": 50, "loss": 50},
        {"heat": 40, "feedback": 30, "loss": 75, "dF3": -10, "max_board": 2, "b4_5": 4},
        {"heat": 8, "feedback": 20, "loss": 95},
        {"heat": 30, "feedback": 45, "loss": 45},
        {"heat": np.nan, "feedback": 45, "loss": 50},
    ]))
    assert list(out["state"]) == ["混沌/试错", "退潮", "冰点候选", "修复", "样本不足"]


def test_classify_main_rise_climax_and_theme_start():
    rows = frame([
        {"heat": 60, "feedback": 65, "loss": 30},
        {"heat": 70, "feedback": 70, "loss": 30},
        {"heat": 75, "feedback": 72, "loss": 35},
        {"heat": 92, "feedback": 55, "loss": 35, "dF3": -5},
        {"heat": 60, "feedback": 62, "loss": 50, "pct_promo1": 70},
    ])
    out = cs.classify(rows, {rows["date"].iloc[4]: "机器人"})
    assert out.iloc[2]["state"] == "主升/扩散"
    assert out.iloc[3]["state"] == "高潮/分化"  # spec order: 主升 is tested before 高潮
    assert out.iloc[4]["state"] == "启动/确认"
    assert cs.classify(rows).iloc[4]["state"] == "混沌/试错"  # needs the theme condition


def zt_pool():
    return {
        "300001": {"name": "甲", "continue_day_cnt": 1, "limit_up_time": "09:40", "limit_up_reason": "机器人+减速器"},
        "300002": {"name": "乙", "continue_day_cnt": 3, "limit_up_time": "10:10", "limit_up_reason": "机器人"},
        "300003": {"name": "丙", "continue_day_cnt": 1, "limit_up_time": "09:31", "limit_up_reason": "机器人"},
        "300004": {"name": "丁", "continue_day_cnt": 1, "limit_up_time": "13:00", "limit_up_reason": "机器人"},
    }


def sets():
    return {"zt": {"300001": 1, "300002": 3, "300003": 1, "300004": 1}, "zb": {"000009"}, "dt": set(),
            "yizi": set(), "moves": {"600009": -2.0}}


def test_themes_ladder_and_persistence():
    top = cs.themes(zt_pool(), sets())
    assert top[0]["name"] == "机器人" and top[0]["count"] == 4 and top[0]["ladder"] == 2
    archive = {date(2026, 1, d): {"themes": [{"name": "机器人", "count": 3}]} for d in (1, 2, 3)}
    hist, jaccard = cs.theme_history(archive, date(2026, 1, 4), top)
    assert top[0]["persistence"] == 3 and jaccard == pytest.approx(0.5)
    assert cs.confirmed_theme(hist, top) == "机器人"


def test_candidates_gated_by_state():
    top = cs.themes(zt_pool(), sets())
    zb = {"000009": {"name": "戊", "price_change_ratio_pct": 6.2, "open_times": 2, "turnover": 9e8}}
    prev = {"pool": {"600009": {"name": "己", "board": 2, "reason": "机器人"}}}
    items = cs.candidates("启动/确认", top, sets(), zt_pool(), zb, prev, [], {})
    by = {(i["code"], i["pattern"]): i for i in items}
    assert by[("300003", "P1")]["allowed"] and by[("300002", "P2")]["allowed"]
    assert ("300004", "P1") not in by  # sealed after 10:30
    assert by[("000009", "P5")]["allowed"]
    assert not by[("600009", "P3")]["allowed"]  # P3 not studied in 启动/确认
    blocked = cs.candidates("退潮", top, sets(), zt_pool(), zb, prev, [], {})
    assert blocked and not any(i["allowed"] for i in blocked)
    assert all(i["证伪"] and i["执行约束"] for i in blocked)


def test_review_outcomes():
    prev = {"candidates": [{"code": c, "pattern": "P1", "allowed": True} for c in ("1", "2", "3", "4", "5")]}
    today = {"zt": {"1": 2}, "zb": {"2"}, "dt": {"3"}, "moves": {"4": -1.234}}
    assert [r["result"] for r in cs.review(prev, today)] == ["涨停", "炸板", "跌停", "收盘 -1.23%", "无收盘数据"]


def test_live_row_from_pools_and_snapshot():
    day = date(2026, 12, 25)
    pools = {
        "zt": {"300001": {"ticker": "300001", "continue_day_cnt": 2}, "300009": {"ticker": "300009"}},
        "dt": {"000003": {"ticker": "000003"}},
        "zb": {"000004": {"ticker": "000004", "price_change_ratio_pct": 6}},
    }
    q = lambda o, c: {"open": o, "high": max(o, c), "low": min(o, c), "close": c, "prev": 10,
                      "ret": (c / 10 - 1) * 100, "amount": 1e8}
    quotes = {f"{i:06d}": q(10, 10.5) for i in range(1200)}
    quotes.update({"000003": q(10, 9), "300001": q(10.2, 12), "000005": q(10.5, 10.4)})
    prev = {"zt": {"300001": 1, "000003": 1, "000005": 2}, "zb": {"000004"}, "dt": set()}
    with patch.object(cs, "pool", side_effect=lambda k, d, r=False: pools[k]), \
            patch.object(cs, "snapshot", return_value=quotes):
        row, today, zt, zb = cs.live_row(day, prev)
    assert row["zt"] == 2 and row["max_board"] == 2 and row["p1n"] == 2 and row["p1h"] == 1
    assert row["prev_zt_dt"] == 1 and row["fb_close"] == pytest.approx(4.0)
    assert row["lb_fail"] == pytest.approx(4.0) and row["core_ret"] == pytest.approx(4.0)
    assert today["zt"]["300009"] == 1 and "300001" in zt


def test_ready_requires_post_close_stamp():
    day = date(2026, 12, 25)
    now = datetime(2026, 12, 25, 16, tzinfo=TZ)
    assert not cs.ready(day, int(datetime(2026, 12, 25, 14, 59, tzinfo=TZ).timestamp() * 1000), now)
    assert cs.ready(day, int(datetime(2026, 12, 25, 15, 1, tzinfo=TZ).timestamp() * 1000), now)
    assert cs.ready(date(2026, 12, 24), None, now)


def test_evaluate_gate_and_report(tmp_path):
    path = tmp_path / "k.parquet"
    dump(path)
    f = cs.classify(cs.score(cm.indicators(path)))
    ev = pd.DataFrame([{"date": d, "thscode": "x", "family": "P3", "tradable": True, "filled": True,
                        "x1": 0.01 * (i % 3 - 1), "x2": 0.0, "x3": 0.0} for i, d in enumerate(f["date"])])
    table = cs.evaluate(f, ev)
    assert {"全部"} <= set(table["group"])
    assert set(table["exit"]) == {"x1", "x2", "x3"}
    assert "状态门控" in cs.report(f, table)


def offline(*_args, **_kwargs):
    raise DataFetchError("offline")


def test_analyze_end_to_end_with_dump(tmp_path):
    path = tmp_path / "k.parquet"
    sessions = dump(path, days=14)
    day, prev = sessions[10], sessions[9]  # stock A breaks after three boards
    pools = {"zt": {}, "dt": {}, "zb": {}}
    with patch.object(cm, "DAILY", path), patch.object(cm, "INDICATORS", tmp_path / "i.parquet"), \
            patch.object(cs, "ARCHIVE", tmp_path / "arch"), \
            patch.object(cs, "previous_day", return_value=prev), \
            patch.object(cs, "cutoff", return_value=day), \
            patch.object(cs, "index_frame", offline), \
            patch.object(cs, "pool", side_effect=lambda k, d, r=False: pools[k]), \
            patch.object(cs, "snapshot", return_value=None):
        record = cs.analyze(day)
        again = cs.analyze(day)
    assert record["source"] == "dump" and record["state"] == "样本不足"
    assert not any("昨日集合" in m for m in record["missing"])  # yesterday came from the dump
    assert record["nodes"][0]["id"] == "N5"
    assert (tmp_path / "arch" / f"{day}.json").exists()
    assert again["generated_at"] == record["generated_at"]
    assert record["self_check"] and "短线情绪" in cs.text(record)


def test_sentiment_endpoint_rejects_future_day():
    from fastapi import HTTPException

    from stocklab.api import router as close_lab

    with patch.object(close_lab, "cutoff", return_value=date(2026, 12, 24)):
        with pytest.raises(HTTPException) as err:
            close_lab.sentiment(date(2026, 12, 25))
    assert err.value.status_code == 422


def test_ai_and_agent_theme_clustering(tmp_path):
    from unittest.mock import Mock

    from stocklab.services import close_plans as cp

    pool = {
        "300001": {"name": "甲", "continue_day_cnt": 2, "limit_up_time": "09:33", "limit_up_reason": "AI安全"},
        "600001": {"name": "乙", "continue_day_cnt": 1, "limit_up_time": "09:40", "limit_up_reason": "抗量子密码"},
        "000002": {"name": "丙", "continue_day_cnt": 1, "limit_up_time": "10:00", "limit_up_reason": "网络安全+虚假标签"},
    }
    s = {"zt": {"300001": 2, "600001": 1, "000002": 1}, "yizi": set()}
    raw = cs.themes(pool, s)
    llm = Mock()
    llm.is_available.return_value = True
    llm._call_litellm.return_value = (
        '{"clusters":[{"theme":"量子与信息安全","tags":["AI安全","抗量子密码","网络安全","不存在的幻觉标签"],"logic":"安全主线归并"}]}',
        "mock/llm",
        {},
    )
    merged, meta = cp.cluster_themes(pool, s, raw, use_ai=True, analyzer=llm)
    assert meta == {"mode": "ai", "model": "mock/llm"}
    top = next(t for t in merged if t["name"] == "量子与信息安全")
    assert top["count"] == 3 and "不存在的幻觉标签" not in top["raw_tags"]

    # Agent offline write-back onto an archived day
    day = date(2026, 12, 25)
    with patch.object(cs, "ARCHIVE", tmp_path):
        cs.write_json(
            tmp_path / f"{day}.json",
            {
                "version": cs.VERSION,
                "date": str(day),
                "state": "启动/确认",
                "themes": [],
                "candidates": [],
                "pool": {
                    k: {"name": v["name"], "board": s["zt"][k], "reason": v["limit_up_reason"], "time": v["limit_up_time"]}
                    for k, v in pool.items()
                },
            },
        )
        updated = cs.apply_agent_themes(
            day,
            [{"theme": "信息安全主线", "tags": ["AI安全", "抗量子密码", "网络安全"], "logic": "Agent归并"}],
            actor="antigravity-agent",
        )
    assert updated["theme_meta"]["model"] == "antigravity-agent"
    assert updated["themes"][0]["name"] == "信息安全主线" and updated["themes"][0]["count"] == 3
    assert any(c["pattern"] == "P1" and c["plan"]["entry"]["max_pos_pct"] > 0 for c in updated["candidates"])


def test_auction_verification_verdicts():
    from stocklab.services import close_plans as cp

    cands = [
        {"code": "600001", "name": "一字股", "pattern": "P1", "theme": "机器人", "allowed": True},
        {"code": "600002", "name": "超预期股", "pattern": "P1", "theme": "机器人", "allowed": True},
        {"code": "600003", "name": "高开禁追股", "pattern": "P1", "theme": "机器人", "allowed": True},
        {"code": "600004", "name": "证伪股", "pattern": "P1", "theme": "机器人", "allowed": True},
    ]
    quotes = {
        "600001": {"price": 11.0, "pct": 9.95, "yday_ratio_pct": 12.0, "vol_ratio": 3.0},
        "600002": {"price": 10.35, "pct": 3.5, "yday_ratio_pct": 10.5, "vol_ratio": 2.5},
        "600003": {"price": 10.75, "pct": 7.5, "yday_ratio_pct": 15.0, "vol_ratio": 4.0},
        "600004": {"price": 9.6, "pct": -4.0, "yday_ratio_pct": 3.0, "vol_ratio": 0.8},
    }
    verdicts = [cp.evaluate_candidate_auction(c, quotes, {"机器人": 1.0}, 0.5)["verdict"] for c in cands]
    assert verdicts == ["一字/排板受限", "超预期", "高开过猛禁追", "证伪/取消"]


def test_holdings_t0_vs_t1_and_fee_breakeven(tmp_path):
    from stocklab.services import close_plans as cp

    bars = [
        {"date": "2026-12-23", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
        {"date": "2026-12-24", "open": 10.0, "high": 10.3, "low": 9.8, "close": 10.0},
        {"date": "2026-12-25", "open": 9.5, "high": 9.6, "low": 9.3, "close": 9.4},
    ]
    with patch.object(cp, "cutoff", return_value=date(2026, 12, 25)), \
            patch.object(cp, "_bars_for_holding", return_value=bars), \
            patch.object(cp, "_fetch_live_auction", return_value=None):
        res = cp.diagnose_holdings(
            [
                {"code": "600001", "buy_date": date(2026, 12, 24), "buy_price": 10.0, "shares": 500, "pattern": "P1"},
                {"code": "600002", "buy_date": date(2026, 12, 25), "buy_price": 9.5, "shares": 500, "pattern": "P1"},
            ],
            sentiment_state="退潮",
        )
    t1, t0 = res["items"]
    assert "T+1 可卖" in t1["t1_status"] and t1["verdict"] == "触发硬止损"
    # 500 shares * 10 RMB = 5000 RMB -> min 5 RMB per side = 10 RMB = 0.20%, plus 0.15% stamp+slip = 0.35% -> 10.035
    assert t1["breakeven_price"] >= 10.03
    assert "T+0 锁仓期" in t0["t1_status"] and "不可卖" in t0["t1_status"]


def test_strategy_t1_stops_and_rush_adverse_selection():
    from stocklab.services.close_strategies import Strategy, simulate

    always_hold = Strategy("hold", "一直持有", {"n": 1}, lambda b, p: 1, "v1")
    # Day 0 signal -> Day 1 buy at 10.0 (intraday drops to 9.2, MUST NOT stop out on T+0!) -> Day 2 T+1 stops out!
    rows = [
        {"date": "2026-01-05", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000, "amount": 10000},
        {"date": "2026-01-06", "open": 10.0, "high": 10.1, "low": 9.2, "close": 9.8, "volume": 1000, "amount": 9800},
        {"date": "2026-01-07", "open": 9.7, "high": 9.75, "low": 9.3, "close": 9.4, "volume": 1000, "amount": 9400},
        {"date": "2026-01-08", "open": 9.4, "high": 9.5, "low": 9.3, "close": 9.4, "volume": 1000, "amount": 9400},
    ]
    out = simulate(rows, "600001", always_hold, slip_bp=0, stop_loss_pct=5.0)
    assert out["trades"][0]["date"] == "2026-01-06" and out["trades"][0]["side"] == "买入"
    assert out["trades"][1]["date"] == "2026-01-07" and out["trades"][1]["reason"] == "T+1硬止损"

    # Weak T+1 open exit
    weak = simulate(rows, "600001", always_hold, slip_bp=0, weak_open_pct=-1.0)
    assert weak["trades"][1]["date"] == "2026-01-07" and weak["trades"][1]["reason"] == "T+1竞价不及预期"

    # Instant near-limit seal blocked when rush_slip_bp > 0, while broken board still fills
    seal_rows = [
        rows[0],
        {"date": "2026-01-06", "open": 10.9, "high": 11.0, "low": 10.9, "close": 11.0, "volume": 1000, "amount": 11000},
        rows[3],
    ]
    assert simulate(seal_rows, "600001", always_hold, rush_slip_bp=15)["blocked"] == 1
    broken_rows = [
        rows[0],
        {"date": "2026-01-06", "open": 10.9, "high": 11.0, "low": 9.8, "close": 9.9, "volume": 1000, "amount": 10500},
        rows[3],
    ]
    filled = simulate(broken_rows, "600001", always_hold, rush_slip_bp=15)
    assert filled["blocked"] == 0 and filled["trades"][0]["price"] > 10.9


def test_ex_rights_adjustment_prevents_fake_limit_down(tmp_path):
    # 10-for-10 bonus split (per_share_bonus=1.0) on session 8: raw price halves from 20 -> 10 (0% true return!)
    k_path = tmp_path / "k.parquet"
    f_path = tmp_path / "f.parquet"
    sessions = [date(2026, 1, 5) + timedelta(days=i) for i in range(10)]
    rows = []
    for i, d in enumerate(sessions):
        px = 20.0 if i < 8 else 10.0
        rows.append(dict(thscode="600001.SH", date_ms=ms(d), open_price=px, high_price=px, low_price=px,
                         close_price=px, volume=1000, turnover=20000))
    pd.DataFrame(rows).to_parquet(k_path)
    pd.DataFrame([{
        "thscode": "600001.SH", "ticker": "600001", "ex_date_ms": ms(sessions[8]),
        "dividend_per_share": 0.0, "per_share_bonus": 1.0, "allotment_ratio": 0.0, "allotment_price": 0.0,
    }]).to_parquet(f_path)

    con = cm._connect()
    df = con.execute(f"SELECT d, ret, dt FROM ({cm._stock_sql(k_path, factors=f_path)}) ORDER BY d").df()
    split_row = df[pd.to_datetime(df["d"]).dt.date == sessions[8]].iloc[0]
    assert split_row["ret"] == pytest.approx(0.0, abs=1e-6) and not bool(split_row["dt"])

    raw_bars = [{"date": str(d), "open": 20.0 if i < 8 else 10.0, "high": 20.0 if i < 8 else 10.0,
                 "low": 20.0 if i < 8 else 10.0, "close": 20.0 if i < 8 else 10.0} for i, d in enumerate(sessions)]
    qfq = cm.adjust_bars("600001", raw_bars, factors_source=f_path)
    assert qfq[0]["close"] == pytest.approx(10.0) and qfq[-1]["close"] == pytest.approx(10.0)


def test_v2_veto_dragon_tiger_and_capacity_cores():
    from stocklab.services import close_plans as cp

    cands = [
        {"code": "600001", "name": "合力股", "pattern": "P1", "allowed": True, "status": "允许观察",
         "plan": cp.build_plan("600001", "P1", "启动/确认", True)},
        {"code": "600002", "name": "拉萨股", "pattern": "P1", "allowed": True, "status": "允许观察",
         "plan": cp.build_plan("600002", "P1", "启动/确认", True)},
        {"code": "600003", "name": "雷股", "pattern": "P2", "allowed": True, "status": "允许观察",
         "plan": cp.build_plan("600003", "P2", "启动/确认", True)},
    ]
    today_rows = pd.DataFrame([
        {"code": "600001", "zt": True, "amt": 5e8, "ac": 12.0, "ma20": 10.0, "ret": 10.0, "band": 0.1, "ret10": 25.0, "ret30": 40.0},
        {"code": "600002", "zt": True, "amt": 5e8, "ac": 12.0, "ma20": 10.0, "ret": 10.0, "band": 0.1, "ret10": 30.0, "ret30": 40.0},
        {"code": "600003", "zt": True, "amt": 5e8, "ac": 15.0, "ma20": 10.0, "ret": 10.0, "band": 0.1, "ret10": 102.0, "ret30": 120.0},
        {"code": "600099", "zt": False, "amt": 4.5e9, "ac": 30.0, "ma20": 26.0, "ret": 6.8, "band": 0.1, "ret10": 18.0, "ret30": 30.0},
    ])
    dt_mock = {
        "600001": {"range_days": 1, "net_yi": 1.2, "net_rate_pct": 8.0, "buy_value": 2e8,
                   "org_net_wan": 4000, "org_buy_num": 2, "org_sell_num": 0, "hm_net_wan": 5000,
                   "hot_rank": 3, "desks": ["章盟主(+5000万)"], "dominant_desk": False},
        "600002": {"range_days": 1, "net_yi": -0.3, "net_rate_pct": -3.0, "buy_value": 1e8,
                   "org_net_wan": 0, "org_buy_num": 0, "org_sell_num": 0, "hm_net_wan": 0,
                   "hot_rank": 5, "desks": [], "dominant_desk": False},
    }
    with patch.object(cp, "cutoff", return_value=date(2026, 12, 25)), \
            patch.object(cp, "_dragon_tiger_map", return_value=dt_mock), \
            patch.object(cp, "_monitor_map", return_value={}), \
            patch.object(cp, "_anomaly_stock_map", return_value={}), \
            patch.object(cp, "_lhasa_count", side_effect=lambda c, d: 4 if c == "600002" else 0), \
            patch.object(cp, "fetch", offline):
        radar = cp.enrich_v2(date(2026, 12, 25), cands, today_rows, hs300_ret10=2.0, hs300_ret30=5.0)

    assert "机构+游资合力" in cands[0]["seat_tag"] and cands[0]["allowed"]
    assert "拉萨散户接盘警示" in cands[1]["seat_tag"]
    assert cands[1]["plan"]["entry"]["max_pos_pct"] < cands[0]["plan"]["entry"]["max_pos_pct"]
    assert cands[2]["veto"] and not cands[2]["allowed"] and cands[2]["plan"]["entry"]["max_pos_pct"] == 0.0
    assert radar["capacity_cores"][0]["code"] == "600099"


def test_0945_opening_followthrough_bull_trap_vs_vwap():
    from stocklab.services import close_plans as cp

    rec = {
        "date": "2026-12-24",
        "pool": {},
        "auction_review": {"items": [{"code": "600001", "verdict": "超预期"}, {"code": "600002", "verdict": "超预期"}]},
        "candidates": [
            {"code": "600001", "name": "真强股", "pattern": "P1", "allowed": True},
            {"code": "600002", "name": "诱多股", "pattern": "P1", "allowed": True},
        ],
    }
    snap = {
        "600001": {"open": 10.3, "last": 10.55, "vwap": 10.42, "open_pct": 3.0, "now_pct": 5.5, "from_open_pct": 2.43, "above_vwap": True, "yizi": False},
        "600002": {"open": 10.4, "last": 9.90, "vwap": 10.15, "open_pct": 4.0, "now_pct": -1.0, "from_open_pct": -4.81, "above_vwap": False, "yizi": False},
    }
    with patch.object(cp, "get_next_trading_date", return_value=date(2026, 12, 25)), \
            patch.object(cp, "_fetch_live_intraday", return_value=snap):
        out = cp.check_opening(rec)
    assert out["confirmed_count"] == 1 and out["trap_count"] == 1
    assert out["items"][0]["verdict"] == "站稳均线承接有效"
    assert out["items"][1]["verdict"] == "高开跳水证伪（诱多）"


def test_midnight_announcement_veto_and_safe_negation():
    from stocklab.services import close_plans as cp

    rec = {
        "date": "2026-12-24",
        "candidates": [
            {"code": "600001", "name": "减持股", "pattern": "P1", "allowed": True, "status": "允许观察",
             "plan": cp.build_plan("600001", "P1", "启动/确认", True), "risk_flags": []},
            {"code": "600002", "name": "承诺不减持股", "pattern": "P1", "allowed": True, "status": "允许观察",
             "plan": cp.build_plan("600002", "P1", "启动/确认", True), "risk_flags": []},
            {"code": "000888", "name": "峨眉山A", "pattern": "P1", "allowed": True, "status": "允许观察",
             "plan": cp.build_plan("000888", "P1", "启动/确认", True), "risk_flags": []},
        ],
    }
    night_ts = int(datetime(2026, 12, 24, 20, 30, tzinfo=TZ).timestamp() * 1000)

    def fake_news(_path, params, *_a, **_kw):
        if params["thscode"] == "600001.SH":
            return {"items": [{"publish_time_ms": night_ts, "title": "关于控股股东拟大额减持股份的预披露公告", "summary": ""}]}
        if params["thscode"] == "000888.SZ":
            return {"items": [{"publish_time_ms": night_ts, "title": "000153，遭证监会立案！一周机构龙虎榜抢筹股出炉", "summary": "峨眉山A获机构净买入"}]}
        return {"items": [{"publish_time_ms": night_ts, "title": "关于控股股东承诺未来12个月不减持公司股份的公告", "summary": ""}]}

    with patch.object(cp, "get_next_trading_date", return_value=date(2026, 12, 25)), \
            patch.object(cp, "fetch", side_effect=fake_news):
        out = cp.check_night_announcements(rec, refresh=True)

    assert out["vetoed_count"] == 1 and out["hits"][0]["code"] == "600001"
    assert rec["candidates"][0]["veto"] and not rec["candidates"][0]["allowed"]
    assert rec["candidates"][0]["plan"]["entry"]["max_pos_pct"] == 0.0
    assert not rec["candidates"][1]["veto"] and rec["candidates"][1]["allowed"]
    assert not rec["candidates"][2]["veto"] and rec["candidates"][2]["allowed"]


def test_overnight_macro_alert_and_partial_take_profit_breakeven(tmp_path):
    from stocklab.llm import CrossAssetQuote as CrossAssetItem
    from stocklab.services import close_plans as cp

    fake_table = {
        "IXIC": CrossAssetItem(status="ok", name="纳斯达克", value=18000.0, change_pct=-2.65, as_of="2026-12-24"),
        "CHA50CFD": CrossAssetItem(status="ok", name="富时A50期货", value=13200.0, change_pct=-1.70, as_of="2026-12-24"),
        "USDCNH": CrossAssetItem(status="ok", name="离岸人民币", value=7.31, change_pct=0.52, as_of="2026-12-24"),
    }
    with patch.object(cp, "CACHE", tmp_path), \
            patch("stocklab.llm.fetch_overnight_quotes", return_value=fake_table):
        macro = cp.overnight_macro(date(2026, 12, 25), refresh=True)
    assert macro["level"] == "alert" and len(macro["triggers"]) == 3

    # Partial sell: bought 1000 @ 10.0, sold 500 @ 11.0 locking +489.75 net RMB -> remaining 500 base breakeven drops ~9.054
    bars = [
        {"date": "2026-12-23", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
        {"date": "2026-12-24", "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2},
        {"date": "2026-12-25", "open": 10.8, "high": 11.1, "low": 10.6, "close": 10.8},
    ]
    with patch.object(cp, "cutoff", return_value=date(2026, 12, 25)), \
            patch.object(cp, "_bars_for_holding", return_value=bars), \
            patch.object(cp, "_fetch_live_auction", return_value=None):
        diag = cp.diagnose_holdings([{
            "code": "600001", "buy_date": date(2026, 12, 24), "buy_price": 10.0,
            "shares": 500, "initial_shares": 1000, "realized_pnl": 489.75, "pattern": "P1",
        }])["items"][0]
    assert diag["remaining_breakeven"] == pytest.approx(9.054, abs=0.02)
    assert diag["remaining_breakeven"] < diag["breakeven_price"]
    assert diag["total_net_pnl_yuan"] > 850.0


def test_funnel_ledger_aggregates_gates_intraday_and_seats(tmp_path):
    k_path = tmp_path / "k.parquet"
    arch = tmp_path / "arch"
    arch.mkdir()
    warmup = [date(2025, 12, 26) + timedelta(days=i) for i in range(7)]
    sessions = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    rows = []
    # 600001: allowed + good seat + holds VWAP -> strong gain; 000002: blocked + warning seat + high-open bull-trap -> big loss
    specs = {
        "600001.SH": [(10.0, 10.0, 10.0, 10.0), (10.2, 10.8, 10.15, 10.7), (10.8, 11.2, 10.7, 11.1)],
        "000002.SZ": [(10.0, 10.0, 10.0, 10.0), (10.3, 10.35, 9.3, 9.35), (9.2, 9.3, 9.0, 9.1)],
    }
    for ths, ohlcs in specs.items():
        for d in warmup:
            rows.append(dict(thscode=ths, date_ms=ms(d), open_price=10.0, high_price=10.0, low_price=10.0,
                             close_price=10.0, volume=10000, turnover=100000))
        for d, (o, h, lo, c) in zip(sessions, ohlcs):
            rows.append(dict(thscode=ths, date_ms=ms(d), open_price=o, high_price=h, low_price=lo,
                             close_price=c, volume=10000, turnover=o * 10000))
    pd.DataFrame(rows).to_parquet(k_path)
    cs.write_json(arch / "2026-01-05.json", {
        "version": cs.VERSION,
        "date": "2026-01-05",
        "state": "启动/确认",
        "pool": {},
        "candidates": [
            {"code": "600001", "name": "强股", "pattern": "P1", "allowed": True, "veto": False,
             "seat_tag": "机构+游资合力(净买+0.80亿)"},
            {"code": "000002", "name": "诱多股", "pattern": "P4", "allowed": False, "veto": True,
             "seat_tag": "拉萨散户接盘警示(买席4家)"},
        ],
    })
    with patch.object(cm, "DAILY", k_path), patch.object(cm, "FACTORS", tmp_path / "none.parquet"), \
            patch.object(cs, "ARCHIVE", arch), patch.object(cs, "cutoff", return_value=sessions[-1]):
        lg = cs.funnel_ledger()
    assert lg["completed_days"] == 1 and lg["total_signals"] == 2
    by_gate = {r["group"]: r for r in lg["gate_comparison"]}
    assert by_gate["门控+排雷允许"]["net_mean_pct"] > 5.0
    assert by_gate["门控或排雷拦截（合计）"]["net_mean_pct"] < -8.0
    assert by_gate["门控或排雷拦截（合计）"]["big_loss_rate_pct"] == 100.0
    assert lg["takeaways"]


def test_next_day_playbook_daban_low_suck_and_chinese_names():
    from stocklab.services import close_plans as cp

    record = {
        "date": "2026-12-25",
        "state": "启动/确认",
        "themes": [
            {"name": "AI与数据安全", "count": 5, "max_board": 3, "ladder": 3, "persistence": 3,
             "logic": "信息安全与抗量子加密共振",
             "leaders": [{"code": "002104", "name": "恒宝股份", "board": 3, "time": "09:30"}]},
        ],
        "pool": {
            "002439": {"name": "启明星辰", "board": 1, "time": "09:32", "seal": 1.2e8, "yizi": False},
            "002101": {"name": "广东鸿图", "board": 4, "time": "09:25", "seal": 2.1e8, "yizi": True},
        },
        "radar": {
            "capacity_cores": [
                {"code": "002268", "name": "电科网安", "ret_pct": 5.16, "amount_yi": 54.6,
                 "dev10_pct": 18.3, "keywords": ["抗量子密码", "网络安全"]},
            ],
        },
        "candidates": [
            {"code": "002439", "name": "启明星辰", "pattern": "P1", "pattern_name": "首板→一进二",
             "theme": "AI与数据安全", "allowed": True, "veto": False,
             "seat_tag": "机构+游资合力(净买+3.15亿)", "dev10_pct": 15.7,
             "plan": cp.build_plan("002439", "P1", "启动/确认", True)},
            {"code": "002101", "name": "广东鸿图", "pattern": "P2", "pattern_name": "连板核心",
             "theme": "机器人", "allowed": True, "veto": False,
             "seat_tag": "龙虎榜净卖出(-0.41亿)", "dev10_pct": 85.0,
             "plan": cp.build_plan("002101", "P2", "启动/确认", True)},
            {"code": "600519", "name": None, "pattern": "P6", "pattern_name": "趋势回踩",
             "theme": None, "why": "回踩 MA10 缩量", "allowed": False, "veto": False,
             "seat_tag": "未上榜", "dev10_pct": 3.2,
             "plan": cp.build_plan("600519", "P6", "启动/确认", False)},
        ],
    }
    today_rows = pd.DataFrame([{"code": "002439", "amt": 8.0e8}, {"code": "002101", "amt": 5.0e8}])
    pb = cp.build_next_day_playbook(record, today_rows)

    assert pb["regime"]["daban_mode"] == "open"
    assert pb["daban_pool"][0]["code"] == "002439" and pb["daban_pool"][0]["score"] >= 80
    assert pb["daban_pool"][0]["rec_pos_pct"] > 15.0
    # 002101 has net sell Dragon-Tiger + >=80% 10d deviation -> flagged in blacklist and position halved
    assert any(b["code"] == "002101" for b in pb["blacklist"])
    # 600519 resolved its Chinese stock name automatically and appears in low_suck_pool alongside 002268
    assert record["candidates"][2]["name"] == "贵州茅台"
    low_codes = {x["code"]: x["name"] for x in pb["low_suck_pool"]}
    assert "002268" in low_codes and low_codes.get("600519") == "贵州茅台"
    assert len(pb["first_board_radar"]["five_rules"]) == 5


def test_market_meta_oneday_wonder_rebound_wrap_and_live_pulse(tmp_path):
    from stocklab.services import close_live as cl
    from stocklab.services import close_plans as cp

    # 1. Theme climax vs One-Day-Wonder vs Sustainable Mainline
    themes = [
        {"name": "真主线安全", "count": 5, "max_board": 3, "ladder": 3, "persistence": 3,
         "codes": ["002104", "002439"], "leaders": [{"code": "002104", "name": "恒宝股份", "board": 3}]},
        {"name": "一日游杂毛", "count": 4, "max_board": 1, "ladder": 1, "persistence": 0,
         "codes": ["600111", "600112"], "leaders": [{"code": "600111", "name": "甲", "board": 1}]},
        {"name": "全面大高潮", "count": 12, "max_board": 4, "ladder": 3, "persistence": 2,
         "codes": ["000001"], "leaders": [{"code": "000001", "name": "乙", "board": 4}]},
    ]
    pool_map = {
        "002104": {"time": "09:30", "seal": 1.5e8, "yizi": False},
        "002439": {"time": "09:42", "seal": 1.0e8, "yizi": False},
        "600111": {"time": "14:40", "seal": 1.5e7, "yizi": False},
        "600112": {"time": "14:51", "seal": 1.2e7, "yizi": False},
    }
    radar = {"capacity_cores": [{"code": "002268", "name": "电科网安", "amount_yi": 54.6, "keywords": ["真主线安全"]}]}
    cands = [{"code": "002439", "seat_tag": "机构+游资合力(净买+3.1亿)"}]
    cl.evaluate_themes_sustainability(themes, total_zt=29, radar=radar, pool_map=pool_map, candidates=cands, fan_index=70)
    assert "可持续真主线" in themes[0]["verdict"] and themes[0]["has_core"]
    assert "高危一日游" in themes[1]["verdict"] and themes[1]["oneday_risk"] >= 64
    assert "板块全面高潮" in themes[2]["verdict"]

    # 2. Rebound-wrap (断板反包) & 20cm arbitrage pools in playbook
    today_rows = pd.DataFrame([
        {"code": "002439", "zt": False, "dt": False, "amt": 1.5e9, "ret10": 22.0, "ac": 15.2,
         "ma5": 15.0, "ma10": 14.5, "ma20": 13.8, "had_zt5": 1, "zt_cnt10": 2, "ret": -2.1, "v": 800, "vol5": 1200, "band": 0.1},
        {"code": "300750", "zt": False, "dt": False, "amt": 4.2e9, "ret10": 14.0, "ac": 210.0,
         "ma5": 202.0, "ma10": 198.0, "ma20": 190.0, "had_zt5": 0, "zt_cnt10": 0, "ret": 7.8, "v": 2000, "vol5": 1500, "band": 0.2},
    ])
    pb = cp.build_next_day_playbook({"state": "启动/确认", "themes": themes[:1], "pool": {}, "candidates": [], "radar": radar}, today_rows)
    assert pb["rebound_wrap_pool"] and pb["rebound_wrap_pool"][0]["code"] == "002439"
    assert pb["elastic_20cm_pool"] and pb["elastic_20cm_pool"][0]["code"] == "300750"

    # 3. Market meta 7-tactic probe & live pulse offline safety
    k_path = tmp_path / "k.parquet"
    dump(k_path, days=18)
    rows = cm.stock_rows(date(2026, 1, 5), date(2026, 1, 22), source=k_path)
    meta = cl.detect_market_meta(date(2026, 1, 22), rows=rows, archive_hist=[{"theme_turnover": 0.1}], today_metrics={"fb_loss": 0.6, "break_rate": 0.4, "max_board": 3})
    assert len(meta["tactics"]) == 7 and meta["fan_index"] >= 55

    with patch.object(cl, "CACHE", tmp_path), patch.object(cl, "fetch", offline), \
            patch.object(cs, "analyze", return_value={"metrics": {"zt": 29, "dt": 10}, "playbook": pb}):
        pulse = cl.live_pulse(refresh=True)
    assert "phase" in pulse and "stats" in pulse


def test_forensic_seats_exact_abnormal_chips_financial_veto_and_account_backtest(tmp_path):
    from stocklab.services import close_forensics as cf
    from stocklab.services import close_plans as cp

    # 1. Predatory Dragon-Tiger seat forensics: Quant, Sanbanzu, Fake-Org, Wash-Trade, vs Genuine Org+HM Synergy
    def fake_inst_fetch(path, params=None, *_a):
        ths = (params or {}).get("thscode")
        if ths == "002001.SZ":  # Quant dumpers
            return {"item": [{"range_days": 1, "buy_departments": [
                {"department_id": "Q1", "name": "华鑫证券有限责任公司上海分公司"},
                {"department_id": "Q2", "name": "中国国际金融股份有限公司上海分公司"},
            ], "sell_departments": []}]}
        if ths == "002002.SZ":  # Sanbanzu same-city 3 branches syndicate
            return {"item": [{"range_days": 1, "buy_departments": [
                {"department_id": "W1", "name": "某券商温州车站大道证券营业部"},
                {"department_id": "W2", "name": "某券商温州市府路证券营业部"},
                {"department_id": "W3", "name": "某券商温州汤家桥路证券营业部"},
            ], "sell_departments": []}]}
        if ths == "002003.SZ":  # Self-dealing wash trade (same branch on buy & sell)
            return {"item": [{"range_days": 1, "buy_departments": [
                {"department_id": "D88", "name": "东莞证券某路证券营业部"},
            ], "sell_departments": [
                {"department_id": "D88", "name": "东莞证券某路证券营业部"},
            ]}]}
        if ths == "003040.SZ":  # Northbound HKEX Connect omnibus seat on both sides -> NOT wash trade!
            return {"item": [{"range_days": 1, "buy_departments": [
                {"department_id": "NB1", "name": "深股通专用"},
            ], "sell_departments": [
                {"department_id": "NB1", "name": "深股通专用"},
            ]}]}
        return {"item": []}

    with patch.object(cf, "fetch", fake_inst_fetch):
        s_quant = cf.inspect_stock_seats("002001", date(2026, 12, 25), {"net_yi": 0.4, "buy_value": 6e7, "amount": 4e8})
        assert s_quant["toxic_level"] == "caution" and "量化席位主导" in s_quant["seat_tag"]

        s_sanban = cf.inspect_stock_seats("002002", date(2026, 12, 25), {"net_yi": 0.8, "buy_value": 1.8e8, "amount": 3.5e8}, board_num=3)
        assert s_sanban["toxic_level"] == "severe" and "三板组" in s_sanban["seat_tag"] and s_sanban["seat_score_delta"] <= -25

        s_wash = cf.inspect_stock_seats("002003", date(2026, 12, 25), {"net_yi": 0.1, "buy_value": 5e7, "amount": 3e8})
        assert s_wash["toxic_level"] == "severe" and "自买自卖对倒" in s_wash["seat_tag"]

        s_nb = cf.inspect_stock_seats("003040", date(2026, 12, 25), {"net_yi": 0.95, "buy_value": 1.4e8, "amount": 9e8})
        assert s_nb["toxic_level"] == "none" and "对倒" not in s_nb["seat_tag"] and "大额净买" in s_nb["seat_tag"]

        s_fake_org = cf.inspect_stock_seats(
            "002004", date(2026, 12, 25),
            {"net_yi": -0.1, "buy_value": 7e7, "amount": 5e8, "org_buy_num": 2, "org_sell_num": 2, "org_net_wan": -350},
            board_num=2,
        )
        assert s_fake_org["toxic_level"] == "severe" and "假机构" in s_fake_org["seat_tag"]

        s_good = cf.inspect_stock_seats(
            "002439", date(2026, 12, 25),
            {"net_yi": 1.8, "buy_value": 2.2e8, "amount": 1.2e9, "org_buy_num": 2, "org_sell_num": 0,
             "org_net_wan": 5200, "hm_names": ["陈小群"], "hm_net_wan": 4800},
        )
        assert s_good["toxic_level"] == "none" and "机构+游资合力" in s_good["seat_tag"] and s_good["seat_score_delta"] >= 15

    # 2. Exact exchange benchmark abnormal ceiling price & left-peak trapped-chip resistance
    days15 = [date(2026, 1, 1) + timedelta(days=i) for i in range(15)]
    prices = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0] + [round(10.0 * (1.078 ** k), 2) for k in range(1, 10)]
    sub_df = pd.DataFrame({
        "d": days15,
        "c": prices,
        "ac": prices,
        "bfac": [1.0] * 15,
        "v": [1000.0] * 15,
        "amt": [p * 1000.0 for p in prices],
    })
    bench = {"399107.SZ": {d: 2000.0 for d in days15}}
    abn = cf.compute_stock_abnormal_and_chips("002439", sub_df, bench)
    assert abn["benchmark_name"] == "深证A指"
    assert abn["safe_max_pct"] < 10.0 and abn["safe_max_price"] < round(prices[-1] * 1.10, 2)
    assert "突破筹码真空" in abn["chip_tag"] and abn["chip_score_delta"] == 8

    # Heavy left-peak trapped volume directly +8% above current price
    trapped_prices = [10.8] * 25 + [10.0] * 5
    sub_trap = pd.DataFrame({
        "d": [date(2026, 1, 1) + timedelta(days=i) for i in range(30)],
        "c": trapped_prices,
        "ac": trapped_prices,
        "bfac": [1.0] * 30,
        "v": [5000.0] * 25 + [400.0] * 5,
        "amt": [10.8 * 5000.0] * 25 + [10.0 * 400.0] * 5,
    })
    abn_trap = cf.compute_stock_abnormal_and_chips("600100", sub_trap, {})
    assert abn_trap["overhead_chip_pct"] >= 50.0 and "左峰套牢盘" in abn_trap["chip_tag"] and abn_trap["chip_score_delta"] == -10

    # 3. Quasi-ST financial delisting redline (<300M RMB revenue + negative profit on main board) & real turnover %
    def fake_fin_fetch(path, params=None, *_a):
        if "income-statements-batch" in path:
            return {"item": [
                {"thscode": "002999.SZ", "item": [{"operating_income": 1.6e8, "parent_holder_net_profit": -4.2e7, "basic_eps": -0.21}]},
                {"thscode": "002439.SZ", "item": [{"operating_income": 4.5e9, "parent_holder_net_profit": 6.0e8, "basic_eps": 0.50}]},
            ]}
        return {"item": []}

    with patch.object(cf, "fetch", fake_fin_fetch):
        fmap = cf.batch_financials_and_mcap(
            ["002999", "002439"],
            close_by_code={"002999": 8.0, "002439": 15.0},
            amt_by_code={"002999": 2.0e8, "002439": 1.8e9},
            seal_by_code={"002439": 3.6e8},
            is_latest=True,
        )
    assert fmap["002999"]["fin_veto"] is True and "准ST退市财务红线" in fmap["002999"]["fin_flag"]
    assert fmap["002439"]["fin_veto"] is False and fmap["002439"]["mcap_yi"] == pytest.approx(180.0, rel=0.02)
    assert fmap["002439"]["turnover_pct"] == pytest.approx(10.0, rel=0.02)

    # 4. Cold-tactic circuit breaker & 30-day former space-dragon 2nd-wave pool
    rec_cb = {
        "date": "2026-01-25",
        "state": "启动/确认",
        "market_meta": {
            "fan_index": 50,
            "tactics": [{"key": "relay_1to2", "name": "一进二换手卡位板", "samples_10d": 20, "avg_next_ret_pct": -1.65, "hot_score": 25}],
        },
        "themes": [{"name": "网络安全", "count": 4, "max_board": 2, "ladder": 2, "verdict": "★ 可持续真主线", "oneday_risk": 20,
                    "leaders": [{"code": "002439", "name": "启明星辰", "board": 1}]}],
        "pool": {"002439": {"name": "启明星辰", "board": 1, "time": "09:35", "seal": 1.2e8, "yizi": False}},
        "radar": {},
        "candidates": [
            {"code": "002439", "name": "启明星辰", "pattern": "P1", "pattern_name": "首板→一进二",
             "theme": "网络安全", "allowed": True, "veto": False, "seat_tag": "游资主买",
             "plan": cp.build_plan("002439", "P1", "启动/确认", True)},
        ],
    }
    sw_rows = []
    for i in range(18):
        d_i = date(2026, 1, 8) + timedelta(days=i)
        is_peak = 3 <= i <= 6
        sw_rows.append({
            "code": "002104", "d": d_i, "zt": is_peak, "dt": False,
            "board": (i - 2) if is_peak else 0,
            "ret10": 46.0 if is_peak else 8.0,
            "ret": 10.0 if is_peak else -1.2,
            "ac": 14.5 if is_peak else 12.6,
            "ma10": 12.5, "ma20": 12.1,
            "v": 5000.0 if is_peak else 1600.0,
            "amt": 6.5e8,
        })
    with patch.object(cf, "GENE_FILE", tmp_path / "genes.json"):
        pb_cb = cp.build_next_day_playbook(rec_cb, pd.DataFrame([{"code": "002439", "amt": 8e8}]), recent_rows=pd.DataFrame(sw_rows))
    assert pb_cb["circuit_breakers"] and pb_cb["daban_pool"][0]["rec_pos_pct"] == 0.0
    assert "自动熔断" in pb_cb["daban_pool"][0]["pos_advice"]
    assert pb_cb["second_wave_pool"] and pb_cb["second_wave_pool"][0]["code"] == "002104"

    # 5. Full-market account rolling compounding backtester
    bt_parquet = tmp_path / "bt.parquet"
    sessions_bt = [date(2025, 9, 1) + timedelta(days=i) for i in range(85)]
    bt_rows = []
    for i, d_i in enumerate(sessions_bt):
        px = round(10.0 * (1.003 ** i), 2)
        if i % 9 == 4:
            o_p, h_p, l_p, c_p = px, round(px * 1.10, 2), px, round(px * 1.10, 2)
        else:
            o_p, h_p, l_p, c_p = px, round(px * 1.02, 2), round(px * 0.99, 2), round(px * 1.01, 2)
        bt_rows.append(dict(
            thscode="002439.SZ", date_ms=ms(d_i), open_price=o_p, high_price=h_p,
            low_price=l_p, close_price=c_p, volume=5e7, turnover=6e8,
        ))
    pd.DataFrame(bt_rows).to_parquet(bt_parquet)
    with patch.object(cf, "optional", lambda fn, *a: None):
        bt_res = cf.account_rolling_backtest(days=25, capital=100000.0, max_positions=2, source=bt_parquet)
    assert bt_res["days"] == 25 and bt_res["final_equity"] > 0 and len(bt_res["curve"]) == 25
    assert {"sharpe", "max_drawdown_pct", "alpha_pct", "blind_open_final_equity", "intraday_confirm_gain_pct", "zero_friction_final_equity", "friction_erosion_pct", "monthly_matrix"} <= set(bt_res.keys())
    assert "blind_open_equity" in bt_res["curve"][0] and "drawdown_pct" in bt_res["curve"][0]
    assert len(bt_res["monthly_matrix"]) >= 1


def test_seven_advanced_upgrades(tmp_path):
    from stocklab.services import close_forensics as cf
    from stocklab.services import close_live as cl
    from stocklab.services import close_notify as cn
    from stocklab.services import close_plans as cp

    # 1. Unknown vest seat empirical smash-rate profiling via local Parquet + dragon-tiger-department-history
    vest_parquet = tmp_path / "vest.parquet"
    v_rows = []
    for i in range(14):
        d_i = date(2026, 1, 5) + timedelta(days=i)
        # Every odd day closes at 11.0, next even day opens 11.2 and smashes to 10.2 (-7.3% T+1 smash!)
        is_buy_day = i % 2 == 0
        v_rows.append(dict(
            thscode="002888.SZ",
            date_ms=ms(d_i),
            open_price=10.5 if is_buy_day else 11.2,
            high_price=11.0 if is_buy_day else 11.2,
            low_price=10.4 if is_buy_day else 10.1,
            close_price=11.0 if is_buy_day else 10.2,
            volume=1e6,
            turnover=1.1e7,
        ))
    pd.DataFrame(v_rows).to_parquet(vest_parquet)
    hist_items = [
        {"thscode": "002888.SZ", "trade_date": (date(2026, 1, 5) + timedelta(days=2 * k)).isoformat(), "net_buy_amount": 1.5e7}
        for k in range(6)
    ]

    def fake_vest_fetch(path, params=None, *_a):
        if "dragon-tiger-department-history" in path:
            return {"item": hist_items}
        if "dragon-tiger-stock-institution" in path:
            return {"item": [{"range_days": 1, "buy_departments": [{"department_id": "VEST99", "name": "某偏远新马甲证券营业部"}], "sell_departments": []}]}
        return {"item": []}

    with patch.object(cf, "DEPT_PROFILE_FILE", tmp_path / "dept.json"), \
            patch.object(cf.close_market, "DAILY", vest_parquet), \
            patch.object(cf, "fetch", fake_vest_fetch):
        s_vest = cf.inspect_stock_seats("002888", date(2026, 2, 1), {"net_yi": 0.3, "buy_value": 4e7, "amount": 3e8})
    assert s_vest["toxic_level"] == "severe" and "数据实测砸盘马甲" in s_vest["seat_tag"]

    # 2. 9:15-9:20 fake limit-up trial cancel trap & market-wide fresh 9:25 auction discovery
    t_0918 = int(datetime(2026, 12, 25, 9, 18, 20, tzinfo=TZ).timestamp() * 1000)
    t_0923 = int(datetime(2026, 12, 25, 9, 23, 15, tzinfo=TZ).timestamp() * 1000)
    ev_info = cp._summarize_cand_auction_events([
        {"warn_timestamp": t_0918, "warn_name": "涨停试盘", "bid_change_ratio": 0.10},
    ])
    cand_trap = {"code": "002439", "name": "启明星辰", "pattern": "P1", "theme": "网络安全", "allowed": True}
    auc_res = cp.evaluate_candidate_auction(cand_trap, {"002439": {"price": 15.2, "pct": 1.4, "yday_ratio_pct": 9.0, "vol_ratio": 2.5}}, {}, 1.0, ev_info)
    assert auc_res["verdict"] == "🚨 竞价试盘撤单诱多"

    def fake_auc_fetch(path, params=None, *_a):
        if "auction-stock-opportunities" in path:
            if (params or {}).get("thscodes"):
                return {"item": [{"ticker": "002439", "warn_timestamp": t_0918, "warn_name": "涨停试盘", "bid_change_ratio": 0.10}]}
            return {"item": [
                {"ticker": "300888", "name": "新发酵先锋", "warn_timestamp": t_0923, "warn_name": "竞价抢筹",
                 "bid_price": 22.5, "bid_change_ratio": 0.045, "bid_amount": 2.5e7, "previous_amount": 1.8e8, "related_block": "固态电池"},
            ]}
        return {"item": []}

    with patch.object(cp, "fetch", fake_auc_fetch), \
            patch.object(cp, "_fetch_live_auction", return_value={"002439": {"price": 15.2, "pct": 1.4, "yday_ratio_pct": 9.0, "vol_ratio": 2.5}}), \
            patch.object(cp, "overnight_macro", return_value={"headline": "ok"}), \
            patch.object(cn, "ALERTS_FILE", tmp_path / "alerts.json"), \
            patch.object(cn, "emit_alert", return_value={"sent": True}):
        chk = cp.check_auction({"date": "2026-12-24", "candidates": [cand_trap], "pool": {}})
    assert chk["items"][0]["verdict"] == "🚨 竞价试盘撤单诱多"
    assert chk["market_discoveries"] and chk["market_discoveries"][0]["code"] == "300888"

    # 3. Official THS sector index divergence penalty & constituent gene sync
    def fake_idx_fetch(path, params=None, *_a):
        if "catalog/ths-index-list" in path:
            return {"item": [{"thscode": "885700.TI", "name": "网络安全概念"}]}
        if "a-share-index/prices/snapshot" in path:
            return {"item": [{"thscode": "885700.TI", "price_change_ratio_pct": -2.35}]}
        if "constituents/ths-stock-list" in path:
            return {"item": [{"ticker": "300999", "name": "新安全股"}]}
        return {"item": []}

    themes_sec = [{"name": "网络与抗量子安全", "raw_tags": ["网络安全"]}]
    with patch.object(cf, "GENE_FILE", tmp_path / "genes2.json"), patch.object(cf, "fetch", fake_idx_fetch):
        res_sec = cf.evaluate_sector_resonance(themes_sec, is_latest=True)
    assert res_sec["网络与抗量子安全"]["score_delta"] == -14 and "背离走弱" in themes_sec[0]["sector_index"]["tag"]

    # 4. Near sub-new IPO free-float death turnover (>=55% on 25% tradable float)
    recent_ipo = (datetime.now(TZ).date() - timedelta(days=120)).isoformat()

    def fake_subnew_fetch(path, params=None, *_a):
        if "meta/tickers/list" in path:
            return {"item": [{"ticker": "301666", "list_date": recent_ipo}]}
        if "income-statements-batch" in path:
            return {"item": [{"thscode": "301666.SZ", "item": [{"operating_income": 8e8, "parent_holder_net_profit": 1e8, "basic_eps": 1.0}]}]}
        return {"item": []}

    with patch.object(cf, "LIST_DATES_FILE", tmp_path / "ld.json"), \
            patch.object(cf.close_market, "DAILY", tmp_path / "no_k.parquet"), \
            patch.object(cf, "fetch", fake_subnew_fetch):
        fin_sn = cf.batch_financials_and_mcap(["301666"], {"301666": 40.0}, {"301666": 7.2e8}, is_latest=True)
    assert fin_sn["301666"]["is_subnew"] is True
    assert fin_sn["301666"]["mcap_yi"] == pytest.approx(40.0, rel=0.02)
    assert fin_sn["301666"]["free_float_mcap_yi"] == pytest.approx(10.0, rel=0.02)
    assert fin_sn["301666"]["free_turnover_pct"] >= 70.0 and "死亡换手" in fin_sn["301666"]["float_warn"]

    # 5. Intraday VWAP tape: filter 1-minute underwater pulse fakeouts
    with patch.object(cl, "CACHE", tmp_path):
        base_t = datetime(2026, 12, 25, 10, 0, 0, tzinfo=TZ)
        for k, above_flag in enumerate((False, False, False, True)):
            t_k = base_t + timedelta(seconds=30 * k)
            tape_res = cl.record_and_summarize_intraday_tape(
                date(2026, 12, 25), t_k,
                {"002439": {"pct": 2.1 if above_flag else -2.5, "above_vwap": above_flag}},
                {}, is_trading=True,
            )
    assert tape_res["002439"]["vwap_hold_pct"] == 25 and tape_res["002439"]["pulse_fakeout"] is True

    # 6. Account consecutive-loss drawdown auto-brake & deduplicated alerts
    with patch.object(cn, "JOURNAL_FILE", tmp_path / "journal.json"), \
            patch.object(cn, "ALERTS_FILE", tmp_path / "alerts2.json"):
        cn.record_journal_trade("002101", pnl_pct=-4.5, pnl_yuan=-450)
        b2 = cn.record_journal_trade("002104", pnl_pct=-5.2, pnl_yuan=-520)
        assert b2["mode"] == "half" and b2["pos_scale"] == 0.5
        b3 = cn.record_journal_trade("600579", pnl_pct=-6.0, pnl_yuan=-600)
        assert b3["mode"] == "halt" and b3["pos_scale"] == 0.0
        a1 = cn.emit_alert("test", "突发预警", "测试内容", desktop=False, push_channels=False)
        a2 = cn.emit_alert("test", "突发预警", "测试内容", desktop=False, push_channels=False)
        assert a1["sent"] is True and a2["sent"] is False


def test_official_notices_balance_sheet_insider_lock_futures_ladder_and_calibration(tmp_path):
    from stocklab.services import close_forensics as cf
    from stocklab.services import close_plans as cp

    # 1. Quarterly balance-sheet negative equity (*ST veto), Q3 revenue deterioration veto, and mature insider lockup
    def fake_qfin_fetch(path, params=None, *_a):
        if "balance-sheets-batch" in path:
            return {"item": [
                {"thscode": "002555.SZ", "item": [{"holder_equity_total": -1.5e8}]},
                {"thscode": "600888.SH", "item": [{"holder_equity_total": 4.0e9}]},
            ]}
        if "income-statements-batch" in path:
            if (params or {}).get("period") == "quarterly":
                return {"item": [
                    {"thscode": "002666.SZ", "item": [{"fiscal_period": "Q3", "operating_income": 1.2e8, "parent_holder_net_profit": -5.0e7}]},
                ]}
            return {"item": [
                {"thscode": "002555.SZ", "item": [{"operating_income": 9e8, "parent_holder_net_profit": 2e7, "basic_eps": 0.10}]},
                {"thscode": "002666.SZ", "item": [{"operating_income": 5e8, "parent_holder_net_profit": 1e7, "basic_eps": 0.05}]},
                {"thscode": "600888.SH", "item": [{"operating_income": 2e9, "parent_holder_net_profit": 2e8, "basic_eps": 0.50}]},
            ]}
        return {"item": []}

    with patch.object(cf, "LIST_DATES_FILE", tmp_path / "ld2.json"), \
            patch.object(cf.close_market, "DAILY", tmp_path / "no_k2.parquet"), \
            patch.object(cf, "fetch", fake_qfin_fetch):
        fmap = cf.batch_financials_and_mcap(
            ["002555", "002666", "600888"],
            close_by_code={"002555": 10.0, "002666": 8.0, "600888": 20.0},
            amt_by_code={"002555": 2e8, "002666": 1.5e8, "600888": 9e8},
            # 600888 has 80B RMB cap (free_float ~62.4B), yet 60-day median daily turnover is only 8M RMB (<0.02% -> insider lockup!)
            median_amt_by_code={"600888": 8.0e6},
            is_latest=True,
        )
    assert fmap["002555"]["fin_veto"] is True and "净资产为负" in fmap["002555"]["fin_flag"]
    assert fmap["002666"]["fin_veto"] is True and "Q3恶化" in fmap["002666"]["fin_flag"]
    assert fmap["600888"]["insider_locked"] is True and "高比例锁仓" in fmap["600888"]["float_warn"]

    # 2. Official exchange filings (news/notice/list + detail): distinguish <=0.15% minor exec trim vs major 3% reduction veto
    ts_night = datetime(2026, 12, 24, 20, 30, tzinfo=TZ).timestamp()

    def fake_notice_fetch(path, params=None, *_a):
        if "news/notice/list" in path:
            ths = (params or {}).get("thscode")
            if ths == "002439.SZ":
                return {"items": [{"seq": "N1", "date": "2026-12-24", "time": str(ts_night), "title": "关于高级管理人员减持股份预披露公告"}]}
            if ths == "002104.SZ":
                return {"items": [{"seq": "N2", "date": "2026-12-24", "time": str(ts_night), "title": "关于控股股东拟减持公司股份的预披露公告"}]}
        if "news/notice/detail" in path:
            seq = (params or {}).get("seq")
            if seq == "N1":
                return {"summary": {"items": [{"title": "减持规模", "content": "高管拟减持不超过0.06%公司股份"}]}}
            if seq == "N2":
                return {"summary": {"items": [{"title": "大额减持", "content": "控股股东拟减持不超过3.00%公司股份"}]}}
        return {"items": []}

    plan_rec = {
        "date": "2026-12-24",
        "state": "启动/确认",
        "allowed_patterns": ["P1", "P2"],
        "candidates": [
            {"code": "002439", "name": "启明星辰", "pattern": "P1", "allowed": True, "plan": cp.build_plan("002439", "P1", "启动/确认", True)},
            {"code": "002104", "name": "恒宝股份", "pattern": "P2", "allowed": True, "plan": cp.build_plan("002104", "P2", "启动/确认", True)},
        ],
    }
    with patch.object(cp, "fetch", fake_notice_fetch):
        nv_res = cp.check_night_announcements(plan_rec, refresh=True)
    assert nv_res["vetoed_count"] == 1 and nv_res["hits"][0]["code"] == "002104"
    assert nv_res["hits"][0]["source"] == "交易所正式公告" and "解读：" in nv_res["hits"][0]["title"]
    assert plan_rec["candidates"][0]["veto"] is False and any("零星减持" in f for f in plan_rec["candidates"][0]["risk_flags"])
    assert plan_rec["candidates"][1]["veto"] is True and plan_rec["candidates"][1]["plan"]["entry"]["max_pos_pct"] == 0.0

    # 3. Daily limit-up ladder, IPO calendar, and IM index futures institutional short position expectation
    def fake_daily_pack_fetch(path, params=None, *_a):
        if "limit-up-ladder" in path:
            return {"item": [{"date": "20261225", "boards": {
                "four_board": [{"ticker": "002101", "name": "广东鸿图", "board_num": 4}],
                "three_board": [{"ticker": "002104", "name": "恒宝股份", "board_num": 3}],
                "two_board": [], "five_board": [], "six_board": [], "seven_over": [],
            }}]}
        if "ipo/calendar-list" in path and (params or {}).get("market") == "sh_sz" and (params or {}).get("status") == "awaiting_listing":
            return {"item": [{"ticker": "601999", "name": "大盘新股", "listing_date": "2026-12-28", "issue_price": 18.8}]}
        if "futures/positions/variety-daily" in path:
            return {"item": [
                {"variety_code": "IM", "main_change_ratio": -0.014, "net_position_change": -800},
                {"variety_code": "AU", "main_change_ratio": 0.021, "net_position_change": 3200},
            ]}
        if "futures/positions/company-variety-daily" in path:
            return {"item": [
                {"variety_code": "IM", "company_name": "中信期货", "short_position_change": 2400, "long_position_change": 300},
            ]}
        if "futures/basis/main-continuous-latest" in path:
            return {"item": [{"ticker": "IM", "close_basis_rate": -0.0065}]}
        return {"item": []}

    with patch.object(cf, "fetch", fake_daily_pack_fetch):
        pack = cf.fetch_daily_ladder_ipo_and_futures(date(2026, 12, 25), is_latest=True)
    assert len(pack["limit_up_ladder"]) == 2 and pack["limit_up_ladder"][0]["stocks"][0]["code"] == "002101"
    assert pack["ipo_calendar"] and pack["ipo_calendar"][0]["code"] == "601999"
    assert "净加空单 +2100手" in pack["futures_macro"]["headline"]
    assert pack["futures_macro"]["commodities"][0]["code"] == "AU" and "高开助攻" in pack["futures_macro"]["commodities"][0]["expectation"]

    # 4. Rolling 120-day out-of-sample adaptive regime calibration
    cal_df = pd.DataFrame({
        "date": [date(2025, 1, 1) + timedelta(days=i) for i in range(220)],
        "state": ["修复"] * 220,
        "fb_intraday": [1.8] * 95 + [-1.5] * 125,
        "fb_close": [2.0] * 95 + [-1.2] * 125,
    })
    cal = cs.compute_adaptive_calibration(cal_df, "修复")
    assert cal is not None and cal["recent_c2_median_pct"] == -1.5 and "下调半档" in cal["headline"]


def test_volume_price_indicators_master_council_search_and_five_gate_checkup(tmp_path):
    from stocklab.services import close_forensics as cf
    from stocklab.services import close_plans as cp

    # 1. Volume-Price Ladder & Technical Indicator Engine:
    #    a) 1st-board double-volume breakout + MACD aerial refueling
    dates = [date(2026, 11, 1) + timedelta(days=i) for i in range(30)]
    closes = [10.0 + 0.08 * i for i in range(29)] + [13.55]
    amts = [3.0e8] * 28 + [3.5e8, 7.8e8]
    df_b1 = pd.DataFrame({
        "d": dates,
        "code": ["002439"] * 30,
        "o": [c * 0.99 for c in closes],
        "h": [c * 1.01 for c in closes[:-1]] + [13.55],
        "l": [c * 0.98 for c in closes],
        "c": closes,
        "ac": closes,
        "bfac": [1.0] * 30,
        "v": [a / 10.0 for a in amts],
        "amt": amts,
        "ret": [0.8] * 29 + [10.0],
        "zt": [False] * 29 + [True],
        "touched": [False] * 29 + [True],
        "board": [0] * 29 + [1],
    })
    vp1 = cf.compute_volume_price_and_indicators("002439", df_b1, board_num=1, limit_up_time="09:48", seal_money=8e7, free_turnover_pct=16.5)
    assert vp1 is not None
    assert "首板倍量突破" in vp1["vp_pattern"] and vp1["vol_ratio_5d"] >= 2.0
    assert "一进二" in vp1["vp_next_rule"] and "🔒" in vp1["lock_signal"]

    #    b) 3rd-board shrinking-volume lockup acceleration vs high-board death turnover
    df_b3 = df_b1.copy()
    df_b3.loc[28, "amt"] = 12.0e8
    df_b3.loc[29, "amt"] = 5.5e8
    df_b3.loc[29, "board"] = 3
    vp3 = cf.compute_volume_price_and_indicators("002439", df_b3, board_num=3, seal_money=9e7, free_turnover_pct=14.0)
    assert "缩量锁仓加速" in vp3["vp_pattern"] and vp3["prev_vol_mult"] <= 0.5
    vp_death = cf.compute_volume_price_and_indicators("002439", df_b3, board_num=3, free_turnover_pct=58.0)
    assert "死亡换手" in vp_death["vp_pattern"] and vp_death["vp_score_delta"] <= -10

    #    c) Overbought BIAS5 warning on non-limit-up surge
    df_bias = df_b1.copy()
    df_bias.loc[29, "c"] = 14.5
    df_bias.loc[29, "ac"] = 14.5
    df_bias.loc[29, "zt"] = False
    df_bias.loc[29, "board"] = 0
    vp_bias = cf.compute_volume_price_and_indicators("002439", df_bias, board_num=0)
    assert vp_bias["bias5_pct"] >= 9.0 and "乖离率超买" in vp_bias["vp_pattern"]

    # 2. Star-Trader Master Council (0-100 Emotion Thermometer + Dual-Cycle Resonance + 4 Master Cards)
    council = cf.build_master_council(
        {
            "state": "混沌/试错",
            "scores": {"heat": {"value": 12}, "feedback": {"value": 14}, "loss": {"value": 86}},
            "metrics": {"zt": 28, "dt": 80, "break_rate": 0.44, "max_board": 4},
            "quadrant": {"index": "恶化", "short": "恶化"},
        },
        ladder_diag={"has_gap_risk": True},
    )
    assert 3 <= council["thermometer"] <= 30
    assert "双周期共振预警" in council["dual_cycle_note"]
    assert len(council["cards"]) == 4 and len(council["intraday_sop"]) == 4

    # 3. Fuzzy Ticker Search (filters out 5-digit HK tickers & boosts today's active stocks) & JSON-safe sanitizer
    with patch.object(cp, "_name_index", return_value={"002439": "启明星辰", "002232": "启明信息", "02500": "启明医疗-B", "002547": "*ST春兴"}), \
            patch("stocklab.services.close_sentiment.load", return_value={"pool": {"002439": {}}, "candidates": []}):
        hits = cf.search_tickers("启明", limit=5)
        assert [h["code"] for h in hits] == ["002439", "002232"]
        assert hits[0]["active_today"] is True

    from fastapi.encoders import jsonable_encoder

    cleaned = cf._sanitize_json({"ok": np.bool_(True), "val": np.float64(1.23), "nan_v": float("nan")})
    assert jsonable_encoder(cleaned) == {"ok": True, "val": 1.23, "nan_v": None}


def test_stocklab_native_battle_anatomy_dna_demons_friction_and_failover(tmp_path):
    import json
    from stocklab.services import close_forensics as cf
    from stocklab.services import close_live as cl
    from stocklab.services import close_notify as cn

    # 1. Battle Anatomy: Intraday 4-Phase ECG, Relay Tier Kill-Zone & 5-Session Divergence-Reflow Wave
    d0 = date(2026, 12, 25)
    prev_zt = {"002101": 3, "002102": 3, "002439": 1}
    # 002101 & 002102 (yesterday 3-board cohort) open high +2.5% and unilaterally dump to -8.5% near low -> 3进4 kill zone!
    today_rows_dump = pd.DataFrame([
        {"code": "002101", "pc": 10.0, "o": 10.25, "h": 10.30, "l": 9.10, "c": 9.15, "ret": -8.5, "touched": False},
        {"code": "002102", "pc": 20.0, "o": 20.40, "h": 20.50, "l": 18.20, "c": 18.30, "ret": -8.5, "touched": False},
        {"code": "002439", "pc": 15.0, "o": 15.30, "h": 16.50, "l": 15.20, "c": 16.50, "ret": 10.0, "touched": True},
    ])
    archives = {
        date(2026, 12, 21): {"themes": [{"name": "AI与数据安全", "count": 4}]},
        date(2026, 12, 22): {"themes": [{"name": "AI与数据安全", "count": 5}]},
        date(2026, 12, 23): {"themes": [{"name": "AI与数据安全", "count": 4}]},
        date(2026, 12, 24): {"themes": [{"name": "AI与数据安全", "count": 1}]},  # Washout divergence day
    }
    themes_today = [{"name": "AI与数据安全", "count": 4, "max_board": 2}]  # Capital reflow day!
    with patch.object(cf, "CACHE", tmp_path):
        ba_dump = cf.compute_short_term_battle_anatomy(
            d0,
            prev_zt,
            {"zt": {"002439": 2}, "zb": set(), "dt": set(), "moves": {}},
            today_rows_dump,
            themes_today,
            archives,
            stock_name_fn=lambda c: {"002101": "广东鸿图", "002102": "乙股", "002439": "启明星辰"}.get(c, c),
        )
    assert "竞价诱多" in ba_dump["intraday_ecg"]["pattern"]
    kz_3to4 = next(z for z in ba_dump["tier_kill_zones"] if z["key"] == "3_to_4")
    assert "接力断魂重灾区" in kz_3to4["zone_tag"] and kz_3to4["nuke_pct"] == 100.0
    assert "3进4" in ba_dump["kill_zone_headline"]
    assert "分歧洗盘→资金回流" in ba_dump["theme_waves"][0]["phase"]
    assert ba_dump["theme_waves"][0]["counts"] == [4, 5, 4, 1, 4]

    # Deep-V anti-nuke intraday ECG check
    today_rows_deepv = pd.DataFrame([
        {"code": "002439", "pc": 10.0, "o": 9.80, "h": 10.45, "l": 9.45, "c": 10.35, "ret": 3.5, "touched": False},
    ])
    with patch.object(cf, "CACHE", tmp_path):
        ba_v = cf.compute_short_term_battle_anatomy(d0, {"002439": 1}, {}, today_rows_deepv, [], {})
    assert "深V反核" in ba_v["intraday_ecg"]["pattern"]

    # 2. Stock 1-Year Limit-Up DNA: Demon-Dragon Bloodline (+6) vs Chronic Bomb Trap (-8)
    dna_parquet = tmp_path / "dna.parquet"
    dna_rows = []
    px_dragon = 10.0
    px_trap = 10.0
    for i in range(40):
        di = date(2026, 9, 1) + timedelta(days=i)
        # 002439 seals limit-up cleanly on days 5,6,7 (3-board) and opens +4% after each seal
        if i in (5, 6, 7, 20):
            o_d, h_d, l_d, c_d = px_dragon, round(px_dragon * 1.10, 2), px_dragon, round(px_dragon * 1.10, 2)
        elif i in (8, 21):
            o_d = round(px_dragon * 1.045, 2)
            h_d, l_d, c_d = round(px_dragon * 1.06, 2), round(px_dragon * 1.01, 2), round(px_dragon * 1.03, 2)
        else:
            o_d = h_d = l_d = c_d = px_dragon
        px_dragon = c_d
        dna_rows.append(dict(thscode="002439.SZ", date_ms=ms(di), open_price=o_d, high_price=h_d, low_price=l_d, close_price=c_d, volume=1e6, turnover=1e7))

        # 002999 touches limit-up 4 times (days 4, 10, 16, 22) and bombs back to +1% every single time!
        if i in (4, 10, 16, 22):
            up_t = round(px_trap * 1.10, 2)
            o_t, h_t, l_t, c_t = px_trap, up_t, px_trap, round(px_trap * 1.01, 2)
        else:
            o_t = h_t = l_t = c_t = px_trap
        px_trap = c_t
        dna_rows.append(dict(thscode="002999.SZ", date_ms=ms(di), open_price=o_t, high_price=h_t, low_price=l_t, close_price=c_t, volume=1e6, turnover=1e7))
    pd.DataFrame(dna_rows).to_parquet(dna_parquet)

    with patch.object(cf.close_market, "DAILY", dna_parquet):
        dna_good = cf.compute_stock_limit_up_dna("002439", date(2026, 10, 20))
        dna_bad = cf.compute_stock_limit_up_dna("002999", date(2026, 10, 20))
    assert dna_good is not None and "顶级妖股溢价血统" in dna_good["dna_badge"] and dna_good["dna_score_delta"] == 6
    assert dna_good["max_streak_1y"] >= 3 and dna_good["seal_success_pct"] == 100.0
    assert dna_bad is not None and "渣男股" in dna_bad["dna_badge"] and dna_bad["dna_score_delta"] == -8
    assert dna_bad["bomb_count_1y"] == 4 and dna_bad["seal_success_pct"] == 0.0

    # 3. Local Offline Broker Delivery-Order Pairing + 3 Short-Term Trader Demons Attribution
    sent_dir = tmp_path / "sentiment"
    sent_dir.mkdir(parents=True, exist_ok=True)
    # 2026-12-22 night plan contains 002439 in daban_pool
    (sent_dir / "2026-12-22.json").write_text(json.dumps({
        "date": "2026-12-22",
        "state": "启动/确认",
        "playbook": {"daban_pool": [{"code": "002439", "pos_advice": "20%"}]},
        "candidates": [],
    }), encoding="utf-8")
    # 2026-12-23 is warm, 2026-12-24 & 2026-12-25 are ice-cold退潮
    (sent_dir / "2026-12-23.json").write_text(json.dumps({
        "date": "2026-12-23", "state": "启动/确认",
        "scores": {"heat": {"value": 72}, "feedback": {"value": 75}, "loss": {"value": 20}},
        "playbook": {"daban_pool": [{"code": "002439", "pos_advice": "20%"}]},
    }), encoding="utf-8")
    (sent_dir / "2026-12-24.json").write_text(json.dumps({
        "date": "2026-12-24", "state": "退潮",
        "scores": {"heat": {"value": 15}, "feedback": {"value": 12}, "loss": {"value": 88}},
    }), encoding="utf-8")
    (sent_dir / "2026-12-25.json").write_text(json.dumps({
        "date": "2026-12-25", "state": "冰点候选",
        "scores": {"heat": {"value": 10}, "feedback": {"value": 10}, "loss": {"value": 90}},
    }), encoding="utf-8")

    broker_paste = "\n".join([
        "发生日期 证券代码 买卖标志 成交均价 成交数量",
        "2026-12-23 002439 证券买入 10.00 1000",
        "2026-12-24 002439 证券卖出 10.20 1000",  # Small +1.85% in-plan win after min-5-RMB fees & stamp tax
        "2026-12-24 600111 -6.5 -650",            # Wild off-plan big loss in 退潮!
        "2026-12-25 600222 -7.2 -720",            # Second cold-regime big loss!
    ])
    with patch.object(cn, "CACHE", tmp_path), patch.object(cn, "JOURNAL_FILE", tmp_path / "journal_dm.json"):
        imp = cn.import_broker_records(broker_paste)
    assert imp["imported_count"] == 3
    dm = imp["demon_diagnosis"]
    assert dm["in_plan_stats"]["count"] == 1 and dm["in_plan_stats"]["avg_pct"] > 1.5
    assert dm["off_plan_stats"]["count"] == 2 and dm["off_plan_stats"]["avg_pct"] < -6.0
    alerts_joined = " ".join(dm["demon_alerts"])
    assert "盘中手痒野单" in alerts_joined
    assert "低温逆势" in alerts_joined
    assert "赚小钱跑、亏大钱扛" in alerts_joined

    # 4. Dual-Source Quote Failover (qt.gtimg.cn fallback when HiThink misses a ticker)
    gtimg_line = 'v_sz002439="51~启明星辰~002439~16.50~15.00~15.30~500000~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~16.50~15.20~16.50/500000/810000000~500000~81000~4.5~20~";'

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self):
            return gtimg_line.encode("gbk")

    with patch.object(cl, "fetch", offline), patch("urllib.request.urlopen", return_value=_FakeResp()):
        q_failover = cl._batch_quotes(["002439"])
    assert "002439" in q_failover and q_failover["002439"]["source"] == "tencent_failover"
    assert q_failover["002439"]["pct"] == 10.0 and q_failover["002439"]["above_vwap"] is True


def test_concrete_closed_loop_enforcement_across_all_pools_and_reviews(tmp_path):
    from stocklab.services import close_forensics as cf
    from stocklab.services import close_notify as cn
    from stocklab.services import close_plans as cp

    # 1. Batch Stock DNA + Battle Anatomy (ECG + Kill-Zone + 5-Day Reflow) + Demon Enforcement across ALL 5 Playbook Pools
    fake_dna = {
        "002439": {"dna_badge": "🔥 顶级妖股溢价血统", "dna_score_delta": 6, "seal_success_pct": 90.0},
        "002999": {"dna_badge": "🚨 惯性炸板骗炮体质(渣男股)", "dna_score_delta": -8, "seal_success_pct": 25.0},
    }
    fake_brake = {
        "mode": "normal",
        "pos_scale": 1.0,
        "headline": "健康",
        "advice": "正常",
        "demon_diagnosis": {
            "demon_alerts": [
                "⚡ 心魔一【盘中手痒野单】：测试",
                "❄ 心魔二【低温逆势管不住手】：测试",
                "⚖ 心魔三【赚小钱跑、亏大钱扛】：测试",
            ]
        },
    }
    record_cl = {
        "date": "2026-12-25",
        "state": "混沌/试错",  # trial mode + low thermo (<=35) -> triggers Cold Demon 0.6x & ECG 0.75x!
        "scores": {"heat": {"value": 12}, "feedback": {"value": 12}, "loss": {"value": 86}},
        "metrics": {"zt": 28, "dt": 90, "break_rate": 0.43, "max_board": 4},
        "themes": [
            {"name": "网络与抗量子安全", "count": 5, "max_board": 2, "ladder": 2, "verdict": "★ 可持续真主线", "oneday_risk": 22,
             "leaders": [{"code": "002439", "name": "启明星辰", "board": 1}]},
        ],
        "pool": {
            "002439": {"name": "启明星辰", "board": 1, "time": "09:38", "seal": 1.5e8, "yizi": False},
            "002999": {"name": "某渣男股", "board": 1, "time": "09:45", "seal": 8.0e7, "yizi": False},
            "002333": {"name": "三板断魂跟风", "board": 3, "time": "10:15", "seal": 6.0e7, "yizi": False},
        },
        "battle_anatomy": {
            "intraday_ecg": {"pattern": "📉 竞价诱多 · 全天单边派发杀", "rebound_vigor_pct": 18.0},
            "tier_kill_zones": [
                {"key": "3_to_4", "tier": "昨3板 → 今3进4渡劫", "zone_tag": "🗡 接力断魂重灾区", "nuke_pct": 80.0, "avg_close_pct": -7.5},
            ],
            "theme_waves": [
                {"theme": "网络与抗量子安全", "phase": "♻ 分歧洗盘→资金回流(二波黄金点)"},
            ],
        },
        "night_veto_review": {
            "hits": [{"code": "002268", "name": "电科网安", "keyword": "减持", "title": "控股股东拟大幅减持3%股份"}],
        },
        "radar": {
            "capacity_cores": [
                {"code": "002268", "name": "电科网安", "ret_pct": 5.2, "amount_yi": 52.0},
                {"code": "000977", "name": "浪潮信息", "ret_pct": 4.8, "amount_yi": 68.0},
            ],
        },
        "candidates": [
            {"code": "002439", "name": "启明星辰", "pattern": "P1", "pattern_name": "首板→一进二",
             "theme": "网络与抗量子安全", "allowed": True, "veto": False, "seat_tag": "游资主买",
             "plan": cp.build_plan("002439", "P1", "混沌/试错", True)},
            {"code": "002999", "name": "某渣男股", "pattern": "P1", "pattern_name": "首板→一进二",
             "theme": "网络与抗量子安全", "allowed": True, "veto": False, "seat_tag": "未上榜",
             "plan": cp.build_plan("002999", "P1", "混沌/试错", True)},
            {"code": "002333", "name": "三板断魂跟风", "pattern": "P2", "pattern_name": "连板核心",
             "theme": "网络与抗量子安全", "allowed": True, "veto": False, "seat_tag": "未上榜",
             "plan": cp.build_plan("002333", "P2", "混沌/试错", True)},
        ],
    }
    today_rows_cl = pd.DataFrame([
        {"code": "002439", "c": 17.41, "ac": 17.41, "amt": 1.2e9, "zt": True, "dt": False, "ret": 10.0, "ret10": 17.0,
         "ma5": 16.1, "ma10": 15.8, "ma20": 15.2, "had_zt5": 1, "zt_cnt10": 1, "v": 2000, "vol5": 1100, "band": 0.1},
        {"code": "002999", "c": 11.0, "ac": 11.0, "amt": 6.0e8, "zt": True, "dt": False, "ret": 10.0, "ret10": 12.0,
         "ma5": 10.2, "ma10": 10.0, "ma20": 9.8, "had_zt5": 1, "zt_cnt10": 1, "v": 1000, "vol5": 900, "band": 0.1},
        {"code": "002333", "c": 15.0, "ac": 15.0, "amt": 7.0e8, "zt": True, "dt": False, "ret": 10.0, "ret10": 33.0,
         "ma5": 13.5, "ma10": 12.6, "ma20": 12.0, "had_zt5": 1, "zt_cnt10": 3, "v": 1200, "vol5": 1000, "band": 0.1},
        {"code": "000977", "c": 48.5, "ac": 48.5, "amt": 6.8e9, "zt": False, "dt": False, "ret": 1.8, "ret10": 15.0,
         "ma5": 47.8, "ma10": 46.5, "ma20": 44.0, "had_zt5": 1, "zt_cnt10": 1, "v": 800, "vol5": 1100, "band": 0.1},
        {"code": "002268", "c": 29.0, "ac": 29.0, "amt": 5.2e9, "zt": False, "dt": False, "ret": 5.2, "ret10": 18.0,
         "ma5": 27.9, "ma10": 27.1, "ma20": 26.0, "had_zt5": 1, "zt_cnt10": 1, "v": 900, "vol5": 1000, "band": 0.1},
    ])
    with patch.object(cf, "compute_stock_limit_up_dna_batch", return_value=fake_dna), \
            patch.object(cf, "batch_financials_and_mcap", return_value={}), \
            patch.object(cf, "check_ongoing_overhang", return_value={}), \
            patch.object(cf, "GENE_FILE", tmp_path / "genes_cl.json"), \
            patch.object(cn, "evaluate_account_brake", return_value=fake_brake):
        pb_cl = cp.build_next_day_playbook(record_cl, today_rows_cl)

    # Verify closed-loop rules actually fired on sizing, evictions, and stop-losses!
    assert pb_cl["regime"]["anatomy_applied"] is True
    assert len(pb_cl["regime"]["closed_loop_rules"]) >= 4
    daban_by_code = {x["code"]: x for x in pb_cl["daban_pool"]}
    # 002439 is top demon-bloodline + 5-day reflow leader; trial 10% * 0.6 (Cold Demon) * 0.75 (ECG dump) = 4.5%!
    assert daban_by_code["002439"]["rec_pos_pct"] == pytest.approx(4.5, abs=0.1)
    assert daban_by_code["002439"]["ref_price"] == 17.41
    # 002999 (渣男股) & 002333 (3->4 断魂身位) are strictly blocked at 0%!
    assert daban_by_code["002999"]["rec_pos_pct"] == 0.0 and "股性基因拦截" in daban_by_code["002999"]["pos_advice"]
    assert daban_by_code["002333"]["rec_pos_pct"] == 0.0 and "断魂身位拦截" in daban_by_code["002333"]["pos_advice"]
    # 002268 hit midnight announcement veto -> strictly evicted from both rebound_wrap_pool AND low_suck_pool into blacklist!
    assert all(x["code"] != "002268" for x in pb_cl["low_suck_pool"])
    assert all(x["code"] != "002268" for x in pb_cl["rebound_wrap_pool"])
    assert any(b["code"] == "002268" for b in pb_cl["blacklist"])
    # 000977 in low_suck_pool also had its position scaled by Cold Demon (10% * 0.6 = 6.0%) and stop tightened by Demon 3 (-3.8%)!
    ls_977 = next(x for x in pb_cl["low_suck_pool"] if x["code"] == "000977")
    assert ls_977["rec_pos_pct"] == pytest.approx(6.0, abs=0.1) and "-3.8%" in ls_977["stop_rule"]

    # 2. All-Pool Targets Coverage (`_collect_plan_targets`) & Demon-3 Stop Tightening in `diagnose_holdings`
    record_cl["playbook"] = pb_cl
    all_targets = cp._collect_plan_targets(record_cl)
    assert "000977" in {t["code"] for t in all_targets}

    fake_bars = [
        {"date": "2026-12-23", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
        {"date": "2026-12-24", "open": 10.0, "high": 10.1, "low": 9.8, "close": 9.95},
        {"date": "2026-12-25", "open": 9.95, "high": 10.0, "low": 9.85, "close": 9.90},
    ]
    with patch.object(cp, "_bars_for_holding", return_value=fake_bars), \
            patch.object(cn, "evaluate_account_brake", return_value=fake_brake):
        diag_h = cp.diagnose_holdings([{"code": "002439", "buy_date": date(2026, 12, 24), "buy_price": 10.0, "shares": 1000, "pattern": "P1"}], sentiment_state="混沌/试错")
    # Standard P1 stop is 4.5% (9.55); Demon-3 tightens it by 15% -> 3.82% (hard_stop ~ 9.618)
    assert diag_h["items"][0]["hard_stop"] > 9.60 and "心魔三" in diag_h["items"][0]["stop_type"]

    # 3. Quantitative T+1 `review()` Attribution (no more hardcoded "待人工...")
    prev_rec_rv = {
        "candidates": [
            {"code": "002101", "name": "被拦大面股", "pattern": "P2", "allowed": False, "veto": True, "plan": cp.build_plan("002101", "P2", "混沌/试错", False)},
            {"code": "002439", "name": "启明星辰", "pattern": "P1", "allowed": True, "veto": False, "plan": cp.build_plan("002439", "P1", "启动/确认", True)},
            {"code": "600111", "name": "高开诱多股", "pattern": "P1", "allowed": True, "veto": False, "plan": cp.build_plan("600111", "P1", "启动/确认", True)},
        ]
    }
    today_rv = {
        "zt": {"002439": 2},
        "zb": set(),
        "dt": {"002101"},
        "yizi": set(),
        "moves": {"002101": -10.0, "002439": 10.0, "600111": -3.2},
        "rows": pd.DataFrame([
            {"code": "002101", "o": 9.2, "h": 9.3, "l": 9.0, "c": 9.0, "v": 1000, "amt": 9100, "ret": -10.0, "open_ret": -8.0, "yizi": False},
            {"code": "002439", "o": 15.4, "h": 16.5, "l": 15.3, "c": 16.5, "v": 1000, "amt": 16100, "ret": 10.0, "open_ret": 2.67, "yizi": False},
            {"code": "600111", "o": 10.35, "h": 10.40, "l": 9.60, "c": 9.68, "v": 1000, "amt": 10150, "ret": -3.2, "open_ret": 3.5, "yizi": False},
        ]),
    }
    rv_out = cs.review(prev_rec_rv, today_rv)
    assert "成功避坑" in rv_out[0]["attribution"]
    assert "标准正反馈" in rv_out[1]["attribution"]
    assert "破均线诱多" in rv_out[2]["attribution"]











