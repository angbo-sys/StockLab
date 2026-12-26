"""AI theme clustering, entry/T+1 expectation plans, 9:25 auction check, and holding diagnostics."""

import json
import logging
import re
from datetime import date, datetime, time as dtime, timedelta
from functools import lru_cache
from statistics import median

from stocklab.calendar import get_next_trading_date, get_trading_dates
from stocklab.client import DataFetchError
from stocklab.services import close_market, close_notify
from stocklab.services.close_data import CACHE, ROOT, TZ, cutoff, fetch, history, load_stock_names, optional, parallel_map, symbol, write_json

LOG = logging.getLogger(__name__)
SPLIT = re.compile(r"[+＋、,，;；/|]")

# Per-pattern quantitative entry window & T+1 risk rules (10cm baseline; scaled for 20cm/30cm).
PATTERN_RULES = {
    "P1": {"min_open": -1.5, "strong_open": 2.0, "max_chase": 5.5, "abort_open": -3.0, "stop": 4.5, "weak_t1": -2.0},
    "P2": {"min_open": -2.0, "strong_open": 2.5, "max_chase": 6.5, "abort_open": -3.5, "stop": 5.0, "weak_t1": -2.5},
    "P3": {"min_open": -2.5, "strong_open": 1.0, "max_chase": 3.5, "abort_open": -4.0, "stop": 3.8, "weak_t1": -2.0},
    "P4": {"min_open": -2.0, "strong_open": 2.0, "max_chase": 5.0, "abort_open": -3.5, "stop": 4.5, "weak_t1": -2.5},
    "P5": {"min_open": -1.0, "strong_open": 2.0, "max_chase": 5.5, "abort_open": -2.5, "stop": 4.5, "weak_t1": -2.0},
    "P6": {"min_open": -1.5, "strong_open": 1.0, "max_chase": 3.0, "abort_open": -2.5, "stop": 3.5, "weak_t1": -1.8},
}


def _scale(code):
    if str(code).startswith(("4", "8", "92")):
        return 2.0
    return 1.6 if str(code).startswith(("30", "68", "588", "589", "159")) else 1.0


def _limit_pct(code):
    if str(code).startswith(("4", "8", "92")):
        return 30.0
    return 20.0 if str(code).startswith(("30", "68", "588", "589", "159")) else 10.0


# ---------------------------------------------------------------- 1. AI theme clustering


def _parse_clusters(raw, valid_tags):
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].removesuffix("```").strip()
    obj = json.loads(text)
    clusters = obj.get("clusters") if isinstance(obj, dict) else None
    if not isinstance(clusters, list) or not clusters:
        raise ValueError("Invalid AI theme JSON")
    used, out = set(), []
    for item in clusters[:15]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("theme") or "").strip()[:18]
        tags = [t for t in (item.get("tags") or []) if isinstance(t, str) and t in valid_tags and t not in used]
        logic = str(item.get("logic") or "").strip()[:80]
        if not name or not tags:
            continue
        used.update(tags)
        out.append({"theme": name, "tags": tags, "logic": logic})
    if not out:
        raise ValueError("No valid mapped tags in AI response")
    return out


def _canonical_fallback(zt_pool, sets, raw_themes):
    raw_tags = {t for item in raw_themes for t in (item.get("raw_tags") or [item["name"]])}
    clusters = canonical_clusters_for_tags(raw_tags)
    if not clusters:
        return raw_themes, {"mode": "rule", "model": None}
    return merge_by_clusters(zt_pool, sets, clusters), {"mode": "dict", "model": "主线同义词典"}


def cluster_themes(zt_pool, sets, raw_themes, use_ai=False, analyzer=None):
    """Merge fragmented limit-up tags into coherent themes via LLM (or canonical dictionary fallback)."""
    for t in raw_themes:
        t.setdefault("raw_tags", [t["name"]])
        t.setdefault("logic", "")
    if len(raw_themes) < 2 or not zt_pool:
        return raw_themes, {"mode": "rule", "model": None}
    if not use_ai:
        return _canonical_fallback(zt_pool, sets, raw_themes)
    try:
        if analyzer is None:
            from stocklab.llm import OpenAICompatibleAnalyzer

            analyzer = OpenAICompatibleAnalyzer()
        if not analyzer.is_available():
            return _canonical_fallback(zt_pool, sets, raw_themes)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("AI theme analyzer unavailable: %s", type(exc).__name__)
        return _canonical_fallback(zt_pool, sets, raw_themes)

    tag_members = {}
    for code, x in zt_pool.items():
        board = sets["zt"].get(code, max(1, int(x.get("continue_day_cnt") or 1)))
        member = {
            "code": code,
            "name": x.get("name"),
            "board": board,
            "time": x.get("limit_up_time"),
            "seal": x.get("seal_money"),
            "yizi": code in sets.get("yizi", set()),
        }
        for tag in {t.strip()[:20] for t in SPLIT.split(x.get("limit_up_reason") or "") if t.strip()}:
            tag_members.setdefault(tag, {})[code] = member

    valid_tags = set(tag_members)
    payload = {
        "tags": {k: len(v) for k, v in sorted(tag_members.items(), key=lambda kv: -len(kv[1]))[:45]},
        "stocks": [
            {"code": c, "name": x.get("name"), "reason": x.get("limit_up_reason")}
            for c, x in list(zt_pool.items())[:80]
            if x.get("limit_up_reason")
        ],
    }
    prompt = (
        "你是A股短线复盘助手。下方是当日涨停池的原始涨停原因标签与股票。同一题材常被拆成多个近义词或上下游子标签"
        "（例如抗量子密码/网络安全/数据安全，或AI智能体/大模型/算力）。请将属于同一炒作主线的原始标签归并，"
        "不相关的独立标签保留原名，禁止发明输入 tags 之外的标签。\n"
        '严格只返回合法 JSON：{"clusters":[{"theme":"主线简称(≤10字)","tags":["原标签1","原标签2"],"logic":"一句话归并或催化逻辑(≤40字)"}]}\n'
        + json.dumps(payload, ensure_ascii=False)
    )
    for attempt in range(2):
        try:
            raw, model, _ = analyzer._call_litellm(
                prompt,
                {"temperature": 0.1, "max_tokens": 1400, "timeout": 30, "close_json": True},
            )
            clusters = _parse_clusters(raw, valid_tags)
            mapped = {t for c in clusters for t in c["tags"]}
            for leftover in valid_tags - mapped:
                clusters.append({"theme": leftover, "tags": [leftover], "logic": ""})
            merged = []
            for c in clusters:
                by_code = {}
                for t in c["tags"]:
                    by_code.update(tag_members[t])
                xs = sorted(by_code.values(), key=lambda x: (x["yizi"], -x["board"], x.get("time") or "99:99"))
                tiers = (any(x["board"] >= 3 for x in xs), any(x["board"] == 2 for x in xs), any(x["board"] == 1 for x in xs))
                merged.append({
                    "name": c["theme"],
                    "raw_tags": c["tags"],
                    "logic": c["logic"],
                    "count": len(xs),
                    "max_board": max(x["board"] for x in xs),
                    "ladder": sum(tiers),
                    "codes": [x["code"] for x in xs],
                    "members": xs,
                })
            merged.sort(key=lambda r: (-r["count"], -r["max_board"], r["name"]))
            return merged[:15], {"mode": "ai", "model": model}
        except Exception as exc:  # noqa: BLE001
            LOG.warning("AI theme clustering attempt %s failed: %s", attempt + 1, type(exc).__name__)
    return raw_themes, {"mode": "rule", "model": None}


def merge_by_clusters(zt_pool, sets, clusters):
    """Apply validated [{"theme":..., "tags":[...], "logic":...}] clusters onto zt_pool offline."""
    tag_members = {}
    for code, x in zt_pool.items():
        board = (sets.get("zt") or {}).get(code, max(1, int(x.get("board") or x.get("continue_day_cnt") or 1)))
        reason = x.get("reason") if "reason" in x else x.get("limit_up_reason")
        member = {
            "code": code,
            "name": x.get("name"),
            "board": board,
            "time": x.get("time") or x.get("limit_up_time"),
            "seal": x.get("seal") if "seal" in x else x.get("seal_money"),
            "yizi": bool(x.get("yizi") or code in (sets.get("yizi") or set())),
        }
        for tag in {t.strip()[:20] for t in SPLIT.split(reason or "") if t.strip()}:
            tag_members.setdefault(tag, {})[code] = member
    valid_tags = set(tag_members)
    parsed = _parse_clusters(json.dumps({"clusters": clusters}, ensure_ascii=False), valid_tags)
    mapped = {t for c in parsed for t in c["tags"]}
    for leftover in valid_tags - mapped:
        parsed.append({"theme": leftover, "tags": [leftover], "logic": ""})
    merged = []
    for c in parsed:
        by_code = {}
        for t in c["tags"]:
            by_code.update(tag_members[t])
        xs = sorted(by_code.values(), key=lambda x: (x["yizi"], -x["board"], x.get("time") or "99:99"))
        tiers = (any(x["board"] >= 3 for x in xs), any(x["board"] == 2 for x in xs), any(x["board"] == 1 for x in xs))
        merged.append({
            "name": c["theme"],
            "raw_tags": c["tags"],
            "logic": c["logic"],
            "count": len(xs),
            "max_board": max(x["board"] for x in xs),
            "ladder": sum(tiers),
            "codes": [x["code"] for x in xs],
            "members": xs,
        })
    merged.sort(key=lambda r: (-r["count"], -r["max_board"], r["name"]))
    return merged[:15]


# ---------------------------------------------------------------- 2. Entry & T+1 expectation plans


def build_plan(code, pattern, state, allowed, account_risk_pct=1.0):
    """Pre-entry quantitative expectation + post-entry T+0/T+1 management & stop-loss rules."""
    base = PATTERN_RULES.get(pattern, PATTERN_RULES["P1"])
    mult = _scale(code)
    min_o = round(base["min_open"] * mult, 2)
    strong_o = round(base["strong_open"] * mult, 2)
    max_c = round(min(_limit_pct(code) - 1.5, base["max_chase"] * mult), 2)
    abort_o = round(base["abort_open"] * mult, 2)
    stop = round(base["stop"] * mult, 2)
    weak_t1 = round(base["weak_t1"] * mult, 2)
    max_pos = 0.0 if not allowed else round(min(25.0, account_risk_pct / stop * 100), 1)
    return {
        "entry": {
            "min_open_pct": min_o,
            "strong_open_pct": strong_o,
            "max_chase_pct": max_c,
            "abort_open_pct": abort_o,
            "window": f"{min_o:+.1f}% ~ {max_c:+.1f}%（超 {max_c:+.1f}% 不追防炸板逆向选择，低于 {abort_o:+.1f}% 放弃）",
            "stop_loss_pct": stop,
            "max_pos_pct": max_pos,
            "risk_note": f"按单笔账户允许亏损 {account_risk_pct:.1f}% ÷ 止损 {stop:.1f}% 估算上限 {max_pos:.1f}%",
        },
        "t0_hold": "T+0 当日不可卖：收盘封板或站稳均价上方为达标；冲高回落破买入价记日内转弱，次日早盘切换去弱防守",
        "t1_plan": {
            "weak_open_pct": weak_t1,
            "breakeven_offset_pct": 0.30,
            "strong": "次日高开快速晋级/封板则锁仓，炸板15分钟不回封止盈",
            "normal": "平开或小高开站稳分时均线：设保本止损（成本+0.3%含费税），冲高分批兑现",
            "weak": f"次日竞价低开 ≤{weak_t1:+.1f}% 或盘中跌破 -{stop:.1f}% 硬止损 / 15分钟反抽不过均线：T+1 早盘无条件退出，禁补仓",
        },
    }


# ---------------------------------------------------------------- 3. Next-day 9:25 auction check


def _fetch_live_auction(codes, auction_day):
    """Fetch 9:25 final auction snapshots in batches of 80; validate data_status and date."""
    now = datetime.now(TZ)
    if auction_day != now.date() or now.time() < dtime(9, 25):
        return None
    thscodes = []
    for c in dict.fromkeys(codes):
        try:
            thscodes.append(symbol(c))
        except ValueError:
            continue
    if not thscodes:
        return None
    items, stamp, ready = {}, None, True
    for i in range(0, len(thscodes), 80):
        chunk = ",".join(thscodes[i : i + 80])
        data = fetch("a-share/auction/snapshot", {"thscodes": chunk, "stage": "final"}, 300, refresh=True)
        stamp = stamp or data.get("timestamp")
        if data.get("data_status") not in ("ready", None):
            ready = False
        for x in data.get("item") or []:
            ticker = str(x.get("ticker") or "")
            if re.fullmatch(r"\d{6}", ticker) and x.get("auction_pct") is not None:
                items[ticker] = {
                    "price": float(x.get("auction_price") or x.get("open_price") or 0),
                    "pct": round(float(x["auction_pct"]), 2),
                    "amount": float(x.get("auction_amount") or 0),
                    "yday_ratio_pct": x.get("auction_yesterday_ratio_pct"),
                    "vol_ratio": x.get("auction_volume_ratio"),
                    "unmatched": x.get("auction_unmatched"),
                }
    if not ready or not items or not stamp:
        return None
    at = datetime.fromtimestamp(int(stamp) / 1000, TZ)
    if at.date() != auction_day:
        return None
    bench = optional(fetch, "a-share/auction/short-term-benchmark", {"date": auction_day.isoformat()}, 600) or {}
    tags = {str(x.get("ticker")): x.get("tags") or [] for x in (bench.get("item") or []) if x.get("ticker")}
    for c, row in items.items():
        row["tags"] = tags.get(c, [])
    return items


def _historical_opens(codes, auction_day):
    """Fallback for past sessions: reconstruct opening gap from local full-market dump."""
    if not close_market.DAILY.exists():
        return None
    rows = close_market.stock_rows(auction_day - timedelta(days=10), auction_day)
    rows = rows[rows["d"] == auction_day]
    if rows.empty:
        return None
    want = set(codes)
    out = {}
    for r in rows.itertuples():
        c = r.thscode[:6]
        if c in want:
            out[c] = {
                "price": round(float(r.o), 3),
                "pct": round(float(r.open_ret), 2),
                "close_pct": round(float(r.ret), 2),
                "yizi": bool(r.yizi and r.zt),
                "yday_ratio_pct": None,
                "vol_ratio": None,
                "tags": [],
            }
    return out or None


def _fetch_auction_opportunities(auction_day, candidate_codes):
    """Fetch HiThink 9:15-9:25 call-auction anomaly events to catch 9:19 fake-trial cancel traps & market-wide fresh surges."""
    cand_ths = []
    for c in dict.fromkeys(candidate_codes):
        try:
            cand_ths.append(symbol(c))
        except ValueError:
            continue

    cand_events: dict[str, list[dict]] = {}
    if cand_ths:
        for i in range(0, len(cand_ths), 45):
            raw = optional(
                fetch,
                "a-share/special-data/auction-stock-opportunities",
                {"date": auction_day.isoformat(), "thscodes": ",".join(cand_ths[i : i + 45]), "page": 1, "size": 20},
                300,
            ) or {}
            for x in raw.get("item") or []:
                tk = str(x.get("ticker") or "")
                if len(tk) == 6:
                    cand_events.setdefault(tk, []).append(x)

    mkt_raw = optional(
        fetch,
        "a-share/special-data/auction-stock-opportunities",
        {"date": auction_day.isoformat(), "exclude_st": "true", "page": 1, "size": 20},
        300,
    ) or {}
    mkt_items = list(mkt_raw.get("item") or [])
    return cand_events, mkt_items


def _summarize_cand_auction_events(events):
    """Extract earliest/peak pre-09:20 trial vs post-09:20 genuine rush from auction opportunity records."""
    if not events:
        return None
    early_peak = None
    late_rush = None
    labels = []
    for ev in events:
        ts = ev.get("warn_timestamp")
        wname = str(ev.get("warn_name") or ev.get("warn_type") or "竞价异动")
        ratio = ev.get("bid_change_ratio")
        bpct = round(float(ratio) * 100.0, 2) if ratio is not None else None
        hhmmss = datetime.fromtimestamp(int(ts) / 1000, TZ).strftime("%H:%M:%S") if ts else ""
        if wname not in labels:
            labels.append(f"{hhmmss[:5]} {wname}" + (f"({bpct:+.1f}%)" if bpct is not None else ""))
        if hhmmss and hhmmss < "09:20:05" and bpct is not None:
            if early_peak is None or bpct > early_peak[0]:
                early_peak = (bpct, wname, hhmmss)
        elif hhmmss >= "09:20:00" and bpct is not None:
            if late_rush is None or bpct > late_rush[0]:
                late_rush = (bpct, wname, hhmmss)
    return {"early_peak": early_peak, "late_rush": late_rush, "summary": " / ".join(labels[:2])}


def evaluate_candidate_auction(cand, quotes, theme_medians, pool_median, event_info=None):
    code = cand["code"]
    cname = cand.get("name") or _stock_name(code)
    q = quotes.get(code)
    if not q:
        return {"code": code, "name": cname, "pattern": cand["pattern"], "verdict": "无竞价数据"}
    plan = (cand.get("plan") or build_plan(code, cand["pattern"], "", cand.get("allowed", True)))["entry"]
    lim = _limit_pct(code)
    pct = q["pct"]
    peer_med = theme_medians.get(cand.get("theme"), pool_median)
    yratio = q.get("yday_ratio_pct")
    vratio = q.get("vol_ratio")
    unmatched = q.get("unmatched")
    vol_strong = (yratio is not None and yratio >= 8.0) or (vratio is not None and vratio >= 2.0)

    early_peak = (event_info or {}).get("early_peak")
    late_rush = (event_info or {}).get("late_rush")
    ev_summary = (event_info or {}).get("summary")

    # Detect 9:15-9:19 fake limit-up trial followed by massive order cancellation after 9:20!
    is_cancel_trap = bool(
        early_peak
        and (early_peak[0] >= lim * 0.68 or "试盘" in early_peak[1])
        and pct <= early_peak[0] - 4.0
    )

    unmatched_note = ""
    if unmatched is not None:
        try:
            um_v = float(unmatched)
            if um_v >= 200000:
                unmatched_note = f"｜未匹配红柱买单+{um_v / 1e4:.0f}万股锁筹"
            elif um_v <= -200000:
                unmatched_note = f"｜⚠ 未匹配绿柱压单{um_v / 1e4:.0f}万股"
        except (TypeError, ValueError):
            unmatched_note = ""

    if is_cancel_trap:
        verdict = "🚨 竞价试盘撤单诱多"
        action = f"{early_peak[2]} 曾挂高至 {early_peak[0]:+.1f}%({early_peak[1]}) 吸引跟风后大幅撤单至 {pct:+.1f}%，典型主力钓鱼诱多，严禁买进"
    elif q.get("yizi") or pct >= lim - 0.15:
        verdict, action = "一字/排板受限", "记未成交，严禁撤单追后排杂毛" + unmatched_note
    elif (pool_median is not None and pool_median < -1.5) or pct <= plan["abort_open_pct"]:
        verdict, action = "证伪/取消", "低于证伪线或昨涨停整体负反馈，取消观察计划"
    elif pct > plan["max_chase_pct"]:
        verdict, action = "高开过猛禁追", f"超出允许上限 {plan['max_chase_pct']:+.1f}%，防一致转分歧冲高炸板大面"
    elif pct >= max(plan["strong_open_pct"], (peer_med if peer_med is not None else 0) + 1.2) and (
        vol_strong or yratio is None
    ):
        verdict, action = "超预期", "观察开盘 15–30 分钟分时均线承接与板块跟随" + unmatched_note
        if late_rush and pct >= late_rush[0] - 0.8:
            action = f"🔥 9:20后真抢筹({late_rush[1]})｜" + action
    elif pct >= plan["min_open_pct"] and (peer_med is None or pct >= peer_med - 0.5):
        verdict, action = "符合预期", "在预设分歧窗口内（92科比真弱转强看平/小高开被大单买上去），等 09:45 均线确认" + unmatched_note
    else:
        verdict, action = "不及预期", "弱于同题材中位数或开盘窗口下限，放弃"
    if not cand.get("allowed", True) and verdict in ("超预期", "符合预期"):
        action = f"盘后周期门控已屏蔽（{cand.get('status')}），仅作复盘样本不实盘开仓"
    tags_out = list(q.get("tags") or [])
    if ev_summary:
        tags_out.append(ev_summary)
    return {
        "code": code,
        "name": cname,
        "pattern": cand["pattern"],
        "theme": cand.get("theme"),
        "allowed": cand.get("allowed", True),
        "auction_price": q["price"],
        "auction_pct": pct,
        "peer_median_pct": round(peer_med, 2) if peer_med is not None else None,
        "yday_ratio_pct": round(float(yratio), 2) if yratio is not None else None,
        "vol_ratio": round(float(vratio), 2) if vratio is not None else None,
        "tags": tags_out,
        "auction_event": ev_summary,
        "close_pct": q.get("close_pct"),
        "verdict": verdict,
        "action": action,
    }


def _collect_plan_targets(plan_record):
    """Gather all unique actionable tickers across frozen `candidates` AND all 5 `playbook` pools for 00:00/09:25/09:45 checks."""
    state = plan_record.get("state") or "混沌/试错"
    cands = list(plan_record.get("candidates") or [])
    seen = {c["code"] for c in cands if c.get("code")}
    pb = plan_record.get("playbook") or {}
    pool_specs = (
        ("daban_pool", "P1", "A.打板池"),
        ("rebound_wrap_pool", "P4", "B.反包池"),
        ("second_wave_pool", "P4", "C.龙回头池"),
        ("low_suck_pool", "P6", "D.低吸池"),
        ("elastic_20cm_pool", "P1", "E.20cm池"),
    )
    for pkey, def_pat, plabel in pool_specs:
        for item in pb.get(pkey) or []:
            code = item.get("code")
            if not code or code in seen:
                continue
            seen.add(code)
            pat = item.get("pattern_code") or item.get("pattern") or def_pat
            allow_flag = float(item.get("rec_pos_pct", 10.0) or 0.0) > 0 and not str(item.get("pos_advice") or "").startswith("0%")
            cands.append({
                "code": code,
                "name": item.get("name") or _stock_name(code),
                "pattern": pat,
                "pattern_name": f"{plabel}精选",
                "pool_source": plabel,
                "theme": item.get("theme"),
                "allowed": allow_flag,
                "veto": False,
                "status": "允许观察" if allow_flag else str(item.get("pos_advice") or "周期/熔断观察"),
                "plan": build_plan(code, pat if pat in PATTERN_RULES else def_pat, state, allow_flag),
            })
    return cands


def check_auction(plan_record):
    """Verify a post-close plan against T+1 9:25 final auction, detect 9:19 trial-cancel traps, and discover fresh market surges."""
    plan_day = date.fromisoformat(str(plan_record["date"])[:10])
    auction_day = optional(get_next_trading_date, "cn", plan_day)
    if not auction_day:
        raise DataFetchError("无法确定下一交易日")
    pool_map = plan_record.get("pool") or {}
    cands = _collect_plan_targets(plan_record)
    cand_codes = [c["code"] for c in cands]
    codes = cand_codes + list(pool_map.keys())
    quotes = optional(_fetch_live_auction, codes, auction_day)
    mode = "live_auction"
    if quotes is None:
        quotes = _historical_opens(codes, auction_day)
        mode = "historical_open"
    if not quotes:
        raise DataFetchError(f"{auction_day} 9:25 集合竞价数据尚未就绪")

    cand_events, mkt_opps = _fetch_auction_opportunities(auction_day, cand_codes)

    pool_pcts = [quotes[c]["pct"] for c in pool_map if c in quotes]
    pool_med = median(pool_pcts) if pool_pcts else None
    theme_pcts = {}
    for c in cands:
        if c.get("theme") and c["code"] in quotes:
            theme_pcts.setdefault(c["theme"], []).append(quotes[c["code"]]["pct"])
    for c, info in pool_map.items():
        if c in quotes:
            for tag in SPLIT.split(info.get("reason") or ""):
                t = tag.strip()[:20]
                if t:
                    theme_pcts.setdefault(t, []).append(quotes[c]["pct"])
    theme_meds = {k: median(v) for k, v in theme_pcts.items() if v}

    items = [
        evaluate_candidate_auction(c, quotes, theme_meds, pool_med, _summarize_cand_auction_events(cand_events.get(c["code"])))
        for c in cands
    ]

    # Active Demon-1 Closed-Loop Guard: warn against off-plan impulse chasing if trader's journal shows wild-trade losses
    brake_now = close_notify.evaluate_account_brake()
    dm_alerts_now = ((brake_now.get("demon_diagnosis") or {}).get("demon_alerts") or [])
    wild_demon_hit = any("心魔一" in a for a in dm_alerts_now)
    wild_prefix = "🪞 心魔一强制拦截（您的账本显示盘中临时野单均亏，严禁手痒追买昨晚池外股！）｜" if wild_demon_hit else ""

    # Market-wide fresh 9:25 call-auction discoveries outside yesterday's frozen watchlist
    watch_set = set(cand_codes)
    discoveries, seen_disc = [], set()
    for x in mkt_opps:
        tk = str(x.get("ticker") or "")
        nm = str(x.get("name") or _stock_name(tk) or "")
        if len(tk) != 6 or tk in watch_set or tk in seen_disc or "ST" in nm.upper():
            continue
        ts = x.get("warn_timestamp")
        hhmm = datetime.fromtimestamp(int(ts) / 1000, TZ).strftime("%H:%M:%S") if ts else ""
        wname = str(x.get("warn_name") or x.get("warn_type") or "竞价异动")
        # Ignore pre-09:20 withdrawable trials unless confirmed >= 09:20
        if hhmm and hhmm < "09:20:00" and "试盘" in wname:
            continue
        ratio = x.get("bid_change_ratio")
        bpct = round(float(ratio) * 100.0, 2) if ratio is not None else None
        bamt = float(x.get("bid_amount") or 0.0)
        pamt = float(x.get("previous_amount") or 0.0)
        y_pct = round(bamt / pamt * 100.0, 1) if pamt > 0 else None
        lim_d = _limit_pct(tk)
        if bpct is None or not (1.2 <= bpct <= lim_d - 0.5):
            continue
        if bamt < 8.0e6 and (y_pct is None or y_pct < 6.5):
            continue
        seen_disc.add(tk)
        blk = x.get("related_block")
        blk_str = ""
        if isinstance(blk, list):
            blk_str = "、".join(str(b.get("name") if isinstance(b, dict) else b) for b in blk[:2])
        elif isinstance(blk, dict):
            blk_str = str(blk.get("name") or "")
        elif isinstance(blk, str) and blk not in ("null", ""):
            blk_str = blk[:24]
        discoveries.append({
            "code": tk,
            "name": nm,
            "time": hhmm,
            "warn_name": wname,
            "bid_price": x.get("bid_price"),
            "bid_pct": bpct,
            "bid_amount_wan": round(bamt / 1e4, 0) if bamt > 0 else None,
            "yday_ratio_pct": y_pct,
            "block": blk_str or "盘前突发异动",
            "tip": wild_prefix + "昨晚池外新发酵：等 09:45 站稳分时均线且同板块有前排涨停助攻再考虑首板/弱转强跟随",
        })
        if len(discoveries) >= 8:
            break

    macro = overnight_macro(auction_day) if mode == "live_auction" else overnight_macro(auction_day, offline_only=True)
    if mode == "live_auction":
        traps = [i for i in items if "撤单诱多" in i.get("verdict", "")]
        strongs = [i for i in items if i.get("verdict") == "超预期" and i.get("allowed")]
        if traps:
            close_notify.emit_alert(
                "auction_trap",
                f"9:25 竞价试盘撤单钓鱼预警 ({len(traps)}只)",
                "；".join(f"{t['code']} {t['name']}: {t['action']}" for t in traps[:3]),
                level="critical",
            )
        if strongs:
            close_notify.emit_alert(
                "auction_strong",
                f"9:25 竞价超预期达标 ({len(strongs)}只)",
                "；".join(f"{s['code']} {s['name']}({s['auction_pct']:+.2f}%)" for s in strongs[:4]),
                level="info",
            )
    return {
        "plan_date": str(plan_day),
        "auction_date": str(auction_day),
        "checked_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "mode": mode,
        "mode_label": "9:25 终态集合竞价快照 + 9:15-9:25 试盘撤单监控" if mode == "live_auction" else "历史 T+1 开盘回溯（无当时竞价量比）",
        "prev_zt_median_pct": round(pool_med, 2) if pool_med is not None else None,
        "overnight": macro,
        "night_veto_review": plan_record.get("night_veto_review"),
        "items": items,
        "market_discoveries": discoveries,
    }


# ---------------------------------------------------------------- 4. T+1 Position Diagnostics


def _bars_for_holding(code, end):
    """Prefer local Parquet dump for A-shares (fast & works offline), fallback to REST history."""
    if close_market.DAILY.exists() and not str(code).startswith(("51", "56", "58", "15")):
        try:
            thscode = symbol(code)
            df = close_market.stock_rows(end - timedelta(days=140), end)
            sub = df[df["thscode"] == thscode].sort_values("d")
            if len(sub) >= 2:
                raw_bars = [
                    {"date": str(r.d), "open": float(r.o), "high": float(r.h), "low": float(r.l), "close": float(r.c)}
                    for r in sub.itertuples()
                ]
                return close_market.adjust_bars(code, raw_bars)
        except Exception:  # noqa: BLE001
            pass
    return close_market.adjust_bars(code, history(code, end, days=120))


def diagnose_holdings(positions, sentiment_state=None):
    """Evaluate open holdings for T+1 sell eligibility, fee-adjusted breakeven, stops, and next-day action."""
    end = cutoff()
    now = datetime.now(TZ)
    today = now.date()
    codes = [p["code"] for p in positions]
    live_intra = (
        optional(_fetch_live_intraday, codes, today)
        if (dtime(9, 30) <= now.time() <= dtime(15, 5))
        else None
    )
    live_auc = (
        optional(_fetch_live_auction, codes, today)
        if (not live_intra and now.time() >= dtime(9, 25))
        else None
    )
    defensive = sentiment_state in ("冰点候选", "退潮")
    pre_brake = close_notify.evaluate_account_brake()
    hold_loss_demon = any("心魔三" in a for a in ((pre_brake.get("demon_diagnosis") or {}).get("demon_alerts") or []))
    results = []
    for p in positions:
        code = p["code"]
        buy_date = p["buy_date"]
        buy_price = float(p["buy_price"])
        qty = int(p.get("shares") or 1000)
        init_qty = max(qty, int(p.get("initial_shares") or qty))
        realized_pnl = round(float(p.get("realized_pnl") or 0.0), 2)
        pattern = p.get("pattern") or "P1"
        bars = _bars_for_holding(code, end)
        held_bars = [b for b in bars if b["date"] >= buy_date.isoformat()]
        latest = bars[-1]
        sessions = get_trading_dates("cn", buy_date, max(end, today))
        held_days = max(0, len(sessions) - 1) if sessions is not None and len(sessions) else max(0, len(held_bars) - 1)
        can_sell = today > buy_date and (held_days >= 1 or end > buy_date)

        # Fee-adjusted breakeven: buy commission (min 5 RMB) + sell commission (min 5 RMB) + 5bp stamp + 10bp slip
        notional = buy_price * qty
        etf = code.startswith(("51", "56", "58", "15"))
        min_fee_pct = (10.0 / max(notional, 100.0)) * 100
        tax_slip_pct = 0.10 if etf else 0.15
        breakeven = round(buy_price * (1 + (max(0.06, min_fee_pct) + tax_slip_pct) / 100), 3)

        # True total-equity breakeven for remaining base shares after partial take-profit / T-trade realized_pnl
        entry_fee_rem = max(5.0, notional * 0.0003) * (qty / init_qty)
        rem_cost = notional + entry_fee_rem
        exit_rate = tax_slip_pct / 100.0
        net_at_risk = rem_cost - realized_pnl
        if net_at_risk <= 0:
            rem_breakeven = 0.0
        else:
            p_min_fee = (net_at_risk + 5.0) / (qty * (1.0 - exit_rate))
            p_prop_fee = net_at_risk / (qty * (1.0 - exit_rate - 0.0003))
            rem_breakeven = round(max(p_min_fee, p_prop_fee), 3)

        rules = PATTERN_RULES.get(pattern, PATTERN_RULES["P1"])
        mult = _scale(code)
        stop_pct = round(rules["stop"] * mult * (0.8 if defensive else 1.0) * (0.85 if hold_loss_demon else 1.0), 2)
        hard_stop = round(buy_price * (1 - stop_pct / 100), 3)
        peak = max([b["high"] for b in held_bars] or [buy_price])
        peak_gain = (peak / buy_price - 1) * 100
        if peak_gain >= 8 * mult:
            protect_stop = round(max(breakeven, peak * (1 - 0.04 * mult)), 3)
            stop_type = "移动止盈保护线"
        elif peak_gain >= 3.5 * mult:
            protect_stop = breakeven
            stop_type = "保本止损线（含最低5元佣金与税滑）"
        else:
            protect_stop = hard_stop
            stop_notes = []
            if defensive:
                stop_notes.append("退潮收紧")
            if hold_loss_demon:
                stop_notes.append("🪞心魔三防扛单收紧15%")
            stop_type = f"硬止损线（-{stop_pct:.1f}%{'·' + '·'.join(stop_notes) if stop_notes else ''}）"

        intra = (live_intra or {}).get(code)
        auc = (live_auc or {}).get(code)
        if intra and intra["last"] > 0:
            ref_price = intra["last"]
            ref_source = f"{today} 盘中实时(均线{intra['vwap']})"
            day_change = intra["now_pct"]
        elif auc and auc["price"] > 0:
            ref_price = auc["price"]
            ref_source = f"{today} 9:25 竞价"
            day_change = auc["pct"]
        else:
            ref_price = latest["close"]
            ref_source = f"{latest['date']} 收盘"
            day_change = round((latest["close"] / bars[-2]["close"] - 1) * 100, 2)
        net_pnl_pct = round((ref_price / breakeven - 1) * 100, 2)
        exit_gross = ref_price * qty
        exit_cost = max(5.0, exit_gross * 0.0003) + exit_gross * exit_rate
        floating_net_yuan = round(exit_gross - exit_cost - rem_cost, 2)
        total_net_yuan = round(realized_pnl + floating_net_yuan, 2)
        total_net_pct = round(total_net_yuan / max(buy_price * init_qty, 100.0) * 100, 2)
        weak_t1 = round(rules["weak_t1"] * mult, 2)

        # Volume-Price & BIAS5 Lock / Partial-Profit / Exit Signal on held bars
        closes_arr = [float(b["close"]) for b in bars[-25:]]
        ma5_h = sum(closes_arr[-5:]) / min(5, len(closes_arr)) if closes_arr else ref_price
        ma10_h = sum(closes_arr[-10:]) / min(10, len(closes_arr)) if closes_arr else ref_price
        bias5_h = round((ref_price / ma5_h - 1.0) * 100.0, 2) if ma5_h > 0 else 0.0
        bias_over = 13.5 if _limit_pct(code) >= 19.5 else 8.8
        if day_change >= _limit_pct(code) - 0.3:
            vp_signal = "🔒 涨停强势锁仓（不炸板一股不卖，炸板30分钟不回封止盈）"
        elif ref_price <= hard_stop or (can_sell and ref_price < ma10_h * 0.975 and day_change <= -2.5):
            vp_signal = "🚨 破位/触线清仓（赵老哥L2铁律：截断亏损绝不扛单）"
        elif bias5_h >= bias_over:
            vp_signal = f"⚖ 5日乖离超买(BIAS5 {bias5_h:+.1f}%)：冲高分批止盈一半，底仓沿5日线锁仓"
        elif intra and not intra["above_vwap"] and day_change < 0:
            vp_signal = "⚠ 盘中跌破分时均线(VWAP)：反抽不过均线执行去弱减仓"
        elif ref_price >= ma5_h and net_pnl_pct >= 1.5:
            vp_signal = f"🔒 线上多头锁仓（站稳5日线{ma5_h:.2f}，BIAS5 {bias5_h:+.1f}%未超买）"
        else:
            vp_signal = f"⚖ 均线观察（5日线{ma5_h:.2f}｜BIAS5 {bias5_h:+.1f}%）"

        if not can_sell:
            status = "T+0 锁仓期（今日不可卖）"
            if ref_price >= buy_price * 1.02:
                verdict, action = "日内达标/偏强", f"明日 T+1 若高开缩量冲板则坚定锁仓；平开把保护线移至保本价 {breakeven}"
            elif ref_price < buy_price:
                verdict, action = "日内转弱（先手浮亏）", f"明日 9:25 若低开 ≤{weak_t1:+.1f}% 或破 {hard_stop} 早盘第一时间去弱止损（L2铁律），禁补仓"
            else:
                verdict, action = "日内持平", f"明日 T+1 观察竞价强弱，防守线 {hard_stop}，保本价 {breakeven}"
        else:
            status = f"T+1 可卖（持有 {max(1, held_days)} 交易日）"
            if ref_price <= hard_stop:
                verdict, action = "触发硬止损", f"现价 {ref_price} 已跌破硬止损 {hard_stop}，无条件退出保护本金"
            elif peak_gain >= 3.5 * mult and ref_price <= protect_stop:
                verdict, action = "触发利润保护线", f"已回撤触及{stop_type} {protect_stop}，兑现离场防浮盈坐电梯变亏损"
            elif day_change <= weak_t1 and net_pnl_pct < 2.0:
                verdict, action = "不及预期（去弱）", f"表现 ≤{weak_t1:+.1f}% 弱于预期，早盘反抽不过分时均线即退出"
            elif day_change >= _limit_pct(code) - 0.3:
                verdict, action = "超预期（冲击涨停）", f"🔒 封单稳定则继续锁仓让利润奔跑；炸板不回封按 {protect_stop} 上方止盈"
            elif bias5_h >= bias_over and net_pnl_pct >= 5.0:
                verdict, action = "乖离偏高（分批止盈）", f"5日乖离达 {bias5_h:+.1f}% 短线一致性偏热，建议逢高兑现 50% 锁利，余仓按 {protect_stop} 锁仓"
            else:
                verdict, action = "符合预期", f"以 {protect_stop}（{stop_type}）为底线持有；{vp_signal}"
        if realized_pnl != 0:
            action += f"｜已记落袋 {realized_pnl:+.2f}元，底仓总权益保本线 {rem_breakeven}（禁因摊薄成本忽视纪律线）"
        if hold_loss_demon and "🔒" in vp_signal:
            action += "｜🪞心魔三纠偏：已触发锁仓信号，严禁赚1-2%早跑错失主升！"

        results.append({
            "code": code,
            "name": _stock_name(code),
            "buy_date": str(buy_date),
            "buy_price": buy_price,
            "shares": qty,
            "initial_shares": init_qty,
            "realized_pnl": realized_pnl,
            "pattern": pattern,
            "ref_price": ref_price,
            "ref_source": ref_source,
            "day_change_pct": day_change,
            "bias5_pct": bias5_h,
            "vp_signal": vp_signal,
            "breakeven_price": breakeven,
            "remaining_breakeven": rem_breakeven,
            "net_pnl_pct": net_pnl_pct,
            "floating_net_yuan": floating_net_yuan,
            "total_net_pnl_yuan": total_net_yuan,
            "total_net_pnl_pct": total_net_pct,
            "hard_stop": hard_stop,
            "active_stop": protect_stop,
            "stop_type": stop_type,
            "t1_status": status,
            "verdict": verdict,
            "action": action,
        })
    stop_hits = [r for r in results if r["verdict"] in ("触发硬止损", "触发利润保护线")]
    if stop_hits and dtime(9, 25) <= now.time() <= dtime(15, 5):
        close_notify.emit_alert(
            "holding_stop",
            f"T+1 持仓触发纪律防守线 ({len(stop_hits)}只)",
            "；".join(f"{r['code']} {r['name']}: {r['action']}" for r in stop_hits[:3]),
            level="critical",
        )
    brake = close_notify.evaluate_account_brake(open_holdings_diag=results)
    return {"checked_at": now.isoformat(timespec="seconds"), "sentiment_state": sentiment_state, "account_brake": brake, "items": results}


# ---------------------------------------------------------------- 5. Canonical cross-day theme taxonomy

CANONICAL_FAMILIES = (
    ("AI智能体与算力", ("AI智能体", "智能体", "AI应用", "大模型", "算力", "算力租赁", "数据中心", "液冷", "CPO", "光模块", "AI语料", "多模态", "Sora", "字节豆包", "豆包", "微信小店", "AI眼镜")),
    ("人形机器人", ("机器人", "人形机器人", "减速器", "丝杠", "灵巧手", "传感器", "具身智能", "机器人电池", "机器视觉")),
    ("网络与抗量子安全", ("抗量子密码", "量子科技", "量子通信", "网络安全", "数据安全", "AI安全", "信创", "国产软件", "密码")),
    ("半导体与光刻机", ("芯片", "半导体", "光刻机", "光刻胶", "先进封装", "存储芯片", "存储测试", "第三代半导体", "EDA", "半导体供应链")),
    ("固态与新能源电池", ("固态电池", "固态电池材料", "电解质", "锂电池", "钠电池", "储能", "光伏", "风电")),
    ("央企国资与并购重组", ("央企", "央企背景", "地方国资", "国企改革", "财政部实控", "并购重组", "股权转让", "实控人变更", "资产注入")),
    ("低空经济与商业航天", ("低空经济", "飞行汽车", "无人机", "商业航天", "卫星导航", "卫星互联网", "军工")),
    ("大消费与冰雪首发", ("首发经济", "冰雪经济", "零售", "百货", "食品饮料", "预制菜", "免税", "旅游", "跨境电商", "银发经济", "谷子经济", "IP经济")),
    ("脑机与医药创新", ("脑机接口", "创新药", "中药", "医疗器械", "AI医疗", "细胞免疫")),
    ("稀土与有色化工", ("稀土", "稀土永磁", "黄金", "铜", "小金属", "磷化工", "氟化工")),
)


def canonical_clusters_for_tags(valid_tags):
    """Deterministic domain synonym grouping so historical archives align across days without drift."""
    clusters, used = [], set()
    for theme_name, keywords in CANONICAL_FAMILIES:
        matched = [
            t for t in valid_tags
            if t not in used and any(t == kw or (len(kw) >= 2 and kw in t) for kw in keywords)
        ]
        if len(matched) >= 2 or (len(matched) == 1 and matched[0] != theme_name and len(matched[0]) >= 3):
            used.update(matched)
            clusters.append({"theme": theme_name, "tags": sorted(matched), "logic": "统一主线词典归并"})
    return clusters


# ---------------------------------------------------------------- 6. v0.2 Veto, Dragon-Tiger & Radar

VETO_RE = re.compile(r"(立案|调查|留置|行政处罚|违规担保|退市风险|终止上市|停牌核查|财务造假|大幅减持|清仓式减持|限售股解禁)")


@lru_cache(maxsize=1)
def _name_index():
    return dict(load_stock_names())


def _stock_name(code):
    c = str(code or "")[:6]
    hit = _name_index().get(c)
    if hit:
        return hit
    from stocklab.services.close_report import name_for

    try:
        n = name_for(symbol(c))
        return None if "." in str(n) else n
    except ValueError:
        return None


def _dragon_tiger_map(day):
    all_data = optional(fetch, "a-share/special-data/dragon-tiger-list", {"board_type": "all", "date": day.isoformat()}, 21600) or {}
    hm_data = optional(fetch, "a-share/special-data/dragon-tiger-list", {"board_type": "hot_money", "date": day.isoformat()}, 21600) or {}
    if all_data.get("trade_date") and all_data.get("trade_date") != day.isoformat():
        return {}
    by_code = {}
    for x in all_data.get("stock_items") or []:
        c = str(x.get("ticker") or "")
        if not re.fullmatch(r"\d{6}", c):
            continue
        prev = by_code.get(c)
        if prev and prev.get("range_days") == 1 and x.get("range_days") != 1:
            continue
        by_code[c] = {
            "range_days": x.get("range_days") or 1,
            "net_yi": round(float(x.get("net_value") or 0) / 1e8, 3),
            "net_rate_pct": round(float(x.get("net_rate") or 0) * 100, 2),
            "buy_value": float(x.get("buy_value") or 0),
            "amount": float(x.get("amount") or 0),
            "org_net_wan": round(float(x.get("org_net_value") or 0) / 1e4, 1),
            "org_buy_num": int(x.get("org_buy_num") or 0),
            "org_sell_num": int(x.get("org_sell_num") or 0),
            "hm_net_wan": round(float(x.get("hot_money_net_value") or 0) / 1e4, 1),
            "hot_rank": x.get("hot_rank"),
            "concepts": [
                str(cp.get("name")).strip()
                for cp in (x.get("concept_list") or [])
                if isinstance(cp, dict) and cp.get("name")
            ],
            "hm_names": [],
            "desks": [],
            "dominant_desk": False,
        }
    for hm in hm_data.get("hot_money_items") or []:
        desk_name = str(hm.get("name") or "").strip()
        for row in hm.get("rows") or []:
            c = str(row.get("ticker") or "")
            if c in by_code and desk_name:
                val = float(row.get("hot_money_item_net_value") or 0)
                rate = float(row.get("hot_money_item_net_rate") or 0)
                if desk_name not in by_code[c]["hm_names"]:
                    by_code[c]["hm_names"].append(desk_name)
                by_code[c]["desks"].append(f"{desk_name}({val / 1e4:+.0f}万)")
                buy_v = by_code[c]["buy_value"]
                if rate >= 0.12 or (buy_v > 0 and val >= 0.48 * buy_v):
                    by_code[c]["dominant_desk"] = True
    return by_code


def _lhasa_count(code, day):
    try:
        thscode = symbol(code)
    except ValueError:
        return 0
    data = optional(fetch, "a-share/special-data/dragon-tiger-stock-institution", {"thscode": thscode, "date": day.isoformat()}, 21600) or {}
    for item in data.get("item") or []:
        buys = item.get("buy_departments") or []
        return sum("拉萨" in str(d.get("name") or "") for d in buys)
    return 0


def _monitor_map(day):
    day_ms = int(datetime.combine(day, dtime(), TZ).timestamp() * 1000)
    out = {}
    for pg in (1, 2):
        data = optional(fetch, "a-share/special-data/abnormal-monitor-list", {"state": "current", "page": pg, "size": 30}, 3600) or {}
        for x in data.get("item") or []:
            ths = str(x.get("thscode") or "")
            code = ths[:6]
            if not re.fullmatch(r"\d{6}", code) or code in out:
                continue
            start_ms = int(x.get("start_date_ms") or 0)
            end_ms = x.get("end_date_ms")
            if start_ms <= day_ms + 86399999 and (end_ms is None or int(end_ms) >= day_ms):
                s_str = datetime.fromtimestamp(start_ms / 1000, TZ).strftime("%Y-%m-%d") if start_ms else ""
                e_str = datetime.fromtimestamp(int(end_ms) / 1000, TZ).strftime("%Y-%m-%d") if end_ms else "未定"
                out[code] = {
                    "code": code,
                    "name": str(x.get("name") or _stock_name(code) or ""),
                    "type": x.get("monitor_type"),
                    "label": x.get("monitor_label") or "重点监控",
                    "window": f"{s_str}~{e_str}",
                }
        if not ((data.get("pagination") or {}).get("has_next")):
            break
    return out


def _anomaly_stock_map(codes, is_latest):
    if not is_latest or not codes:
        return {}
    thscodes = []
    for c in dict.fromkeys(codes):
        try:
            thscodes.append(symbol(c))
        except ValueError:
            continue
    out = {}
    for i in range(0, len(thscodes), 45):
        data = optional(fetch, "a-share/special-data/anomaly-analysis-stock", {"thscodes": ",".join(thscodes[i : i + 45])}, 1800) or {}
        for x in data.get("item") or []:
            c = str(x.get("thscode") or "")[:6]
            if re.fullmatch(r"\d{6}", c):
                out[c] = {
                    "tag": x.get("tag_name"),
                    "keywords": x.get("keyword_list") or [],
                    "content": str(x.get("analysis_content") or "")[:120],
                }
    return out


def enrich_v2(day, candidates, today_rows=None, hs300_ret10=0.0, hs300_ret30=0.0, recent_rows=None, seal_by_code=None, themes=None):
    """Attach v0.2+ forensic Dragon-Tiger tags, sector index resonance, free-float turnover %, exact abnormal price caps, chip pressure, and vetoes."""
    from stocklab.services import close_forensics as cf

    is_latest = day == cutoff()
    dt_map = _dragon_tiger_map(day)
    mon_map = _monitor_map(day) if is_latest else {}
    sector_res = cf.evaluate_sector_resonance(themes, is_latest=is_latest) if themes else {}
    row_by_code, close_by_code, amt_by_code = {}, {}, {}
    if today_rows is not None and len(today_rows):
        for r in today_rows.itertuples():
            row_by_code[r.code] = r
            close_by_code[r.code] = float(getattr(r, "c", None) or getattr(r, "ac", 0) or 0)
            amt_by_code[r.code] = float(getattr(r, "amt", 0) or 0)

    hist_by_code, median_amt_by_code = {}, {}
    if recent_rows is not None and len(recent_rows):
        for code_k, g in recent_rows.groupby("code"):
            hist_by_code[code_k] = g
            if "amt" in g.columns and len(g) >= 10:
                median_amt_by_code[code_k] = float(g["amt"].tail(60).median() or 0.0)
    bench_series = cf.fetch_benchmark_closes(day) if (is_latest and hist_by_code) else {}
    hot_map = cf.fetch_hot_stock_map(day, is_latest=is_latest)
    daily_pack = cf.fetch_daily_ladder_ipo_and_futures(day, is_latest=is_latest)

    cand_codes = [c["code"] for c in candidates]
    dna_map = cf.compute_stock_limit_up_dna_batch(cand_codes, day)
    anom_map = _anomaly_stock_map(cand_codes, is_latest)
    fin_map = cf.batch_financials_and_mcap(
        cand_codes, close_by_code, amt_by_code, seal_by_code, median_amt_by_code=median_amt_by_code, is_latest=is_latest
    )
    overhang_map = cf.check_ongoing_overhang(cand_codes, day, is_latest=is_latest)

    extra_genes = {}
    for c_k, dt_v in dt_map.items():
        if dt_v.get("concepts"):
            extra_genes.setdefault(c_k, []).extend(dt_v["concepts"])
    for c_k, an_v in anom_map.items():
        if an_v.get("keywords"):
            extra_genes.setdefault(c_k, []).extend(an_v["keywords"])
    if extra_genes:
        cf.update_concept_gene_map(extra_code_tags=extra_genes)

    # Pre-audit all Dragon-Tiger listed candidate seats in 4-thread parallel (fast ~4x speedup)
    uniq_dt_codes = [ck for ck in dict.fromkeys(cand_codes) if ck in dt_map]

    def _audit_one(ck):
        r_one = row_by_code.get(ck)
        b_num = int(getattr(r_one, "board", 1) or 1) if r_one is not None else 1
        return ck, cf.inspect_stock_seats(
            ck, day, dt_map.get(ck), board_num=b_num, lhasa_override=_lhasa_count(ck, day), fetch_fn=fetch
        )

    seat_audit_map = dict(parallel_map(_audit_one, uniq_dt_codes, max_workers=4))

    for c in candidates:
        code = c["code"]
        vetoes, warnings = [], []
        mon = mon_map.get(code)
        if mon:
            if mon["type"] in (1, 2) or "严重" in str(mon["label"]):
                vetoes.append(f"官方{mon['label']}监控期")
            else:
                warnings.append(f"官方{mon['label']}")

        r = row_by_code.get(code)
        abn_info = cf.compute_stock_abnormal_and_chips(code, hist_by_code.get(code), bench_series) if code in hist_by_code else None
        if abn_info:
            dev10 = abn_info["dev10_pct"]
            dev30 = abn_info["dev30_pct"]
            safe_pct = abn_info["safe_max_pct"]
            safe_px = abn_info["safe_max_price"]
            c["abnormal_tag"] = abn_info["abnormal_tag"]
            c["safe_max_pct"] = safe_pct
            c["safe_max_price"] = safe_px
            c["abn_triggers_10d"] = abn_info["abn_triggers_10d"]
            c["chip_tag"] = abn_info["chip_tag"]
            c["overhead_chip_pct"] = abn_info["overhead_chip_pct"]
            c["chip_score_delta"] = abn_info["chip_score_delta"]
            if safe_pct is not None and safe_pct <= 0.0:
                vetoes.append(abn_info["abnormal_tag"])
            elif safe_pct is not None and safe_pct < _limit_pct(code):
                warnings.append(abn_info["abnormal_tag"])
        else:
            dev10 = round(float(r.ret10) - (hs300_ret10 or 0.0), 1) if r is not None and r.ret10 == r.ret10 else None
            dev30 = round(float(r.ret30) - (hs300_ret30 or 0.0), 1) if r is not None and r.ret30 == r.ret30 else None

        if (dev10 is not None and dev10 >= 95) or (dev30 is not None and dev30 >= 190):
            if not any("严重异动" in v for v in vetoes):
                vetoes.append(f"严重异动阈值边缘(10日偏离{dev10 or 0:+.0f}%/30日{dev30 or 0:+.0f}%)")
        elif (dev10 is not None and dev10 >= 80) or (dev30 is not None and dev30 >= 160):
            if not any("异动" in w for w in warnings):
                warnings.append(f"异动偏离预警(10日{dev10 or 0:+.0f}%)")

        anom = anom_map.get(code)
        if anom and VETO_RE.search(anom["content"]):
            hit = VETO_RE.search(anom["content"]).group(1)
            vetoes.append(f"异动排雷命中「{hit}」")

        fin = fin_map.get(code) or {}
        c["mcap_yi"] = fin.get("mcap_yi")
        c["free_float_mcap_yi"] = fin.get("free_float_mcap_yi")
        c["turnover_pct"] = fin.get("turnover_pct")
        c["free_turnover_pct"] = fin.get("free_turnover_pct")
        c["seal_mcap_pct"] = fin.get("seal_mcap_pct")
        if fin.get("fin_veto") and fin.get("fin_flag"):
            vetoes.append(fin["fin_flag"])
        elif fin.get("fin_flag"):
            warnings.append(fin["fin_flag"])
        if fin.get("float_warn"):
            warnings.append(fin["float_warn"])

        # Volume-Price Ladder & Technical Indicator Engine (放量/缩量/锁仓/加速/BIAS5/MACD空中加油)
        vp_info = (
            cf.compute_volume_price_and_indicators(
                code,
                hist_by_code.get(code),
                board_num=int(getattr(r, "board", 0) or 0) if r is not None else 0,
                yizi=bool(getattr(r, "yizi", False)) if r is not None else False,
                seal_money=float((seal_by_code or {}).get(code) or 0.0),
                free_turnover_pct=fin.get("free_turnover_pct") or fin.get("turnover_pct"),
            )
            if code in hist_by_code
            else None
        )
        if vp_info:
            c["vp_pattern"] = vp_info["vp_pattern"]
            c["vp_next_rule"] = vp_info["vp_next_rule"]
            c["lock_signal"] = vp_info["lock_signal"]
            c["vol_ratio_5d"] = vp_info["vol_ratio_5d"]
            c["prev_vol_mult"] = vp_info["prev_vol_mult"]
            c["bias5_pct"] = vp_info["bias5_pct"]
            c["macd_state"] = vp_info["macd_state"]
            c["rsi6"] = vp_info["rsi6"]
            c["vp_score_delta"] = vp_info["vp_score_delta"]
            if "🚨" in vp_info["vp_pattern"]:
                warnings.append(vp_info["vp_pattern"])

        sec = sector_res.get(c.get("theme"))
        if sec:
            c["sector_tag"] = sec["tag"]
            c["sector_score_delta"] = sec["score_delta"]
            if sec["score_delta"] < 0:
                warnings.append(sec["tag"])

        hot_info = hot_map.get(code)
        hrk = hot_info["rank"] if hot_info else None
        c["hot_rank"] = hrk
        b_num_c = int(getattr(r, "board", 1) or 1) if r is not None else 1
        eff_to = fin.get("free_turnover_pct") or fin.get("turnover_pct") or 0.0
        if hrk is not None and hrk <= 5 and (eff_to >= 25.0 or b_num_c >= 3 or c["pattern"] == "P5"):
            warnings.append(f"🔥 全网热榜第{hrk}名散户极度拥挤(防人声鼎沸次日兑现)")

        for ov_flag in overhang_map.get(code) or []:
            if "解禁" in ov_flag:
                vetoes.append(ov_flag)
            else:
                warnings.append(ov_flag)

        dt = dt_map.get(code)
        seat_audit = seat_audit_map.get(code) or cf.inspect_stock_seats(code, day, None)
        seat_tag = seat_audit["seat_tag"]
        if dt is not None:
            dt["toxic_level"] = seat_audit["toxic_level"]
            dt["toxic_flags"] = seat_audit["toxic_flags"]
            dt["buy_depts"] = seat_audit["buy_depts"]
            dt["sell_depts"] = seat_audit["sell_depts"]
        for tf in seat_audit["toxic_flags"]:
            if tf not in warnings:
                warnings.append(tf)

        dna_info = dna_map.get(code) or {}
        if dna_info:
            c["dna_badge"] = dna_info["dna_badge"]
            c["dna_score_delta"] = dna_info["dna_score_delta"]
            c["seal_success_pct"] = dna_info["seal_success_pct"]
            c["avg_next_open_pct"] = dna_info["avg_next_open_pct"]
            if "渣男股" in str(dna_info.get("dna_badge") or ""):
                warnings.append(dna_info["dna_badge"])

        c["seat_tag"] = seat_tag
        c["seat_score_delta"] = seat_audit["seat_score_delta"]
        c["toxic_level"] = seat_audit["toxic_level"]
        c["dragon_tiger"] = dt
        c["dev10_pct"] = dev10
        c["dev30_pct"] = dev30
        c["veto"] = bool(vetoes)
        c["risk_flags"] = vetoes + warnings
        if vetoes:
            c["allowed"] = False
            c["status"] = "排雷否决：" + "；".join(vetoes)
            if c.get("plan"):
                c["plan"]["entry"]["max_pos_pct"] = 0.0
        elif seat_audit["toxic_level"] == "severe" and c.get("plan"):
            c["allowed"] = False
            c["status"] = "恶劣席位拦截：" + "；".join(seat_audit["toxic_flags"][:2])
            c["plan"]["entry"]["max_pos_pct"] = 0.0
        elif warnings and c.get("allowed") and c.get("plan"):
            base_pos = build_plan(code, c["pattern"], "", True)["entry"]["max_pos_pct"]
            c["plan"]["entry"]["max_pos_pct"] = round(base_pos * 0.5, 1)

    # M3: Non-limit-up large-capacity trend cores (>= 2B RMB or top 2% turnover, strong gain, above MA20)
    cores = []
    if today_rows is not None and len(today_rows):
        amt_cut = max(2.0e9, float(today_rows["amt"].quantile(0.98)))
        sub = today_rows[
            (~today_rows["zt"].astype(bool))
            & (today_rows["amt"] >= amt_cut)
            & (today_rows["ac"] > today_rows["ma20"])
            & (today_rows["ret"] >= today_rows["band"] * 45)
        ].sort_values("amt", ascending=False)
        core_codes = [r.code for r in sub.head(8).itertuples()]
        core_anom = _anomaly_stock_map(core_codes, is_latest)
        for r in sub.head(8).itertuples():
            an = core_anom.get(r.code) or {}
            cores.append({
                "code": r.code,
                "name": an.get("tag") and None or _stock_name(r.code),
                "ret_pct": round(float(r.ret), 2),
                "amount_yi": round(float(r.amt) / 1e8, 2),
                "dev10_pct": round(float(r.ret10) - (hs300_ret10 or 0.0), 1) if r.ret10 == r.ret10 else None,
                "keywords": an.get("keywords") or [],
                "note": an.get("content") or "大容量趋势中军（大涨未封板，站稳MA20）",
            })

    # Emerging theme & attention radar (skyrocket list + sharp-rise anomaly keywords; new-concepts is internal-only)
    new_concepts = []
    sky_raw = optional(fetch, "a-share/special-data/skyrocket-list", {"period": "day", "limit": 12}, 900) if is_latest else None
    skyrocket = []
    for x in ((sky_raw or {}).get("item") or [])[:10]:
        c = str(x.get("ticker") or "")
        r = row_by_code.get(c)
        skyrocket.append({
            "code": c,
            "name": x.get("name"),
            "rank": x.get("rank"),
            "rank_change": x.get("rank_change"),
            "ret_pct": round(float(r.ret), 2) if r is not None else None,
            "is_zt": bool(r.zt) if r is not None else False,
        })
    anom_all = optional(fetch, "a-share/special-data/anomaly-analysis-list", {"tag_codes": "SHARP_RISE,RAPID_RALLY"}, 900) if is_latest else None
    kw_counts = {}
    for x in (anom_all or {}).get("item") or []:
        for kw in x.get("keyword_list") or []:
            k = str(kw).strip()[:20]
            if k:
                kw_counts[k] = kw_counts.get(k, 0) + 1
    emerging_keywords = [{"keyword": k, "count": n} for k, n in sorted(kw_counts.items(), key=lambda kv: -kv[1])[:10]]
    hot_stocks = []
    for tk_h, h_obj in sorted(hot_map.items(), key=lambda kv: kv[1]["rank"])[:15]:
        r_h = row_by_code.get(tk_h)
        hot_stocks.append({
            "code": tk_h,
            "name": h_obj.get("name") or _stock_name(tk_h),
            "rank": h_obj["rank"],
            "rank_change": h_obj.get("rank_change"),
            "ret_pct": round(float(r_h.ret), 2) if r_h is not None else None,
            "is_zt": bool(r_h.zt) if r_h is not None else False,
        })
    ex_monitors = [
        m_v for m_v in mon_map.values()
        if m_v.get("name") and "ST" not in str(m_v.get("name")).upper()
    ][:12]
    return {
        "capacity_cores": cores,
        "new_concepts": new_concepts,
        "new_concepts_note": None if new_concepts else "官方新增概念为端内专用接口或当日无返回，已由大涨异动关键词与飙升榜替代",
        "skyrocket": skyrocket,
        "hot_stocks": hot_stocks,
        "limit_up_ladder": daily_pack.get("limit_up_ladder") or [],
        "ladder_diagnosis": daily_pack.get("ladder_diagnosis") or {},
        "exchange_monitors": ex_monitors,
        "ipo_calendar": daily_pack.get("ipo_calendar") or [],
        "futures_macro": daily_pack.get("futures_macro") or {},
        "emerging_keywords": emerging_keywords,
    }


# ---------------------------------------------------------------- 7. 09:45 Opening Follow-Through Verification


def _fetch_live_intraday(codes, session_day):
    now = datetime.now(TZ)
    if session_day != now.date() or now.time() < dtime(9, 40):
        return None
    thscodes = []
    for c in dict.fromkeys(codes):
        try:
            thscodes.append(symbol(c))
        except ValueError:
            continue
    if not thscodes:
        return None
    items, stamp = {}, None
    for i in range(0, len(thscodes), 80):
        data = fetch("a-share/prices/snapshot", {"thscodes": ",".join(thscodes[i : i + 80])}, 120, refresh=True)
        stamp = stamp or data.get("timestamp")
        for x in data.get("item") or []:
            c = str(x.get("ticker") or "")
            try:
                o, h, lo, last, prev, vol, amt = (
                    float(x[k])
                    for k in ("open_price", "high_price", "low_price", "last_price", "prev_price", "volume", "turnover")
                )
            except (KeyError, TypeError, ValueError):
                continue
            if re.fullmatch(r"\d{6}", c) and prev > 0 and last > 0 and vol > 0:
                vwap = amt / vol if lo <= amt / vol <= h else (h + lo + last) / 3
                items[c] = {
                    "open": round(o, 3),
                    "last": round(last, 3),
                    "vwap": round(vwap, 3),
                    "open_pct": round((o / prev - 1) * 100, 2),
                    "now_pct": round((last / prev - 1) * 100, 2),
                    "from_open_pct": round((last / o - 1) * 100, 2) if o > 0 else 0.0,
                    "above_vwap": last >= vwap - 0.002,
                    "yizi": lo >= round(prev * (1 + _limit_pct(c) / 100) + 1e-9, 2) - 0.001,
                }
    if not items or not stamp or datetime.fromtimestamp(int(stamp) / 1000, TZ).date() != session_day:
        return None
    return items


def _historical_followthrough(codes, session_day):
    if not close_market.DAILY.exists():
        return None
    rows = close_market.stock_rows(session_day - timedelta(days=10), session_day)
    rows = rows[rows["d"] == session_day]
    if rows.empty:
        return None
    want = set(codes)
    out = {}
    for r in rows.itertuples():
        c = r.thscode[:6]
        if c in want and r.v > 0:
            raw_vwap = (r.amt or 0) / r.v
            vwap = raw_vwap if r.l <= raw_vwap <= r.h else (r.h + r.l + r.c) / 3
            out[c] = {
                "open": round(float(r.o), 3),
                "last": round(float(r.c), 3),
                "vwap": round(float(vwap), 3),
                "open_pct": round(float(r.open_ret), 2),
                "now_pct": round(float(r.ret), 2),
                "from_open_pct": round((float(r.c) / float(r.o) - 1) * 100, 2) if r.o > 0 else 0.0,
                "above_vwap": float(r.c) >= vwap - 0.002,
                "yizi": bool(r.yizi and r.zt),
            }
    return out or None


def check_opening(plan_record):
    """09:45 follow-through check: detect high-open bull traps vs genuine VWAP support after 09:26 auction."""
    plan_day = date.fromisoformat(str(plan_record["date"])[:10])
    session_day = optional(get_next_trading_date, "cn", plan_day)
    if not session_day:
        raise DataFetchError("无法确定下一交易日")
    cands = _collect_plan_targets(plan_record)
    pool_map = plan_record.get("pool") or {}
    auc_items = {x["code"]: x["verdict"] for x in ((plan_record.get("auction_review") or {}).get("items") or [])}
    codes = [c["code"] for c in cands] + list(pool_map.keys())
    quotes = optional(_fetch_live_intraday, codes, session_day)
    mode = "live_0945"
    if quotes is None:
        quotes = _historical_followthrough(codes, session_day)
        mode = "historical_eod"
    if not quotes:
        raise DataFetchError(f"{session_day} 09:45 盘中承接快照尚未就绪")

    items = []
    for c in cands:
        code = c["code"]
        cname = c.get("name") or _stock_name(code)
        q = quotes.get(code)
        auc_v = auc_items.get(code, "未核对")
        if not q:
            items.append({"code": code, "name": cname, "pattern": c["pattern"], "auction_verdict": auc_v, "verdict": "无快照"})
            continue
        lim = _limit_pct(code)
        if q["yizi"]:
            verdict, action = "一字封死无买点", "维持未成交记录，不追后排"
        elif q["now_pct"] >= lim - 0.15:
            verdict, action = "封板晋级确认", "承接极强已封板；仅跟踪炸板风险"
        elif q["open_pct"] >= 1.5 and (q["from_open_pct"] <= -2.0 or q["now_pct"] < 0) and not q["above_vwap"]:
            verdict, action = "高开跳水证伪（诱多）", "跌破开盘价与分时均价线，竞价强信号证伪，严禁买入/持仓逢反抽去弱"
        elif q["above_vwap"] and q["now_pct"] > 0 and q["from_open_pct"] >= -0.5:
            verdict, action = "站稳均线承接有效", "价格位于分时均线之上，竞价预期得到盘中承接确认"
        elif not q["above_vwap"] and q["now_pct"] <= 0:
            verdict, action = "水下走弱放弃", "位于分时均线下方且翻绿，无承接放弃"
        else:
            verdict, action = "分歧换手观察", f"围绕分时均价 {q['vwap']} 震荡，以均线得失为准"
        if not c.get("allowed", True) and verdict in ("封板晋级确认", "站稳均线承接有效"):
            action = f"盘后门控/排雷已屏蔽（{c.get('status')}），仅作样本验证"
        items.append({
            "code": code,
            "name": cname,
            "pattern": c["pattern"],
            "auction_verdict": auc_v,
            "open_pct": q["open_pct"],
            "now_pct": q["now_pct"],
            "from_open_pct": q["from_open_pct"],
            "last_price": q["last"],
            "vwap": q["vwap"],
            "above_vwap": q["above_vwap"],
            "verdict": verdict,
            "action": action,
        })
    trap_cnt = sum("跳水证伪" in x.get("verdict", "") for x in items)
    ok_cnt = sum(x.get("verdict") in ("封板晋级确认", "站稳均线承接有效") for x in items)
    if mode == "live_0945" and (trap_cnt or ok_cnt):
        close_notify.emit_alert(
            "opening_0945",
            f"09:45 均线承接复核：确认 {ok_cnt} 只 / 诱多跳水 {trap_cnt} 只",
            "；".join(f"{x['code']} {x['name']}->{x['verdict']}" for x in items[:4] if x.get("verdict") != "无快照"),
            level="warn" if trap_cnt else "info",
        )
    return {
        "plan_date": str(plan_day),
        "session_date": str(session_day),
        "checked_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "mode": mode,
        "mode_label": "09:45 盘中分时均线承接快照" if mode == "live_0945" else "历史 T+1 日内/收盘承接回溯",
        "confirmed_count": ok_cnt,
        "trap_count": trap_cnt,
        "items": items,
    }


# ---------------------------------------------------------------- 8. 00:00 Midnight Bad-Announcement Veto & M1 Overnight Macro

NIGHT_VETO_RE = re.compile(
    r"(减持|立案|调查|留置|行政处罚|监管工作函|关注函|警示函|问询函|违规担保|"
    r"退市风险|终止上市|停牌核查|财务造假|业绩预亏|业绩大幅下降|限售股解禁|重大诉讼|账户冻结|债务违约)"
)
NIGHT_SAFE_RE = re.compile(r"(不减持|未减持|终止减持|提前终止减持|不存在违规担保|未收到.{0,6}立案)")

OVERNIGHT_SYMBOLS = {
    "IXIC": ("^IXIC", "纳斯达克"),
    "SPX": ("^GSPC", "标普500"),
    "CHA50CFD": ("FXI", "海外中国大盘(FXI)"),
    "HSI": ("^HSI", "恒生指数"),
    "HSTECH": ("HSTECH.HK", "恒生科技"),
    "USDCNH": ("USDCNH=X", "离岸人民币"),
    "VIX": ("^VIX", "VIX恐慌"),
}


def check_night_announcements(plan_record, refresh=True):
    """Scan post-close (15:00 -> T+1 09:25) stock news/announcements for sudden bad-news vetoes."""
    plan_day = date.fromisoformat(str(plan_record["date"])[:10])
    next_day = optional(get_next_trading_date, "cn", plan_day) or (plan_day + timedelta(days=1))
    after_dt = datetime.combine(plan_day, dtime(15, 0), TZ)
    before_dt = min(datetime.now(TZ), datetime.combine(next_day, dtime(9, 25), TZ))
    after_ms = int(after_dt.timestamp() * 1000)
    before_ms = int(before_dt.timestamp() * 1000)

    cands = _collect_plan_targets(plan_record)
    allowed_set = set(plan_record.get("allowed_patterns") or [])
    by_code = {}
    for c in cands:
        if c.pop("night_veto", None):
            c["risk_flags"] = [f for f in (c.get("risk_flags") or []) if not str(f).startswith("晚间公告")]
            if not c["risk_flags"]:
                c["veto"] = False
                ok = (c["pattern"] in allowed_set) if allowed_set else True
                c["allowed"] = ok
                c["status"] = "允许观察" if ok else f"屏蔽：{plan_record.get('state') or ''} 默认不研究 {c.get('pattern_name') or c['pattern']}"
                c["plan"] = build_plan(c["code"], c["pattern"], plan_record.get("state") or "", ok)
        c.setdefault("veto", False)
        by_code.setdefault(c["code"], []).append(c)

    def _scan_night_code(item_pair):
        from stocklab.services import close_forensics as cf

        code, rows = item_pair
        try:
            ths = symbol(code)
        except ValueError:
            return None
        matched = None
        minor_warn = None
        raw_name = str(rows[0].get("name") or "").replace("*ST", "").replace("ST", "").strip()
        name_core = re.sub(r"[ＡＢABab\-－\s]+$", "", raw_name)
        direct_prefixes = ("关于", "公司", "控股股东", "实际控制人", "持股", "收到", "董事会")

        # 1. Primary authoritative scan: official exchange filings (news/notice/list + news/notice/detail)
        notices = optional(
            fetch,
            "news/notice/list",
            {"thscode": ths, "ctime": "0", "limit": 10, "classify": "all"},
            300,
            refresh,
        ) or {}
        plan_d_str = str(plan_day)
        for nt in notices.get("items") or []:
            nd = str(nt.get("date") or "")[:10]
            title = str(nt.get("title") or "").strip()
            t_raw = nt.get("time")
            if not title:
                continue
            ts_nt = None
            if t_raw is not None:
                try:
                    val_t = float(str(t_raw))
                    ts_nt = int(val_t * 1000) if val_t < 1e11 else int(val_t)
                except ValueError:
                    ts_nt = None
            if ts_nt is not None:
                if not (after_ms <= ts_nt <= before_ms):
                    continue
            elif not nd or nd < plan_d_str:
                continue
            if NIGHT_SAFE_RE.search(title):
                continue
            m = NIGHT_VETO_RE.search(title)
            if m:
                detail_txt = cf.inspect_notice_detail(nt.get("seq"), fetch_fn=fetch)
                kw = m.group(1)
                if kw == "减持":
                    pct_m = cf.MINOR_REDUCE_PCT_RE.search(title + " " + detail_txt)
                    is_major = any(k in (title + detail_txt) for k in ("控股股东", "实际控制人", "5%以上"))
                    if pct_m and float(pct_m.group(1)) <= 0.15 and not is_major:
                        minor_warn = f"晚间正式公告高管零星减持(≤{pct_m.group(1)}%)：{title[:30]}"
                        continue
                pub_at = datetime.fromtimestamp(ts_nt / 1000, TZ).isoformat(timespec="minutes") if ts_nt else nd
                matched = {
                    "code": code,
                    "name": rows[0].get("name"),
                    "keyword": kw,
                    "source": "交易所正式公告",
                    "title": (title + (f"｜解读：{detail_txt[:45]}" if detail_txt else ""))[:110],
                    "published_at": pub_at,
                }
                break

        # 2. Secondary net: stock news timeline
        if not matched:
            data = optional(
                fetch,
                "news/stock/timeline-list",
                {"thscode": ths, "offset": "first", "size": 15},
                300,
                refresh,
            ) or {}
            for item in data.get("items") or []:
                ts = item.get("publish_time_ms")
                title = str(item.get("title") or "").strip()
                summary = str(item.get("summary") or "").strip()
                if not ts or not title:
                    continue
                ts_int = int(ts)
                if not (after_ms <= ts_int <= before_ms):
                    continue
                has_subject = (
                    code in title
                    or (len(name_core) >= 2 and name_core in title)
                    or title.startswith(direct_prefixes)
                )
                if not has_subject:
                    continue
                other_title_codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", title)) - {code}
                if other_title_codes and code not in title and not (len(name_core) >= 2 and title.startswith(name_core)):
                    continue
                for clause in re.split(r"[；;！!。\n｜|]", f"{title}。{summary[:80]}"):
                    if not clause or NIGHT_SAFE_RE.search(clause):
                        continue
                    other_clause_codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", clause)) - {code}
                    if other_clause_codes and code not in clause:
                        continue
                    m = NIGHT_VETO_RE.search(clause)
                    if m:
                        if (
                            len(name_core) >= 2
                            and name_core in title
                            and not title.startswith((name_core, *direct_prefixes))
                            and name_core not in clause
                            and code not in clause
                        ):
                            continue
                        if m.group(1) == "减持" and minor_warn:
                            continue
                        pub_at = datetime.fromtimestamp(ts_int / 1000, TZ).isoformat(timespec="minutes")
                        matched = {"code": code, "name": rows[0].get("name"), "keyword": m.group(1), "source": "晚间资讯快讯", "title": title[:80], "published_at": pub_at}
                        break
                if matched:
                    break
        if minor_warn and not matched:
            for c in rows:
                flags = list(c.get("risk_flags") or [])
                if minor_warn not in flags:
                    flags.append(minor_warn)
                c["risk_flags"] = flags
        return (rows, matched) if matched else None

    hits = []
    for res_pair in parallel_map(_scan_night_code, list(by_code.items()), max_workers=4):
        if not res_pair:
            continue
        rows, matched = res_pair
        hits.append(matched)
        flag = f"晚间公告「{matched['keyword']}」：{matched['title'][:28]}"
        for c in rows:
            c["veto"] = True
            c["allowed"] = False
            c["night_veto"] = matched
            flags = list(c.get("risk_flags") or [])
            if flag not in flags:
                flags.insert(0, flag)
            c["risk_flags"] = flags
            c["status"] = "晚间公告否决：" + flag
            if c.get("plan") and c["plan"].get("entry"):
                c["plan"]["entry"]["max_pos_pct"] = 0.0

    if hits:
        close_notify.emit_alert(
            "night_veto",
            f"00:00 午夜突发利空排雷命中 ({len(hits)}只)",
            "；".join(f"{h['code']} {h.get('name') or ''}「{h['keyword']}」{h['title'][:26]}" for h in hits[:3]),
            level="critical",
        )

    return {
        "plan_date": str(plan_day),
        "window": f"{after_dt.strftime('%Y-%m-%d %H:%M')} ~ {before_dt.strftime('%Y-%m-%d %H:%M')}",
        "checked_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "scanned_codes": len(by_code),
        "vetoed_count": len(hits),
        "hits": hits,
    }


def overnight_macro(trade_date=None, refresh=False, offline_only=False):
    """Fetch v0.2 M1 overnight external environment snapshot (Nasdaq/SPX/A50/HSTECH/USDCNH/VIX)."""
    import time as _time

    target = trade_date or datetime.now(TZ).date()
    cache_file = CACHE / f"overnight_{target.isoformat()}.json"
    if not refresh and cache_file.exists():
        age = _time.time() - cache_file.stat().st_mtime
        if offline_only or target < datetime.now(TZ).date() or age < 900:
            try:
                return json.loads(cache_file.read_text())
            except (OSError, ValueError):
                pass
    if offline_only:
        return {
            "trade_date": str(target),
            "level": "unavailable",
            "headline": "历史回溯未存档当晚外盘快照",
            "advice": "按当日情绪门控与竞价承接复盘。",
            "triggers": [],
            "items": [],
        }

    raw_items = {}
    try:
        from stocklab.llm import fetch_overnight_quotes

        raw_items = fetch_overnight_quotes(OVERNIGHT_SYMBOLS, timeout=5.0)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Overnight cross-asset snapshot unavailable: %s", type(exc).__name__)

    items, by_key = [], {}
    for key, (_, label) in OVERNIGHT_SYMBOLS.items():
        it = raw_items.get(key)
        if it is not None and getattr(it, "status", None) == "ok" and it.change_pct is not None:
            row = {
                "key": key,
                "name": label,
                "value": round(float(it.value), 4) if it.value is not None else None,
                "change_pct": round(float(it.change_pct), 2),
                "as_of": it.as_of,
            }
            items.append(row)
            by_key[key] = row["change_pct"]

    if not items:
        return {
            "trade_date": str(target),
            "level": "unavailable",
            "headline": "隔夜外盘快照暂不可用（离线或超时）",
            "advice": "开盘前请人工瞥一眼隔夜纳指、A50 期货与离岸人民币汇率。",
            "triggers": [],
            "items": [],
        }

    severe, moderate = [], []
    checks = (
        ("IXIC", "纳斯达克", -2.0, -1.0, False),
        ("SPX", "标普500", -1.8, -1.0, False),
        ("CHA50CFD", "富时A50", -1.5, -0.8, False),
        ("HSTECH", "恒生科技", -2.5, -1.5, False),
        ("HSI", "恒生指数", -2.0, -1.2, False),
        ("USDCNH", "离岸人民币贬值", 0.45, 0.25, True),
        ("VIX", "VIX恐慌飙升", 15.0, 8.0, True),
    )
    for key, label, hi_th, lo_th, upward_bad in checks:
        chg = by_key.get(key)
        if chg is None:
            continue
        if (upward_bad and chg >= hi_th) or (not upward_bad and chg <= hi_th):
            severe.append(f"{label} {chg:+.2f}%")
        elif (upward_bad and chg >= lo_th) or (not upward_bad and chg <= lo_th):
            moderate.append(f"{label} {chg:+.2f}%")

    if severe:
        level = "alert"
        triggers = severe + moderate
        headline = "⚠ 隔夜外盘暴跌 / 宏观逆风预警：" + "、".join(triggers)
        advice = "外部风险偏好骤降：早盘严防高开诱多跳水，建议将单笔仓位上限减半或只看不做，仅保留 09:45 站稳均线的绝对主线核心。"
    elif moderate:
        level = "caution"
        triggers = moderate
        headline = "隔夜外盘偏弱：" + "、".join(triggers)
        advice = "外围存在一定逆风：竞价追高上限向内收紧 1~1.5%，务必等 09:45 分时均线承接确认后再决定。"
    else:
        level = "normal"
        triggers = []
        headline = "隔夜外盘平稳（无极端宏观逆风）"
        advice = "外部环境未构成系统性拖累，按本市场情绪周期门控与竞价承接规则正常执行。"

    payload = {
        "trade_date": str(target),
        "checked_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "level": level,
        "headline": headline,
        "advice": advice,
        "triggers": triggers,
        "items": items,
    }
    try:
        write_json(cache_file, payload)
    except OSError:
        pass
    return payload


# ---------------------------------------------------------------- 9. Next-Day Stock Selection & Board-Hitting Playbook

REGIME_GUIDES = {
    "冰点候选": {
        "headline": "极度亏钱冰点期：保命第一，空仓观望，等待止跌修复信号",
        "total_pos_cap": "0%（空仓休息）",
        "daban_mode": "ban",
        "main_tactics": "只复盘不下单；重点标记今日逆势抗跌的早盘首板与百亿容量核心，等次日跌停家数明显缩减后再动手",
        "forbidden": "严禁顶风打连板接力、严禁水下接飞刀抄底跌停股、严禁浮亏补仓",
    },
    "退潮": {
        "headline": "高位断板退潮期：补跌正在蔓延，全面收缩防守",
        "total_pos_cap": "0% ~ 10%（防守观望）",
        "daban_mode": "ban",
        "main_tactics": "回避一切老主线高位连板与中位跟风；仅观察是否有完全独立于老周期的新题材首板试探",
        "forbidden": "严禁去接断板老龙头首阴反抽、严禁打 3 板以上缩量接力板",
    },
    "混沌/试错": {
        "headline": "主线混沌轮动期：不见兔子不撒鹰，只做唯一破局先锋小仓试错或核心低吸",
        "total_pos_cap": "≤ 20%（轻仓试错）",
        "daban_mode": "trial",
        "main_tactics": "① 仅对评分第 1 的主线前排留 ≤10% 破局确认打板试错仓（须 9:25 竞价爆量 + 09:45 站稳均线共振）；② 百亿容量中军与上升趋势股回踩均线低吸",
        "forbidden": "严禁同板块铺开买后排跟风、严禁盘中追高无封板把握的脉冲股、09:45 跌破分时均线一律放弃",
    },
    "修复": {
        "headline": "冰点后情绪回暖修复期：聚焦与情绪共振的新题材前排一进二换手板",
        "total_pos_cap": "≤ 35%（择强试攻）",
        "daban_mode": "open",
        "main_tactics": "① 重点做新主线早盘一进二（1→2）放量换手确认板；② 主线大容量中军回踩分时均线低吸或突破半路",
        "forbidden": "禁买老退潮题材的反抽杂毛板，防止修复一日游回落",
    },
    "启动/确认": {
        "headline": "新主线跨日确认期：黄金进攻窗口，围绕主线前排积极打板晋级与中军跟随",
        "total_pos_cap": "≤ 60%（主线进攻）",
        "daban_mode": "open",
        "main_tactics": "① 主线前排一进二放量换手扫板；② 核心梯队二进三/三进四换手晋级板；③ 百亿容量中军分时均线低吸或放量半路",
        "forbidden": "前排一字封死买不到时，严禁撤单退而求其次去买 10:30 后的后排杂毛跟风板",
    },
    "主升/扩散": {
        "headline": "赚钱效应全面扩散主升期：紧咬主线核心龙头与大容量中军，良性分歧即买点",
        "total_pos_cap": "≤ 75%（重仓主线）",
        "daban_mode": "open",
        "main_tactics": "① 主线高标分歧换手回封打板；② 核心人气股首次断板首阴水下企稳低吸；③ 大容量中军沿 5 日线趋势抱团",
        "forbidden": "禁在非主线冷门分支里频繁切换丢掉主线筹码",
    },
    "高潮/分化": {
        "headline": "情绪过热高潮次日：大分化去弱留强在即，兑现后排、谨防缩量加速炸板大面",
        "total_pos_cap": "≤ 30%（去弱留强）",
        "daban_mode": "selective",
        "main_tactics": "优先分批止盈中后排；仅保留绝对主线龙头盘中充分换手后的分歧回封板，或老龙头断板反包确认板",
        "forbidden": "严禁顶一字开板秒砸股、严禁追高开超 +6% 的缩量一致加速跟风板",
    },
}


def build_next_day_playbook(record, today_rows=None, recent_rows=None, archives=None):
    """Generate actionable, plain-Chinese next-day stock selection with toxic-seat veto, abnormal price caps, chip vacuum, gene matching, 2nd-wave dragons, and tactic auto-circuit-breakers."""
    from stocklab.services import close_forensics as cf

    state = record.get("state") or "样本不足"
    guide = REGIME_GUIDES.get(
        state,
        {
            "headline": "历史样本不足，暂按观察模式运行",
            "total_pos_cap": "0%（仅观察）",
            "daban_mode": "ban",
            "main_tactics": "观察记录为主",
            "forbidden": "不盲目开仓",
        },
    )
    themes = record.get("themes") or []
    pool_map = record.get("pool") or {}
    cands = record.get("candidates") or []
    radar = record.get("radar") or {}
    meta = record.get("market_meta") or {}
    fan_idx = int(meta.get("fan_index") or 50)

    # Closed-loop Tactic Auto-Circuit-Breakers from rolling 10-day real stats
    tripped_tactics: dict[str, str] = {}
    for t in meta.get("tactics") or []:
        n10 = int(t.get("samples_10d") or 0)
        hs = int(t.get("hot_score") or 50)
        wr = t.get("win_rate_pct")
        ar = t.get("avg_next_ret_pct")
        if n10 >= 15 and (hs <= 28 or (wr is not None and wr < 32.0) or (ar is not None and ar <= -1.5)):
            tripped_tactics[t["key"]] = f"【{t.get('name') or t['key']}】近10日样本{n10}笔胜率仅{wr}%/净均{ar:+.2f}%，自动熔断"

    gene_map = cf.update_concept_gene_map(archives)
    mainline_names = [
        t["name"] for t in themes[:5]
        if t.get("name") and "高危一日游" not in str(t.get("verdict") or "")
    ] or [t["name"] for t in themes[:3] if t.get("name")]

    plan_day = date.fromisoformat(str(record.get("date") or cutoff())[:10])
    is_latest_day = plan_day == cutoff()

    amt_by_code, close_by_code = {}, {}
    if today_rows is not None and len(today_rows):
        for r in today_rows.itertuples():
            amt_by_code[r.code] = float(r.amt or 0)
            close_by_code[r.code] = float(getattr(r, "c", None) or getattr(r, "ac", 0) or 0)

    theme_rank = {t["name"]: idx + 1 for idx, t in enumerate(themes[:8]) if t.get("name")}
    theme_obj = {t["name"]: t for t in themes if t.get("name")}

    # Closed-Loop Signal Layer 1: Battle Anatomy (Intraday 4-Phase ECG + Relay Tier Kill-Zones + 5-Day Reflow Waves)
    ba = record.get("battle_anatomy") or {}
    ecg = ba.get("intraday_ecg") or {}
    ecg_pat = str(ecg.get("pattern") or "")
    is_unilateral_dump = "竞价诱多" in ecg_pat
    is_deep_v = "深V反核" in ecg_pat
    ecg_pos_mult = 0.75 if is_unilateral_dump else 1.0

    tier_num_map = {"1_to_2": 1, "2_to_3": 2, "3_to_4": 3, "high_relay": 4}
    kill_tiers: dict[int, str] = {}
    safe_tiers: set[int] = set()
    for kz in ba.get("tier_kill_zones") or []:
        tb = tier_num_map.get(kz.get("key"))
        if tb:
            ztag = str(kz.get("zone_tag") or "")
            if "断魂重灾区" in ztag:
                kill_tiers[tb] = f"{kz.get('tier')}(大面率{kz.get('nuke_pct')}%/均收{kz.get('avg_close_pct')}%)"
            elif "高容错" in ztag:
                safe_tiers.add(tb)

    wave_by_theme = {w["theme"]: w["phase"] for w in (ba.get("theme_waves") or []) if w.get("theme") and w.get("phase")}

    # Closed-Loop Signal Layer 2: Master Council Temperature + Account Brake + Active Trader Demon Rules
    ladder_diag_pb = radar.get("ladder_diagnosis") or {}
    master_council = cf.build_master_council(record, ladder_diag=ladder_diag_pb)
    thermo_now = int(master_council.get("thermometer") or 50)

    account_brake = close_notify.evaluate_account_brake()
    b_scale = float(account_brake.get("pos_scale", 1.0))
    dm_alerts = ((account_brake.get("demon_diagnosis") or {}).get("demon_alerts") or [])
    has_wild_demon = any("心魔一" in a for a in dm_alerts)
    has_cold_demon = any("心魔二" in a for a in dm_alerts) and thermo_now <= 35
    has_hold_demon = any("心魔三" in a for a in dm_alerts)
    demon_pos_mult = 0.6 if has_cold_demon else 1.0
    eff_scale = round(b_scale * demon_pos_mult, 3)

    closed_loop_rules = []
    if is_unilateral_dump:
        closed_loop_rules.append(f"💓 心电控仓：今日昨涨停群呈【{ecg_pat}】，明日打板接力仓位自动×0.75并禁缩量秒抢")
    elif is_deep_v:
        closed_loop_rules.append(f"💓 心电共振：今日呈【{ecg_pat}】恐慌已日内宣泄，主线前排1进2/弱转强评分+6")
    if kill_tiers:
        closed_loop_rules.append("🗡 断魂禁区：自动规避今日核按钮重灾身位 — " + "、".join(kill_tiers.values()))
    reflow_themes = [th for th, ph in wave_by_theme.items() if "分歧洗盘→资金回流" in ph]
    ebbing_themes = [th for th, ph in wave_by_theme.items() if "峰值退潮余温" in ph]
    if reflow_themes:
        closed_loop_rules.append("♻ 五日回流加成：重点加权二波回流主线【" + "、".join(reflow_themes[:3]) + "】(+8分)")
    if ebbing_themes:
        closed_loop_rules.append("🥀 退潮余温降权：自动压降【" + "、".join(ebbing_themes[:3]) + "】后排跟风仓位(-12分)")
    if has_cold_demon:
        closed_loop_rules.append(f"🪞 心魔二强制纠偏：实盘账本低温期逆势亏损，当前温度 {thermo_now}° 已自动将开仓上限再压缩×60%")
    if has_hold_demon:
        closed_loop_rules.append("🪞 心魔三强制纠偏：实盘账本盈亏比倒挂，全选股池单笔止损红线自动收紧15%")
    if has_wild_demon:
        closed_loop_rules.append("🪞 心魔一强制纠偏：实盘账本盘中野单均亏，明日严禁交易本作战单以外的临时脉冲股")

    # Closed-Loop Signal Layer 3: Pre-scan all candidate tickers across Pools A-E for Batch Stock DNA & Hard Forensic Vetoes
    hot_lookup = {x["code"]: {"rank": x["rank"]} for x in (radar.get("hot_stocks") or []) if x.get("code") and x.get("rank")}
    second_wave_raw = cf.find_second_wave_dragons(
        recent_rows,
        plan_day,
        active_theme_names=mainline_names,
        gene_map=gene_map,
        stock_name_fn=_stock_name,
        hot_map=hot_lookup,
    )
    night_hit_map = {h["code"]: h for h in ((record.get("night_veto_review") or {}).get("hits") or []) if h.get("code")}
    mon_code_map = {m["code"]: m for m in (radar.get("exchange_monitors") or []) if m.get("code")}

    # Ensure all candidates carry resolved Chinese names
    for c in cands:
        if not c.get("name"):
            c["name"] = (pool_map.get(c["code"]) or {}).get("name") or _stock_name(c["code"])

    # Gather candidate codes across all 5 sleeves for unified Stock DNA batch query
    pre_wrap_rows = []
    if today_rows is not None and len(today_rows) and "had_zt5" in today_rows.columns and "ma5" in today_rows.columns:
        df_r = today_rows
        wrap_df = df_r[
            (~df_r["zt"].astype(bool))
            & (~df_r["dt"].astype(bool))
            & (df_r["amt"] >= 4.5e8)
            & (df_r["ret10"].fillna(0) < 76.0)
            & (df_r["ac"] >= df_r["ma10"] * 0.985)
            & (df_r["ma10"] >= df_r["ma20"] * 0.99)
            & (
                ((df_r["had_zt5"] == 1) & (df_r["ret"] >= -6.5) & (df_r["ret"] <= 3.8))
                | ((df_r["zt_cnt10"].fillna(0) >= 1) & (df_r["amt"] >= 1.2e9) & (df_r["ac"] >= df_r["ma5"] * 0.985) & (df_r["ac"] <= df_r["ma5"] * 1.06) & (df_r["ma5"] > df_r["ma10"]))
            )
        ].sort_values("amt", ascending=False)
        pre_wrap_rows = list(wrap_df.head(30).itertuples())

    pre_el_rows = []
    if today_rows is not None and len(today_rows) and "band" in today_rows.columns:
        df_e = today_rows[
            (today_rows["band"] >= 0.19)
            & (~today_rows["zt"].astype(bool))
            & (today_rows["ret"] >= 6.0)
            & (today_rows["amt"] >= 5.0e8)
            & (today_rows["ac"] > today_rows["ma20"])
            & (today_rows["ret10"].fillna(0) < 75.0)
        ].sort_values("amt", ascending=False)
        pre_el_rows = list(df_e.head(25).itertuples())

    all_sleeve_codes = list(
        dict.fromkeys(
            [c["code"] for c in cands]
            + [r.code for r in pre_wrap_rows]
            + [r.code for r in pre_el_rows]
            + [x["code"] for x in second_wave_raw]
            + [x["code"] for x in (radar.get("capacity_cores") or [])[:6]]
            + [ck for ck in pool_map if str(ck).startswith(("30", "68", "4", "8", "92"))]
        )
    )
    dna_all = cf.compute_stock_limit_up_dna_batch(all_sleeve_codes, plan_day)

    # Vet non-`cands` sleeve tickers against financial *ST/negative-equity, 45d unlock/reduction overhang, darkroom & midnight vetoes
    cand_vetted_set = {c["code"] for c in cands if "veto" in c}
    extra_check_codes = [ck for ck in all_sleeve_codes if ck not in cand_vetted_set][:35]
    has_live_radar = is_latest_day and bool(radar.get("limit_up_ladder") or radar.get("futures_macro") or radar.get("exchange_monitors"))
    extra_fin_map = (
        cf.batch_financials_and_mcap(extra_check_codes, close_by_code, amt_by_code, is_latest=True)
        if (extra_check_codes and close_by_code and has_live_radar)
        else {}
    )
    extra_ov_map = (
        cf.check_ongoing_overhang(extra_check_codes, plan_day, is_latest=True)
        if (extra_check_codes and has_live_radar)
        else {}
    )

    def _extra_hard_veto_reason(ck: str):
        reasons_x = []
        nv_h = night_hit_map.get(ck)
        if nv_h:
            reasons_x.append(f"晚间公告「{nv_h.get('keyword')}」：{str(nv_h.get('title') or '')[:26]}")
        mon_x = mon_code_map.get(ck)
        if mon_x and (mon_x.get("type") in (1, 2) or "严重" in str(mon_x.get("label"))):
            reasons_x.append(f"官方{mon_x.get('label')}监控期")
        fx = extra_fin_map.get(ck) or {}
        if fx.get("fin_veto") and fx.get("fin_flag"):
            reasons_x.append(fx["fin_flag"])
        for ov_x in extra_ov_map.get(ck) or []:
            if "解禁" in ov_x:
                reasons_x.append(ov_x)
        return "；".join(reasons_x)

    # 1. Blacklist (vetoed, night-vetoed, extreme 10d deviation, toxic Dragon-Tiger seats, or chronic bomb-trap DNA)
    blacklist = []
    seen_black = set()
    seen_hard_black = set()
    for c in cands:
        code = c["code"]
        if code in seen_black:
            continue
        seat = str(c.get("seat_tag") or "")
        dev10 = c.get("dev10_pct")
        dna_c = dna_all.get(code) or {}
        dna_b = c.get("dna_badge") or dna_c.get("dna_badge") or ""
        reasons = []
        hard_hit = False
        if c.get("veto"):
            reasons.append(c.get("status") or "命中硬排雷否决")
            hard_hit = True
        if code in night_hit_map and not c.get("veto"):
            nh = night_hit_map[code]
            reasons.append(f"晚间公告「{nh.get('keyword')}」：{str(nh.get('title') or '')[:28]}")
            hard_hit = True
        if c.get("toxic_level") == "severe":
            reasons.append(seat)
            hard_hit = True
        elif any(k in seat for k in ("拉萨", "一家独大", "净卖出", "三板组", "对倒", "假机构", "量化席位主导")):
            reasons.append(f"龙虎榜席位风险：{seat}")
            hard_hit = True
        if "渣男股" in dna_b:
            reasons.append(f"打板股性预警：{dna_b}（近一年封死率仅{dna_c.get('seal_success_pct')}%）")
        if c.get("safe_max_pct") is not None and c["safe_max_pct"] < _limit_pct(code):
            reasons.append(c.get("abnormal_tag") or f"明日控异动限高 {c.get('safe_max_price')}元")
            hard_hit = True
        elif dev10 is not None and dev10 >= 80:
            reasons.append(f"10日涨幅偏离已达 {dev10:+.1f}%（临近异动监管红线）")
            hard_hit = True
        for rf in (c.get("risk_flags") or []):
            if any(k in str(rf) for k in ("准ST", "净资产为负", "减持计划窗口", "解禁")):
                reasons.append(str(rf))
                hard_hit = True
        if reasons:
            seen_black.add(code)
            if hard_hit:
                seen_hard_black.add(code)
            blacklist.append({
                "code": code,
                "name": c.get("name") or _stock_name(code),
                "pattern": f"{c['pattern']} {c.get('pattern_name') or ''}".strip(),
                "reason": "；".join(dict.fromkeys(reasons)),
            })

    # Also evict & log any extra sleeve stock (Pools B-E) that hits hard financial/unlock/darkroom/midnight veto
    hard_vetoed_extra = set()
    for ck_x in extra_check_codes:
        hv_txt = _extra_hard_veto_reason(ck_x)
        if hv_txt:
            hard_vetoed_extra.add(ck_x)
            seen_hard_black.add(ck_x)
            if ck_x not in seen_black:
                seen_black.add(ck_x)
                blacklist.append({
                    "code": ck_x,
                    "name": _stock_name(ck_x),
                    "pattern": "扩展选股池排雷拦截",
                    "reason": hv_txt,
                })

    # 2. Board-Hitting & Relay Pool (P1 1->2, P2 multi-board relay, P5 weak-to-strong re-seal)
    daban_raw = []
    seen_daban = set()
    for c in cands:
        if (
            c["pattern"] not in ("P1", "P2", "P5")
            or c.get("veto")
            or c.get("toxic_level") == "severe"
            or "ST" in str(c.get("name") or "").upper()
        ):
            continue
        code = c["code"]
        if code in seen_daban:
            continue
        seen_daban.add(code)
        pinfo = pool_map.get(code) or {}
        board = int(pinfo.get("board") or (2 if c["pattern"] == "P2" else 1))
        ltime = str(pinfo.get("time") or "")
        seal = float(pinfo.get("seal") or 0)
        yizi = bool(pinfo.get("yizi"))
        amt = amt_by_code.get(code) or 0.0
        seal_yi = round(seal / 1e8, 2) if seal > 0 else 0.0
        seal_ratio = round(seal / amt * 100, 1) if (seal > 0 and amt > 0) else None
        tname = c.get("theme") or "独立逻辑"
        trank = theme_rank.get(tname, 9)
        tobj = theme_obj.get(tname) or {}
        seat = str(c.get("seat_tag") or "未上榜")
        dev10 = c.get("dev10_pct")

        score = 50
        if c["pattern"] in ("P1", "P2"):
            if ltime and ltime <= "09:35":
                score += 15
            elif ltime and ltime <= "10:00":
                score += 11
            elif ltime and ltime <= "10:30":
                score += 6
            elif ltime > "13:30":
                score -= 6
            if seal_ratio is not None:
                score += 12 if seal_ratio >= 15 else (8 if seal_ratio >= 8 else (4 if seal_ratio >= 3 else -4))
            elif seal_yi >= 1.0:
                score += 9
            elif seal_yi >= 0.5:
                score += 5
            if yizi:
                score -= 8
        else:
            score += 4  # P5 high-turnover broken board candidate

        score += 14 if trank == 1 else (10 if trank == 2 else (6 if trank <= 5 else 0))
        if int(tobj.get("ladder") or 1) >= 3:
            score += 6
        elif int(tobj.get("ladder") or 1) == 2:
            score += 3

        if "seat_score_delta" in c:
            score += int(c["seat_score_delta"])
        elif "合力" in seat:
            score += 16
        elif "机构主买" in seat or "游资主买" in seat:
            score += 10
        elif any(k in seat for k in ("拉萨", "一家独大", "净卖出")):
            score -= 22

        score += int(c.get("chip_score_delta") or 0)
        score += int(c.get("sector_score_delta") or 0)
        score += int(c.get("vp_score_delta") or 0)

        # Concrete Application of Stock Limit-Up DNA, 5-Day Capital Wave, Relay Tier Kill-Zone & Intraday 4-Phase ECG
        dna_c = dna_all.get(code) or {}
        dna_badge_c = c.get("dna_badge") or dna_c.get("dna_badge") or ""
        dna_delta_c = int(c.get("dna_score_delta") if c.get("dna_score_delta") is not None else (dna_c.get("dna_score_delta") or 0))
        is_dna_trap = "渣男股" in dna_badge_c
        score += dna_delta_c

        eff_theme = tname if tname != "独立逻辑" else (cf.match_mainline_gene(code, mainline_names, gene_map) or "独立逻辑")
        wave_phase_c = wave_by_theme.get(eff_theme, "")
        if "分歧洗盘→资金回流" in wave_phase_c:
            score += 8
        elif "连阳扩容主升浪" in wave_phase_c:
            score += 5
        elif "峰值退潮余温" in wave_phase_c:
            score -= 12

        tier_bucket = min(4, max(1, board))
        in_kill_zone = c["pattern"] in ("P1", "P2") and (tier_bucket in kill_tiers)
        if in_kill_zone:
            score -= 15
        elif c["pattern"] in ("P1", "P2") and (tier_bucket in safe_tiers):
            score += 5

        if is_deep_v and trank <= 2 and c["pattern"] in ("P1", "P5"):
            score += 6
        elif is_unilateral_dump and c["pattern"] == "P5":
            score -= 8
        # Zhao Laoge / 92 Kobe laws: penalize 14:30+ late-sneak boards & non-leading middle-tier followers; boost 1->2 low-board substitution under height gap
        if ltime and ltime >= "14:30" and c["pattern"] in ("P1", "P2"):
            score -= 8
        ladder_diag = radar.get("ladder_diagnosis") or {}
        if ladder_diag.get("has_gap_risk"):
            if c["pattern"] == "P1" and trank <= 2 and (not ltime or ltime <= "10:15"):
                score += 6  # High-low switch substitution vanguard (高低切卡位先锋)
            elif c["pattern"] == "P2" and board in (2, 3) and trank > 2:
                score -= 8  # 92 Kobe: cut middle-tier non-mainline followers!
        to_pct = c.get("turnover_pct")
        free_to = c.get("free_turnover_pct")
        mcap = c.get("mcap_yi")
        free_mcap = c.get("free_float_mcap_yi")
        if (free_to or to_pct or 0) >= 55.0:
            score -= 10  # excessive free-float death turnover
        elif (to_pct or 0) >= 45.0:
            score -= 8
        if (free_mcap is not None and free_mcap < 10.0) or (mcap is not None and mcap < 18.0):
            score -= 8  # tiny free-float manipulation risk
        if c.get("seal_mcap_pct") is not None and c["seal_mcap_pct"] >= 1.5:
            score += 5
        hot_rk = c.get("hot_rank")
        if hot_rk is not None and hot_rk <= 5 and ((free_to or to_pct or 0) >= 25.0 or board >= 3 or c["pattern"] == "P5"):
            score -= 10  # Top-5 retail crowding climax penalty

        safe_pct = c.get("safe_max_pct")
        safe_px = c.get("safe_max_price")
        lim_p = _limit_pct(code)
        hit_abn_cap = safe_pct is not None and safe_pct < lim_p
        if hit_abn_cap:
            score -= 18
        elif dev10 is not None and dev10 >= 80:
            score -= 18
        t_verdict = str(tobj.get("verdict") or "")
        t_oneday = int(tobj.get("oneday_risk") or 45)
        if "高危一日游" in t_verdict or t_oneday >= 65:
            score -= 14
        elif "全面高潮" in t_verdict:
            score -= 8
        elif "可持续真主线" in t_verdict:
            score += 6
        if fan_idx >= 65 and c["pattern"] == "P2" and board >= 3:
            score -= 6
        score = max(5, min(99, score))

        if c["pattern"] == "P5":
            role = "炸板爆量 → 博弈弱转强回封板"
            seal_desc = c.get("why") or "昨日冲板炸板充分换手"
            tactic_name = "竞价弱转强 + 分时放量回封打板"
            auc_req = "明日 9:25 必须高开 +2.0% ~ +5.5% 且爆量（证明主力主动纠错反包，平低开直接放弃）"
            hit_point = "开盘 15 分钟稳在分时均价线（VWAP）上方不跳水，放量突破昨日最高价、大单扫货推涨停瞬间打回封板"
        elif yizi:
            role = f"{board}进{board + 1} 一字高标（需换手检验）"
            seal_desc = f"{ltime or '09:25'} 一字封板｜封单 {seal_yi:.2f}亿"
            tactic_name = "开板换手回封二封（禁排一字秒死板）"
            auc_req = "不挂隔夜排板单；观察开盘是否放量开板充分换手"
            hit_point = "仅在盘中开板爆量换手、回踩不跌破分时均线（且回落不超 +4%）、重新大单封死涨停瞬间打回封板；若一字不开或直线核按钮直接放弃"
        elif c["pattern"] == "P2":
            role = f"{board}进{board + 1} 主线身位连板"
            ratio_txt = f"｜封成比 {seal_ratio:.1f}%" if seal_ratio is not None else ""
            seal_desc = f"{ltime or '盘中'} 封板｜封单 {seal_yi:.2f}亿{ratio_txt}"
            tactic_name = "龙头分歧换手晋级打板"
            auc_req = "9:25 竞价在 -1.0% ~ +6.0% 之间，竞价金额 ≥ 昨日全天成交 8%，同板块无批量跌停负反馈"
            hit_point = "早盘分歧换手达到昨日成交 40%~70% 且股价站稳分时均线，带量拉升越过 +7.5%（创业/科创 +15%）出现连续万手主买大单扫板时打第一封；若首封炸板不破均线可打二次回封"
        else:
            role = "1进2 主线前排一进二"
            ratio_txt = f"｜封成比 {seal_ratio:.1f}%" if seal_ratio is not None else ""
            seal_desc = f"{ltime or '早盘'} 首封｜封单 {seal_yi:.2f}亿{ratio_txt}"
            tactic_name = "一进二爆量换手确认打板"
            auc_req = "9:25 竞价高开 +1.5% ~ +5.5%（高开超 +5.5% 禁追防炸板），竞价额占昨成交 ≥ 8% 且强于同题材中位数"
            hit_point = "09:30–10:15 回踩不破分时均价线（VWAP），早盘换手充分后直线放量冲板、大买单啃掉卖一压单瞬间打确认板"

        chip_note = f"｜{c['chip_tag']}" if c.get("chip_tag") else ""
        sec_note = f"｜{c['sector_tag']}" if c.get("sector_tag") else ""
        vp_note = (
            f"｜{c['vp_pattern']}(量比{c.get('vol_ratio_5d', '—')}x·BIAS5 {c.get('bias5_pct', 0):+.1f}%·{c.get('macd_state', '')})"
            if c.get("vp_pattern")
            else ""
        )
        if free_to is not None and free_mcap is not None:
            to_note = f"｜实换 {free_to:.1f}%(流通{free_mcap:.0f}亿/总{mcap:.0f}亿)"
        elif to_pct is not None and mcap is not None:
            to_note = f"｜换手 {to_pct:.1f}%(市值{mcap:.0f}亿)"
        else:
            to_note = ""
        abn_note = f"｜{c['abnormal_tag']}" if c.get("abnormal_tag") and hit_abn_cap else ""
        dna_note = f"｜{dna_badge_c}" if ("妖股溢价" in dna_badge_c or "渣男股" in dna_badge_c) else ""
        wave_note = f"｜{wave_phase_c}" if ("分歧洗盘→资金回流" in wave_phase_c or "峰值退潮余温" in wave_phase_c) else ""
        kz_note = f"｜🗡断魂重灾层({kill_tiers[tier_bucket]})" if in_kill_zone else ""
        if is_unilateral_dump:
            auc_req += "｜💓昨接力单边派发杀：严禁高开秒抢，必须等09:45换手站稳均线"
        eff_stop_pct = round(float(c["plan"]["entry"]["stop_loss_pct"]) * (0.85 if has_hold_demon else 1.0), 1)
        t_key = "weak_to_strong" if c["pattern"] == "P5" else ("high_relay" if c["pattern"] == "P2" else "relay_1to2")

        daban_raw.append({
            "code": code,
            "name": c.get("name") or _stock_name(code),
            "theme": eff_theme,
            "theme_verdict": t_verdict,
            "wave_phase": wave_phase_c,
            "dna_badge": dna_badge_c,
            "in_kill_zone": in_kill_zone,
            "pattern": c["pattern"],
            "pattern_code": c["pattern"],
            "ref_price": close_by_code.get(code),
            "tactic_key": t_key,
            "role": role + (" · ★高低切卡位先锋" if (ladder_diag.get("has_gap_risk") and c["pattern"] == "P1" and trank <= 2 and (not ltime or ltime <= "10:15")) else ""),
            "score": score,
            "seal_desc": seal_desc + to_note + vp_note + dna_note + wave_note + kz_note + chip_note + sec_note,
            "vp_pattern": c.get("vp_pattern"),
            "vp_next_rule": c.get("vp_next_rule"),
            "lock_signal": c.get("lock_signal"),
            "bias5_pct": c.get("bias5_pct"),
            "macd_state": c.get("macd_state"),
            "seat_tag": seat + abn_note,
            "dev10_pct": dev10,
            "safe_max_price": safe_px,
            "safe_max_pct": safe_pct,
            "chip_tag": c.get("chip_tag"),
            "sector_tag": c.get("sector_tag"),
            "turnover_pct": to_pct,
            "free_turnover_pct": free_to,
            "mcap_yi": mcap,
            "free_float_mcap_yi": free_mcap,
            "is_dna_trap": is_dna_trap,
            "warn": (
                c.get("toxic_level") in ("caution", "severe")
                or any(k in seat for k in ("拉萨", "一家独大", "净卖出", "量化席位", "一日游砸盘"))
                or hit_abn_cap
                or (dev10 is not None and dev10 >= 80)
                or is_dna_trap
                or in_kill_zone
            ),
            "tactic_name": tactic_name,
            "auction_must": auc_req,
            "hit_trigger": (
                f"⚠ 明日涨至 {safe_px}元({safe_pct:+.1f}%)即触严重异动红线，严禁打涨停板！仅可水下回踩5日线做控异动趋势低吸"
                if hit_abn_cap
                else hit_point
            ),
            "never_hit": "① 低开 ≤ -2.0% 或 09:45 跌破分时均线（高开跳水诱多）绝不打；② 无换手缩量秒封后反复炸板超 2 次成烂板不打；③ 命中量化/三板组/对倒席位或触及严重异动限高价绝不打",
            "stop_loss_pct": eff_stop_pct,
            "base_pos_pct": build_plan(code, c["pattern"], state, True)["entry"]["max_pos_pct"],
        })

    daban_raw.sort(key=lambda x: (-x["score"], x["warn"]))
    daban_pool = []
    trial_assigned = False
    mode = guide["daban_mode"]
    for idx_d, item in enumerate(daban_raw[:6]):
        cb_reason = tripped_tactics.get(item["tactic_key"])
        if b_scale == 0.0:
            pos_pct = 0.0
            pos_text = f"🛑 0% 账户连亏强制停手保护（{account_brake['headline']}）"
        elif item.get("safe_max_pct") is not None and item["safe_max_pct"] < _limit_pct(item["code"]):
            pos_pct = 0.0
            pos_text = f"0% 禁打板（明日触 {item['safe_max_price']}元即触发严重异动小黑屋）"
        elif cb_reason:
            pos_pct = 0.0
            pos_text = f"⚡ 0% 自动熔断（{cb_reason}）"
        elif item.get("is_dna_trap") and mode != "open":
            pos_pct = 0.0
            pos_text = f"🚨 0% 股性基因拦截（{item['dna_badge']}，非主升期禁打板防骗炮）"
        elif item.get("in_kill_zone") and not (idx_d == 0 and item["score"] >= 78):
            pos_pct = 0.0
            pos_text = "🗡 0% 断魂身位拦截（今日同身位核按钮重灾区，禁硬顶跟风）"
        elif mode == "ban":
            pos_pct = 0.0
            pos_text = "0%（当前周期严禁打板，仅作情绪风向标观察）"
        elif mode == "trial":
            if not trial_assigned and not item["warn"] and item["score"] >= 60:
                trial_assigned = True
                pos_pct = round(10.0 * eff_scale * ecg_pos_mult, 1)
                mods = []
                if b_scale < 1.0:
                    mods.append("连亏半仓")
                if has_cold_demon:
                    mods.append("心魔二低温压缩")
                if is_unilateral_dump:
                    mods.append("心电控仓")
                mod_txt = f"（已叠加{'/'.join(mods)}）" if mods else "（仅限明日 9:25 竞价爆量达标 + 09:45 站稳均线才可出手 1 笔）"
                pos_text = f"≤ {pos_pct:g}% 破局试错仓{mod_txt}"
            else:
                pos_pct = 0.0
                pos_text = "0%（混沌期只盯第 1 无警示破局先锋，后排或有警示股一律不打）"
        elif mode == "selective":
            if len(daban_pool) < 2 and not item["warn"] and item["score"] >= 65:
                pos_pct = round(min(12.0, item["base_pos_pct"]) * eff_scale * ecg_pos_mult, 1)
                pos_text = f"≤ {pos_pct:g}% 分歧回封仓（拒绝一致加速，只做换手回封）"
            else:
                pos_pct = 0.0
                pos_text = "0%（高潮次日防中后排炸板大面，放弃）"
        else:
            ebbing_pen = "峰值退潮余温" in str(item.get("wave_phase") or "")
            factor = 0.5 if (item["warn"] or ebbing_pen or "高危一日游" in item.get("theme_verdict", "") or "全面高潮" in item.get("theme_verdict", "")) else 1.0
            pos_pct = round(item["base_pos_pct"] * factor * eff_scale * ecg_pos_mult, 1)
            extra_note = "（席位/股性/心电/刹车联动降仓）" if (factor * eff_scale * ecg_pos_mult) < 0.99 else "（次日 T+1 低开不强早盘果断去弱）"
            pos_text = f"≤ {pos_pct:g}% 标准打板仓{extra_note}"
        item["rec_pos_pct"] = pos_pct
        item["pos_advice"] = pos_text
        daban_pool.append(item)

    def _format_scaled_pos(base_cap: float, label: str, cb_msg: str | None = None, ebbing_flag: bool = False):
        if b_scale == 0.0:
            return 0.0, f"🛑 0% 账户连亏强制停手保护"
        if base_cap <= 0.0:
            return 0.0, "0%（当前周期屏蔽，仅观察）"
        if cb_msg:
            scaled_cb = round(5.0 * eff_scale, 1)
            return scaled_cb, f"⚡ ≤ {scaled_cb:g}% 熔断观察仓（{cb_msg}）"
        mult_e = 0.5 if ebbing_flag else 1.0
        final_p = round(base_cap * eff_scale * mult_e, 1)
        tags_p = []
        if b_scale < 1.0:
            tags_p.append("连亏半仓")
        if has_cold_demon:
            tags_p.append("心魔二控仓")
        if ebbing_flag:
            tags_p.append("退潮余温减半")
        suffix_p = f"（{'/'.join(tags_p)}）" if tags_p else ""
        return final_p, f"≤ {final_p:g}% {label}{suffix_p}"

    # 2B. Active Board-Break Rebound / Twin-Cannon & 5-Day MA Anti-Abnormal Trend Pool
    rebound_wrap_pool = []
    seen_rebound = set(seen_hard_black) | hard_vetoed_extra
    if pre_wrap_rows:
        wrap_candidates = []
        for r in pre_wrap_rows:
            nm = _stock_name(r.code)
            if not nm or "ST" in nm.upper() or r.code in seen_rebound:
                continue
            gene_theme = cf.match_mainline_gene(r.code, mainline_names, gene_map)
            is_main = gene_theme in mainline_names
            w_ph = wave_by_theme.get(gene_theme or "", "")
            is_reflow = "分歧洗盘→资金回流" in w_ph
            dna_r = dna_all.get(r.code) or {}
            is_trap_r = "渣男股" in str(dna_r.get("dna_badge") or "")
            wrap_candidates.append((is_reflow, is_main and not is_trap_r, float(r.amt), gene_theme, r, nm, dna_r, w_ph))
        wrap_candidates.sort(key=lambda x: (-int(x[0]), -int(x[1]), -x[2]))
        rb_cb = tripped_tactics.get("rebound_wrap")
        for _, is_main, _, gene_theme, r, nm, dna_r, w_ph in wrap_candidates[:5]:
            seen_rebound.add(r.code)
            vol_ratio = round(float(r.v) / max(float(r.vol5 or r.v), 1.0), 2)
            bias5_r = round((float(r.ac) / max(float(r.ma5 or r.ac), 0.01) - 1.0) * 100.0, 2)
            is_wrap = int(getattr(r, "had_zt5", 0) or 0) == 1 and float(r.ret) <= 3.8
            tactic_label = ("主动断板洗盘 → 博弈N字反包/双响炮" if is_wrap else "涨停基因 · 5日线趋势抱团（控异动）") + (
                f" [{gene_theme}]" if gene_theme else ""
            )
            dna_tag_r = f"｜{dna_r['dna_badge']}" if dna_r.get("dna_badge") and ("妖股" in dna_r["dna_badge"] or "渣男" in dna_r["dna_badge"]) else ""
            wave_tag_r = f"｜{w_ph}" if w_ph else ""
            bg = (
                f"{'★ 主线题材基因：' + gene_theme + '｜' if is_main else (f'历史基因：{gene_theme}｜' if gene_theme else '')}"
                f"今日 {r.ret:+.2f}%（量比5日均 {vol_ratio}x·{'缩量洗盘锁筹' if vol_ratio <= 0.9 else '良性换手'}｜BIAS5 {bias5_r:+.1f}%）"
                f"{dna_tag_r}{wave_tag_r}，成交 {r.amt / 1e8:.2f}亿"
            )
            trigger = (
                "量价要求（回调缩量→启动必须放量）：明日竞价不低于 -2.0%，回踩 5/10 日线不破、早盘放量(量比>1.5)站稳分时均价线吞没今日阴线一半时介入，封板则锁仓"
                if is_wrap
                else f"乖离率监控(当前BIAS5 {bias5_r:+.1f}%，超+8.5%禁追)：明日回踩 5 日线或分时均线缩量企稳低吸，线上多头不破 5 日线锁仓"
            )
            base_rb_cap = 0.0 if state == "冰点候选" else (10.0 if state in ("退潮", "混沌/试错") else 16.0)
            if "渣男股" in str(dna_r.get("dna_badge") or ""):
                base_rb_cap *= 0.5
            rec_rb, pos_txt = _format_scaled_pos(base_rb_cap, "反包/抱团仓", rb_cb, "峰值退潮余温" in w_ph)
            stop_rb = round(4.5 * (0.85 if has_hold_demon else 1.0), 1)
            rebound_wrap_pool.append({
                "code": r.code,
                "name": nm,
                "theme": gene_theme,
                "is_mainline": is_main,
                "dna_badge": dna_r.get("dna_badge"),
                "wave_phase": w_ph,
                "pattern_code": "P4" if is_wrap else "P6",
                "ref_price": close_by_code.get(r.code),
                "rec_pos_pct": rec_rb,
                "tactic": tactic_label,
                "background": bg,
                "buy_trigger": trigger,
                "stop_rule": f"有效跌破 10 日均线或单笔亏损 -{stop_rb}% 止损{'(🪞心魔三收紧)' if has_hold_demon else ''}",
                "pos_advice": pos_txt,
            })

    # 2C. 10cm Anchor -> 20cm / 30cm ChiNext & STAR High-Elasticity Arbitrage Pool
    elastic_20cm_pool = []
    seen_20cm = set(seen_hard_black) | hard_vetoed_extra
    active_themes = [t for t in themes[:4] if "高危一日游" not in str(t.get("verdict") or "")]
    anchor_text = (
        f"锚定主板风向标【{active_themes[0]['leaders'][0]['code']} {active_themes[0]['leaders'][0].get('name') or ''}】红盘强承接"
        if (active_themes and active_themes[0].get("leaders"))
        else "锚定当日最强主线10cm高标红盘不核按钮"
    )
    el_cb = tripped_tactics.get("elastic_20cm")
    stop_20 = round(6.5 * (0.85 if has_hold_demon else 1.0), 1)
    for code, pinfo in pool_map.items():
        if not code.startswith(("30", "68", "4", "8", "92")) or code in seen_20cm:
            continue
        nm = pinfo.get("name") or _stock_name(code)
        if not nm or "ST" in nm.upper():
            continue
        seen_20cm.add(code)
        dna_e = dna_all.get(code) or {}
        gt_e = cf.match_mainline_gene(code, mainline_names, gene_map)
        w_e = wave_by_theme.get(gt_e or "", "")
        base_el_cap = 0.0 if (mode == "ban" or el_cb) else (8.0 if mode in ("trial", "selective") else 12.0)
        if el_cb:
            rec_el, pos_el = 0.0, f"⚡ 0% 自动熔断（{el_cb}）"
        else:
            rec_el, pos_el = _format_scaled_pos(base_el_cap, "弹性套利仓", None, "峰值退潮余温" in w_e)
        dna_txt_e = f"｜{dna_e['dna_badge']}" if dna_e.get("dna_badge") else ""
        elastic_20cm_pool.append({
            "code": code,
            "name": nm,
            "theme": gt_e,
            "dna_badge": dna_e.get("dna_badge"),
            "wave_phase": w_e,
            "pattern_code": "P1",
            "ref_price": close_by_code.get(code),
            "rec_pos_pct": rec_el,
            "style": f"20cm 首板弹性先锋（{int(pinfo.get('board') or 1)}板）",
            "logic": f"涨停原因：{pinfo.get('reason') or '主线共振'}｜{pinfo.get('time') or ''} 封板，封单 {float(pinfo.get('seal') or 0) / 1e8:.2f}亿{dna_txt_e}",
            "buy_trigger": f"{anchor_text}；明日平开或小高开（-2% ~ +6%）回踩分时均线不破承接低吸/半路，高开超 +9% 防20cm冲高回落大面禁追",
            "stop_rule": f"20cm 波动大快进快出：跌破分时均线不回或触及 -{stop_20}% 硬止损离场",
            "pos_advice": pos_el,
        })
    if pre_el_rows and len(elastic_20cm_pool) < 5:
        el_cands = []
        for r in pre_el_rows:
            nm = _stock_name(r.code)
            if not nm or "ST" in nm.upper() or r.code in seen_20cm:
                continue
            gt = cf.match_mainline_gene(r.code, mainline_names, gene_map)
            w_e = wave_by_theme.get(gt or "", "")
            el_cands.append(("分歧洗盘→资金回流" in w_e, gt in mainline_names, float(r.amt), gt, r, nm, w_e))
        el_cands.sort(key=lambda x: (-int(x[0]), -int(x[1]), -x[2]))
        for _, is_m, _, gt, r, nm, w_e in el_cands:
            if len(elastic_20cm_pool) >= 5:
                break
            seen_20cm.add(r.code)
            dna_e = dna_all.get(r.code) or {}
            base_el_cap = 0.0 if (state == "冰点候选" or el_cb) else (8.0 if state in ("退潮", "混沌/试错") else 12.0)
            if el_cb:
                rec_el, pos_el = 0.0, f"⚡ 0% 自动熔断（{el_cb}）"
            else:
                rec_el, pos_el = _format_scaled_pos(base_el_cap, "弹性套利仓", None, "峰值退潮余温" in w_e)
            elastic_20cm_pool.append({
                "code": r.code,
                "name": nm,
                "theme": gt,
                "dna_badge": dna_e.get("dna_badge"),
                "wave_phase": w_e,
                "pattern_code": "P6",
                "ref_price": close_by_code.get(r.code),
                "rec_pos_pct": rec_el,
                "style": "20cm 大容量趋势突破套利" + (f" [{gt}]" if gt else ""),
                "logic": f"{'★ 主线基因：' + gt + '｜' if is_m else (f'题材基因：{gt}｜' if gt else '')}今日放量大涨 {r.ret:+.2f}%（未封板），成交 {r.amt / 1e8:.2f}亿，站稳均线多头通道",
                "buy_trigger": f"{anchor_text}；明日回踩 -1.5% ~ -4.0% 触及分时均线/5日线企稳低吸，或放量突破今日高点半路套利",
                "stop_rule": f"跌破 5/10 日线或单笔亏损 -{stop_20}% 果断止损，不恋战",
                "pos_advice": pos_el,
            })

    # 3. Low-Suck / Halfway / Large-Capacity Trend Core Pool
    low_suck_pool = []
    seen_low = set()
    defensive = mode == "ban"
    trend_cb = tripped_tactics.get("trend_hug")
    for core in (radar.get("capacity_cores") or [])[:4]:
        code = core["code"]
        if code in seen_low or code in seen_hard_black or code in hard_vetoed_extra:
            continue
        nm_c = core.get("name") or _stock_name(code)
        if nm_c and "ST" in nm_c.upper():
            continue
        seen_low.add(code)
        kws = " / ".join((core.get("keywords") or [])[:3]) or "大容量趋势主线"
        dna_l = dna_all.get(code) or {}
        base_low_cap = 0.0 if state == "冰点候选" else (10.0 if state in ("退潮", "混沌/试错") else 18.0)
        rec_low, pos_low = _format_scaled_pos(base_low_cap, "趋势底仓", trend_cb)
        stop_low = round(4.5 * (0.85 if has_hold_demon else 1.0), 1)
        ret_val = float(core.get("ret_pct") or 0.0)
        low_suck_pool.append({
            "code": code,
            "name": nm_c,
            "dna_badge": dna_l.get("dna_badge"),
            "pattern_code": "P6",
            "ref_price": close_by_code.get(code),
            "rec_pos_pct": rec_low,
            "style": "百亿/大容量趋势中军（低吸 / 半路）",
            "theme_or_why": f"{kws}｜今日 {ret_val:+.2f}%，成交 {core.get('amount_yi', '—')}亿，站稳 MA20" + (f"｜{dna_l['dna_badge']}" if dna_l.get("dna_badge") else ""),
            "buy_zone": "① 低吸点：明日平开或水下回踩 -1.0% ~ -3.5% 触及分时均线/5日线缩量企稳拐头时分批低吸；② 半路点：早盘横盘站稳均线上方，板块前排涨停带动其放量突破早盘高点时半路介入（涨幅超 +5.5% 不追）",
            "stop_rule": f"跌破 5/10 日趋势线或亏损达 -{stop_low}% 无条件止损",
            "pos_advice": pos_low,
        })

    for c in cands:
        if c["pattern"] not in ("P3", "P4", "P6") or c.get("veto") or "ST" in str(c.get("name") or "").upper():
            continue
        code = c["code"]
        if code in seen_low or code in seen_hard_black or code in hard_vetoed_extra:
            continue
        seen_low.add(code)
        dna_l = dna_all.get(code) or {}
        if c["pattern"] == "P3":
            style = "主线连板首阴（分歧水下低吸）"
            zone = "明日早盘急跌 -3.0% ~ -6.0% 回踩 5 日均线不封跌停、分时止跌放量站回均价线时低吸博反包（若一字按跌停核按钮严禁抄底）"
            base_c_cap = 0.0 if defensive else 12.0
        elif c["pattern"] == "P4":
            style = "断板核心反包观察（半路 / 回封）"
            zone = "明日竞价必须红盘或小低开 >-2%，早盘放量收复昨日阴线一半以上且站稳分时均线时半路/打反包板（继续大幅低开走弱放弃）"
            base_c_cap = 10.0 if state == "高潮/分化" else 0.0
        else:
            style = "上升趋势缩量回踩 10 日线（稳健低吸）"
            zone = f"明日竞价不低于 -1.5%，盘中围绕 10 日均线（{c['plan']['entry']['min_open_pct']:+.1f}% ~ +1.5%）缩量企稳低吸，高开超 +3% 不追"
            base_c_cap = 0.0 if defensive else min(15.0, c["plan"]["entry"]["max_pos_pct"])
        rec_low, pos_low = _format_scaled_pos(base_c_cap, "低吸仓")
        stop_c = round(float(c["plan"]["entry"]["stop_loss_pct"]) * (0.85 if has_hold_demon else 1.0), 1)
        low_suck_pool.append({
            "code": code,
            "name": c.get("name") or _stock_name(code),
            "theme": c.get("theme"),
            "dna_badge": c.get("dna_badge") or dna_l.get("dna_badge"),
            "pattern_code": c["pattern"],
            "ref_price": close_by_code.get(code),
            "rec_pos_pct": rec_low,
            "style": style,
            "theme_or_why": (c.get("why") or "") + (f"｜{dna_l['dna_badge']}" if dna_l.get("dna_badge") else ""),
            "buy_zone": zone,
            "stop_rule": f"跌破 20 日均线或单笔触及 -{stop_c:.1f}% 硬止损离场",
            "pos_advice": pos_low,
        })
        if len(low_suck_pool) >= 8:
            break

    # 3B. 30-Day Former Space-Dragon Second-Wave / Dragon-Turnaround Pool
    dt_cb = tripped_tactics.get("dragon_turn")
    second_wave_pool = []
    for sw in second_wave_raw:
        sw_c = sw["code"]
        if sw_c in seen_hard_black or sw_c in hard_vetoed_extra:
            continue
        dna_sw = dna_all.get(sw_c) or {}
        w_sw = wave_by_theme.get(sw.get("theme") or "", "")
        base_sw_cap = 0.0 if state == "冰点候选" else (13.0 if "分歧洗盘→资金回流" in w_sw else 10.0)
        if "渣男股" in str(dna_sw.get("dna_badge") or ""):
            base_sw_cap *= 0.5
        rec_sw, pos_sw = _format_scaled_pos(base_sw_cap, "二波右侧启动仓", dt_cb, "峰值退潮余温" in w_sw)
        sw["dna_badge"] = dna_sw.get("dna_badge")
        sw["wave_phase"] = w_sw
        sw["pattern_code"] = "P4"
        sw["ref_price"] = close_by_code.get(sw_c)
        sw["rec_pos_pct"] = rec_sw
        if dna_sw.get("dna_badge"):
            sw["background"] = f"{sw['background']}｜{dna_sw['dna_badge']}"
        if w_sw:
            sw["background"] = f"{sw['background']}｜{w_sw}"
        if has_hold_demon:
            sw["stop_rule"] = sw["stop_rule"] + "（🪞心魔三强制防扛单）"
        sw["pos_advice"] = pos_sw
        second_wave_pool.append(sw)
    second_wave_pool.sort(key=lambda x: (-int("分歧洗盘→资金回流" in str(x.get("wave_phase") or "")), -float(x.get("rec_pos_pct") or 0)))

    # 4. Tomorrow Morning 09:30-10:00 First-Board (首板打板) Hunting Directions
    directions = []
    for t in themes[:4]:
        leaders = t.get("leaders") or []
        anchor = f"{leaders[0]['code']} {leaders[0].get('name') or _stock_name(leaders[0]['code'])}({leaders[0]['board']}板)" if leaders else "板块前排高标"
        v_tag = t.get("verdict") or ""
        w_dir = wave_by_theme.get(t["name"], "")
        if "一日游" in v_tag or "全面高潮" in v_tag or "峰值退潮余温" in w_dir:
            tip = f"⚠ 该方向命中【{w_dir or v_tag}】，明日严禁追高接力后排，仅看前排核心能否超预期卡位"
        elif "分歧洗盘→资金回流" in w_dir:
            tip = f"♻ 【二波黄金回流主线】先看风向标【{anchor}】红盘承接，重点狙击 09:30–10:00 率先爆量突破的首板先锋与老龙反包板！"
        else:
            tip = f"明日 9:25 先看风向标【{anchor}】是否红盘强承接；若风向标强势且无核按钮，重点盯该题材 09:30–10:00 第 1~2 只放量突破平台的首板（若10cm顶死一字，同步看同题材创业/科创 20cm 首板套利）"
        directions.append({
            "theme": t["name"],
            "verdict": v_tag,
            "wave_phase": w_dir,
            "heat": f"今日涨停 {t['count']} 家｜最高 {t['max_board']} 板｜近5日持续 {t.get('persistence', 0)} 日" + (f"｜{w_dir}" if w_dir else ""),
            "anchor": anchor,
            "logic": t.get("logic") or "同花顺涨停主线聚合",
            "hunting_tip": tip,
        })

    first_board_rules = [
        "只打早盘前排：只打 09:30–10:00 同题材前 1~2 只主动上板的日内先锋，午后偷袭首板与第 4 只以后的跟风板一律不打",
        "先看风向标脸色：板块最高板或百亿中军 9:25 竞价必须红盘强承接；若风向标被核按钮大低开，该题材首板坚决不打",
        "优选突破形态：优先选放量突破近 20~60 日横盘箱体或前高压力位、上方无密集套牢盘且非『惯性炸板渣男股』的首板",
        "封单封成比硬指标：扫板瞬间大买单连续吃掉压单，封死后封单额占当时成交额 ≥ 10%（或封单 ≥ 5000万），频繁撤单秒炸不追",
        "排雷红线一票否决：10日偏离已超 80%、处于重点监控期、或近期有减持/立案/预亏公告的标的绝对不碰",
    ]

    forbidden_final = guide["forbidden"]
    if has_wild_demon:
        forbidden_final += "；🪞【心魔一硬约束】实盘账本盘中野单均亏，严禁交易本作战单以外的临时脉冲股"
    if kill_tiers:
        forbidden_final += "；🗡【断魂身位禁令】严禁硬顶今日重灾层跟风（" + "、".join(kill_tiers.values()) + "）"

    if b_scale == 0.0:
        cap_label = "0%（账户连亏强制停手冷静期）"
    elif eff_scale < 1.0 or ecg_pos_mult < 1.0:
        tags_cap = []
        if b_scale < 1.0:
            tags_cap.append("连亏半仓×50%")
        if has_cold_demon:
            tags_cap.append("心魔二低温×60%")
        if is_unilateral_dump:
            tags_cap.append("四相心电控仓×75%")
        cap_label = f"{guide['total_pos_cap']}（已闭环联动：{' + '.join(tags_cap)}）"
    else:
        cap_label = guide["total_pos_cap"]

    return {
        "regime": {
            "state": state,
            "anatomy_applied": True,
            "headline": guide["headline"],
            "total_pos_cap": cap_label,
            "daban_mode": guide["daban_mode"],
            "main_tactics": guide["main_tactics"],
            "forbidden": forbidden_final,
            "closed_loop_rules": closed_loop_rules,
            "ladder_note": ladder_diag_pb.get("headline"),
            "calendar_note": ladder_diag_pb.get("calendar_note"),
            "futures_expectation": ((radar.get("futures_macro") or {}).get("headline")),
            "adaptive_note": ((record.get("adaptive_calibration") or {}).get("headline")),
        },
        "master_council": master_council,
        "account_brake": account_brake,
        "circuit_breakers": [{"tactic_key": k, "reason": v} for k, v in tripped_tactics.items()],
        "daban_pool": daban_pool,
        "rebound_wrap_pool": rebound_wrap_pool,
        "elastic_20cm_pool": elastic_20cm_pool,
        "second_wave_pool": second_wave_pool,
        "low_suck_pool": low_suck_pool,
        "first_board_radar": {
            "directions": directions,
            "five_rules": first_board_rules,
        },
        "blacklist": blacklist,
    }
