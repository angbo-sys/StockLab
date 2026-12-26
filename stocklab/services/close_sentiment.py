"""Post-close short-term sentiment per research spec v0.1 (盘后量化分析策略.md).

Indicators A/B/C/D -> rolling percentiles -> H/F/L sub-scores -> state + quadrant ->
nodes N1-N8 -> state-gated candidates P1-P6 with measurable next-day expectations.
All thresholds are the spec's initial hypotheses; outputs are research records, not orders.
"""

import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime, timedelta

import numpy as np
import pandas as pd

from stocklab.calendar import get_next_trading_date, get_trading_dates
from stocklab.client import DataFetchError
from stocklab.services import close_market
from stocklab.services.close_data import CACHE, TZ, candles, cutoff, fetch, optional, window, write_json
from stocklab.services.close_live import detect_market_meta, evaluate_themes_sustainability
from stocklab.services.close_plans import (
    SPLIT as _PLAN_SPLIT,
    _stock_name,
    build_next_day_playbook,
    build_plan,
    canonical_clusters_for_tags,
    check_auction,
    check_night_announcements,
    check_opening,
    cluster_themes,
    enrich_v2,
    evaluate_candidate_auction,
    merge_by_clusters,
)

ARCHIVE = CACHE / "sentiment"
VERSION = 3
WINDOW = 250
MIN_SAMPLE = 60
LOG = logging.getLogger(__name__)

# Spec 3.1. Direction -1 means the component enters as 100 - pct.
SCORES = {
    "heat": (("zt", 1), ("up_ratio", 1), ("median_ret", 1), ("max_board", 1)),
    "feedback": (("fb_intraday", 1), ("fb_close", 1), ("promo1", 1), ("break_rate", -1)),
    "loss": (("dt", 1), ("big_down", 1), ("fb_bigloss", 1), ("lb_fail", -1)),
}
LABELS = {
    "zt": "B1 涨停数", "up_ratio": "A1 上涨占比", "median_ret": "A2 中位数收益", "max_board": "B4 最高板",
    "fb_intraday": "C2 昨日涨停可成交日内收益", "fb_close": "C3 昨日涨停收盘收益中位数",
    "promo1": "B3 首板晋级率", "break_rate": "B2 炸板率（反向）", "dt": "B1 跌停数",
    "big_down": "A4 大跌家数（按限幅缩放）", "fb_bigloss": "C4 大面率", "lb_fail": "C5 高位失败损失（反向）",
}
# Spec 3.2 order and "主要反证"; 5.1 gating.
STATES = {
    "冰点候选": "次日 L 继续创新高（第二次极差）",
    "退潮": "核心反馈 D5 转正",
    "修复": "修复次日核心再创新低",
    "启动/确认": "只有一字可买，C2 为负",
    "主升/扩散": "首次分歧后核心与梯队同时走弱",
    "高潮/分化": "强催化扩散、F 继续上升",
    "混沌/试错": "某题材出现跨日正反馈",
    "样本不足": "积累至少 60 个交易日历史",
}
ALLOWED = {
    "冰点候选": set(), "退潮": set(), "修复": {"P1"}, "混沌/试错": {"P3", "P6"},
    "启动/确认": {"P1", "P2", "P5"}, "主升/扩散": {"P2", "P3", "P5", "P6"}, "高潮/分化": {"P4"},
    "样本不足": set(),
}
PATTERNS = {"P1": "首板→一进二", "P2": "连板核心", "P3": "分歧低吸/首阴", "P4": "断板反包观察",
            "P5": "弱转强观察", "P6": "趋势回踩"}
QUADRANTS = {(True, True): "共振候选：仍须核对价格位置和可成交性",
             (True, False): "权重主导：指数红不代表接力安全",
             (False, True): "局部抱团：机会范围与容量可能更小",
             (False, False): "风险共振：减少不符合系统的试错"}


# ---------------------------------------------------------------- scoring and states


def derive(frame):
    frame = frame.copy()

    def ratio(a, b):
        den = frame[b].astype(float)
        return (frame[a].astype(float) / den.where(den > 0)).astype(float)

    frame["promo1"] = ratio("p1h", "p1n")
    frame["promo2"] = ratio("p2h", "p2n")
    frame["seal_rate"] = ratio("zt", "touched")
    frame["break_rate"] = ratio("zb", "touched")
    return frame


def pct_rank(values, window=WINDOW, minimum=MIN_SAMPLE):
    """Percentile of each value within [T-window, T-1]; T itself is excluded (spec 2)."""
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if math.isnan(arr[i]):
            continue
        past = arr[max(0, i - window):i]
        past = past[~np.isnan(past)]
        if len(past) >= minimum:
            out[i] = 100 * ((past < arr[i]).sum() + 0.5 * (past == arr[i]).sum()) / len(past)
    return out


def score(frame):
    frame = derive(frame).reset_index(drop=True)
    extra = ("amount_yi",)
    for cols in SCORES.values():
        for col, _ in cols:
            frame["pct_" + col] = pct_rank(frame[col]) if col in frame else np.nan
    for col in extra:
        if col in frame:
            frame["pct_" + col] = pct_rank(frame[col])
    for name, cols in SCORES.items():
        parts = pd.concat([frame["pct_" + c] if d > 0 else 100 - frame["pct_" + c] for c, d in cols], axis=1)
        frame[name] = parts.mean(axis=1).where(parts.notna().sum(axis=1) >= 2)
    frame["dF3"] = frame["feedback"] - frame["feedback"].shift(3)
    frame["dL3"] = frame["loss"] - frame["loss"].shift(3)
    frame["b4_5"] = frame["max_board"].shift(5)
    return frame


def _rules(r, hist, theme_confirmed):
    """Spec 3.2 in order. Returns [(state, supporting evidence)]."""
    h, f, lo = r["heat"], r["feedback"], r["loss"]
    if any(pd.isna(x) for x in (h, f, lo)):
        return [("样本不足", "历史分位样本不足或关键指标缺失")]
    prev3 = hist[-3:]
    pf = hist[-1]["feedback"] if hist else np.nan
    out = []
    if lo >= 90 or h <= 10:
        out.append(("冰点候选", f"L={lo:.0f} ≥90 或 H={h:.0f} ≤10"))
    if pd.notna(r["dF3"]) and r["dF3"] < 0 and lo >= 70 and pd.notna(r["b4_5"]) and r["max_board"] < r["b4_5"]:
        out.append(("退潮", f"ΔF3={r['dF3']:.0f}<0，L={lo:.0f}≥70，最高板 {r['max_board']:.0f} 低于 5 日前 {r['b4_5']:.0f}"))
    if (any(x["state"] in ("冰点候选", "退潮") for x in prev3)
            and max((x["loss"] for x in prev3 if pd.notna(x["loss"])), default=0) >= 80
            and lo <= 50 and pd.notna(pf) and f > pf):
        out.append(("修复", f"前 3 日有冰点/退潮且 L 曾 ≥80，今日 L={lo:.0f}≤50，F 由 {pf:.0f} 升至 {f:.0f}"))
    if theme_confirmed and f >= 60 and pd.notna(r.get("pct_promo1")) and r["pct_promo1"] >= 60:
        out.append(("启动/确认", f"同一题材连续 2 日涨停数前 3（{theme_confirmed}），F={f:.0f}，首板晋级率分位 {r['pct_promo1']:.0f}"))
    lastf = [x["feedback"] for x in hist[-2:]]
    if (len(lastf) == 2 and all(pd.notna(x) and x >= 60 for x in lastf) and f >= 60 and lo <= 40
            and pd.notna(r["b4_5"]) and r["max_board"] >= r["b4_5"]):
        out.append(("主升/扩散", f"F 连续 3 日 ≥60，最高板未降，L={lo:.0f}≤40"))
    if h >= 90 and ((pd.notna(r["dF3"]) and r["dF3"] < 0)
                    or (pd.notna(r.get("pct_break_rate")) and r["pct_break_rate"] >= 70)
                    or (pd.notna(r.get("core_ret")) and r["core_ret"] < 0)):
        out.append(("高潮/分化", f"H={h:.0f}≥90，且反馈回落、炸板率偏高或核心收跌"))
    return out or [("混沌/试错", f"未命中其他规则（H={h:.0f}，F={f:.0f}，L={lo:.0f}）")]


def classify(frame, theme_confirmed=None):
    """Sequential pass; each day only sees itself and earlier rows. theme_confirmed: {date: theme}."""
    theme_confirmed = theme_confirmed or {}
    states, reasons, alts, hist = [], [], [], []
    for _, r in frame.iterrows():
        m = _rules(r, hist, theme_confirmed.get(r["date"]))
        states.append(m[0][0])
        reasons.append(m[0][1])
        alts.append([x[0] for x in m[1:]])
        hist.append({"state": m[0][0], "feedback": r["feedback"], "loss": r["loss"]})
    frame = frame.copy()
    frame["state"], frame["reason"], frame["alternatives"] = states, reasons, alts
    return frame


def index_frame(end):
    """CSI 300 closes and MA20 for the quadrant (spec 3.3). The API serves the last 5 years only."""
    data = fetch("a-share-index/prices/historical", {"thscode": "000300.SH", **window(end, 1820)}, 21600)
    bars = candles(data.get("item"), end)
    frame = pd.DataFrame(bars)[["date", "close"]]
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame["hs300_ma20"] = frame["close"].rolling(20).mean()
    frame["hs300_ret"] = frame["close"].pct_change() * 100
    return frame.rename(columns={"close": "hs300"})


def quadrant(r):
    if pd.isna(r.get("hs300")) or pd.isna(r.get("hs300_ma20")) or pd.isna(r.get("feedback")):
        return None
    index_ok = bool(r["hs300"] > r["hs300_ma20"] and (r.get("up_ratio") or 0) >= 0.5)
    short_ok = bool(r["feedback"] >= 50 and (pd.isna(r["dF3"]) or r["dF3"] >= 0))
    return {"index": "改善" if index_ok else "恶化", "short": "改善" if short_ok else "恶化",
            "text": QUADRANTS[(index_ok, short_ok)]}


# ---------------------------------------------------------------- live REST inputs


def midnight_ms(day):
    return int(datetime.combine(day, dtime(), TZ).timestamp() * 1000)


def ready(day, stamp, now=None):
    now = now or datetime.now(TZ)
    if day < now.date():
        return True
    if not stamp:
        return False
    at = datetime.fromtimestamp(int(stamp) / 1000, TZ)
    return at.date() == day and at.time() >= dtime(15, 0)


def previous_day(day):
    days = get_trading_dates("cn", day - timedelta(days=20), day - timedelta(days=1))
    if days is None or not len(days):
        raise ValueError("交易日历不可用")
    return days[-1].date()


def pool(kind, day, refresh=False):
    path = {"zt": "limit-up-pool", "dt": "limit-down-pool", "zb": "limit-break-pool"}[kind]
    final = day < datetime.now(TZ).date()
    rows, page, stamp = {}, 1, None
    while page <= 15:
        data = fetch("a-share/special-data/" + path, {"date_ms": midnight_ms(day), "page": page, "size": 200},
                     30 * 86400 if final else 600, refresh)
        stamp = stamp or data.get("timestamp")
        for x in data.get("item") or []:
            if isinstance(x, dict) and re.fullmatch(r"\d{6}", str(x.get("ticker") or "")):
                rows[x["ticker"]] = x
        if page >= ((data.get("pagination") or {}).get("pages") or 1):
            break
        page += 1
    if not ready(day, stamp):
        raise DataFetchError("Closing pool not ready")
    return rows


def snapshot(day):
    """Full-market quotes; only describe `day` when it is today after the close."""
    if day != datetime.now(TZ).date():
        return None
    items, offset = [], 0
    for _ in range(6):
        data = fetch("a-share/prices/snapshot", {"limit": 2000, "offset": offset}, 1800)
        page = data.get("item") or []
        items.extend(page)
        if len(page) < 2000:
            break
        offset += 2000
    if not ready(day, data.get("timestamp")):
        return None
    quotes = {}
    for x in items:
        try:
            o, h, lo, c, p, v = (float(x[k]) for k in
                                 ("open_price", "high_price", "low_price", "last_price", "prev_price", "volume"))
        except (KeyError, TypeError, ValueError):
            continue
        if p > 0 and c > 0 and v > 0 and re.fullmatch(r"\d{6}", str(x.get("ticker"))):
            quotes[x["ticker"]] = {"open": o, "high": h, "low": lo, "close": c, "prev": p,
                                   "ret": (c / p - 1) * 100, "amount": float(x.get("turnover") or 0)}
    return quotes if len(quotes) >= 1000 else None


def band(code):
    if code.startswith(("4", "8", "92")):
        return 0.3
    return 0.2 if code.startswith(("30", "68")) else 0.1


def limit_price(prev, code, up=True):
    return round(prev * (1 + (band(code) if up else -band(code))) + 1e-9, 2)


def _board(x):
    try:
        return max(1, int(x.get("continue_day_cnt") or 1))
    except (TypeError, ValueError):
        return 1


def _median(xs):
    return float(np.median(xs)) if len(xs) else np.nan


def live_row(day, prev, refresh=False):
    """Indicators for a session absent from the dump: official pools plus the close snapshot."""
    with ThreadPoolExecutor(3) as ex:
        jobs = {k: ex.submit(pool, k, day, refresh) for k in ("zt", "dt", "zb")}
        zt, dt, zb = (jobs[k].result() for k in ("zt", "dt", "zb"))
    quotes = optional(snapshot, day) or {}
    boards = [_board(x) for x in zt.values()]
    pzt = prev["zt"]
    row = {"date": day, "zt": len(zt), "dt": len(dt), "zb": len(zb), "touched": len(zt) + len(zb),
           "max_board": max(boards, default=0), "b1": boards.count(1), "b2": boards.count(2),
           "b3": boards.count(3), "b4": sum(b >= 4 for b in boards), "prev_zt_n": len(pzt),
           "prev_zt_dt": sum(c in dt for c in pzt)}
    for k, test in (("1", lambda b: b == 1), ("2", lambda b: b == 2),
                    ("3", lambda b: b == 3), ("4", lambda b: b >= 4)):
        base = [c for c, b in pzt.items() if test(b)]
        row[f"p{k}n"], row[f"p{k}h"] = len(base), sum(c in zt for c in base)
    yizi = {c for c in zt if c in quotes and quotes[c]["low"] >= quotes[c]["close"] - 0.001}
    top = [c for c, x in zt.items() if _board(x) == row["max_board"]]
    row["top_tradable"] = any(c not in yizi for c in top) if top else None
    if quotes:
        rets = [q["ret"] for q in quotes.values()]
        big = lambda c, q, s: s * q["ret"] >= 50 * band(c)
        row.update(n=len(rets), up_ratio=sum(r > 0 for r in rets) / len(rets), median_ret=_median(rets),
                   mean_ret=float(np.mean(rets)), big_up=sum(big(c, q, 1) for c, q in quotes.items()),
                   big_down=sum(big(c, q, -1) for c, q in quotes.items()),
                   amount_yi=sum(q["amount"] for q in quotes.values()) / 1e8)
        fb = {c: quotes[c] for c in pzt if c in quotes}
        rets_fb = [q["ret"] for q in fb.values()]
        fill = [(q["close"] / q["open"] - 1) * 100 for c, q in fb.items()
                if 0 < q["open"] < limit_price(q["prev"], c) - 0.001]
        fails = [q["ret"] for c, q in fb.items() if pzt[c] >= 2 and c not in zt]
        pmax = max(pzt.values(), default=0)
        row.update(
            fb_open=_median([(q["open"] / q["prev"] - 1) * 100 for q in fb.values() if q["open"] > 0]),
            fb_intraday=_median(fill), fb_close=_median(rets_fb),
            fb_p10=float(np.quantile(rets_fb, 0.1)) if rets_fb else np.nan,
            fb_bigloss=float(np.mean([-q["ret"] >= 50 * band(c) for c, q in fb.items()])) if fb else np.nan,
            fb_loss=float(np.mean([r < 0 for r in rets_fb])) if rets_fb else np.nan,
            fb_multi=_median([q["ret"] for c, q in fb.items() if pzt[c] >= 2]),
            lb_fail=float(np.mean(fails)) if fails else np.nan,
            core_ret=_median([q["ret"] for c, q in fb.items() if pzt[c] == pmax and pmax >= 2]),
            fb_zb=_median([quotes[c]["ret"] for c in prev["zb"] if c in quotes]),
            dt_repair=float(np.mean([quotes[c]["ret"] > 0 for c in prev["dt"] if c in quotes]))
            if any(c in quotes for c in prev["dt"]) else np.nan)
    sets = {"zt": {c: _board(x) for c, x in zt.items()}, "zb": set(zb), "dt": set(dt), "yizi": yizi,
            "moves": {c: q["ret"] for c, q in quotes.items()}}
    return row, sets, zt, zb


def stock_sets(day, rows=None):
    """Limit sets of one session from the dump, plus rows needed for P3/P6."""
    rows = rows if rows is not None else close_market.stock_rows(day - timedelta(days=60), day)
    rows = rows[rows["d"] == day]
    if rows.empty:
        return None
    code = rows["thscode"].str[:6]
    zt = rows["zt"].astype(bool)
    return {
        "zt": dict(zip(code[zt], rows.loc[zt, "board"].astype(int))),
        "zb": set(code[rows["touched"].astype(bool) & ~zt]),
        "dt": set(code[rows["dt"].astype(bool)]),
        "yizi": set(code[zt & rows["yizi"].astype(bool)]),
        "moves": dict(zip(code, rows["ret"].round(2))),
        "rows": rows.assign(code=code),
    }


# ---------------------------------------------------------------- themes (spec D)

SPLIT = re.compile(r"[+＋、,，;；/|]")


def themes(zt_pool, sets):
    groups = {}
    for code, x in zt_pool.items():
        board = sets["zt"].get(code, _board(x))
        for tag in {t.strip()[:20] for t in SPLIT.split(x.get("limit_up_reason") or "") if t.strip()}:
            groups.setdefault(tag, []).append({"code": code, "name": x.get("name"), "board": board,
                                               "time": x.get("limit_up_time"), "seal": x.get("seal_money"),
                                               "yizi": code in sets.get("yizi", set())})
    rows = []
    for tag, xs in groups.items():
        xs.sort(key=lambda x: (x["yizi"], -x["board"], x.get("time") or "99:99"))
        tiers = (any(x["board"] >= 3 for x in xs), any(x["board"] == 2 for x in xs),
                 any(x["board"] == 1 for x in xs))
        rows.append({"name": tag, "count": len(xs), "max_board": max(x["board"] for x in xs),
                     "ladder": sum(tiers), "codes": [x["code"] for x in xs], "members": xs})
    rows.sort(key=lambda r: (-r["count"], -r["max_board"], r["name"]))
    return rows[:15]


def _theme_match(a, b):
    if a["name"] == b["name"]:
        return True
    ta = set(a.get("raw_tags") or [a["name"]])
    tb = set(b.get("raw_tags") or [b["name"]])
    return bool(ta & tb)


def theme_history(archive, day, top):
    """Attach D3 persistence and D6 turnover using archived theme rankings (name or raw_tags overlap)."""
    hist = [archive[d] for d in sorted(archive) if d < day][-5:]
    for t in top:
        t["persistence"] = sum(
            any(_theme_match(t, x) for x in h.get("themes", [])[:5])
            for h in hist
        )
    if hist and top:
        prev_top = hist[-1].get("themes", [])[:3]
        today_top = top[:3]
        inter = sum(any(_theme_match(t, p) for p in prev_top) for t in today_top)
        union = len(prev_top) + len(today_top) - inter
        jaccard = inter / union if union > 0 else None
    else:
        jaccard = None
    return hist, jaccard


def confirmed_theme(hist, top):
    """Spec 3.2 启动/确认: the same theme ranks top 3 by limit-ups on two consecutive days."""
    if not hist:
        return None
    prev = hist[-1].get("themes", [])[:3]
    return next((t["name"] for t in top[:3] if any(_theme_match(t, p) for p in prev)), None)


# ---------------------------------------------------------------- nodes (spec 4)


def node(code, name, subject, evidence, verify):
    return {"id": code, "name": name, "subject": subject, "evidence": evidence, "verify": verify}


def detect_nodes(r, frame, today, prev, top, hist, archive_prev, day):
    out = []
    past = frame[frame["date"] < r["date"]]
    if len(past):
        y = past.iloc[-1]
        if pd.notna(y["loss"]) and y["loss"] >= 90 and pd.notna(r["loss"]) and y["loss"] - r["loss"] >= 30 \
                and pd.notna(r.get("fb_close")) and r["fb_close"] >= 0:
            out.append(node("N1", "冰点转修复", "全市场", f"L 由 {y['loss']:.0f} 降至 {r['loss']:.0f}，C3={r['fb_close']:+.2f}%",
                            "未来 3 日 L 不再回到 ≥90"))
    names = {t["name"]: t for t in top}
    count = lambda h, n: next((x["count"] for x in h.get("themes", []) if x["name"] == n), 0)
    if len(hist) >= 3:
        for t in top[:8]:
            if t["count"] >= 3 and sum(count(h, t["name"]) for h in hist) <= 1:
                out.append(node("N2", "新题材首次发酵", t["name"], f"今日 {t['count']} 家涨停，过去 5 日合计 ≤1",
                                "T+1 该题材昨日涨停股 C2 中位数 > 0"))
        older = hist[:-1]
        for t in top:
            was_n2 = count(hist[-1], t["name"]) >= 3 and sum(count(h, t["name"]) for h in older) <= 1
            if was_n2 and t["count"] >= 3 and t["ladder"] >= 2:
                out.append(node("N3", "新方向跨日确认", t["name"], f"昨日 N2，今日 {t['count']} 家、梯队完整度 {t['ladder']}",
                                "T+1、T+2 题材相对强度 > 0"))
        for t in top:
            if t.get("persistence", 0) >= 3:
                avg = np.mean([count(h, t["name"]) for h in hist[-3:]])
                if t["count"] < 0.5 * avg:
                    out.append(node("N4", "主升首次分歧", t["name"], f"持续度 {t['persistence']}，今日 {t['count']} 家 < 3 日均值 {avg:.1f} 的一半",
                                    "3 日内题材涨停数回到均值以上→正常分歧，否则→退潮开端"))
    broken = []
    if prev and today and prev["zt"]:
        top_b = max(prev["zt"].values())
        broken = [c for c, b in prev["zt"].items() if b == top_b and c not in prev.get("yizi", set())
                  and c not in today["zt"]]
        if broken:
            moves = today.get("moves") or {}
            text = "，".join(f"{c} {moves[c]:+.2f}%" if c in moves else c for c in broken[:4])
            out.append(node("N5", "旧核心断板", f"昨日最高 {top_b} 板", text,
                            "记录 T+1..T+3 收益及同题材 C3，判定补涨 / 反包 / 退潮"))
    p20 = past.tail(20)
    if len(p20) >= 20 and r["max_board"] > p20["max_board"].max() and r.get("top_tradable") is not False:
        out.append(node("N6", "高度压制改变", f"最高 {int(r['max_board'])} 板", f"高于过去 20 日最高 {int(p20['max_board'].max())} 板，且非一字",
                        "T+1 是否晋级，1→2 晋级率是否同步改善"))
    if broken and archive_prev:
        old = {c: x for c, x in (archive_prev.get("pool") or {}).items() if c in broken}
        for c, x in old.items():
            for tag in {t.strip()[:20] for t in SPLIT.split(x.get("reason") or "") if t.strip()}:
                t = names.get(tag)
                firsts = [m for m in (t["members"] if t else []) if m["board"] == 1]
                if len(firsts) >= 3:
                    out.append(node("N7", "高低切", tag, f"旧核心 {c} 断板当日，同题材首板 {len(firsts)} 家",
                                    "低位首板 T+1 C2 中位数 > 0 且不随旧核心同跌"))
    nxt = optional(get_next_trading_date, "cn", day)
    if nxt and (nxt - day).days - 1 >= 3:
        out.append(node("N8", "事件/假期", f"下一交易日 {nxt}", f"休市 {(nxt - day).days - 1} 天", "只做标记，节后单独统计"))
    return out


def follow_up(frame, archive, day):
    """Auto-verdicts for market-level nodes triggered in the previous three sessions."""
    out = []
    dates = list(frame["date"])
    for d in [x for x in sorted(archive) if x < day][-3:]:
        later = frame[(frame["date"] > d) & (frame["date"] <= day)]
        for n in archive[d].get("nodes", []):
            item = {"date": str(d), "id": n["id"], "name": n["name"], "subject": n["subject"], "verdict": "进行中"}
            if n["id"] == "N1" and len(later):
                bad = (later["loss"] >= 90).any()
                item["verdict"] = "失败：L 重回 ≥90" if bad else ("成功" if len(later) >= 3 else "进行中")
            elif n["id"] == "N6" and len(later):
                base = frame.loc[frame["date"] == d, "max_board"]
                if len(base):
                    item["verdict"] = "成功：高度继续抬升" if later["max_board"].iloc[0] > base.iloc[0] else "未晋级"
            if d in dates:
                out.append(item)
    return out


# ---------------------------------------------------------------- candidates (spec 5)

EXPECT = {
    "符合": "9:25 竞价涨幅 ≥ 同题材候选竞价涨幅中位数；开盘 30 分钟题材相对强度 > 0",
    "不符合": "竞价涨幅低于题材中位数 2 个百分点以上；或题材核心低开 > 3%",
    "超预期": "竞价成交额 ÷ 昨日全天成交额高于该模式历史 P80",
    "证伪": "题材整体负反馈（昨日涨停股竞价中位数 < 0）或市场 L 盘中扩散",
    "执行约束": "一字开盘记未成交；T+1 新买当日不可卖；跌停无法卖出顺延",
}
EXPECT_P6 = dict(EXPECT, 符合="9:25 竞价不低于昨收 -1%；开盘 30 分钟站稳 MA10",
                 不符合="低开超过 2% 或开盘 30 分钟跌破 MA20", 超预期="放量突破近 20 日高点",
                 证伪="收盘跌破 MA20 或市场 L 盘中扩散")


def _tags(reason):
    return {t.strip()[:20] for t in SPLIT.split(reason or "") if t.strip()}


def candidates(state, top, today, zt_pool, zb_pool, prev_record, nodes, frame_row):
    """Frozen pool for T+1: every candidate is kept, blocked ones carry the reason (spec 5.1)."""
    allowed = ALLOWED.get(state, set())
    tag_to_theme = {
        tag: t["name"]
        for t in top[:5]
        for tag in [t["name"], *(t.get("raw_tags") or [])]
    }
    related = {n["subject"] for n in nodes if n["id"] in ("N1", "N2")}
    out, seen = [], set()

    def add(code, pattern, why, name=None, theme=None):
        if (code, pattern) in seen:
            return
        seen.add((code, pattern))
        ok = pattern in allowed
        if ok and state == "修复" and pattern == "P1" and not ({"全市场"} & related or theme in related):
            ok, gate = False, "修复期仅限 N1/N2 关联题材"
        else:
            gate = "允许观察" if ok else f"屏蔽：{state} 默认不研究 {PATTERNS[pattern]}"
        out.append({"code": code, "name": name, "pattern": pattern, "pattern_name": PATTERNS[pattern],
                    "theme": theme, "why": why, "status": gate, "allowed": ok,
                    "plan": build_plan(code, pattern, state, ok),
                    **(EXPECT_P6 if pattern == "P6" else EXPECT)})

    yizi = today.get("yizi", set())
    for t in top[:5]:
        members = t["members"]
        firsts = sorted((m for m in members if m["board"] == 1 and not m["yizi"] and (m.get("time") or "99") <= "10:30"),
                        key=lambda m: (m.get("time") or "99", -(m.get("seal") or 0)))
        for m in firsts[:3]:
            add(m["code"], "P1", f"{t['name']} 首板，{m.get('time')} 封板", m["name"], t["name"])
        core = [m for m in members if m["board"] >= 2]
        if core:
            m = sorted(core, key=lambda m: (m["yizi"], -m["board"]))[0]
            add(m["code"], "P2", f"{t['name']} 最高 {m['board']} 板{'（一字降权）' if m['yizi'] else ''}，梯队 {t['ladder']}",
                m["name"], t["name"])
    prev_pool = (prev_record or {}).get("pool") or {}
    moves = today.get("moves") or {}
    for c, x in prev_pool.items():
        matched = [tag_to_theme[t] for t in _tags(x.get("reason")) if t in tag_to_theme]
        if x.get("board", 0) >= 2 and c not in today["zt"] and c in moves and -50 * band(c) < moves[c] < 0 and matched:
            add(c, "P3", f"昨日 {x['board']} 板，今日 {moves[c]:+.2f}%，题材 {matched[0]} 仍在前 5",
                x.get("name"), matched[0])
    for n in nodes:
        if n["id"] == "N5":
            for c in re.findall(r"\d{6}", n["evidence"]):
                add(c, "P4", f"旧核心断板，{n['subject']}", prev_pool.get(c, {}).get("name"))
    for c, x in sorted(zb_pool.items(), key=lambda cx: -(cx[1].get("turnover") or 0)):
        ret = x.get("price_change_ratio_pct") or 0
        if (x.get("open_times") or 1) >= 1 and ret >= 50 * band(c):
            add(c, "P5", f"炸板 {x.get('open_times')} 次，收涨 {ret:.2f}%（≥半个限幅）；炸板池无题材字段",
                x.get("name"))
        if sum(o["pattern"] == "P5" for o in out) >= 5:
            break
    rows = today.get("rows")
    if rows is not None and len(rows):
        p6 = rows[(~rows["zt"].astype(bool)) & (rows["c"] > rows["ma20"]) & (rows["ma20"] > rows["ma20_5"])
                  & ((rows["c"] / rows["ma10"] - 1).abs() <= 0.02) & (rows["v"] < rows["vol5"])]
        for r in p6.sort_values("amt", ascending=False).head(5).itertuples():
            add(r.code, "P6", f"收盘高于上行 MA20，回踩 MA10 {100 * (r.c / r.ma10 - 1):+.1f}%，缩量", _stock_name(r.code))
    return out


def review(prev_record, today):
    if not prev_record or not today:
        return []
    moves = today.get("moves") or {}
    yizi_set = today.get("yizi") or set()
    row_by_code = {}
    t_rows = today.get("rows")
    if t_rows is not None and len(t_rows):
        for r in t_rows.itertuples():
            row_by_code[r.code] = r

    out = []
    for c in prev_record.get("candidates", []):
        code = c["code"]
        allowed = bool(c.get("allowed"))
        vetoed = bool(c.get("veto"))
        r_t = row_by_code.get(code)
        ret_v = float(r_t.ret) if r_t is not None else moves.get(code)
        open_v = float(r_t.open_ret) if (r_t is not None and hasattr(r_t, "open_ret") and pd.notna(r_t.open_ret)) else None
        above_vwap = None
        if r_t is not None and getattr(r_t, "v", 0) and float(r_t.v) > 0:
            raw_vw = float(r_t.amt or 0) / float(r_t.v)
            vw = raw_vw if float(r_t.l) <= raw_vw <= float(r_t.h) else (float(r_t.h) + float(r_t.l) + float(r_t.c)) / 3.0
            above_vwap = float(r_t.c) >= vw - 0.002
        is_yizi_zt = (code in today["zt"]) and (code in yizi_set or (r_t is not None and bool(getattr(r_t, "yizi", False))))

        if code in today["zt"]:
            result = "涨停"
        elif code in today["zb"]:
            result = "炸板"
        elif code in today["dt"]:
            result = "跌停"
        elif ret_v is not None:
            result = f"收盘 {ret_v:+.2f}%"
        else:
            result = "无收盘数据"

        entry = ((c.get("plan") or {}).get("entry") or {})
        min_op = float(entry.get("min_open_pct", -3.0))
        max_ch = float(entry.get("max_chase_pct", 7.0))
        abort_op = float(entry.get("abort_open_pct", -4.0))

        if not allowed or vetoed:
            why_blk = "排雷硬否决" if vetoed else "周期门控屏蔽"
            if code in today["dt"] or (ret_v is not None and ret_v <= -3.0):
                attr = f"🛡 {why_blk}成功避坑（今日重挫 {ret_v if ret_v is not None else -10.0:+.2f}%）"
            elif is_yizi_zt:
                attr = f"🔒 {why_blk}且一字封死无买点（无实盘机会损失）"
            elif code in today["zt"]:
                attr = f"🔎 {why_blk}偏保守错失换手板（复盘转折先锋信号）"
            else:
                attr = f"✓ {why_blk}合规观望（规避非模式内震荡噪音）"
        else:
            if is_yizi_zt:
                attr = "🔒 一字秒板排单受限（合规记未成交·严禁撤单追后排）"
            elif open_v is not None and (open_v <= abort_op or open_v < min_op):
                attr = f"✋ 9:25竞价({open_v:+.2f}%)低于窗口下限（合规放弃未开仓）"
            elif open_v is not None and open_v > max_ch:
                attr = f"✋ 9:25高开({open_v:+.2f}%)超追高红线（防炸板合规放弃）"
            elif open_v is not None and open_v >= 1.5 and above_vwap is False and (ret_v is not None and ret_v < 0):
                attr = f"⚡ 高开({open_v:+.2f}%)破均线诱多（09:45去伪规避/先手去弱）"
            elif code in today["zt"] or (ret_v is not None and ret_v >= 2.5):
                attr = "★ 模式内标准正反馈（竞价入窗+均线承接确认吃肉）"
            elif code in today["zb"]:
                attr = "⚠ 盘中冲板炸板分歧（打板须看封成比/次日低开按L1止损）"
            elif ret_v is not None and ret_v <= -4.0:
                attr = "⚠ 模式内试错回撤（次日按L2低开/破位铁律一刀截断）"
            else:
                attr = "⚖ 模式内分歧换手（按保本线与5日线去弱留强）"

        out.append({
            "code": code,
            "name": c.get("name") or _stock_name(code),
            "pattern": c["pattern"],
            "allowed": allowed,
            "result": result,
            "ret": round(ret_v, 2) if ret_v is not None else None,
            "attribution": attr,
        })
    return out


# ---------------------------------------------------------------- archive and orchestration


def load(day):
    try:
        return json.loads((ARCHIVE / f"{day.isoformat()}.json").read_text())
    except (OSError, ValueError):
        return None


def archive_index():
    out = {}
    for path in sorted(ARCHIVE.glob("????-??-??.json")):
        try:
            out[date.fromisoformat(path.stem)] = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return out


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else round(float(value), 4)
    if isinstance(value, (date, pd.Timestamp)):
        return str(value)[:10]
    return value


def history_frame():
    try:
        return close_market.indicators()
    except (DataFetchError, OSError) as exc:
        LOG.warning("Market dump unavailable for sentiment: %s", type(exc).__name__)
        return pd.DataFrame(columns=["date"])


def maybe_sync(day, force=False):
    """Pull the 10-session increment at most every 30 minutes when the dump lags (or immediately when force=True at 00:00)."""
    marker = close_market.STORE / ".last_sync_attempt"
    if not close_market.DAILY.exists() or (close_market.latest_date() or day) >= day:
        return False
    if not force and marker.exists() and datetime.now().timestamp() - marker.stat().st_mtime < 1800:
        return False
    marker.touch()
    try:
        close_market.sync()
        return (close_market.latest_date() or date.min) >= day
    except Exception as exc:  # noqa: BLE001 - the live path still works without the dump
        LOG.warning("Incremental dump sync failed: %s", type(exc).__name__)
        return False


def compute_adaptive_calibration(frame, current_state):
    """Rolling 120-session out-of-sample feedback drift check for `current_state` against full-history v0.1 baseline."""
    if frame is None or len(frame) < 80 or "fb_intraday" not in frame.columns:
        return None
    f = frame.copy().reset_index(drop=True)
    f["next_c2"] = f["fb_intraday"].shift(-1)
    f["next_c3"] = f["fb_close"].shift(-1)
    valid = f[f["next_c2"].notna() & (f["state"] == current_state)]
    if len(valid) < 8:
        return None
    recent_w = f.iloc[-125:-1]
    prior_w = f.iloc[:-125]
    prior_sub = prior_w[prior_w["next_c2"].notna() & (prior_w["state"] == current_state)]
    rec_sub = recent_w[recent_w["next_c2"].notna() & (recent_w["state"] == current_state)]
    base_sub = prior_sub if len(prior_sub) >= 8 else valid
    hist_med = round(float(base_sub["next_c2"].median()), 2)
    if len(rec_sub) < 3:
        return {
            "state": current_state,
            "samples_120d": int(len(rec_sub)),
            "hist_c2_median_pct": hist_med,
            "recent_c2_median_pct": None,
            "headline": f"十年同状态（{current_state}）次日可成交溢价中位数 {hist_med:+.2f}%（近120日样本较少，维持标准预期）",
        }
    rec_med = round(float(rec_sub["next_c2"].median()), 2)
    drift = round(rec_med - hist_med, 2)
    if rec_med <= -0.8 and drift <= -0.8:
        headline = f"⚠ 滚动自适应校准：近120日【{current_state}】次日实测中位收益降至 {rec_med:+.2f}%（低于十年基准 {hist_med:+.2f}%），量化兑现偏快，明日预期自动下调半档、拒绝追高"
    elif rec_med >= 1.2 and drift >= 0.6:
        headline = f"★ 滚动自适应校准：近120日【{current_state}】次日实测中位收益 {rec_med:+.2f}%（优于十年基准 {hist_med:+.2f}%），接力溢价顺畅"
    else:
        headline = f"✓ 滚动自适应校准：近120日【{current_state}】次日实测中位 {rec_med:+.2f}%（十年基准 {hist_med:+.2f}%，阈值分布稳定）"
    return {
        "state": current_state,
        "samples_120d": int(len(rec_sub)),
        "hist_c2_median_pct": hist_med,
        "recent_c2_median_pct": rec_med,
        "drift_pct": drift,
        "headline": headline,
    }


def _prev_sets(prev_day, rows=None):
    sets = optional(stock_sets, prev_day, rows) if close_market.DAILY.exists() else None
    if sets:
        return sets, False
    zt = optional(pool, "zt", prev_day) or {}
    zb = optional(pool, "zb", prev_day) or {}
    dt = optional(pool, "dt", prev_day) or {}
    return {"zt": {c: _board(x) for c, x in zt.items()}, "zb": set(zb), "dt": set(dt), "yizi": set()}, True


def self_check(source, missing, record_has_pools):
    """Spec 6.3: research section 16 checklist, answered for this run."""
    return [
        {"item": "盘后数据未用于当日盘前信号", "ok": True, "note": "候选只描述 T+1，竞价条件次日核对"},
        {"item": "一字、跌停样本未剔除", "ok": True, "note": "一字记未成交、跌停卖不出顺延"},
        {"item": "未混合涨跌幅制度", "ok": True, "note": "大涨大跌按板块限幅缩放；ST 无法从日K区分（近似）"},
        {"item": "题材归属为当时信息", "ok": record_has_pools, "note": "来自当日官方涨停原因" if record_has_pools else "当日无涨停池"},
        {"item": "不只看均值和胜率", "ok": True, "note": "回测报告含中位数、P10、亏损占比、盈亏比、最长连亏"},
        {"item": "同日样本已聚合", "ok": True, "note": "按信号日等权"},
        {"item": "留出期未调参", "ok": True, "note": "规则为规格书初始值，未校准"},
        {"item": "数据来源", "ok": source == "dump", "note": "本地全市场日K" if source == "dump" else "官方池与快照（口径不同）"},
        *[{"item": "缺口", "ok": False, "note": m} for m in missing],
    ]


def archived_dates():
    return [p.stem for p in sorted(ARCHIVE.glob("????-??-??.json"), reverse=True)]


def analyze(day=None, refresh=False, ai=False):
    day = day or cutoff()
    cached = load(day)
    if cached and not refresh and cached.get("version") == VERSION:
        has_ai = (cached.get("theme_meta") or {}).get("mode") in ("ai", "dict")
        gen_dt = datetime.fromisoformat(cached["generated_at"])
        closed_final = gen_dt.date() > day or (gen_dt.date() == day and gen_dt.time() >= dtime(15, 5))
        age = (datetime.now(TZ) - gen_dt).total_seconds()
        if (not ai or has_ai) and ((bool(cached.get("pool")) and closed_final) or age < 900):
            need_upgrade = (
                not cached.get("playbook")
                or not cached.get("market_meta")
                or not cached.get("battle_anatomy")
                or not ((cached.get("playbook") or {}).get("regime") or {}).get("anatomy_applied")
                or "second_wave_pool" not in (cached.get("playbook") or {})
                or "circuit_breakers" not in (cached.get("playbook") or {})
                or "account_brake" not in (cached.get("playbook") or {})
                or "futures_macro" not in (cached.get("radar") or {})
                or any(not c.get("name") or "toxic_level" not in c for c in (cached.get("candidates") or []))
            )
            if need_upgrade:
                for c in cached.get("candidates") or []:
                    if not c.get("name"):
                        c["name"] = _stock_name(c["code"])
                for rv in cached.get("review") or []:
                    if not rv.get("name"):
                        rv["name"] = _stock_name(rv["code"])
                recent = (
                    optional(close_market.stock_rows, day - timedelta(days=95), day)
                    if close_market.DAILY.exists()
                    else None
                )
                day_sets = optional(stock_sets, day, recent) if recent is not None else None
                arch_all = archive_index()
                seal_map = {k: float(v.get("seal") or 0) for k, v in (cached.get("pool") or {}).items()}
                if cached.get("candidates"):
                    cached["radar"] = _clean(
                        enrich_v2(
                            day,
                            cached["candidates"],
                            (day_sets or {}).get("rows"),
                            recent_rows=recent,
                            seal_by_code=seal_map,
                            themes=cached.get("themes"),
                        )
                    )
                hist_list = [arch_all[d] for d in sorted(arch_all) if d < day][-5:]
                meta = detect_market_meta(day, recent, hist_list, cached.get("metrics"))
                cached["market_meta"] = _clean(meta)
                evaluate_themes_sustainability(
                    cached.get("themes") or [],
                    (cached.get("metrics") or {}).get("zt") or 1,
                    cached.get("radar"),
                    cached.get("pool"),
                    cached.get("candidates"),
                    fan_index=meta["fan_index"],
                )
                from stocklab.services import close_forensics as cf_up

                prev_d_up = previous_day(day)
                prev_sets_up, _ = _prev_sets(prev_d_up, recent)
                if prev_d_up in arch_all and day_sets:
                    cached["review"] = _clean(review(arch_all[prev_d_up], day_sets))
                cached["battle_anatomy"] = _clean(
                    cf_up.compute_short_term_battle_anatomy(
                        day,
                        (prev_sets_up or {}).get("zt"),
                        day_sets,
                        (day_sets or {}).get("rows"),
                        cached.get("themes"),
                        arch_all,
                        stock_name_fn=_stock_name,
                    )
                )
                cached["playbook"] = _clean(
                    build_next_day_playbook(cached, (day_sets or {}).get("rows"), recent_rows=recent, archives=arch_all)
                )
                write_json(ARCHIVE / f"{day.isoformat()}.json", _clean(cached))
            return dict(cached, archived_dates=archived_dates())
    maybe_sync(day)
    base = history_frame()
    base = base[base["date"] <= day]
    missing = []
    prev_day = previous_day(day)
    recent_rows = (
        optional(close_market.stock_rows, day - timedelta(days=95), day)
        if close_market.DAILY.exists()
        else None
    )
    prev, from_pool = _prev_sets(prev_day, recent_rows)
    if from_pool:
        missing.append("昨日集合来自官方涨停池（本地日K缺失）")
    live = optional(live_row, day, prev, refresh)
    zt_pool, zb_pool = (live[2], live[3]) if live else ({}, {})
    if not zt_pool and cached and cached.get("pool"):
        zt_pool = {
            c: {
                "name": v.get("name"),
                "continue_day_cnt": v.get("board", 1),
                "limit_up_reason": v.get("reason"),
                "limit_up_time": v.get("time"),
                "seal_money": v.get("seal"),
            }
            for c, v in cached["pool"].items()
        }
    source = "dump"
    if base.empty or base["date"].iloc[-1] != day:
        if not live:
            raise DataFetchError("No closing data for target day")
        source = "live"
        base = pd.concat([base, pd.DataFrame([live[0]])], ignore_index=True)
        if "n" not in live[0]:
            missing.append("全市场宽度与次日反馈：仅当日收盘快照可得")
    today = optional(stock_sets, day, recent_rows) if source == "dump" else None
    if today is None and live:
        today = live[1]
    if today is None:
        today = {"zt": {}, "zb": set(), "dt": set(), "yizi": set(), "moves": {}}
    if not zt_pool:
        missing.append("官方涨停池不可用：无题材、题材节点与 P1/P2/P3 候选")
    archive = archive_index()
    top, theme_meta = cluster_themes(zt_pool, today, themes(zt_pool, today), use_ai=ai)
    hist, jaccard = theme_history(archive, day, top)
    confirmed = {d: v.get("confirmed_theme") for d, v in archive.items() if v.get("confirmed_theme")}
    confirmed[day] = confirmed_theme(hist, top)
    idx = optional(index_frame, day)
    hs_ret10 = hs_ret30 = 0.0
    if idx is not None:
        if len(idx) >= 11:
            hs_ret10 = float((idx["hs300"].iloc[-1] / idx["hs300"].iloc[-11] - 1) * 100)
        if len(idx) >= 31:
            hs_ret30 = float((idx["hs300"].iloc[-1] / idx["hs300"].iloc[-31] - 1) * 100)
        base = base.merge(idx, on="date", how="left")
    else:
        missing.append("沪深300 历史不可用：无四象限")
    frame = classify(score(base), confirmed)
    r = frame.iloc[-1]
    nodes = detect_nodes(r, frame, today, prev, top, hist, archive.get(prev_day), day)
    prev_record = archive.get(prev_day)
    cands = candidates(r["state"], top, today, zt_pool, zb_pool, prev_record, nodes, r)
    seal_map = {k: float(v.get("seal_money") or 0) for k, v in zt_pool.items()}
    radar = enrich_v2(day, cands, today.get("rows"), hs_ret10, hs_ret30, recent_rows=recent_rows, seal_by_code=seal_map, themes=top)
    prev_nv = (cached or {}).get("night_veto_review")
    if prev_nv and prev_nv.get("hits"):
        hit_by_code = {h["code"]: h for h in prev_nv["hits"] if h.get("code")}
        for c in cands:
            matched = hit_by_code.get(c["code"])
            if matched:
                flag = f"晚间公告「{matched['keyword']}」：{matched['title'][:28]}"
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
    record = {
        "version": VERSION, "date": day, "prev_date": prev_day, "source": source,
        "generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "state": r["state"], "reason": r["reason"], "alternatives": r["alternatives"],
        "contra": STATES[r["state"]], "quadrant": quadrant(r), "confirmed_theme": confirmed[day],
        "allowed_patterns": sorted(ALLOWED.get(r["state"], set())),
        "scores": {name: {"value": r[name], "components": {
            c: {"label": LABELS[c], "value": r.get(c), "pct": r.get("pct_" + c), "direction": d}
            for c, d in cols}} for name, cols in SCORES.items()},
        "deltas": {"dF3": r.get("dF3"), "dL3": r.get("dL3")},
        "metrics": {k: r.get(k) for k in (
            "n", "up_ratio", "median_ret", "hs300_ret", "big_up", "big_down", "amount_yi", "pct_amount_yi",
            "amt_top5", "zt", "zb", "dt", "touched", "seal_rate", "break_rate", "max_board", "yizi", "b1", "b2",
            "b3", "b4", "p1n", "p1h", "p2n", "p2h", "p3n", "p3h", "p4n", "p4h", "promo1", "promo2",
            "fb_open", "fb_intraday", "fb_close", "fb_p10", "fb_bigloss", "fb_loss", "fb_multi", "lb_fail",
            "core_ret", "fb_zb", "dt_repair", "prev_zt_n", "prev_zt_dt")},
        "ew_vs_hs300": (r["mean_ret"] - r["hs300_ret"]) if pd.notna(r.get("mean_ret")) and pd.notna(r.get("hs300_ret")) else None,
        "themes": [{k: v for k, v in t.items() if k != "members"} | {"leaders": t["members"][:3]} for t in top],
        "theme_meta": theme_meta,
        "theme_turnover": jaccard,
        "nodes": nodes,
        "node_followup": follow_up(frame, archive, day),
        "candidates": cands,
        "radar": radar,
        "night_veto_review": prev_nv,
        "auction_review": (cached or {}).get("auction_review"),
        "opening_review": (cached or {}).get("opening_review"),
        "review": review(prev_record, today),
        "pool": {c: {"name": x.get("name"), "board": today["zt"].get(c, _board(x)),
                     "reason": x.get("limit_up_reason"), "time": x.get("limit_up_time"),
                     "seal": x.get("seal_money"), "yizi": c in today.get("yizi", set())}
                 for c, x in zt_pool.items()},
        "series": frame.tail(60)[["date", "zt", "dt", "max_board", "heat", "feedback", "loss", "state"]]
        .to_dict("records"),
        "sample_days": int(frame["heat"].notna().sum()),
        "missing": missing,
        "self_check": self_check(source, missing, bool(zt_pool)),
        "dump": optional(close_market.status) or {"available": False},
        "adaptive_calibration": compute_adaptive_calibration(frame, r["state"]),
    }
    meta = detect_market_meta(day, recent_rows, hist, record["metrics"])
    record["market_meta"] = meta
    evaluate_themes_sustainability(
        record["themes"],
        record["metrics"].get("zt") or 1,
        radar,
        record["pool"],
        cands,
        fan_index=meta["fan_index"],
    )
    from stocklab.services import close_forensics as cf_an

    record["battle_anatomy"] = cf_an.compute_short_term_battle_anatomy(
        day,
        (prev or {}).get("zt"),
        today,
        today.get("rows"),
        record["themes"],
        archive,
        stock_name_fn=_stock_name,
    )
    record["playbook"] = build_next_day_playbook(record, today.get("rows"), recent_rows=recent_rows, archives=archive)
    record = _clean(record)
    if day <= cutoff():
        write_json(ARCHIVE / f"{day.isoformat()}.json", record)
    return dict(record, archived_dates=archived_dates())


def apply_agent_themes(day, clusters, actor="agent"):
    """Persist Agent- or external-LLM-grouped themes onto an archived day without inventable stocks."""
    day = day or cutoff()
    record = load(day) or analyze(day)
    pool_map = record.get("pool") or {}
    if not pool_map:
        raise ValueError(f"{day} 存档无涨停池记录，无法归并题材")
    sets = {
        "zt": {c: int(x.get("board") or 1) for c, x in pool_map.items()},
        "yizi": {c for c, x in pool_map.items() if x.get("yizi")},
    }
    top = merge_by_clusters(pool_map, sets, clusters)
    archive = archive_index()
    hist, jaccard = theme_history(archive, day, top)
    record["themes"] = [{k: v for k, v in t.items() if k != "members"} | {"leaders": t["members"][:3]} for t in top]
    record["theme_meta"] = {"mode": "ai", "model": actor}
    record["theme_turnover"] = jaccard
    record["confirmed_theme"] = confirmed_theme(hist, top)
    # Refresh theme-dependent P1/P2 candidates from the merged themes while preserving P3-P6.
    kept = [c for c in record.get("candidates", []) if c["pattern"] not in ("P1", "P2")]
    allowed = ALLOWED.get(record["state"], set())
    rebuilt = []
    seen = set()
    for t in top[:5]:
        members = t["members"]
        firsts = sorted(
            (m for m in members if m["board"] == 1 and not m["yizi"] and (m.get("time") or "99") <= "10:30"),
            key=lambda m: (m.get("time") or "99", -(m.get("seal") or 0)),
        )
        for m in firsts[:3]:
            if (m["code"], "P1") not in seen:
                seen.add((m["code"], "P1"))
                ok = "P1" in allowed
                rebuilt.append({
                    "code": m["code"], "name": m["name"], "pattern": "P1", "pattern_name": PATTERNS["P1"],
                    "theme": t["name"], "why": f"{t['name']} 首板，{m.get('time') or '盘中'} 封板",
                    "status": "允许观察" if ok else f"屏蔽：{record['state']} 默认不研究 {PATTERNS['P1']}",
                    "allowed": ok, "plan": build_plan(m["code"], "P1", record["state"], ok), **EXPECT,
                })
        core = [m for m in members if m["board"] >= 2]
        if core:
            m = sorted(core, key=lambda m: (m["yizi"], -m["board"]))[0]
            if (m["code"], "P2") not in seen:
                seen.add((m["code"], "P2"))
                ok = "P2" in allowed
                rebuilt.append({
                    "code": m["code"], "name": m["name"], "pattern": "P2", "pattern_name": PATTERNS["P2"],
                    "theme": t["name"], "why": f"{t['name']} 最高 {m['board']} 板，梯队 {t['ladder']}",
                    "status": "允许观察" if ok else f"屏蔽：{record['state']} 默认不研究 {PATTERNS['P2']}",
                    "allowed": ok, "plan": build_plan(m["code"], "P2", record["state"], ok), **EXPECT,
                })
    old_by_code = {c["code"]: c for c in record.get("candidates", [])}
    missing_enrich = []
    for item in rebuilt:
        prev_c = old_by_code.get(item["code"]) or {}
        for k in ("seat_tag", "dragon_tiger", "dev10_pct", "dev30_pct", "veto", "risk_flags", "night_veto"):
            if k in prev_c:
                item[k] = prev_c[k]
        if "seat_tag" not in item:
            missing_enrich.append(item)
        elif item.get("veto"):
            item["allowed"] = False
            item["status"] = "排雷否决：" + "；".join(item.get("risk_flags") or ["高危监控"])
            item["plan"]["entry"]["max_pos_pct"] = 0.0
    recent = optional(close_market.stock_rows, day - timedelta(days=95), day) if close_market.DAILY.exists() else None
    day_sets = optional(stock_sets, day, recent) if recent is not None else None
    if missing_enrich:
        enrich_v2(day, missing_enrich, (day_sets or {}).get("rows"), recent_rows=recent)
    record["candidates"] = _clean(rebuilt + kept)
    evaluate_themes_sustainability(
        record["themes"],
        (record.get("metrics") or {}).get("zt") or 1,
        record.get("radar"),
        record.get("pool"),
        record["candidates"],
        fan_index=((record.get("market_meta") or {}).get("fan_index")) or 55,
    )
    from stocklab.services import close_forensics as cf_ag

    prev_ag, _ = _prev_sets(previous_day(day), recent)
    record["battle_anatomy"] = cf_ag.compute_short_term_battle_anatomy(
        day,
        (prev_ag or {}).get("zt"),
        day_sets,
        (day_sets or {}).get("rows"),
        record["themes"],
        archive,
        stock_name_fn=_stock_name,
    )
    record["playbook"] = build_next_day_playbook(record, (day_sets or {}).get("rows"), recent_rows=recent, archives=archive)
    record = _clean(record)
    write_json(ARCHIVE / f"{day.isoformat()}.json", record)
    return dict(record, archived_dates=archived_dates())


def verify_night_veto(plan_day=None, refresh=True):
    """Run 00:00 midnight bad-announcement veto check, and auto-backfill `daily-k-10d` if 17:45 ran before upstream dump was ready."""
    now = datetime.now(TZ)
    plan_day = plan_day or cutoff(now)
    record = load(plan_day)
    # Auto-heal 17:45 upstream Parquet generation lag at midnight!
    if refresh and close_market.DAILY.exists() and ((record or {}).get("source") == "live" or (close_market.latest_date() or date.min) < plan_day):
        if maybe_sync(plan_day, force=True):
            record = analyze(plan_day, refresh=True, ai=False)
    if not record:
        record = analyze(plan_day)
    result = _clean(check_night_announcements(record, refresh=refresh))
    saved = load(plan_day) or record
    saved["candidates"] = _clean(record.get("candidates") or [])
    saved["night_veto_review"] = result
    recent_nv = optional(close_market.stock_rows, plan_day - timedelta(days=95), plan_day) if close_market.DAILY.exists() else None
    day_sets = optional(stock_sets, plan_day, recent_nv) if recent_nv is not None else None
    saved["playbook"] = build_next_day_playbook(saved, (day_sets or {}).get("rows"), recent_rows=recent_nv, archives=archive_index())
    write_json(ARCHIVE / f"{plan_day.isoformat()}.json", _clean(saved))
    return result


def verify_auction(plan_day=None, refresh=False):
    """Run T+1 9:25 auction verification against `plan_day` and persist into its archive."""
    now = datetime.now(TZ)
    if plan_day is None:
        today = now.date()
        end = cutoff(now)
        plan_day = end if today > end else previous_day(end)
    record = analyze(plan_day)
    # Automatic catch-up if 00:00 midnight job did not run due to sleep before live T+1 morning open
    caught_up_nv = False
    if not record.get("night_veto_review") and plan_day >= cutoff(now):
        record["night_veto_review"] = _clean(check_night_announcements(record, refresh=False))
        caught_up_nv = True
    existing = record.get("auction_review")
    if existing and not refresh and (existing.get("mode") == "live_auction" or plan_day < cutoff(now)) and not caught_up_nv:
        return existing
    result = _clean(check_auction(record))
    saved = load(plan_day)
    if saved:
        if caught_up_nv:
            saved["candidates"] = _clean(record.get("candidates") or [])
            saved["night_veto_review"] = record["night_veto_review"]
        saved["auction_review"] = result
        write_json(ARCHIVE / f"{plan_day.isoformat()}.json", saved)
    return result


def verify_opening(plan_day=None, refresh=False):
    """Run T+1 09:45 opening follow-through check against `plan_day` and persist into its archive."""
    now = datetime.now(TZ)
    if plan_day is None:
        today = now.date()
        end = cutoff(now)
        plan_day = end if today > end else previous_day(end)
    record = analyze(plan_day)
    existing = record.get("opening_review")
    if existing and not refresh and (existing.get("mode") == "live_0945" or plan_day < cutoff(now)):
        return existing
    result = _clean(check_opening(record))
    saved = load(plan_day)
    if saved:
        saved["opening_review"] = result
        write_json(ARCHIVE / f"{plan_day.isoformat()}.json", saved)
    return result


def align_archives(use_ai=False):
    """Unify theme grouping, persistence, turnover, and v0.2 radar across all existing local archives oldest-first."""
    days = sorted(archive_index())
    aligned = []
    for d in days:
        rec = load(d)
        if not rec:
            continue
        pool_map = rec.get("pool") or {}
        if pool_map:
            raw_tags = {
                t.strip()[:20]
                for x in pool_map.values()
                for t in SPLIT.split(x.get("reason") or "")
                if t.strip()
            }
            clusters = canonical_clusters_for_tags(raw_tags)
            if clusters:
                rec = apply_agent_themes(d, clusters, actor="主线同义词典")
                saved = load(d)
                if saved:
                    saved["version"] = VERSION
                    write_json(ARCHIVE / f"{d.isoformat()}.json", _clean(saved))
            elif use_ai:
                analyze(d, refresh=True, ai=True)
            else:
                # Recompute persistence/turnover against earlier aligned days
                archive = archive_index()
                top = rec.get("themes") or []
                _, jaccard = theme_history(archive, d, top)
                rec["themes"] = top
                rec["theme_turnover"] = jaccard
                rec["version"] = VERSION
                write_json(ARCHIVE / f"{d.isoformat()}.json", _clean(rec))
        # Ensure all candidates have v0.2 seat_tag / dev10_pct and completed past days have historical reviews
        saved = load(d)
        if saved:
            dirty = False
            cands = saved.get("candidates") or []
            if cands and not any(c.get("dragon_tiger") for c in cands):
                day_sets = optional(stock_sets, d) if close_market.DAILY.exists() else None
                enrich_v2(d, cands, (day_sets or {}).get("rows"))
                dirty = True
            if d < cutoff():
                if not saved.get("auction_review"):
                    ar = optional(check_auction, saved)
                    if ar:
                        saved["auction_review"] = _clean(ar)
                        dirty = True
                if not saved.get("opening_review"):
                    orv = optional(check_opening, saved)
                    if orv:
                        saved["opening_review"] = _clean(orv)
                        dirty = True
            if dirty:
                write_json(ARCHIVE / f"{d.isoformat()}.json", _clean(saved))
        aligned.append(str(d))
    return {"aligned_days": len(aligned), "first": aligned[0] if aligned else None, "last": aligned[-1] if aligned else None}


def _ledger_bucket(label, samples):
    n_sig = len(samples)
    filled = [s for s in samples if s["filled"]]
    n_fill = len(filled)
    if not n_fill:
        return {
            "group": label,
            "signals": n_sig,
            "filled": 0,
            "fill_rate_pct": 0.0 if n_sig else None,
            "t1_intraday_mean_pct": None,
            "net_mean_pct": None,
            "net_median_pct": None,
            "win_rate_pct": None,
            "big_loss_rate_pct": None,
        }
    t1s = [s["t1_intraday"] for s in filled]
    nets = [s["net"] for s in filled]
    return {
        "group": label,
        "signals": n_sig,
        "filled": n_fill,
        "fill_rate_pct": round(100.0 * n_fill / max(1, n_sig), 1),
        "t1_intraday_mean_pct": round(float(np.mean(t1s)), 2),
        "net_mean_pct": round(float(np.mean(nets)), 2),
        "net_median_pct": round(float(np.median(nets)), 2),
        "win_rate_pct": round(100.0 * sum(x > 0 for x in nets) / n_fill, 1),
        "big_loss_rate_pct": round(100.0 * sum(s["big_loss"] for s in filled) / n_fill, 1),
    }


def funnel_ledger():
    """Aggregate all local daily sentiment archives into a forward-validation funnel performance ledger."""
    archive = archive_index()
    if not archive or not close_market.DAILY.exists():
        return {
            "completed_days": 0,
            "pending_days": len(archive),
            "span": None,
            "gate_comparison": [],
            "intraday_comparison": [],
            "seat_comparison": [],
            "pattern_breakdown": [],
            "takeaways": [],
        }

    days = sorted(archive)
    rows = close_market.stock_rows(days[0] - timedelta(days=10), max(days[-1], cutoff()) + timedelta(days=15))
    if rows.empty:
        return {
            "completed_days": 0,
            "pending_days": len(archive),
            "span": None,
            "gate_comparison": [],
            "intraday_comparison": [],
            "seat_comparison": [],
            "pattern_breakdown": [],
            "takeaways": [],
        }

    as_date = lambda x: x.date() if hasattr(x, "date") else x
    by_dc = {(as_date(r.d), r.thscode[:6]): r for r in rows.itertuples()}
    trading_days = sorted({d for d, _ in by_dc})
    day_idx = {d: i for i, d in enumerate(trading_days)}

    samples = []
    completed, pending = [], 0
    for d in days:
        idx = day_idx.get(d)
        if idx is None or idx + 1 >= len(trading_days):
            pending += 1
            continue
        t1_d = trading_days[idx + 1]
        t2_d = trading_days[idx + 2] if idx + 2 < len(trading_days) else None
        t3_d = trading_days[idx + 3] if idx + 3 < len(trading_days) else None
        completed.append(str(d))

        rec = archive[d]
        cands = rec.get("candidates") or []
        pool_map = rec.get("pool") or {}

        # Saved or reconstructed 9:25 auction verdicts
        auc_map = {x["code"]: x["verdict"] for x in ((rec.get("auction_review") or {}).get("items") or []) if x.get("code")}
        if not auc_map and cands:
            quotes = {}
            for code in {*(c["code"] for c in cands), *pool_map.keys()}:
                r1 = by_dc.get((t1_d, code))
                if r1 is not None and r1.o > 0:
                    quotes[code] = {
                        "price": float(r1.o),
                        "pct": round(float(r1.open_ret), 2),
                        "close_pct": round(float(r1.ret), 2),
                        "yizi": bool(r1.yizi and r1.zt),
                        "yday_ratio_pct": None,
                        "vol_ratio": None,
                        "tags": [],
                    }
            pool_pcts = [quotes[c]["pct"] for c in pool_map if c in quotes]
            pool_med = float(np.median(pool_pcts)) if pool_pcts else None
            theme_pcts = {}
            for c in cands:
                if c.get("theme") and c["code"] in quotes:
                    theme_pcts.setdefault(c["theme"], []).append(quotes[c["code"]]["pct"])
            for c, info in pool_map.items():
                if c in quotes:
                    for tag in _PLAN_SPLIT.split(info.get("reason") or ""):
                        t = tag.strip()[:20]
                        if t:
                            theme_pcts.setdefault(t, []).append(quotes[c]["pct"])
            theme_meds = {k: float(np.median(v)) for k, v in theme_pcts.items() if v}
            for c in cands:
                auc_map[c["code"]] = evaluate_candidate_auction(c, quotes, theme_meds, pool_med)["verdict"]

        # Saved or reconstructed 09:45 / intraday VWAP support verdicts
        opn_map = {x["code"]: x["verdict"] for x in ((rec.get("opening_review") or {}).get("items") or []) if x.get("code")}

        for c in cands:
            code = c["code"]
            r1 = by_dc.get((t1_d, code))
            if r1 is None or r1.o <= 0:
                continue
            opn_v = opn_map.get(code)
            if not opn_v:
                raw_vwap = (float(r1.amt or 0) / float(r1.v)) if r1.v > 0 else float(r1.c)
                vwap = raw_vwap if r1.l <= raw_vwap <= r1.h else (float(r1.h) + float(r1.l) + float(r1.c)) / 3.0
                above_vwap = float(r1.c) >= vwap - 0.002
                from_open = (float(r1.c) / float(r1.o) - 1.0) * 100.0
                lim = float(r1.band) * 100.0
                if r1.yizi and r1.zt:
                    opn_v = "一字封死无买点"
                elif float(r1.ret) >= lim - 0.15:
                    opn_v = "封板晋级确认"
                elif float(r1.open_ret) >= 1.5 and (from_open <= -2.0 or float(r1.ret) < 0) and not above_vwap:
                    opn_v = "高开跳水证伪（诱多）"
                elif above_vwap and float(r1.ret) > 0 and from_open >= -0.5:
                    opn_v = "站稳均线承接有效"
                else:
                    opn_v = "水下或分歧走弱"

            unfillable = bool(
                (r1.yizi and r1.zt)
                or (float(r1.open_ret) >= float(r1.band) * 85.0 and r1.zt and float(r1.l) >= float(r1.o) * 0.998)
            )
            if unfillable:
                samples.append({
                    "date": str(d),
                    "code": code,
                    "pattern": c["pattern"],
                    "allowed": bool(c.get("allowed")),
                    "veto": bool(c.get("veto")),
                    "seat_tag": str(c.get("seat_tag") or "未上榜"),
                    "auc": auc_map.get(code, "未知"),
                    "opn": opn_v,
                    "filled": False,
                })
                continue

            rush = 0.0015 if float(r1.open_ret) >= 3.0 else 0.0
            buy_px = float(r1.o) * (1.0 + 0.0005 + rush)
            t1_intraday = (float(r1.c) / (buy_px * 1.0005) - 1.0) * 100.0

            r2 = by_dc.get((t2_d, code)) if t2_d else None
            r3 = by_dc.get((t3_d, code)) if t3_d else None
            if r2 is not None and r2.o > 0:
                stop_hit = (float(r1.c) / float(r1.o) - 1.0 <= -0.03) or (float(r2.open_ret) <= -1.8)
                if r2.yizi and r2.dt:
                    raw_exit = float(r3.o) if (r3 is not None and r3.o > 0) else float(r2.c)
                else:
                    raw_exit = float(r2.o) if stop_hit else float(r2.c)
                net = (raw_exit * (1.0 - 0.0015) / (buy_px * 1.0005) - 1.0) * 100.0
            else:
                net = t1_intraday

            samples.append({
                "date": str(d),
                "code": code,
                "pattern": c["pattern"],
                "allowed": bool(c.get("allowed")),
                "veto": bool(c.get("veto")),
                "seat_tag": str(c.get("seat_tag") or "未上榜"),
                "auc": auc_map.get(code, "未知"),
                "opn": opn_v,
                "filled": True,
                "t1_intraday": t1_intraday,
                "net": net,
                "big_loss": (t1_intraday <= -5.0) or (net <= -5.0),
            })

    allow_grp = _ledger_bucket("门控+排雷允许", [s for s in samples if s["allowed"] and not s["veto"]])
    block_all = _ledger_bucket("门控或排雷拦截（合计）", [s for s in samples if (not s["allowed"]) or s["veto"]])
    gate_only = _ledger_bucket("其中：周期门控屏蔽", [s for s in samples if (not s["allowed"]) and (not s["veto"])])
    veto_only = _ledger_bucket("其中：硬排雷/晚间公告否决", [s for s in samples if s["veto"]])

    ok_flow = _ledger_bucket(
        "9:25达标 + 09:45站稳均线/封板",
        [s for s in samples if s["auc"] in ("超预期", "符合预期") and s["opn"] in ("封板晋级确认", "站稳均线承接有效")],
    )
    trap_flow = _ledger_bucket(
        "9:25达标 但 09:45高开跳水诱多证伪",
        [s for s in samples if s["auc"] in ("超预期", "符合预期") and "跳水证伪" in s["opn"]],
    )
    overhigh_flow = _ledger_bucket("9:25高开过猛禁追", [s for s in samples if s["auc"] == "高开过猛禁追"])
    weak_flow = _ledger_bucket("9:25竞价不及预期 / 证伪取消", [s for s in samples if s["auc"] in ("不及预期", "证伪/取消")])

    good_keys = ("合力", "真机构", "机构主买", "游资主买")
    bad_keys = ("拉萨", "一家独大", "净卖出", "恶劣席位", "三板组", "对倒", "假机构", "量化席位主导", "一日游砸盘")
    good_seat = _ledger_bucket(
        "龙虎榜真机构/格局游资合力主买",
        [s for s in samples if any(k in s["seat_tag"] for k in good_keys)],
    )
    warn_seat = _ledger_bucket(
        "恶劣席位(量化/三板组/假机构/对倒) / 拉萨接盘 / 净卖警示",
        [s for s in samples if any(k in s["seat_tag"] for k in bad_keys)],
    )
    plain_seat = _ledger_bucket(
        "未上榜或普通中性席位",
        [
            s
            for s in samples
            if not any(k in s["seat_tag"] for k in (*good_keys, *bad_keys))
        ],
    )

    pat_rows = [
        _ledger_bucket(f"{p} {PATTERNS[p]}（门控允许）", [s for s in samples if s["pattern"] == p and s["allowed"] and not s["veto"]])
        for p in PATTERNS
    ]
    pat_rows = [r for r in pat_rows if r["signals"] > 0]

    takeaways = []
    if allow_grp["net_mean_pct"] is not None and block_all["net_mean_pct"] is not None:
        diff = round(allow_grp["net_mean_pct"] - block_all["net_mean_pct"], 2)
        bl_diff = round((allow_grp["big_loss_rate_pct"] or 0) - (block_all["big_loss_rate_pct"] or 0), 1)
        takeaways.append(
            f"周期门控与排雷层：允许组平均净收益 {allow_grp['net_mean_pct']:+.2f}% vs 拦截组 {block_all['net_mean_pct']:+.2f}%（超额 {diff:+.2f}%，大面率差 {bl_diff:+.1f}pct）。"
        )
    if ok_flow["net_mean_pct"] is not None and trap_flow["net_mean_pct"] is not None:
        diff2 = round(ok_flow["net_mean_pct"] - trap_flow["net_mean_pct"], 2)
        takeaways.append(
            f"早盘 09:45 均线承接层：站稳确认组净均值 {ok_flow['net_mean_pct']:+.2f}% vs 高开跳水诱多组 {trap_flow['net_mean_pct']:+.2f}%（规避诱多差值 {diff2:+.2f}%）。"
        )
    if good_seat["net_mean_pct"] is not None and warn_seat["net_mean_pct"] is not None:
        diff3 = round(good_seat["net_mean_pct"] - warn_seat["net_mean_pct"], 2)
        takeaways.append(
            f"龙虎榜资金席位层：机构/游资主买组净均值 {good_seat['net_mean_pct']:+.2f}% vs 拉萨/一家独大/净卖警示组 {warn_seat['net_mean_pct']:+.2f}%（溢价差 {diff3:+.2f}%）。"
        )

    return _clean({
        "completed_days": len(completed),
        "pending_days": pending,
        "span": f"{completed[0]} 至 {completed[-1]}" if completed else None,
        "total_signals": len(samples),
        "note": "基于本地每日真实存档前向核验；计入高开≥3%附加15bp抢筹滑点、秒板不可成交、1万元单笔双边最低5元佣金+印花税及X3 T+1预期管理止损。",
        "gate_comparison": [allow_grp, block_all, gate_only, veto_only],
        "intraday_comparison": [ok_flow, trap_flow, overhigh_flow, weak_flow],
        "seat_comparison": [good_seat, warn_seat, plain_seat],
        "pattern_breakdown": pat_rows,
        "takeaways": takeaways,
    })


def text(record):
    """Compact factual summary for the market-review prompt."""
    m = record["metrics"]
    pct = lambda v: "—" if v is None else f"{v * 100:.0f}%"
    n = lambda v: "—" if v is None else f"{v:.0f}"
    s = {k: record["scores"][k]["value"] for k in ("heat", "feedback", "loss")}
    lines = [
        f"短线情绪（{record['date']}，规格书 v0.1 规则假设，非交易信号）：{record['state']}。{record['reason']}",
        "H/F/L = " + " / ".join(n(s[k]) for k in ("heat", "feedback", "loss")) + f"；主要反证：{record['contra']}",
        f"涨停 {n(m.get('zt'))}，炸板 {n(m.get('zb'))}，跌停 {n(m.get('dt'))}，炸板率 {pct(m.get('break_rate'))}，"
        f"最高 {n(m.get('max_board'))} 板，首板晋级率 {pct(m.get('promo1'))}（n={n(m.get('p1n'))}）。",
    ]
    if m.get("fb_close") is not None:
        lines.append(f"昨日涨停今日收盘中位 {m['fb_close']:+.2f}%，上涨占比 {pct(m.get('up_ratio'))}。")
    if record.get("quadrant"):
        q = record["quadrant"]
        lines.append(f"指数×短线：{q['index']}×{q['short']}，{q['text']}")
    if record["themes"]:
        lines.append("涨停原因前列：" + "，".join(f"{t['name']} {t['count']}家" for t in record["themes"][:5]))
    lines += [f"节点 {x['id']} {x['name']} · {x['subject']} · {x['evidence']}" for x in record["nodes"][:5]]
    return "\n".join(lines)


def daily_text(day):
    try:
        return "\n" + text(analyze(day))
    except Exception as exc:  # noqa: BLE001 - optional enrichment of the market review
        LOG.warning("Sentiment summary unavailable: %s", type(exc).__name__)
        return ""


# ---------------------------------------------------------------- validation (spec 6)

PERIODS = (("校准期 2016–2021", date(2000, 1, 1), date(2021, 12, 31)),
           ("验证期 2022–2023", date(2022, 1, 1), date(2023, 12, 31)),
           ("留出期 2024–", date(2024, 1, 1), date(2100, 1, 1)))
EXITS = {
    "x1": "T+2 开盘",
    "x2": "T+2 收盘",
    "x3": "T+1 预期管理（日内跌3%或次日低开1.8%则T+2早盘止损，否则T+2收盘）",
}


def _stats(series, events=None, filled=None):
    r = series.dropna()
    if len(r) < 5:
        return None
    std = r.std(ddof=1)
    wins, losses = r[r > 0], r[r < 0]
    streak = longest = 0
    for x in r:
        streak = streak + 1 if x < 0 else 0
        longest = max(longest, streak)
    curve = (1 + r).cumprod()
    return {"days": len(r), "events": int(events.sum()) if events is not None else None,
            "fill": round(float(filled.sum() / max(1, events.sum())), 3) if events is not None else None,
            "mean": round(100 * r.mean(), 3), "median": round(100 * r.median(), 3),
            "p10": round(100 * r.quantile(0.1), 2), "loss_share": round(float((r < 0).mean()), 3),
            "payoff": round(float(wins.mean() / -losses.mean()), 2) if len(wins) and len(losses) else None,
            "max_losing": longest, "mdd": round(100 * float((curve / curve.cummax() - 1).min()), 1),
            "t": round(float(r.mean() / std * math.sqrt(len(r))), 2) if std > 0 else None}


def evaluate(frame, ev, base=None):
    """Per pattern/exit/state statistics on equal-weight signal-day returns, plus gate and baseline."""
    ev = ev[ev["tradable"]]
    rows = []
    states = frame[["date", "state"]]
    for x in EXITS:
        daily = (ev.assign(net=ev[x].where(ev["filled"]))
                 .groupby(["date", "family"]).agg(net=("net", "mean"), events=("net", "size"),
                                                  filled=("filled", "sum")).reset_index()
                 .merge(states, on="date", how="left"))
        for period, lo, hi in PERIODS:
            part = daily[(daily["date"] >= lo) & (daily["date"] <= hi)]
            for fam in PATTERNS:
                sub = part[part["family"] == fam]
                gated = sub.loc[sub["state"].map(lambda s: fam in ALLOWED.get(s, set())).astype(bool)]
                groups = [("全部", sub), ("状态门控", gated)]
                if x == "x1":
                    groups += [(s, sub[sub["state"] == s]) for s in STATES if s != "样本不足"]
                for label, g in groups:
                    s = _stats(g["net"], g["events"], g["filled"])
                    if s:
                        rows.append({"exit": x, "period": period, "pattern": f"{fam} {PATTERNS[fam]}",
                                     "group": label, **s})
            if base is not None:
                b = base[(base["date"] >= lo) & (base["date"] <= hi)]
                s = _stats(b[x], b["events"], b["filled"])
                if s:
                    rows.append({"exit": x, "period": period, "pattern": "全市场基准", "group": "全部", **s})
    return pd.DataFrame(rows)


def report(frame, table):
    span = f"{frame['date'].iloc[0]} 至 {frame['date'].iloc[-1]}"
    counts = frame["state"].value_counts()
    head = "|区间|形态|分组|信号日|事件|可成交|日均净%|中位%|P10%|亏损日|盈亏比|最长连亏|回撤%|t|"
    rule = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"

    def rows(sub):
        for r in sub.itertuples():
            fill = f"{r.fill:.0%}" if r.fill == r.fill and r.fill is not None else "—"
            yield (f"|{r.period}|{r.pattern}|{r.group}|{r.days}|{r.events}|{fill}|{r.mean:+.3f}|{r.median:+.3f}|"
                   f"{r.p10:+.2f}|{r.loss_share:.0%}|{r.payoff if r.payoff == r.payoff else '—'}|{r.max_losing}|"
                   f"{r.mdd}|{r.t if r.t == r.t else '—'}|")

    x1 = table[table["exit"] == "x1"]
    lines = [
        "# 盘后情绪状态回测（规格书 v0.1 第 6 节，自动生成）", "",
        f"数据：同花顺全市场不复权日K，{span}，{len(frame)} 个交易日。状态与门控使用规格书初始阈值，**未经校准**（规格书第二阶段回放）。",
        "入场 T+1 开盘：一字板与高开≥8.5%秒封不炸的真强股均记排板未成交，而摸板炸板的伪强股保留成交（计入逆向选择）；"
        "高开≥3%额外加收 15bp 抢筹滑点；按单笔 1 万元小资金计最低 5 元佣金（单边 5bp）＋基础滑点 5bp＋当期卖出印花税；"
        "T+2 一字跌停卖不出顺延至 T+3 开盘。",
        "统计单位为信号日（同日等权），t 值、最长连亏与回撤均按信号日序列计算；回撤为逐日复利近似，持有期重叠未拆分。",
        "日K只能近似形态：P1/P2 缺少题材前 5 与封板时间过滤，P2 取全市场最高板，P5 无开板次数。题材版本只能用每日存档前向检验。", "",
        "## 状态分布", "", "|状态|交易日|", "|---|---|", *[f"|{k}|{v}|" for k, v in counts.items()], "",
        "## 1. 状态门控 vs 不过滤 vs 全市场基准（出场 X1）", "", head, rule,
        *rows(x1[x1["group"].isin(["全部", "状态门控"])]), "",
        "## 2. 三种出场的对比（不过滤）", "",
        "|出场|区间|形态|信号日|日均净%|中位%|亏损日|t|", "|---|---|---|---|---|---|---|---|",
        *[f"|{EXITS[r.exit]}|{r.period}|{r.pattern}|{r.days}|{r.mean:+.3f}|{r.median:+.3f}|{r.loss_share:.0%}|"
          f"{r.t if r.t == r.t else '—'}|" for r in table[table["group"] == "全部"].itertuples()], "",
        "## 3. 各状态明细（出场 X1）", "", head, rule,
        *rows(x1[~x1["group"].isin(["全部", "状态门控"])]), "",
        "## 解读边界", "",
        "- 若门控在三个区间都未稳定优于“全部”，说明该状态规则对该形态没有增量信息。",
        "- 已纳入高开抢筹附加滑点（+15bp）、秒板排不到而炸板吃面的逆向选择、以及 1 万元小资金最低 5 元佣金损耗；仍未模拟 ST 5% 限幅与除权参考价。",
        "- 本表只检验情绪状态过滤是否增加信息，不构成交易系统。"]
    return "\n".join(lines) + "\n"
