"""Dynamic A-share popular tactic detector, theme climax / one-day-wonder analyzer, and real-time intraday pulse."""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime, timedelta

import numpy as np
import pandas as pd

from stocklab.calendar import get_effective_trading_date
from stocklab.services import close_market
from stocklab.services.close_data import CACHE, TZ, cutoff, fetch, optional, symbol, write_json

LOG = logging.getLogger(__name__)
SPLIT = re.compile(r"[+＋、,，;；/|]")


# ---------------------------------------------------------------- 1. Market Meta: What Tactic Is Working Right Now?


def _tactic_stat(key, name, style_family, sub_df, ret_col, win_cond=None, big_loss_th=-5.0, desc="", how_to=""):
    valid = sub_df[sub_df[ret_col].notna()] if len(sub_df) else sub_df
    n = int(len(valid))
    if n == 0:
        return {
            "key": key,
            "name": name,
            "family": style_family,
            "samples_10d": 0,
            "avg_next_ret_pct": None,
            "median_next_ret_pct": None,
            "win_rate_pct": None,
            "big_loss_rate_pct": None,
            "hot_score": 40,
            "temperature": "样本观望",
            "desc": desc,
            "how_to": how_to,
        }
    rets = valid[ret_col].astype(float)
    avg_r = float(rets.mean())
    med_r = float(rets.median())
    wins = float(win_cond(valid).mean() * 100.0) if win_cond is not None else float((rets > 0).mean() * 100.0)
    big_loss = float((rets <= big_loss_th).mean() * 100.0)
    # Blend return expectancy, win rate, and tail-risk penalty into 0-100 hot_score
    raw_score = 48.0 + avg_r * 7.5 + (wins - 48.0) * 0.65 - max(0.0, big_loss - 15.0) * 0.6
    if n < 5:
        raw_score = 0.5 * raw_score + 22.0
    hot = int(round(max(5.0, min(98.0, raw_score))))
    if hot >= 68:
        temp = "🔥 当前主流赚钱"
    elif hot >= 52:
        temp = "✓ 局部有效"
    elif hot >= 38:
        temp = "△ 分化谨慎"
    else:
        temp = "❄ 亏钱效应重(回避)"
    return {
        "key": key,
        "name": name,
        "family": style_family,
        "samples_10d": n,
        "avg_next_ret_pct": round(avg_r, 2),
        "median_next_ret_pct": round(med_r, 2),
        "win_rate_pct": round(wins, 1),
        "big_loss_rate_pct": round(big_loss, 1),
        "hot_score": hot,
        "temperature": temp,
        "desc": desc,
        "how_to": how_to,
    }


def detect_market_meta(day, rows=None, archive_hist=None, today_metrics=None):
    """Probe the last 10 completed A-share sessions to detect prevailing profitable tactics & quant fan-rotation risk."""
    if rows is None and close_market.DAILY.exists():
        rows = optional(close_market.stock_rows, day - timedelta(days=28), day)
    if rows is None or rows.empty:
        return {
            "window_days": 0,
            "fan_index": 50,
            "ecosystem": "数据待同步",
            "headline": "缺少近10日全市场日K样本，暂按当前周期默认战法执行",
            "advice": "优先跟随主线核心与分时均线承接确认。",
            "dominant_tactics": [],
            "avoid_tactics": [],
            "tactics": [],
        }

    df = rows.copy()
    df["d"] = pd.to_datetime(df["d"]).dt.date
    completed_dates = sorted(d for d in df["d"].unique() if d < day)
    if not completed_dates:
        completed_dates = sorted(df["d"].unique())[:-1]
    win_dates = set(completed_dates[-10:])
    sub = df[df["d"].isin(win_dates) & df["c1"].notna() & (df["o1"] > 0) & (df["ac"] > 0)].copy()
    if sub.empty:
        return {
            "window_days": 0,
            "fan_index": 50,
            "ecosystem": "样本不足",
            "headline": "近期完整 T+1 样本不足",
            "advice": "按当日主状态门控执行。",
            "dominant_tactics": [],
            "avoid_tactics": [],
            "tactics": [],
        }

    # Realistic T->T+1 close return (ex-rights continuous) & T+1 open->close fillable return (deducting ~15bp friction)
    bfac_ratio = (sub["bfac1"].fillna(sub["bfac"]) / sub["bfac"].where(sub["bfac"] > 0, 1.0)).fillna(1.0)
    sub["next_hold_ret"] = ((sub["c1"] * bfac_ratio) / sub["c"] - 1.0 - 0.0015) * 100.0
    fillable = sub["o1"] < (sub["up_px1"] - 0.001)
    sub["next_fill_ret"] = np.where(fillable, (sub["c1"] / sub["o1"] - 1.0 - 0.0015) * 100.0, np.nan)
    sub["next_zt"] = sub["c1"] >= (sub["up_px1"] - 0.001)

    zt = sub["zt"].astype(bool)
    yizi = sub["yizi"].astype(bool)
    touched = sub["touched"].astype(bool)
    dt = sub["dt"].astype(bool)

    tactics = [
        _tactic_stat(
            "trend_hug",
            "大容量趋势抱团（5/10日线中军）",
            "趋势低吸/抱团",
            sub[(~zt) & (sub["amt"] >= 1.5e9) & (sub["ac"] > sub["ma5"]) & (sub["ma5"] > sub["ma10"]) & (sub["ma10"] > sub["ma20"]) & (sub["ret"] >= 2.0)],
            "next_hold_ret",
            desc="日成交≥15亿主线大票沿5/10日线阶梯慢牛（不涨停涨不停，规避异动监管）",
            how_to="绝不追高大阳顶，等缩量回踩 5 日线或分时均线企稳低吸，跌破 10 日线离场",
        ),
        _tactic_stat(
            "rebound_wrap",
            "主动断板反包 / 涨停双响炮（绕异动）",
            "反包/双响炮",
            sub[(sub["had_zt5"] == 1) & (sub["pboard"].fillna(0) == 0) & (~yizi) & (sub["ac"] > sub["ma10"]) & (sub["ret"] >= 5.0)],
            "next_hold_ret",
            desc="游资为避开10日100%异动红线主动断板洗盘1~4天，缩量不破10日线后放量反包走二波",
            how_to="锁定近5日有过涨停、断板缩量守住5/10日线的主线人气股，次日放量吞没阴线一半或站稳均线时介入",
        ),
        _tactic_stat(
            "elastic_20cm",
            "20cm / 30cm 创业科创高弹性套利",
            "弹性套利",
            sub[(sub["band"] >= 0.19) & (zt | (sub["ret"] >= 10.0)) & (sub["amt"] >= 3.0e8) & (~yizi)],
            "next_hold_ret",
            desc="主板10cm前排顶一字买不到时，资金溢出扫货同题材创业板/科创板首板或趋势突破大阳",
            how_to="锚定主板一字龙所属题材，早盘狙击同题材突破箱体的 20cm 首板或放量突破平台先锋，快进快出",
        ),
        _tactic_stat(
            "relay_1to2",
            "一进二爆量换手卡位打板",
            "连板打板",
            sub[(sub["board"] == 1) & (~yizi) & (sub["band"] <= 0.11)],
            "next_fill_ret",
            desc="首板海选后次日高开爆量晋级2板，筛选日内新主线龙头的第一道生死门",
            how_to="只做 9:25 竞价 +1.5%~+5.5% 且竞价额占昨量 ≥8% 的主线前排，09:45 站稳均线后放量扫第一封",
        ),
        _tactic_stat(
            "high_relay",
            "高标连板空间接力（3板+龙头博弈）",
            "连板打板",
            sub[(sub["board"] >= 2) & (~yizi)],
            "next_hold_ret",
            big_loss_th=-6.0,
            desc="2板以上连板高标向上拓展空间板，情绪主升期暴利、退潮/量化砸盘期易遭遇A字核按钮",
            how_to="仅在最高板持续抬升且此项温度为『主流赚钱/局部有效』时打分歧换手晋级板；冰冷期坚决回避中高位接力",
        ),
        _tactic_stat(
            "weak_to_strong",
            "分歧炸板 → 次日竞价弱转强回封",
            "弱转强打板",
            sub[touched & (~zt) & (sub["ret"] >= sub["band"] * 35.0) & (sub["o1"] > sub["c"])],
            "next_fill_ret",
            desc="前一日炸板烂板充分换手清洗浮筹，次日主力不低开反而高开抢筹纠错反包",
            how_to="昨日炸板收大阳股，次日 9:25 必须超预期高开 +2%~+5.5% 且开盘 15 分钟不破分时均线，突破昨高时打回封板",
        ),
        _tactic_stat(
            "dragon_turn",
            "强势股首阴低吸 / 龙回头回踩5-10日线",
            "分歧低吸",
            sub[((sub["pboard"].fillna(0) >= 2) | ((sub["had_zt5"] == 1) & (sub["ret10"].fillna(0) >= 15.0))) & (~zt) & (~dt) & (sub["ret"] <= -1.0) & (sub["ret"] >= -7.5) & (sub["ac"] >= sub["ma10"] * 0.98)],
            "next_fill_ret",
            desc="『旧爱还是最美』：前期连板龙或主线牛股首次缩量收阴回踩 5/10 日生命线后的反抽/二波买点",
            how_to="只做有板块辨识度的真龙头缩量首阴（放巨量跌停出货不接），次日水下急杀至5/10日线止跌翻红站上均线低吸",
        ),
    ]
    tactics.sort(key=lambda x: -x["hot_score"])

    # Quant Fan-Rotation / One-Day-Wonder Ecosystem Index (0-100)
    turnovers = [
        float(h["theme_turnover"])
        for h in (archive_hist or [])[-4:]
        if h.get("theme_turnover") is not None
    ]
    rot_component = (1.0 - (float(np.mean(turnovers)) if turnovers else 0.35)) * 100.0
    m = today_metrics or {}
    fb_loss = float(m.get("fb_loss") if m.get("fb_loss") is not None else 0.5) * 100.0
    brk_rate = float(m.get("break_rate") if m.get("break_rate") is not None else 0.3) * 100.0
    max_b = int(m.get("max_board") or 4)
    height_suppress = 80.0 if max_b <= 3 else (60.0 if max_b == 4 else (35.0 if max_b == 5 else 15.0))
    fan_index = int(round(max(5.0, min(98.0, 0.32 * rot_component + 0.28 * fb_loss + 0.22 * brk_rate + 0.18 * height_suppress))))

    if fan_index >= 65:
        ecosystem = "⚡ 量化平铺 / 电风扇快速轮动生态（一日游高发）"
        advice = "近期题材切换极快、追涨昨日高潮板块极易次日被量化砸盘兑现：严禁追高后排接力，优先采用【大容量中军回踩低吸、主动断板缩量潜伏反包、首阴5日线低吸】，次日冲高见利就收不恋战！"
    elif fan_index >= 45:
        ecosystem = "⚖ 结构性分化博弈生态（主线抱团与支线轮动并存）"
        advice = "市场并非全面普涨：资金集中在唯一真主线前排与趋势中军，支线题材多为一日游脉冲，只做有梯队+有大中军护航的主线。"
    else:
        ecosystem = "🔥 游资与机构主线合力主升生态"
        advice = "跨日持续性与接力溢价良好，可围绕主线龙头换手晋级、一进二卡位及 20cm 弹性先锋积极做多。"

    dom = [t["name"] for t in tactics[:2] if t["hot_score"] >= 50] or [tactics[0]["name"]]
    avoid = [t["name"] for t in tactics if t["hot_score"] < 42][:2]
    headline = f"近{len(win_dates)}日大A实盘占优战法：{'、'.join(dom)}" + (f"｜当前高危少碰：{'、'.join(avoid)}" if avoid else "")
    return {
        "window_days": len(win_dates),
        "fan_index": fan_index,
        "ecosystem": ecosystem,
        "headline": headline,
        "advice": advice,
        "dominant_tactics": dom,
        "avoid_tactics": avoid,
        "tactics": tactics,
    }


# ---------------------------------------------------------------- 2. Theme Climax & One-Day-Wonder Detector


def evaluate_themes_sustainability(themes, total_zt, radar=None, pool_map=None, candidates=None, fan_index=55):
    """Classify each theme's climax stage (全面高潮/局部高潮/发酵) and One-Day-Wonder (一日游) risk score."""
    total_zt = max(1, int(total_zt or 1))
    pool_map = pool_map or {}
    cores = (radar or {}).get("capacity_cores") or []
    cands_by_code = {c["code"]: c for c in (candidates or [])}

    for t in themes:
        cnt = int(t.get("count") or 0)
        max_b = int(t.get("max_board") or 1)
        ladder = int(t.get("ladder") or 1)
        persist = int(t.get("persistence") or 0)
        share = cnt / total_zt
        raw_tags = set([t["name"], *(t.get("raw_tags") or [])])
        codes = t.get("codes") or [m["code"] for m in (t.get("leaders") or [])]

        # Match large-capacity trend cores (>=20B turnover) backing this theme
        matched_cores = []
        for core in cores:
            ckws = set(core.get("keywords") or [])
            if any(
                rt == kw or (len(rt) >= 2 and rt in kw) or (len(kw) >= 2 and kw in rt)
                for rt in raw_tags
                for kw in ckws
            ):
                matched_cores.append(f"{core['code']} {core.get('name') or ''}({core['amount_yi']}亿)")

        # Check seal timing, yizi crowding, and Dragon-Tiger synergy across theme members
        times = [str((pool_map.get(c) or {}).get("time") or "") for c in codes if (pool_map.get(c) or {}).get("time")]
        late_cnt = sum(tm >= "13:30" for tm in times)
        early_cnt = sum(tm <= "10:05" for tm in times)
        late_ratio = late_cnt / len(times) if times else 0.0
        early_ratio = early_cnt / len(times) if times else 0.0
        yizi_cnt = sum(bool((pool_map.get(c) or {}).get("yizi")) for c in codes)
        has_inst_hm = any(
            any(k in str((cands_by_code.get(c) or {}).get("seat_tag") or "") for k in ("合力", "机构主买", "游资主买"))
            for c in codes
        )

        # Climax classification
        if cnt >= 10 or (cnt >= 6 and share >= 0.30):
            climax = "全面高潮"
        elif cnt >= 4 and ladder >= 2:
            climax = "局部高潮/前排抱团"
        elif cnt >= 3 and persist <= 1:
            climax = "新发酵试探"
        else:
            climax = "常规轮动/分支"

        # One-Day-Wonder (一日游) 0-100 risk score
        risk = 45
        reasons = []
        if max_b == 1 and ladder == 1:
            risk += 25
            reasons.append("纯首板扎堆无连板身位龙")
        elif ladder >= 3:
            risk -= 18
            reasons.append(f"3-2-1板梯队完整(最高{max_b}板)")
        elif ladder == 2:
            risk -= 8

        if late_ratio >= 0.5 and cnt >= 2:
            risk += 20
            reasons.append(f"午后/尾盘偷袭封板占{late_ratio:.0%}")
        elif early_ratio >= 0.6 and cnt >= 2:
            risk -= 10
            reasons.append("早盘主动封板合力强")

        if matched_cores:
            risk -= 16
            reasons.append("大容量中军护航：" + "、".join(matched_cores[:2]))
        elif cnt >= 3:
            risk += 14
            reasons.append("缺席20亿+大容量中军配合")

        if has_inst_hm:
            risk -= 12
            reasons.append("龙虎榜机构/游资主买进场")

        if cnt >= 4 and yizi_cnt / max(1, len(codes)) >= 0.6:
            risk += 12
            reasons.append("一字缩量过多防次日获利盘集中砸盘")

        if persist == 0 and fan_index >= 60:
            risk += 12
            reasons.append("电风扇行情首日脉冲待确认")
        elif persist >= 2:
            risk -= 12
            reasons.append(f"已跨日持续活跃{persist}日")

        if climax == "全面高潮":
            risk += 10
            reasons.append(f"单日{cnt}家涨停占全市场{share:.0%}达高潮阈值")

        risk = int(round(max(5, min(96, risk))))

        if climax == "全面高潮":
            verdict = "🔥 板块全面高潮（次日必分化兑现）"
            script = "高潮次日量化与先手资金必兑现：严禁追涨中后排补涨！只留绝对前排核心换手回封，或等分歧回踩中军5日线低吸。"
        elif risk >= 64:
            verdict = "⚠ 高危一日游（防次日冲高砸盘）"
            script = "典型量化平铺/首板脉冲特征，次日大概率低开或冲高回落：绝不盲目接力后排，仅观察能否走出唯一爆量1进2真卡位。"
        elif risk <= 38 and ladder >= 2:
            verdict = "★ 可持续真主线（梯队+资金共振）"
            script = "具备跨日主升基因：明日重点围绕前排做一进二/换手晋级打板、同题材20cm弹性套利及大容量中军分时均线低吸。"
        else:
            verdict = "⚖ 分歧检验期（看次日竞价去弱留强）"
            script = "明天 9:25 紧盯该题材最高标风向标能否高开爆量承接；风向标强则做前排1进2，风向标被核则放弃该板块。"

        t["climax"] = climax
        t["oneday_risk"] = risk
        t["verdict"] = verdict
        t["has_core"] = bool(matched_cores)
        t["backing_cores"] = matched_cores[:2]
        t["judge_basis"] = "；".join(reasons[:4])
        t["next_day_script"] = script
    return themes


# ---------------------------------------------------------------- 3. Real-Time Intraday Pulse & Watchlist Trigger Engine


def market_phase(now=None):
    now = (now or datetime.now(TZ)).astimezone(TZ)
    eff_day = get_effective_trading_date("cn", current_time=now)
    is_trade_day = eff_day == now.date() and now.weekday() < 5
    tm = now.time()
    if not is_trade_day:
        return {"code": "closed_holiday", "label": "休市复盘与快讯监控期", "is_trading": False, "poll_sec": 0}
    if dtime(9, 15) <= tm < dtime(9, 25):
        return {"code": "pre_auction", "label": "09:15–09:25 集合竞价试盘期", "is_trading": True, "poll_sec": 15}
    if dtime(9, 25) <= tm < dtime(9, 30):
        return {"code": "final_auction", "label": "09:25–09:30 终态竞价定盘期", "is_trading": True, "poll_sec": 15}
    if (dtime(9, 30) <= tm <= dtime(11, 30)) or (dtime(13, 0) <= tm < dtime(14, 30)):
        return {"code": "continuous", "label": "盘中实时连续竞价期", "is_trading": True, "poll_sec": 30}
    if dtime(14, 30) <= tm <= dtime(15, 0):
        return {"code": "tail_session", "label": "14:30–15:00 尾盘抢筹/高潮兑现窗口", "is_trading": True, "poll_sec": 20}
    if dtime(11, 30) < tm < dtime(13, 0):
        return {"code": "midday_break", "label": "11:30–13:00 午间休市复盘期", "is_trading": False, "poll_sec": 120}
    return {"code": "post_close", "label": "盘后复盘与晚间公告监控期", "is_trading": False, "poll_sec": 0}


def _tencent_fallback_quotes(codes):
    """Lightweight zero-key quote failover (qt.gtimg.cn) so intraday pulse & stop-loss checks never go blind if HiThink throttles."""
    import urllib.request

    q_syms = []
    for c in dict.fromkeys(codes):
        c6 = str(c or "")[:6]
        if not re.fullmatch(r"\d{6}", c6):
            continue
        pfx = "sh" if c6.startswith(("6", "5")) else ("bj" if c6.startswith(("4", "8", "92")) else "sz")
        q_syms.append((c6, pfx + c6))
    if not q_syms:
        return {}
    out = {}
    for i in range(0, len(q_syms), 60):
        batch = q_syms[i : i + 60]
        url = "https://qt.gtimg.cn/q=" + ",".join(s for _, s in batch)
        try:
            raw = urllib.request.urlopen(url, timeout=3.0).read().decode("gbk", "ignore")
        except Exception:  # noqa: BLE001
            continue
        for line in raw.splitlines():
            m = re.match(r'v_[a-z]{2}(\d{6})="([^"]+)"', line.strip())
            if not m:
                continue
            c6, body = m.group(1), m.group(2)
            parts = body.split("~")
            if len(parts) < 38:
                continue
            try:
                nm = parts[1].strip()
                last = float(parts[3] or 0)
                prev = float(parts[4] or 0)
                o = float(parts[5] or 0)
                vol_lots = float(parts[6] or 0)
                h = float(parts[33] or last)
                lo = float(parts[34] or last)
                amt_wan = float(parts[37] or 0)
            except ValueError:
                continue
            if prev > 0 and last > 0:
                vol = vol_lots * 100.0
                amt = amt_wan * 10000.0
                vwap = (amt / vol) if (vol > 0 and lo <= amt / vol <= h) else (h + lo + last) / 3.0
                out[c6] = {
                    "name": nm,
                    "open": round(o, 3),
                    "high": round(h, 3),
                    "low": round(lo, 3),
                    "last": round(last, 3),
                    "prev": round(prev, 3),
                    "vwap": round(vwap, 3),
                    "open_pct": round((o / prev - 1.0) * 100.0, 2) if o > 0 else 0.0,
                    "pct": round((last / prev - 1.0) * 100.0, 2),
                    "above_vwap": last >= vwap - 0.002,
                    "amount_yi": round(amt / 1e8, 2),
                    "source": "tencent_failover",
                }
    return out


def _batch_quotes(codes, ttl=25, refresh=False):
    uniq_codes = [str(c)[:6] for c in dict.fromkeys(codes) if re.fullmatch(r"\d{6}", str(c or "")[:6])]
    thscodes = []
    for c in uniq_codes:
        try:
            thscodes.append(symbol(c))
        except ValueError:
            continue
    if not thscodes:
        return {}
    out = {}
    for i in range(0, len(thscodes), 75):
        data = optional(fetch, "a-share/prices/snapshot", {"thscodes": ",".join(thscodes[i : i + 75])}, ttl, refresh) or {}
        for x in data.get("item") or []:
            c = str(x.get("ticker") or "")
            try:
                o, h, lo, last, prev, vol, amt = (
                    float(x[k])
                    for k in ("open_price", "high_price", "low_price", "last_price", "prev_price", "volume", "turnover")
                )
            except (KeyError, TypeError, ValueError):
                continue
            if len(c) == 6 and prev > 0 and last > 0:
                vwap = (amt / vol) if (vol > 0 and lo <= amt / vol <= h) else (h + lo + last) / 3.0
                out[c] = {
                    "name": x.get("name"),
                    "open": round(o, 3),
                    "high": round(h, 3),
                    "low": round(lo, 3),
                    "last": round(last, 3),
                    "prev": round(prev, 3),
                    "vwap": round(vwap, 3),
                    "open_pct": round((o / prev - 1.0) * 100.0, 2) if o > 0 else 0.0,
                    "pct": round((last / prev - 1.0) * 100.0, 2),
                    "above_vwap": last >= vwap - 0.002,
                    "amount_yi": round(amt / 1e8, 2),
                }
    missing_codes = [c for c in uniq_codes if c not in out]
    if missing_codes:
        out.update(_tencent_fallback_quotes(missing_codes))
    return out


def _limit_pct_for(code):
    c = str(code)
    if c.startswith(("4", "8", "92")):
        return 30.0
    return 20.0 if c.startswith(("30", "68")) else 10.0


def record_and_summarize_intraday_tape(eff_day, now, quotes, zt_pool, is_trading=False):
    """Append intraday quote tick to daily JSONL tape and compute VWAP time-above ratio, max pullback & pulse-fakeout flags."""
    tape_dir = CACHE / "intraday_tape"
    tape_file = tape_dir / f"{eff_day.isoformat()}.jsonl"
    ticks = []
    if tape_file.exists():
        try:
            for line in tape_file.read_text().splitlines()[-480:]:
                if line.strip():
                    ticks.append(json.loads(line))
        except (OSError, ValueError):
            ticks = []

    now_ts = int(now.timestamp())
    if is_trading and quotes:
        last_ts = int(ticks[-1].get("ts") or 0) if ticks else 0
        if now_ts - last_ts >= 18:
            snap = {
                "ts": now_ts,
                "hhmm": now.strftime("%H:%M:%S"),
                "q": {
                    c: {
                        "p": q["pct"],
                        "a": bool(q["above_vwap"]),
                        "z": bool(c in (zt_pool or {}) or q["pct"] >= _limit_pct_for(c) - 0.15),
                    }
                    for c, q in quotes.items()
                },
            }
            ticks.append(snap)
            try:
                tape_dir.mkdir(parents=True, exist_ok=True)
                with tape_file.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(snap, ensure_ascii=False) + "\n")
            except OSError:
                pass

    summary = {}
    for c, q in (quotes or {}).items():
        pts = [(t["ts"], t["q"][c]) for t in ticks if c in (t.get("q") or {})]
        if not pts:
            continue
        n = len(pts)
        above_cnt = sum(1 for _, v in pts if v.get("a"))
        hold_pct = round(above_cnt / n * 100.0, 0)
        peak_pct = max(float(v.get("p") or q["pct"]) for _, v in pts)
        pullback = round(max(0.0, peak_pct - float(q["pct"])), 2)
        zt_times = [ts for ts, v in pts if v.get("z")]
        broken_mins = None
        if zt_times and not pts[-1][1].get("z"):
            broken_mins = max(1, int(round((now_ts - zt_times[-1]) / 60.0)))
        # Short-window slope delta (~3 min lookback across ticks) for rapid rocket / waterfall detection
        slope_delta = None
        for ts_old, v_old in reversed(pts[:-1]):
            if 30 <= (now_ts - ts_old) <= 300:
                slope_delta = round(float(q["pct"]) - float(v_old.get("p") or 0.0), 2)
                break
        just_sealed = bool(len(pts) >= 2 and pts[-1][1].get("z") and not pts[-2][1].get("z"))
        just_broken = bool(len(pts) >= 2 and not pts[-1][1].get("z") and pts[-2][1].get("z"))
        pulse_fakeout = bool(n >= 3 and hold_pct < 35.0 and q.get("above_vwap") and float(q["pct"]) < _limit_pct_for(c) * 0.65)
        summary[c] = {
            "samples": n,
            "vwap_hold_pct": int(hold_pct),
            "max_pullback_pct": pullback,
            "board_broken_mins": broken_mins,
            "slope_3m_pct": slope_delta,
            "just_sealed": just_sealed,
            "just_broken": just_broken,
            "pulse_fakeout": pulse_fakeout,
        }
    return summary


def live_pulse(refresh=False):
    """Real-time all-day & intraday short-term radar: live pools, hourly skyrockets, hot topics, flashes, and watchlist triggers."""
    from stocklab.services import close_plans, close_sentiment

    now = datetime.now(TZ)
    phase = market_phase(now)
    ttl = 30 if phase["is_trading"] else 180
    cache_path = CACHE / "live_pulse.json"
    if not refresh and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < ttl:
        try:
            return json.loads(cache_path.read_text())
        except (OSError, ValueError):
            pass

    base_day = cutoff(now)
    base_rec = optional(close_sentiment.analyze, base_day) or {}
    pb = base_rec.get("playbook") or {}

    # Parallel real-time fetches from HiThink REST
    eff_day = get_effective_trading_date("cn", current_time=now)
    day_ms = int(datetime.combine(eff_day, dtime(), TZ).timestamp() * 1000)

    with ThreadPoolExecutor(6) as ex:
        f_stat = ex.submit(optional, fetch, "a-share/special-data/limit-up-statistics", {"date": eff_day.isoformat()}, ttl, refresh)
        f_zt = ex.submit(optional, fetch, "a-share/special-data/limit-up-pool", {"date_ms": day_ms, "page": 1, "size": 200}, ttl, refresh)
        f_dt = ex.submit(optional, fetch, "a-share/special-data/limit-down-pool", {"date_ms": day_ms, "page": 1, "size": 100}, ttl, refresh)
        f_zb = ex.submit(optional, fetch, "a-share/special-data/limit-break-pool", {"date_ms": day_ms, "page": 1, "size": 100}, ttl, refresh)
        f_sky = ex.submit(optional, fetch, "a-share/special-data/skyrocket-list", {"period": "hour", "limit": 12}, ttl, refresh)
        f_anom = ex.submit(optional, fetch, "a-share/special-data/anomaly-analysis-list", {"tag_codes": "RAPID_RALLY,LIMIT_UP,SHARP_FALL"}, ttl, refresh)

    stat_data = f_stat.result() or {}
    zt_items = [x for x in ((f_zt.result() or {}).get("item") or []) if not x.get("is_st")]
    dt_total = int(((f_dt.result() or {}).get("pagination") or {}).get("total") or len((f_dt.result() or {}).get("item") or []))
    zb_total = int(stat_data.get("open_stock_count") or ((f_zb.result() or {}).get("pagination") or {}).get("total") or 0)
    zt_total = int(stat_data.get("limit_up_stock_count") or ((f_zt.result() or {}).get("pagination") or {}).get("total") or len(zt_items))
    seal_rate = stat_data.get("seal_rate")
    if seal_rate is None and (zt_total + zb_total) > 0:
        seal_rate = zt_total / (zt_total + zb_total)

    # Fetch live flashes (21111 = anomaly flash, 21103 = A-share flash) and deep hot topics
    with ThreadPoolExecutor(3) as ex:
        f_fl_anom = ex.submit(optional, fetch, "news/flash/list", {"tag_id": 21111, "seq": "0"}, ttl, refresh)
        f_fl_main = ex.submit(optional, fetch, "news/flash/list", {"tag_id": 21103, "seq": "0"}, ttl, refresh)
        f_topics = ex.submit(optional, fetch, "news/topic/hot-list", {"limit": 6}, 300, refresh)

    flashes, seen_f = [], set()
    for src_label, raw_f in (("异动", f_fl_anom.result()), ("A股", f_fl_main.result())):
        for it in ((raw_f or {}).get("items") or [])[:8]:
            fid = str(it.get("id") or "")
            title = str(it.get("title") or it.get("summary") or "").strip()
            ts = it.get("create_time_ms")
            if not title or fid in seen_f:
                continue
            seen_f.add(fid)
            tm_str = datetime.fromtimestamp(int(ts) / 1000, TZ).strftime("%m-%d %H:%M") if ts else ""
            flashes.append({"id": fid, "tag": src_label, "time": tm_str, "ts": int(ts or 0), "title": title[:110]})
    flashes.sort(key=lambda x: -x["ts"])

    topics = []
    for tp in ((f_topics.result() or {}).get("items") or [])[:6]:
        if tp.get("title"):
            topics.append({
                "title": str(tp["title"])[:80],
                "chain": str(tp.get("propagation_chain") or ""),
                "label": str(tp.get("pin_label") or ""),
                "updated": str(tp.get("source_updated_at") or "")[:16],
            })

    # Live intraday theme clustering + climax/one-day-wonder evaluation
    zt_pool = {str(x["ticker"]): x for x in zt_items if re.fullmatch(r"\d{6}", str(x.get("ticker") or ""))}
    sets = {"zt": {c: max(1, int(x.get("continue_day_cnt") or 1)) for c, x in zt_pool.items()}, "yizi": set()}
    raw_themes = close_sentiment.themes(zt_pool, sets) if zt_pool else []
    merged_themes, _ = close_plans.cluster_themes(zt_pool, sets, raw_themes, use_ai=False) if raw_themes else ([], {})
    fan_idx = ((base_rec.get("market_meta") or {}).get("fan_index")) or 55
    live_themes = evaluate_themes_sustainability(
        [{k: v for k, v in t.items() if k != "members"} | {"leaders": t["members"][:3]} for t in merged_themes[:8]],
        max(1, zt_total),
        base_rec.get("radar"),
        {c: {"time": x.get("limit_up_time"), "seal": x.get("seal_money"), "board": sets["zt"][c]} for c, x in zt_pool.items()},
        base_rec.get("candidates"),
        fan_index=fan_idx,
    )

    # Watchlist real-time quotes & actionable trigger lights
    watch_entries = []
    seen_w = set()
    for group_key, group_label in (
        ("daban_pool", "打板接力池"),
        ("rebound_wrap_pool", "断板反包/双响炮池"),
        ("elastic_20cm_pool", "20cm弹性套利池"),
        ("low_suck_pool", "中军/趋势低吸池"),
    ):
        for item in (pb.get(group_key) or [])[:4]:
            c = item["code"]
            if c not in seen_w:
                seen_w.add(c)
                watch_entries.append((c, item.get("name"), group_label, item))

    sky_raw = ((f_sky.result() or {}).get("item") or [])[:10]
    prev_ladder_codes = [c for c, v in ((base_rec.get("pool") or {}).items()) if int(v.get("board") or 1) >= 2][:12]
    quote_codes = [w[0] for w in watch_entries] + prev_ladder_codes + [str(s.get("ticker") or "") for s in sky_raw if s.get("ticker")]
    quotes = _batch_quotes(quote_codes, ttl=ttl, refresh=refresh)
    tape_map = record_and_summarize_intraday_tape(eff_day, now, quotes, zt_pool, is_trading=phase["is_trading"])

    # Persist intraday market emotion ECG checkpoint during trading / post-auction
    if phase["is_trading"] or now.time() >= dtime(9, 25):
        ecg_dir = CACHE / "emotion_ecg"
        ecg_file = ecg_dir / f"{eff_day.isoformat()}.jsonl"
        try:
            ecg_dir.mkdir(parents=True, exist_ok=True)
            existing_ecg = [json.loads(x) for x in ecg_file.read_text().splitlines() if x.strip()] if ecg_file.exists() else []
            hhmm_now = now.strftime("%H:%M")
            if not existing_ecg or existing_ecg[-1].get("time") != hhmm_now:
                pt_ecg = {
                    "time": hhmm_now,
                    "zt": zt_total,
                    "zb": zb_total,
                    "dt": dt_total,
                    "seal_rate_pct": round(float(seal_rate) * 100.0, 1) if seal_rate is not None else None,
                }
                with ecg_file.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(pt_ecg, ensure_ascii=False) + "\n")
        except (OSError, ValueError):
            pass

    # Extract rapid vanguard slope flashes (🚀 急拉冲刺 / 🌊 分时跳水 / 🔒 新封涨停 / 💥 高标炸板)
    vanguard_flashes = []
    for c_vf, t_vf in tape_map.items():
        q_vf = quotes.get(c_vf) or {}
        nm_vf = q_vf.get("name") or close_plans._stock_name(c_vf) or c_vf
        slp = t_vf.get("slope_3m_pct")
        if t_vf.get("just_broken"):
            vanguard_flashes.append({"code": c_vf, "name": nm_vf, "type": "💥 涨停炸板", "pct": q_vf.get("pct"), "detail": f"现跌落至 {q_vf.get('pct', 0):+.2f}%，警惕回封乏力"})
        elif t_vf.get("just_sealed"):
            vanguard_flashes.append({"code": c_vf, "name": nm_vf, "type": "🔒 新晋封板", "pct": q_vf.get("pct"), "detail": "刚刚触及涨停封板"})
        elif slp is not None and slp >= 2.0:
            vanguard_flashes.append({"code": c_vf, "name": nm_vf, "type": "🚀 急拉火箭", "pct": q_vf.get("pct"), "detail": f"3分钟急拉 +{slp:.2f}%（{'水上真强' if q_vf.get('above_vwap') else '水下防诱多'}）"})
        elif slp is not None and slp <= -2.0:
            vanguard_flashes.append({"code": c_vf, "name": nm_vf, "type": "🌊 分时跳水", "pct": q_vf.get("pct"), "detail": f"3分钟急挫 {slp:.2f}%，注意均线破位风险"})

    # Build sector divergence reference map from base themes' official sector indices & intraday break counts
    weak_themes = {
        t.get("name")
        for t in (base_rec.get("themes") or [])
        if ((t.get("sector_index") or {}).get("pct") or 0) <= -1.2
    }
    zb_codes = {str(x.get("ticker") or "") for x in ((f_zb.result() or {}).get("item") or []) if x.get("ticker")}

    watch_signals = []
    live_alerts = []
    for code, name, grp, item in watch_entries:
        q = quotes.get(code)
        if not q:
            continue
        lim = _limit_pct_for(code)
        pct_now = q["pct"]
        open_pct = q["open_pct"]
        above = q["above_vwap"]
        tape = tape_map.get(code) or {}
        hold_r = tape.get("vwap_hold_pct")
        broken_m = tape.get("board_broken_mins")
        is_fakeout = bool(tape.get("pulse_fakeout"))
        item_theme = item.get("theme")
        peer_warn = "｜⚠同板块走弱参考：防独苗补跌" if (item_theme in weak_themes or code in zb_codes) else ""
        tape_badge = ""
        if tape.get("samples", 0) >= 2:
            tape_badge = f"｜参考驻留 {hold_r}%" + (f"·开板参考" if broken_m else "")
        tape_badge += peer_warn

        if pct_now >= lim - 0.15:
            signal = "🟢 已封涨停确认"
            tip = "已上板，紧盯封单稳定性，炸板不回封止盈/放弃" + tape_badge
        elif is_fakeout:
            signal = "⚠ 水下脉冲假突破（防骗炮）"
            tip = f"全天仅 {hold_r}% 时间在分时均线上方，刚从水下脉冲拉起，谨防量化点火一分钟骗炮，等回踩均线不破再看"
        elif grp == "打板接力池" and pct_now >= lim * 0.68 and above:
            signal = "🔥 冲击涨停/临板预警"
            tip = "站稳分时均线上方强势逼近涨停，核对换手与大单封成比准备打确认板" + tape_badge
            live_alerts.append(f"{code} {name or ''} 临板冲击({pct_now:+.2f}%)")
        elif open_pct >= 1.5 and pct_now < 0 and not above:
            signal = "🔴 高开破均线诱多（划掉）"
            tip = "跌破开盘价与分时均价线，典型量化冲高兑现，严禁买入" + tape_badge
        elif grp in ("断板反包/双响炮池", "20cm弹性套利池") and pct_now >= 3.5 and above:
            signal = "🟢 放量转强/反包启动"
            tip = "站稳分时均线放量拉升，符合反包/弹性突破右侧条件" + tape_badge
        elif grp == "中军/趋势低吸池" and -3.8 <= pct_now <= 1.8 and above:
            signal = "🔵 均线企稳低吸窗口"
            tip = ("★ 全天水上强承接｜" if (tape.get("samples", 0) >= 3 and (hold_r or 0) >= 85) else "") + "位于低吸目标带且站回分时均线，可按仓位上限分批低吸" + tape_badge
        elif not above and pct_now <= -3.5:
            signal = "⚪ 水下弱势观望"
            tip = "位于分时均线下方走弱，不接飞刀" + tape_badge
        else:
            signal = "🟡 盘中分歧观察"
            tip = f"围绕分时均线 {q['vwap']} 博弈，以站稳均线为准" + tape_badge

        watch_signals.append({
            "code": code,
            "name": name or q.get("name") or close_plans._stock_name(code),
            "pool": grp,
            "last": q["last"],
            "vwap": q["vwap"],
            "open_pct": open_pct,
            "pct": pct_now,
            "above_vwap": above,
            "vwap_hold_pct": hold_r,
            "max_pullback_pct": tape.get("max_pullback_pct"),
            "board_broken_mins": broken_m,
            "pulse_fakeout": is_fakeout,
            "amount_yi": q["amount_yi"],
            "signal": signal,
            "tip": tip,
        })

    if phase["is_trading"] and live_alerts:
        from stocklab.services import close_notify

        close_notify.emit_alert("live_trigger", "盘中打板池临板冲击预警", "；".join(live_alerts[:3]), level="info")

    hourly_skyrocket = []
    for s in sky_raw:
        c = str(s.get("ticker") or "")
        q = quotes.get(c) or {}
        hourly_skyrocket.append({
            "code": c,
            "name": s.get("name") or q.get("name"),
            "rank": s.get("rank"),
            "rank_change": s.get("rank_change"),
            "pct": q.get("pct"),
            "above_vwap": q.get("above_vwap"),
        })

    anomalies = []
    for a in ((f_anom.result() or {}).get("item") or [])[:10]:
        c = str(a.get("thscode") or "")[:6]
        if re.fullmatch(r"\d{6}", c):
            anomalies.append({
                "code": c,
                "name": a.get("stock_name"),
                "tag": a.get("tag_name"),
                "keywords": (a.get("keyword_list") or [])[:4],
                "content": str(a.get("analysis_content") or "")[:90],
            })

    max_board_now = max([sets["zt"].get(c, 1) for c in zt_pool] or [0])
    base_zt = int(((base_rec.get("metrics") or {}).get("zt")) or 0)
    base_dt = int(((base_rec.get("metrics") or {}).get("dt")) or 0)
    if zt_total >= max(65, base_zt + 20) and (seal_rate or 0) >= 0.72 and dt_total <= 15:
        mood = "🔥 盘面强势升温（封板率高，主线前排积极进攻）"
    elif dt_total >= 40 or ((seal_rate is not None) and seal_rate < 0.58):
        mood = "⚠ 盘面炸板/亏钱效应偏高（量化砸盘明显，严控追高只看均线承接）"
    else:
        mood = "⚖ 盘面结构分化（去弱留强，紧盯真主线与大容量核心）"

    payload = {
        "as_of": now.isoformat(timespec="seconds"),
        "trade_date": str(eff_day),
        "base_plan_date": str(base_day),
        "phase": phase,
        "mood": mood,
        "stats": {
            "zt": zt_total,
            "zb": zb_total,
            "dt": dt_total,
            "seal_rate_pct": round(float(seal_rate) * 100.0, 1) if seal_rate is not None else None,
            "max_board": max_board_now,
            "prev_zt": base_zt,
            "prev_dt": base_dt,
        },
        "live_themes": live_themes[:6],
        "watch_signals": watch_signals,
        "vanguard_flashes": vanguard_flashes[:10],
        "hourly_skyrocket": hourly_skyrocket,
        "anomalies": anomalies,
        "flashes": flashes[:8],
        "hot_topics": topics,
    }
    try:
        write_json(cache_path, payload)
    except OSError:
        pass
    return payload
