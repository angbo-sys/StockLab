"""Forensic short-term quant modules:
1. Predatory Dragon-Tiger seat recognition (quant dumpers, Sanbanzu syndicates, fake institutions, wash-trading, Lhasa).
2. Exchange-matched exact abnormal / severe-abnormal rules & tomorrow's exact safe max price.
3. Left-peak overhead trapped-chip supply vs breakout vacuum, real market-cap turnover %, and financial/overhang vetoes.
4. Persistent stock->concept gene dictionary & 30-day former space-dragon second-wave pool.
5. Account-level rolling full-market compounding portfolio backtester.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from datetime import date, datetime, time as dtime, timedelta

import numpy as np
import pandas as pd

from stocklab.services import close_market
from stocklab.services.close_data import CACHE, TZ, candles, cutoff, fetch, optional, parallel_map, symbol, window, write_json

LOG = logging.getLogger(__name__)
GENE_FILE = CACHE / "concept_gene_map.json"
DEPT_PROFILE_FILE = CACHE / "dept_profiles.json"
LIST_DATES_FILE = CACHE / "ashare_list_dates.json"
SPLIT = re.compile(r"[+＋、,，;；/|]")

# ---------------------------------------------------------------- 1. Toxic / Predatory Dragon-Tiger Forensics

QUANT_DESK_RE = re.compile(
    r"(华鑫证券.*上海分公司|中国国际金融.*上海分公司|中金.*上海分公司|国泰君安.*总部|国泰海通.*总部|"
    r"华泰证券.*总部|中信证券.*上海分公司|瑞银证券.*花园石桥路|高盛.*世纪大道|摩根大通.*银城中路|"
    r"开源证券.*西安西大街|东方证券.*浦电路|中信建投.*总部)"
)
QUANT_HM_NAMES = {"量化打板", "量化基金", "高频量化"}
ONEDAY_DUMPER_RE = re.compile(
    r"(财通证券.*杭州上塘路|财通证券.*体育馆路|国盛证券.*宁波桑田路|光大证券.*佛山绿景路|湘财证券.*上海陆家嘴)"
)
ONEDAY_HM_NAMES = {"上塘路", "体育馆路", "宁波桑田路", "佛山系", "苏南帮", "温州帮", "成都系", "三板组"}
SANBANZU_NICHE_RE = re.compile(
    r"(东亚前海|联储证券|万和证券|诚通证券|甬兴证券|华宝证券|爱建证券|九州证券|银泰证券|网信证券|麦高证券)"
)
CITY_CLUSTER_RE = re.compile(r"(温州|金华|绍兴|台州|泉州|福州|厦门|东莞|佛山|常州|无锡|苏州)")
TOP_PATTERN_HM = {"章盟主", "陈小群", "六一中路", "呼家楼", "余哥", "作手新一", "方新侠", "消闲派", "炒股养家"}
LHASA_RE = re.compile(r"拉萨")
NORTHBOUND_RE = re.compile(r"(沪股通|深股通|港股通)")


def _query_t1_outcomes(appearances, source=None):
    """Given [(thscode, trade_date_str)], compute T+1 close return % and red-to-green smash flag from local Parquet."""
    src = source or close_market.DAILY
    if not appearances or not src.exists():
        return []
    import duckdb

    codes_sql = ",".join(f"'{c}'" for c, _ in dict.fromkeys(appearances) if re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", str(c)))
    if not codes_sql:
        return []
    min_d = min(d for _, d in appearances)
    min_ms = int((datetime.fromisoformat(min_d) - timedelta(days=5)).replace(tzinfo=TZ).timestamp() * 1000)
    con = duckdb.connect()
    try:
        q = f"""
        SELECT thscode,
               CAST(timezone('Asia/Shanghai', to_timestamp(date_ms / 1000.0)) AS DATE) AS d,
               close_price AS c,
               lead(open_price) OVER (PARTITION BY thscode ORDER BY date_ms) AS o1,
               lead(close_price) OVER (PARTITION BY thscode ORDER BY date_ms) AS c1
        FROM read_parquet('{src.as_posix()}')
        WHERE thscode IN ({codes_sql}) AND date_ms >= {min_ms} AND close_price > 0
        """
        df = con.execute(q).df()
    finally:
        con.close()
    if df.empty:
        return []
    df["d_str"] = pd.to_datetime(df["d"]).dt.strftime("%Y-%m-%d")
    by_key = {(r.thscode, r.d_str): r for r in df.itertuples() if pd.notna(r.c1) and r.c1 > 0 and pd.notna(r.o1) and r.o1 > 0}
    outcomes = []
    for ths, d_str in appearances:
        r = by_key.get((ths, d_str))
        if r is not None:
            t1_ret = (float(r.c1) / float(r.c) - 1.0) * 100.0
            from_open = (float(r.c1) / float(r.o1) - 1.0) * 100.0
            smashed = (t1_ret <= -2.0) or (from_open <= -2.8)
            outcomes.append((t1_ret, smashed))
    return outcomes


def evaluate_department_track_record(dept_id, dept_name, before_day, source=None, fetch_fn=None):
    """Empirically profile any unknown brokerage branch's historical T+1 smash rate & premium from past Dragon-Tiger buys."""
    if not dept_id or dept_id == "THS59" or LHASA_RE.search(dept_name or "") or NORTHBOUND_RE.search(dept_name or ""):
        return None
    cache_key = f"{dept_id}:{before_day.isoformat()}"
    saved = {}
    if DEPT_PROFILE_FILE.exists():
        try:
            saved = json.loads(DEPT_PROFILE_FILE.read_text())
        except (OSError, ValueError):
            saved = {}
    if cache_key in saved:
        return saved[cache_key]

    hist_raw = optional(
        fetch_fn or fetch,
        "a-share/special-data/dragon-tiger-department-history",
        {"department_id": dept_id, "page": 1, "size": 25},
        3 * 86400,
    ) or {}
    pairs = []
    b_str = before_day.isoformat()
    for it in hist_raw.get("item") or []:
        ths = str(it.get("thscode") or "").strip()
        td = str(it.get("trade_date") or "")[:10]
        net_b = it.get("net_buy_amount")
        if ths and td and td < b_str and net_b is not None and float(net_b) > 2.0e6:
            pairs.append((ths, td))
    outcomes = _query_t1_outcomes(pairs[:20], source=source)
    if len(outcomes) < 5:
        return None

    avg_ret = round(sum(x[0] for x in outcomes) / len(outcomes), 2)
    smash_rate = round(sum(1 for x in outcomes if x[1]) / len(outcomes) * 100.0, 1)
    classic_raw = optional(
        fetch_fn or fetch,
        "a-share/special-data/dragon-tiger-department-classic-record",
        {"department_id": dept_id},
        30 * 86400,
    ) or {}
    cr = classic_raw.get("classic_record") or {}
    classic_txt = f"{cr.get('name')}({cr.get('board_pattern')})" if (cr.get("name") and cr.get("board_pattern")) else None
    profile = {
        "department_id": dept_id,
        "name": dept_name,
        "samples": len(outcomes),
        "avg_t1_ret_pct": avg_ret,
        "smash_rate_pct": smash_rate,
        "classic_record": classic_txt,
    }
    saved[cache_key] = profile
    if len(saved) > 300:
        for old_k in list(saved.keys())[:-250]:
            saved.pop(old_k, None)
    try:
        write_json(DEPT_PROFILE_FILE, saved)
    except OSError:
        pass
    return profile


def inspect_stock_seats(code, day, dt_summary, board_num=1, lhasa_override=None, fetch_fn=None):
    """Deep forensic audit of a stock's Dragon-Tiger buy/sell seats for quant, Sanbanzu, fake-org, wash-trade, Lhasa & unknown vests."""
    if not dt_summary:
        return {
            "seat_tag": "未上榜",
            "seat_score_delta": 0,
            "toxic_level": "none",
            "toxic_flags": [],
            "dept_profiles": [],
            "buy_depts": [],
            "sell_depts": [],
        }

    try:
        thscode = symbol(code)
    except ValueError:
        thscode = ""

    use_fetch = fetch_fn or fetch
    inst_raw = (
        optional(use_fetch, "a-share/special-data/dragon-tiger-stock-institution", {"thscode": thscode, "date": day.isoformat()}, 21600)
        if thscode
        else None
    ) or {}
    rec = None
    for item in inst_raw.get("item") or []:
        rec = item
        if item.get("range_days") == 1:
            break

    buy_depts = [str(d.get("name") or "").strip() for d in ((rec or {}).get("buy_departments") or []) if d.get("name")]
    sell_depts = [str(d.get("name") or "").strip() for d in ((rec or {}).get("sell_departments") or []) if d.get("name")]
    buy_ids = {str(d.get("department_id") or d.get("name")) for d in ((rec or {}).get("buy_departments") or []) if d.get("name")}
    sell_ids = {str(d.get("department_id") or d.get("name")) for d in ((rec or {}).get("sell_departments") or []) if d.get("name")}

    hm_names = list(dt_summary.get("hm_names") or [])
    desks = list(dt_summary.get("desks") or [])
    net_yi = float(dt_summary.get("net_yi") or 0.0)
    buy_val = float(dt_summary.get("buy_value") or 0.0)
    amt_val = float(dt_summary.get("amount") or 0.0)
    org_buy_n = int(dt_summary.get("org_buy_num") or (rec or {}).get("org_buy_num") or 0)
    org_sell_n = int(dt_summary.get("org_sell_num") or (rec or {}).get("org_sell_num") or 0)
    org_net_wan = float(dt_summary.get("org_net_wan") or 0.0)
    hm_net_wan = float(dt_summary.get("hm_net_wan") or 0.0)

    toxic_flags = []
    score_delta = 0
    toxic_level = "none"  # none | caution | severe

    # 1. Lhasa retail takeover
    lhasa_buys = sum(bool(LHASA_RE.search(n)) for n in buy_depts)
    if lhasa_buys == 0 and lhasa_override:
        lhasa_buys = int(lhasa_override)
    if lhasa_buys >= 3 or (lhasa_buys >= 2 and net_yi <= 0):
        toxic_flags.append(f"拉萨散户接盘警示(买榜{lhasa_buys}家且主力净流出)")
        score_delta -= 25
        toxic_level = "severe"

    # 2. Wash-trading / Self-dealing (对倒钓鱼: identical non-Lhasa, non-org, non-northbound branch on BOTH buy & sell top 5)
    overlap_depts = [
        n for n in set(buy_depts) & set(sell_depts)
        if n != "机构专用" and not LHASA_RE.search(n) and not NORTHBOUND_RE.search(n)
    ]
    if not overlap_depts and (buy_ids & sell_ids):
        overlap_ids = {i for i in (buy_ids & sell_ids) if i != "THS59"}
        if overlap_ids:
            overlap_depts = [
                str(d.get("name"))
                for d in ((rec or {}).get("buy_departments") or [])
                if str(d.get("department_id")) in overlap_ids
                and not LHASA_RE.search(str(d.get("name") or ""))
                and not NORTHBOUND_RE.search(str(d.get("name") or ""))
            ]
    if overlap_depts and not all(QUANT_DESK_RE.search(n) for n in overlap_depts):
        short_n = overlap_depts[0].replace("股份有限公司", "").replace("有限责任公司", "")[:14]
        toxic_flags.append(f"自买自卖对倒嫌疑({short_n}同登买卖榜)")
        score_delta -= 22
        toxic_level = "severe"

    # 3. Fake Institution / Quant Wearing Org Disguise (假机构马甲做T)
    if org_buy_n >= 1 and org_sell_n >= 1 and (org_net_wan <= 500 or (org_sell_n >= org_buy_n and board_num >= 2)):
        toxic_flags.append(f"疑似假机构/量化马甲做T(机构{org_buy_n}买{org_sell_n}卖对冲)")
        score_delta -= 18
        toxic_level = "severe" if (org_net_wan < 0 or toxic_level == "severe") else "caution"

    # 4. Sanbanzu / Collusive Pump-and-Dump Syndicate (三板组 / 温州帮 / 同城冷门席位协同锁筹吃独食)
    non_org_buys = [n for n in buy_depts if n != "机构专用" and not LHASA_RE.search(n) and not NORTHBOUND_RE.search(n)]
    niche_cnt = sum(bool(SANBANZU_NICHE_RE.search(n)) for n in non_org_buys)
    cities = [CITY_CLUSTER_RE.search(n).group(1) for n in non_org_buys if CITY_CLUSTER_RE.search(n)]
    city_cluster = Counter(cities).most_common(1)
    buy_conc = (buy_val / amt_val) if amt_val > 0 else 0.0
    hm_sanban = [h for h in hm_names if h in {"温州帮", "三板组", "苏南帮", "佛山系"}]
    if (
        "三板组" in hm_names
        or (board_num >= 2 and niche_cnt >= 2 and buy_conc >= 0.25)
        or (city_cluster and city_cluster[0][1] >= 3)
        or (board_num in (2, 3, 4) and buy_conc >= 0.42 and org_buy_n == 0)
        or (hm_sanban and (dt_summary.get("dominant_desk") or board_num >= 2))
    ):
        reason_sb = (
            f"{city_cluster[0][0]}同城{city_cluster[0][1]}席位抱团"
            if (city_cluster and city_cluster[0][1] >= 3)
            else (hm_sanban[0] if hm_sanban else f"买榜吃独食占成交{buy_conc:.0%}")
        )
        toxic_flags.append(f"疑似三板组/庄游协同锁筹({reason_sb}，防次日断魂核按钮)")
        score_delta -= 28
        toxic_level = "severe"

    # 5. High-Frequency Quant Dumpers (量化平铺助涨席位)
    quant_buys = [n for n in non_org_buys if QUANT_DESK_RE.search(n)]
    quant_hm = [h for h in hm_names if h in QUANT_HM_NAMES]
    has_top_hm = any(h in TOP_PATTERN_HM for h in hm_names)
    if len(quant_buys) >= 2 or quant_hm:
        q_label = quant_hm[0] if quant_hm else f"量化席位{len(quant_buys)}家扎堆"
        if not has_top_hm and org_net_wan < 2000:
            toxic_flags.append(f"量化席位主导({q_label}，防次日竞价程序化砸盘)")
            score_delta -= 15
            if toxic_level == "none":
                toxic_level = "caution"
        else:
            toxic_flags.append(f"含量化席位助涨({q_label})")
            score_delta -= 5

    # 6. Solo One-Day Dumper / Dominant Monopoly Desk (一日游砸盘游资 / 一家独大)
    dumper_buys = [n for n in non_org_buys if ONEDAY_DUMPER_RE.search(n)]
    dumper_hm = [h for h in hm_names if h in ONEDAY_HM_NAMES]
    if (dumper_buys or dumper_hm) and not has_top_hm:
        d_name = dumper_hm[0] if dumper_hm else dumper_buys[0].replace("股份有限公司", "")[-7:]
        toxic_flags.append(f"一日游砸盘席位({d_name}，防次日高开兑现)")
        score_delta -= 14
        if toxic_level == "none":
            toxic_level = "caution"
    elif dt_summary.get("dominant_desk"):
        toxic_flags.append("买一席位一家独大(防次日砸盘)")
        score_delta -= 14
        if toxic_level == "none":
            toxic_level = "caution"

    if net_yi <= -0.25 and toxic_level == "none":
        toxic_flags.append(f"龙虎榜主力净卖出({net_yi:+.2f}亿)")
        score_delta -= 14
        toxic_level = "caution"

    # 7. Empirical Big-Data Track Record on Unknown / Vest Buy Branches (未知马甲席位历史砸盘率大数据画像)
    dept_profiles = []
    for d_obj in ((rec or {}).get("buy_departments") or [])[:3]:
        did = str(d_obj.get("department_id") or "").strip()
        dnm = str(d_obj.get("name") or "").strip()
        prof = evaluate_department_track_record(did, dnm, day, fetch_fn=use_fetch) if did else None
        if prof:
            dept_profiles.append(prof)
    for prof in dept_profiles:
        short_d = prof["name"].replace("股份有限公司", "").replace("有限责任公司", "")[-9:]
        if prof["smash_rate_pct"] >= 62.0 and prof["avg_t1_ret_pct"] <= -1.0:
            flag_txt = f"数据实测砸盘马甲({short_d}:近{prof['samples']}次次日砸盘率{prof['smash_rate_pct']:.0f}%/均{prof['avg_t1_ret_pct']:+.1f}%)"
            if not any("砸盘" in f for f in toxic_flags):
                toxic_flags.append(flag_txt)
                score_delta -= 18
                if prof["smash_rate_pct"] >= 72.0:
                    toxic_level = "severe"
                elif toxic_level == "none":
                    toxic_level = "caution"
            break
        if prof["smash_rate_pct"] <= 30.0 and prof["avg_t1_ret_pct"] >= 2.2 and toxic_level == "none":
            score_delta += 10
            cr_note = f"·成名作{prof['classic_record']}" if prof.get("classic_record") else ""
            desks.insert(0, f"高溢价席位{short_d}(历史次日均{prof['avg_t1_ret_pct']:+.1f}%{cr_note})")
            break

    # Build crisp primary seat_tag
    if toxic_level == "severe":
        seat_tag = "🚨 恶劣席位：" + toxic_flags[0]
    elif toxic_flags:
        seat_tag = "⚠ " + toxic_flags[0]
    elif org_buy_n >= 1 and org_sell_n == 0 and org_net_wan >= 1500 and (has_top_hm or hm_net_wan >= 1500):
        seat_tag = f"★ 机构+游资合力(净买{net_yi:+.2f}亿)"
        score_delta += 18
    elif org_buy_n >= 1 and org_sell_n == 0 and org_net_wan >= 2000:
        seat_tag = f"★ 真机构纯买({org_buy_n}家净买{org_net_wan:+.0f}万)"
        score_delta += 14
    elif has_top_hm and net_yi > 0:
        top_list = [h for h in hm_names if h in TOP_PATTERN_HM][:2]
        seat_tag = f"★ 格局游资主买({'/'.join(top_list)} 净{net_yi:+.2f}亿)"
        score_delta += 14
    elif desks and net_yi > 0:
        seat_tag = "游资主买：" + "、".join(desks[:2])
        score_delta += 8
    elif net_yi >= 0.80:
        seat_tag = f"★ 龙虎榜大额净买({net_yi:+.2f}亿)"
        score_delta += 12
    else:
        seat_tag = f"普通上榜(净额{net_yi:+.2f}亿)"

    return {
        "seat_tag": seat_tag,
        "seat_score_delta": max(-35, min(22, score_delta)),
        "toxic_level": toxic_level,
        "toxic_flags": toxic_flags,
        "dept_profiles": dept_profiles,
        "buy_depts": [d.replace("股份有限公司", "") for d in buy_depts[:5]],
        "sell_depts": [d.replace("股份有限公司", "") for d in sell_depts[:5]],
    }


# ---------------------------------------------------------------- 2. Exact Exchange Abnormal Rules & Tomorrow's Safe Max Price

BENCHMARK_MAP = (
    (("688", "689"), "000688.SH", "科创50", 30.0, 3),
    (("300", "301"), "399102.SZ", "创业板综", 30.0, 3),
    (("4", "8", "92"), "899050.BJ", "北证50", 60.0, 3),
    (("60",), "000001.SH", "上证指数", 20.0, 4),
    (("00",), "399107.SZ", "深证A指", 20.0, 4),
)


def board_rule_for(code):
    c = str(code)
    for prefixes, idx_code, idx_name, norm_th, max_times in BENCHMARK_MAP:
        if c.startswith(prefixes):
            return idx_code, idx_name, norm_th, max_times
    return "000001.SH", "上证指数", 20.0, 4


def fetch_benchmark_closes(end_day):
    """Fetch last ~60 sessions of close series for all 5 exchange abnormal benchmark indices."""
    idx_codes = sorted({x[1] for x in BENCHMARK_MAP} | {"399001.SZ", "399006.SZ"})
    data = optional(
        fetch,
        "a-share-index/prices/historical-batch",
        {"thscodes": ",".join(idx_codes), **window(end_day, 110)},
        21600,
    ) or {}
    series = {}
    for item in data.get("item") or []:
        ths = item.get("thscode")
        try:
            bars = candles(item.get("item"), end_day)
        except ValueError:
            bars = []
        if ths and len(bars) >= 5:
            series[ths] = {date.fromisoformat(b["date"]): float(b["close"]) for b in bars}
    # Fallback aliases if composite index isn't entitled
    if "399107.SZ" not in series and "399001.SZ" in series:
        series["399107.SZ"] = series["399001.SZ"]
    if "399102.SZ" not in series and "399006.SZ" in series:
        series["399102.SZ"] = series["399006.SZ"]
    return series


def _idx_ret(idx_map, d_start_prev, d_end):
    if not idx_map:
        return 0.0
    p0 = idx_map.get(d_start_prev)
    p1 = idx_map.get(d_end)
    if p0 and p1 and p0 > 0:
        return (p1 / p0 - 1.0) * 100.0
    # Nearest prior lookup
    prior = [d for d in idx_map if d <= d_start_prev]
    end_d = [d for d in idx_map if d <= d_end]
    if prior and end_d:
        c0, c1 = idx_map[max(prior)], idx_map[max(end_d)]
        if c0 > 0:
            return (c1 / c0 - 1.0) * 100.0
    return 0.0


def compute_stock_abnormal_and_chips(code, stock_df, bench_series=None):
    """Compute exact exchange-matched 10d/30d deviation, 10d abnormal trigger count, tomorrow's safe max price, and left-peak chip pressure."""
    if stock_df is None or len(stock_df) < 3:
        return None
    sub = stock_df.sort_values("d").reset_index(drop=True)
    idx_code, idx_name, norm_th, max_times = board_rule_for(code)
    idx_map = (bench_series or {}).get(idx_code) or {}

    ac = sub["ac"].astype(float).to_numpy()
    raw_c = sub["c"].astype(float).to_numpy()
    dates = list(sub["d"])
    n = len(sub)
    cur_ac = ac[-1]
    cur_raw_c = raw_c[-1]
    cur_day = dates[-1]
    lim_pct = 30.0 if str(code).startswith(("4", "8", "92")) else (20.0 if str(code).startswith(("30", "68")) else 10.0)

    # Exact 10-session window [n-10 .. n-1] uses baseline pre-close at n-11
    dev10 = None
    if n >= 11 and ac[-11] > 0:
        stk10 = (cur_ac / ac[-11] - 1.0) * 100.0
        dev10 = round(stk10 - _idx_ret(idx_map, dates[-11], cur_day), 1)
    dev30 = None
    if n >= 31 and ac[-31] > 0:
        stk30 = (cur_ac / ac[-31] - 1.0) * 100.0
        dev30 = round(stk30 - _idx_ret(idx_map, dates[-31], cur_day), 1)

    # Count distinct upward normal-abnormal triggers (2-day or 3-day cumulative deviation >= norm_th) in last 10 sessions
    start_i = max(1, n - 10)
    abn_triggers = 0
    anchor_i = start_i - 1
    for i in range(start_i, n):
        hit = False
        for span in (2, 3):
            base_i = i - span
            if base_i >= anchor_i and base_i >= 0 and ac[base_i] > 0:
                dev = (ac[i] / ac[base_i] - 1.0) * 100.0 - _idx_ret(idx_map, dates[base_i], dates[i])
                if dev >= norm_th:
                    hit = True
                    break
        if hit:
            abn_triggers += 1
            anchor_i = i  # exchange counter resets after an abnormal announcement

    # Tomorrow (T+1) exact severe-abnormal ceiling % (assuming 0% benchmark move tomorrow):
    # 1) 10-session window tomorrow spans [n-9 .. T+1], baseline pre-close is n-10!
    ceilings = []
    if n >= 10 and ac[-10] > 0:
        idx_9d = _idx_ret(idx_map, dates[-10], cur_day)
        target_ac_100 = ac[-10] * (1.0 + (100.0 + idx_9d) / 100.0)
        ceilings.append(("10日偏离100%", (target_ac_100 / cur_ac - 1.0) * 100.0))
    # 2) 30-session window tomorrow spans [n-29 .. T+1], baseline pre-close is n-30!
    if n >= 30 and ac[-30] > 0:
        idx_29d = _idx_ret(idx_map, dates[-30], cur_day)
        target_ac_200 = ac[-30] * (1.0 + (200.0 + idx_29d) / 100.0)
        ceilings.append(("30日偏离200%", (target_ac_200 / cur_ac - 1.0) * 100.0))
    # 3) If only 1 trigger away from max_times in the 9-day rolling lookback, tomorrow hitting normal abnormal triggers severe abnormal!
    start_tmr = max(1, n - 9)
    tmr_cnt = 0
    tmr_anchor = start_tmr - 1
    for i in range(start_tmr, n):
        hit = False
        for span in (2, 3):
            bi = i - span
            if bi >= tmr_anchor and bi >= 0 and ac[bi] > 0:
                if (ac[i] / ac[bi] - 1.0) * 100.0 - _idx_ret(idx_map, dates[bi], dates[i]) >= norm_th:
                    hit = True
                    break
        if hit:
            tmr_cnt += 1
            tmr_anchor = i
    if tmr_cnt >= max_times - 1:
        for span in (1, 2):  # tomorrow + last 1 or 2 days = 2 or 3 session window
            bi = n - span
            if bi >= tmr_anchor and bi >= 0 and ac[bi] > 0:
                idx_sp = _idx_ret(idx_map, dates[bi], cur_day)
                target_ac_n = ac[bi] * (1.0 + (norm_th + idx_sp) / 100.0)
                ceilings.append((f"10日第{max_times}次同向异动", (target_ac_n / cur_ac - 1.0) * 100.0))

    if ceilings:
        bind_rule, min_pct = min(ceilings, key=lambda kv: kv[1])
        safe_max_pct = round(min_pct - 0.15, 2)
        safe_max_price = round(cur_raw_c * (1.0 + max(-20.0, safe_max_pct) / 100.0), 2)
    else:
        bind_rule, safe_max_pct, safe_max_price = None, 99.0, None

    if safe_max_pct <= 0.0:
        abn_tag = f"🚨 已触及严重异动红线({bind_rule})"
    elif safe_max_pct < lim_pct:
        abn_tag = f"⚠ 明日控异动限高 {safe_max_price}元({safe_max_pct:+.1f}%触{bind_rule})"
    elif safe_max_pct < lim_pct * 2.1:
        abn_tag = f"留意2日内异动线(余量{safe_max_pct:+.1f}%)"
    else:
        abn_tag = f"安全(对标{idx_name}余量充足)"

    # Left-peak overhead trapped chip resistance over past 60 sessions
    tail60 = sub.tail(60)
    high60 = float(tail60["ac"].max())
    prior60 = tail60.iloc[:-1]
    overhead_pct = 0.0
    if len(prior60) >= 10:
        vols = prior60["v"].astype(float).to_numpy()
        tot_v = float(vols.sum())
        if tot_v > 0:
            # Approximate daily mean traded price in forward-adjusted space
            bf = prior60["bfac"].astype(float).to_numpy()
            vwap_adj = np.where(
                prior60["v"] > 0,
                (prior60["amt"].astype(float) / prior60["v"].astype(float)) * bf,
                prior60["ac"].astype(float),
            )
            # Volume trapped directly above current price (+2% .. +18% resistance band)
            trapped = vols[(vwap_adj >= cur_ac * 1.02) & (vwap_adj <= cur_ac * 1.18)].sum()
            overhead_pct = round(float(trapped / tot_v * 100.0), 1)

    is_breakout = bool(cur_ac >= high60 * 0.985)
    if is_breakout or overhead_pct <= 4.0:
        chip_tag = "★ 突破筹码真空/阶段新高(无左峰压制)"
        chip_score_delta = 8
    elif overhead_pct >= 32.0:
        chip_tag = f"⚠ 头顶巨量左峰套牢盘(上方阻力筹码占{overhead_pct:.0f}%)"
        chip_score_delta = -10
    else:
        chip_tag = f"筹码阻力适中(上方套牢{overhead_pct:.0f}%)"
        chip_score_delta = 0

    return {
        "benchmark_name": idx_name,
        "dev10_pct": dev10,
        "dev30_pct": dev30,
        "abn_triggers_10d": abn_triggers,
        "safe_max_pct": safe_max_pct,
        "safe_max_price": safe_max_price,
        "bind_abnormal_rule": bind_rule,
        "abnormal_tag": abn_tag,
        "overhead_chip_pct": overhead_pct,
        "is_60d_breakout": is_breakout,
        "chip_tag": chip_tag,
        "chip_score_delta": chip_score_delta,
    }


def compute_volume_price_and_indicators(
    code,
    hist_df,
    board_num=0,
    yizi=False,
    limit_up_time="",
    seal_money=0.0,
    free_turnover_pct=None,
):
    """Short-term volume-price ladder & technical indicator engine:
    Quantifies when to expand volume (放量), shrink volume (缩量), lock positions (锁仓), accelerate (加速), or exit death turnover (死亡换手),
    alongside BIAS5/BIAS10, MACD aerial refueling (水上空中加油), RSI6, and ATR5%.
    """
    if hist_df is None or len(hist_df) < 6:
        return None
    sub = hist_df.sort_values("d").reset_index(drop=True)
    cur = sub.iloc[-1]
    ac_s = sub["ac"].astype(float)
    amt_s = sub["amt"].astype(float) if "amt" in sub.columns else pd.Series(1.0, index=sub.index)
    c_s = sub["c"].astype(float) if "c" in sub.columns else ac_s
    o_s = sub["o"].astype(float) if "o" in sub.columns else c_s
    h_s = sub["h"].astype(float) if "h" in sub.columns else c_s
    l_s = sub["l"].astype(float) if "l" in sub.columns else c_s

    cur_ac = float(ac_s.iloc[-1] or 0.0)
    cur_amt = float(amt_s.iloc[-1] or 0.0)
    cur_ret = float(cur.get("ret") or 0.0)
    is_zt = bool(cur.get("zt")) or board_num >= 1
    is_touched = bool(cur.get("touched"))
    b_num = int(board_num or cur.get("board") or (1 if is_zt else 0))

    # 1. Volume ladder metrics
    prior5_amt = float(amt_s.iloc[-6:-1].mean() or 0.0) if len(amt_s) >= 6 else float(amt_s.iloc[:-1].mean() or 0.0)
    prev_amt = float(amt_s.iloc[-2] or 0.0) if len(amt_s) >= 2 else prior5_amt
    peak10_amt = float(amt_s.tail(11).iloc[:-1].max() or 0.0) if len(amt_s) >= 4 else prior5_amt

    vol_ratio_5d = round(cur_amt / prior5_amt, 2) if prior5_amt > 0 else 1.0
    prev_vol_mult = round(cur_amt / prev_amt, 2) if prev_amt > 0 else 1.0
    peak10_shrink_pct = round(cur_amt / peak10_amt * 100.0, 1) if peak10_amt > 0 else 100.0
    seal_turnover_pct = round(float(seal_money) / cur_amt * 100.0, 1) if (seal_money and cur_amt > 0) else None

    # 2. Moving averages & BIAS5 / BIAS10 (5日/10日乖离率)
    ma5 = float(ac_s.tail(5).mean())
    ma10 = float(ac_s.tail(10).mean())
    ma20 = float(ac_s.tail(min(20, len(ac_s))).mean())
    bias5 = round((cur_ac / ma5 - 1.0) * 100.0, 2) if ma5 > 0 else 0.0
    bias10 = round((cur_ac / ma10 - 1.0) * 100.0, 2) if ma10 > 0 else 0.0
    ma_bullish = bool(cur_ac >= ma5 * 0.995 and ma5 >= ma10 * 0.995 and ma10 >= ma20 * 0.99)

    # 3. MACD (12, 26, 9) & Aerial Refueling (水上空中加油)
    ema12 = ac_s.ewm(span=12, adjust=False).mean()
    ema26 = ac_s.ewm(span=26, adjust=False).mean()
    dif_s = ema12 - ema26
    dea_s = dif_s.ewm(span=9, adjust=False).mean()
    hist_s = (dif_s - dea_s) * 2.0
    dif_now, dea_now, h_now = float(dif_s.iloc[-1]), float(dea_s.iloc[-1]), float(hist_s.iloc[-1])
    h_prev = float(hist_s.iloc[-2]) if len(hist_s) >= 2 else h_now
    h_prev2 = float(hist_s.iloc[-3]) if len(hist_s) >= 3 else h_prev

    if dif_now > 0 and dea_now > 0 and h_now > h_prev and (h_prev <= h_prev2 or abs(dif_now - dea_now) / max(cur_ac, 0.01) < 0.018):
        macd_state = "★ MACD水上空中加油"
        macd_delta = 5
    elif dif_now > 0 and h_now >= 0 and h_now >= h_prev:
        macd_state = "MACD水上多头扩张"
        macd_delta = 3
    elif dif_now > 0 and h_now < h_prev:
        macd_state = "MACD水上红柱收敛"
        macd_delta = 0
    elif h_now >= 0 and h_prev < 0:
        macd_state = "MACD水下金叉转强"
        macd_delta = 2
    else:
        macd_state = "MACD零轴下弱势"
        macd_delta = -3

    # 4. RSI6 & ATR5% + Intraday Upper Shadow
    delta_c = ac_s.diff()
    gain6 = delta_c.clip(lower=0).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1]
    loss6 = (-delta_c.clip(upper=0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1]
    rsi6 = round(100.0 - (100.0 / (1.0 + gain6 / loss6)), 1) if loss6 > 1e-9 else 95.0

    prev_c_raw = c_s.shift(1).fillna(o_s)
    tr_pct = pd.concat(
        [(h_s - l_s).abs(), (h_s - prev_c_raw).abs(), (l_s - prev_c_raw).abs()],
        axis=1,
    ).max(axis=1) / prev_c_raw.where(prev_c_raw > 0, 1.0) * 100.0
    atr5_pct = round(float(tr_pct.tail(5).mean()), 2)

    cur_h, cur_l, cur_c = float(h_s.iloc[-1]), float(l_s.iloc[-1]), float(c_s.iloc[-1])
    upper_shadow_pct = round((cur_h - cur_c) / max(cur_c, 0.01) * 100.0, 2) if cur_h > cur_c else 0.0

    # 5. Eight-Regime Volume-Price Battle Matrix
    is_20cm = str(code).startswith(("30", "68", "4", "8", "92"))
    bias_hot_line = 13.5 if is_20cm else 8.8
    fto = float(free_turnover_pct) if free_turnover_pct is not None else None
    late_sneak = bool(limit_up_time and str(limit_up_time) >= "14:30")

    vp_delta = macd_delta
    if (fto is not None and fto >= 52.0) or (not is_zt and is_touched and vol_ratio_5d >= 2.6 and upper_shadow_pct >= 4.0):
        vp_pattern = "🚨 高位死亡换手/放量派发"
        vp_next_rule = "筹码彻底松动且量化/主力借巨量派发：明日严禁接盘；若有底仓竞价不反包一键清仓"
        lock_signal = "🚨 破位/死亡换手清仓（严禁锁仓幻想）"
        vp_delta -= 16
    elif is_zt and b_num == 1:
        if yizi:
            vp_pattern = "一字首板锁筹(未换手)"
            vp_next_rule = "今日无换手筹码断层：明日一进二必须放量（达平日 1.8x+）检验承接，严禁排秒死一字"
            lock_signal = "🔒 先手锁仓至开板爆量；场外等开板换手回封"
            vp_delta -= 3
        elif late_sneak and vol_ratio_5d < 1.35:
            vp_pattern = "⚠ 尾盘缩量偷袭首板"
            vp_next_rule = "14:30后避开抛压偷袭上板、资金底气偏弱：明日竞价必须补量高开(+2%以上且占昨量≥10%)才有效"
            lock_signal = "⚖ 次日冲高不板逢高止盈，防低开闷杀"
            vp_delta -= 9
        elif vol_ratio_5d >= 1.55 and (fto is None or 4.5 <= fto <= 32.0):
            vp_pattern = "★ 首板倍量突破换手"
            vp_next_rule = f"符合『无放量不首板』(量比{vol_ratio_5d}x)：明日一进二淘汰赛必须继续放量(1.2x~2.2x倍量换手)消化前高筹码"
            lock_signal = "🔒 明日若高开快速爆量晋级2板则锁仓，炸板破均线去弱"
            vp_delta += 7
        else:
            vp_pattern = "首板温和换手"
            vp_next_rule = f"首板量比{vol_ratio_5d}x：明日一进二需温和补量(≥1.2x昨量)并站稳分时均线确认合力"
            lock_signal = "⚖ 站稳分时均线持有，高开低走破均线落袋"
            vp_delta += 2
    elif is_zt and b_num == 2:
        if yizi or prev_vol_mult < 0.58:
            vp_pattern = "⚠ 二板缩量未换手(三板渡劫)"
            vp_next_rule = f"二板较首板缩量({prev_vol_mult}x)未充分清洗获利盘：明日二进三必遇集中兑现，必须经历盘中放量分歧回封才可打"
            lock_signal = "🔒 底仓不炸板锁仓；一旦放巨量炸板不回封立即止盈"
            vp_delta -= 5
        elif 1.05 <= prev_vol_mult <= 2.65 and (fto is None or 8.0 <= fto <= 40.0):
            vp_pattern = "★ 二板倍量换手定龙头"
            vp_next_rule = f"『二板定龙头』已完成{prev_vol_mult}x充分换手：明日二进三理想走势为『分歧转一致·缩量加速』(量缩至60%~85%早盘速封)"
            lock_signal = "🔒 明日高开缩量秒板则坚定锁仓享主升溢价！"
            vp_delta += 9
        else:
            vp_pattern = "二板巨量分歧晋级"
            vp_next_rule = f"二板放出{prev_vol_mult}x巨量分歧：明日必须竞价弱转强高开缩量加速，若低开水下说明接力枯竭直接放弃"
            lock_signal = "⚖ 明日只留高开弱转强，低开破均线清仓"
            vp_delta += 1
    elif is_zt and b_num >= 3:
        if prev_vol_mult <= 0.82 and (fto is None or fto <= 28.0) and (seal_turnover_pct is None or seal_turnover_pct >= 6.0):
            vp_pattern = "🔥 高标缩量锁仓加速"
            vp_next_rule = f"连续换手后量缩至昨量{prev_vol_mult}x高度锁仓一致：有先手者躺赢锁仓；场外资金谨防『一致转分歧』爆量砸盘，不顶缩量板"
            lock_signal = "🔒 铁律锁仓不动！直至盘中爆巨量炸板不回封再止盈"
            vp_delta += 6
        else:
            vp_pattern = "⚖ 高标爆量分歧换手板"
            vp_next_rule = f"{b_num}板放出昨量{prev_vol_mult}x大分歧：明日生死门看竞价能否转一致高开，一旦低开核按钮严禁接飞刀"
            lock_signal = "⚖ 分批减半锁定利润，底仓以分时均线为最后防守"
            vp_delta += 2
    else:
        # Non-limit-up trend / pullback / broken-board stock
        if cur_ret <= -3.0 and (prev_vol_mult >= 1.28 or vol_ratio_5d >= 1.55) and cur_ac < ma10:
            vp_pattern = "🚨 放量破位阴线派发"
            vp_next_rule = f"下跌反而放量({vol_ratio_5d}x均量)且跌破10日线：属主力真出货而非洗盘，严禁左侧抄底"
            lock_signal = "🚨 反抽不过分时均线无条件止损清仓"
            vp_delta -= 14
        elif bias5 >= bias_hot_line:
            vp_pattern = f"⚠ 乖离率超买透支(BIAS5 {bias5:+.1f}%)"
            vp_next_rule = f"5日乖离率高达{bias5:+.1f}%短线获利盘丰厚：此时严禁追高，必须等缩量回踩5日线(BIAS5回落至0~+4%)再低吸"
            lock_signal = "⚖ 冲高分批止盈一半防回吐，余仓沿5日线锁仓"
            vp_delta -= 7
        elif peak10_shrink_pct <= 55.0 and cur_ac >= ma20 * 0.985 and -3.0 <= bias5 <= 4.5:
            vp_pattern = "★ 极致缩量洗盘锁筹" + ("·空中加油" if "空中加油" in macd_state else "")
            vp_next_rule = f"成交已缩至近10日峰量的{peak10_shrink_pct:.0f}%且贴近均线(BIAS5 {bias5:+.1f}%)：浮筹清洗完毕，明日见『早盘放量(量比>1.5)站稳分时均线』由缩转放即右侧买点"
            lock_signal = "🔒 守住10/20日线底仓锁仓等待放量阳线爆发"
            vp_delta += 8
        elif ma_bullish and vol_ratio_5d >= 1.2 and 0.0 <= bias5 < bias_hot_line:
            vp_pattern = "★ 量价齐升多头主升"
            vp_next_rule = f"均线多头排列+温和放量({vol_ratio_5d}x)+乖离适中(BIAS5 {bias5:+.1f}%)：明日回踩分时均线缩量承接可低吸/顺势锁仓"
            lock_signal = "🔒 分时均线与5日线不破坚定锁仓，不做飞主升段"
            vp_delta += 6
        else:
            vp_pattern = "量价震荡蓄势"
            vp_next_rule = f"当前量比{vol_ratio_5d}x、5日乖离{bias5:+.1f}%：明日需放量站上分时均线才具备短线爆发力，无量冲高勿追"
            lock_signal = "⚖ 按预设纪律止损/保本线执行去弱留强"

    return {
        "vol_ratio_5d": vol_ratio_5d,
        "prev_vol_mult": prev_vol_mult,
        "peak10_shrink_pct": peak10_shrink_pct,
        "seal_turnover_pct": seal_turnover_pct,
        "bias5_pct": bias5,
        "bias10_pct": bias10,
        "ma_bullish": ma_bullish,
        "macd_dif": round(dif_now, 3),
        "macd_dea": round(dea_now, 3),
        "macd_hist": round(h_now, 3),
        "macd_state": macd_state,
        "rsi6": rsi6,
        "atr5_pct": atr5_pct,
        "upper_shadow_pct": upper_shadow_pct,
        "late_sneak": late_sneak,
        "vp_pattern": vp_pattern,
        "vp_next_rule": vp_next_rule,
        "lock_signal": lock_signal,
        "vp_score_delta": int(max(-20, min(15, vp_delta))),
    }


# ---------------------------------------------------------------- 3. Market Cap, Real Turnover %, Financial Redlines & Ongoing Overhang

OVERHANG_REDUCE_RE = re.compile(r"(减持股份预披露|拟减持不超过|股东减持计划)")
OVERHANG_DONE_RE = re.compile(r"(减持计划时间届满|减持计划实施完毕|提前终止减持|承诺不减持)")
OVERHANG_UNLOCK_RE = re.compile(r"(限售股上市流通|解除限售并上市)")


def _load_list_dates(is_latest=True):
    """Load first-trading/IPO list_date map {code: 'YYYY-MM-DD'} from local 10-year Parquet (instant & offline) or meta/tickers/list."""
    if LIST_DATES_FILE.exists():
        age_ok = (datetime.now(TZ).timestamp() - LIST_DATES_FILE.stat().st_mtime) < 7 * 86400
        if age_ok or not is_latest:
            try:
                return json.loads(LIST_DATES_FILE.read_text())
            except (OSError, ValueError):
                pass
    mapping = {}
    if close_market.DAILY.exists():
        try:
            import duckdb

            con = duckdb.connect()
            try:
                df = con.execute(
                    f"""
                    SELECT substr(thscode, 1, 6) AS tk,
                           strftime(CAST(timezone('Asia/Shanghai', to_timestamp(min(date_ms) / 1000.0)) AS DATE), '%Y-%m-%d') AS ld
                    FROM read_parquet('{close_market.DAILY.as_posix()}')
                    GROUP BY 1
                    """
                ).df()
            finally:
                con.close()
            mapping = {str(r.tk): str(r.ld) for r in df.itertuples() if len(str(r.tk)) == 6 and r.ld}
        except Exception:  # noqa: BLE001
            mapping = {}
    if not mapping and is_latest:
        data = optional(fetch, "meta/tickers/list", {"asset_type": "a-share", "limit": 5000, "offset": 0}, 7 * 86400) or {}
        for it in data.get("item") or []:
            tk = str(it.get("ticker") or "")
            ld = it.get("list_date")
            if len(tk) == 6 and ld:
                mapping[tk] = str(ld)[:10]
    if mapping:
        try:
            write_json(LIST_DATES_FILE, mapping)
        except OSError:
            pass
    return mapping


def _estimate_free_float_ratio(code, mcap_yi, list_date_str, ref_day):
    """Estimate tradable free-float ratio accounting for sub-new IPO lockups (25% / 45%) & giant SOE state blocks."""
    age_days = 2000
    if list_date_str:
        try:
            age_days = max(1, (ref_day - date.fromisoformat(list_date_str[:10])).days)
        except ValueError:
            age_days = 2000
    if age_days <= 370:
        return 0.25, True
    if age_days <= 1095:
        return 0.45, True
    if mcap_yi is not None and mcap_yi >= 800:
        return 0.36, False
    if mcap_yi is not None and mcap_yi >= 300 and str(code).startswith("60"):
        return 0.44, False
    if mcap_yi is not None and mcap_yi >= 150:
        return 0.62, False
    return 0.78, False


def batch_financials_and_mcap(codes, close_by_code, amt_by_code, seal_by_code=None, median_amt_by_code=None, is_latest=True):
    """Fetch batch annual+quarterly income statements, quarterly balance sheets & valuations to compute active free-float turnover & *ST redlines."""
    if not codes or not is_latest:
        return {}
    seal_by_code = seal_by_code or {}
    median_amt_by_code = median_amt_by_code or {}
    thscodes = []
    for c in dict.fromkeys(codes):
        try:
            thscodes.append(symbol(c))
        except ValueError:
            continue
    if not thscodes:
        return {}

    inc_by_code, qinc_by_code, bs_by_code, val_by_code = {}, {}, {}, {}
    for i in range(0, len(thscodes), 10):
        chunk = ",".join(thscodes[i : i + 10])
        inc_data = optional(
            fetch,
            "a-share/financials/income-statements-batch",
            {"thscodes": chunk, "period": "annual", "limit": 1},
            7 * 86400,
        ) or {}
        for grp in inc_data.get("item") or []:
            c = str(grp.get("thscode") or "")[:6]
            rows = grp.get("item") or []
            if len(c) == 6 and rows:
                inc_by_code[c] = rows[0]
        qinc_data = optional(
            fetch,
            "a-share/financials/income-statements-batch",
            {"thscodes": chunk, "period": "quarterly", "limit": 1},
            3 * 86400,
        ) or {}
        for grp in qinc_data.get("item") or []:
            c = str(grp.get("thscode") or "")[:6]
            rows = grp.get("item") or []
            if len(c) == 6 and rows:
                qinc_by_code[c] = rows[0]
        bs_data = optional(
            fetch,
            "a-share/financials/balance-sheets-batch",
            {"thscodes": chunk, "period": "quarterly", "limit": 1},
            3 * 86400,
        ) or {}
        for grp in bs_data.get("item") or []:
            c = str(grp.get("thscode") or "")[:6]
            rows = grp.get("item") or []
            if len(c) == 6 and rows:
                bs_by_code[c] = rows[0]
    for i in range(0, len(thscodes), 80):
        chunk = ",".join(thscodes[i : i + 80])
        val_data = optional(fetch, "a-share/valuations/snapshot", {"thscodes": chunk}, 21600) or {}
        for v in val_data.get("item") or []:
            c = str(v.get("thscode") or v.get("ticker") or "")[:6]
            if len(c) == 6:
                val_by_code[c] = v

    now_d = datetime.now(TZ).date()
    list_dates = _load_list_dates(is_latest=is_latest)
    in_earnings_window = (
        (now_d.month == 1 and now_d.day >= 15)
        or (now_d.month == 4 and now_d.day >= 10)
        or (now_d.month in (8, 10) and now_d.day >= 20)
    )

    out = {}
    for c in dict.fromkeys(codes):
        inc = inc_by_code.get(c) or {}
        qinc = qinc_by_code.get(c) or {}
        bs = bs_by_code.get(c) or {}
        val = val_by_code.get(c) or {}
        px = float(close_by_code.get(c) or 0.0)
        amt = float(amt_by_code.get(c) or 0.0)
        seal = float(seal_by_code.get(c) or 0.0)
        med_amt60 = float(median_amt_by_code.get(c) or 0.0)

        rev = inc.get("operating_income")
        prof = inc.get("parent_holder_net_profit")
        eps = inc.get("basic_eps")
        rev_f = float(rev) if rev is not None else None
        prof_f = float(prof) if prof is not None else None
        eps_f = float(eps) if eps is not None else None

        q_rev = qinc.get("operating_income")
        q_prof = qinc.get("parent_holder_net_profit")
        q_fp = str(qinc.get("fiscal_period") or "").upper()
        q_rev_f = float(q_rev) if q_rev is not None else None
        q_prof_f = float(q_prof) if q_prof is not None else None
        q_mult = {"Q1": 4.0, "Q2": 2.0, "Q3": 4.0 / 3.0, "Q4": 1.0, "FY": 1.0}.get(q_fp, 1.0)
        q_ann_rev = (q_rev_f * q_mult) if q_rev_f is not None else None

        eq_raw = bs.get("holder_equity_total")
        equity_f = float(eq_raw) if eq_raw is not None else None

        mcap_yi = None
        if prof_f is not None and eps_f is not None and abs(eps_f) >= 0.02 and px > 0:
            shares = abs(prof_f / eps_f)
            if 1e7 <= shares <= 5e11:
                mcap_yi = round(shares * px / 1e8, 1)
        if mcap_yi is None and equity_f and equity_f > 0:
            pb = val.get("pb_mrq")
            if pb is not None and float(pb) > 0:
                mcap_yi = round(equity_f * float(pb) / 1e8, 1)
        if mcap_yi is None and rev_f and rev_f > 0:
            ps = val.get("ps_ttm") or val.get("ps")
            if ps is not None and float(ps) > 0:
                mcap_yi = round(rev_f * float(ps) / 1e8, 1)

        ff_ratio, is_subnew = _estimate_free_float_ratio(c, mcap_yi, list_dates.get(c), now_d)
        free_float_yi = round(mcap_yi * ff_ratio, 1) if (mcap_yi and mcap_yi > 0) else None

        # Detect mature stocks with heavy insider / old-zhuang share lockup via 60-day median daily turnover (<0.35% normal daily turnover!)
        insider_locked = False
        if (
            not is_subnew
            and free_float_yi
            and free_float_yi >= 15.0
            and med_amt60 > 0
            and (med_amt60 / (free_float_yi * 1e8)) < 0.0035
        ):
            insider_locked = True
            free_float_yi = round(max(mcap_yi * 0.18, min(free_float_yi * 0.55, med_amt60 * 65.0 / 1e8)), 1)

        turnover_pct = round(amt / (mcap_yi * 1e8) * 100.0, 1) if (mcap_yi and mcap_yi > 0 and amt > 0) else None
        free_turnover_pct = round(amt / (free_float_yi * 1e8) * 100.0, 1) if (free_float_yi and free_float_yi > 0 and amt > 0) else None
        seal_mcap_pct = round(seal / ((free_float_yi or mcap_yi) * 1e8) * 100.0, 2) if ((free_float_yi or mcap_yi) and seal > 0) else None

        is_20cm = str(c).startswith(("30", "68"))
        rev_redline = 1.0e8 if is_20cm else 3.0e8
        fin_veto = False
        fin_flag = None
        if equity_f is not None and equity_f < 0:
            fin_veto = True
            fin_flag = f"期末股东净资产为负({equity_f / 1e8:.2f}亿，触及资不抵债*ST退市红线)"
        elif rev_f is not None and prof_f is not None and rev_f < rev_redline and prof_f < 0:
            fin_veto = True
            fin_flag = f"触及国九条准ST退市财务红线(年营收{rev_f / 1e8:.2f}亿且亏损)"
        elif q_ann_rev is not None and q_prof_f is not None and q_ann_rev < rev_redline and q_prof_f < 0:
            fin_veto = True
            fin_flag = f"最新{q_fp or '季报'}恶化触及准ST红线(折年营收{q_ann_rev / 1e8:.2f}亿且亏损)"
        elif in_earnings_window and ((q_prof_f is not None and q_prof_f < -2.0e8) or (prof_f is not None and prof_f < -2.5e8)) and (mcap_yi or 50) < 45:
            loss_v = abs(q_prof_f if (q_prof_f is not None and q_prof_f < -2.0e8) else prof_f) / 1e8
            fin_flag = f"财报披露窗口大额亏损预警(亏损{loss_v:.1f}亿)"

        float_warn = None
        if free_turnover_pct is not None and free_turnover_pct >= 55.0:
            prefix_w = "次新" if is_subnew else ("高比例锁仓·" if insider_locked else "")
            float_warn = f"自由流通死亡换手预警({prefix_w}实换{free_turnover_pct:.0f}%)"
        elif insider_locked:
            float_warn = f"疑似大股东/老庄高比例锁仓(近60日常态极缩量，活跃流通盘仅约{free_float_yi:.0f}亿)"
        elif free_float_yi is not None and free_float_yi < 9.5:
            float_warn = f"微小自由流通盘({free_float_yi:.1f}亿，警惕庄游控盘杀猪)"

        out[c] = {
            "mcap_yi": mcap_yi,
            "free_float_mcap_yi": free_float_yi,
            "turnover_pct": turnover_pct,
            "free_turnover_pct": free_turnover_pct,
            "is_subnew": is_subnew,
            "insider_locked": insider_locked,
            "holder_equity_yi": round(equity_f / 1e8, 2) if equity_f is not None else None,
            "float_warn": float_warn,
            "seal_mcap_pct": seal_mcap_pct,
            "fin_veto": fin_veto,
            "fin_flag": fin_flag,
        }
    return out


MINOR_REDUCE_PCT_RE = re.compile(r"不超过.{0,12}?(\d+(?:\.\d+)?)\s*%")


def inspect_notice_detail(seq, fetch_fn=None):
    """Fetch official structured filing summary from news/notice/detail."""
    if not seq:
        return ""
    data = optional(fetch_fn or fetch, "news/notice/detail", {"seq": str(seq)}, 7 * 86400) or {}
    summ = data.get("summary") or {}
    parts = [
        f"{it.get('title') or ''}:{it.get('content') or ''}"
        for it in (summ.get("items") or [])[:3]
        if isinstance(it, dict) and (it.get("title") or it.get("content"))
    ]
    return "；".join(parts)[:180]


def check_ongoing_overhang(codes, ref_day, is_latest=True):
    """Scan past 45 days of official exchange filings (news/notice/list + detail) & stock news timelines in 4-thread parallel."""
    if not is_latest or not codes:
        return {}
    since_day = (ref_day - timedelta(days=45)).isoformat()
    unlock_day = (ref_day - timedelta(days=12)).isoformat()
    since_ms = int(datetime.combine(ref_day - timedelta(days=45), dtime(), TZ).timestamp() * 1000)
    unlock_ms = int(datetime.combine(ref_day - timedelta(days=12), dtime(), TZ).timestamp() * 1000)
    targets = list(dict.fromkeys(codes))[:18]

    def _scan_one(c):
        try:
            ths = symbol(c)
        except ValueError:
            return c, []
        notices = optional(fetch, "news/notice/list", {"thscode": ths, "ctime": "0", "limit": 12, "classify": "all"}, 21600) or {}
        tl_data = optional(fetch, "news/stock/timeline-list", {"thscode": ths, "offset": "first", "size": 15}, 21600) or {}

        has_reduce, minor_reduce_only, reduce_done, has_unlock, has_cb = False, False, False, False, False

        for nt in notices.get("items") or []:
            nd = str(nt.get("date") or "")[:10]
            title = str(nt.get("title") or "")
            if not title or (nd and nd < since_day):
                continue
            if OVERHANG_DONE_RE.search(title):
                reduce_done = True
            elif OVERHANG_REDUCE_RE.search(title) or "减持股份" in title:
                detail_txt = inspect_notice_detail(nt.get("seq"))
                pct_m = MINOR_REDUCE_PCT_RE.search(title + " " + detail_txt)
                is_major_holder = any(k in (title + detail_txt) for k in ("控股股东", "实际控制人", "5%以上"))
                if pct_m and float(pct_m.group(1)) <= 0.15 and not is_major_holder:
                    minor_reduce_only = True
                else:
                    has_reduce = True
            if (not nd or nd >= unlock_day) and OVERHANG_UNLOCK_RE.search(title):
                has_unlock = True
            if "转债" in title:
                has_cb = True

        for it in tl_data.get("items") or []:
            ts = int(it.get("publish_time_ms") or 0)
            title = str(it.get("title") or "")
            if ts < since_ms or not title:
                continue
            if OVERHANG_DONE_RE.search(title):
                reduce_done = True
            elif OVERHANG_REDUCE_RE.search(title) and not minor_reduce_only:
                has_reduce = True
            if ts >= unlock_ms and OVERHANG_UNLOCK_RE.search(title):
                has_unlock = True
            if "转债" in title:
                has_cb = True

        flags = []
        if has_reduce and not reduce_done:
            flags.append("正式公告：处于股东减持计划窗口期")
        elif minor_reduce_only and not reduce_done:
            flags.append("高管零星小额减持(≤0.15%，影响有限)")
        if has_unlock:
            flags.append("正式公告：近期存在限售股解禁上市")
        if has_cb:
            flags.append("含关联活跃可转债(留意股债抽血)")
        return c, flags

    return {c: fl for c, fl in parallel_map(_scan_one, targets, max_workers=4) if fl}


# ---------------------------------------------------------------- 3B. Official THS Concept / Sector Index Resonance


def evaluate_sector_resonance(themes, is_latest=True):
    """Match active themes to official THS concept/industry indices, fetch real index returns, and enrich official constituents into gene map."""
    if not themes or not is_latest:
        return {}
    cat_c = optional(fetch, "a-share-index/catalog/ths-index-list", {"tag": "cn_concept"}, 7 * 86400) or {}
    cat_i = optional(fetch, "a-share-index/catalog/ths-index-list", {"tag": "industry"}, 7 * 86400) or {}
    catalog = [(str(x.get("thscode") or ""), str(x.get("name") or "").strip()) for x in [*(cat_c.get("item") or []), *(cat_i.get("item") or [])] if x.get("thscode") and x.get("name")]
    if not catalog:
        return {}

    matched_idx: dict[str, tuple[str, str]] = {}
    for t in themes[:8]:
        tname = str(t.get("name") or "").strip()
        raw_tags = [tname, *(t.get("raw_tags") or [])]
        best = None
        for q in raw_tags:
            q_clean = q.replace("概念", "").strip()
            if len(q_clean) < 2:
                continue
            for idx_code, idx_name in catalog:
                in_clean = idx_name.replace("概念", "").strip()
                if q_clean == in_clean:
                    best = (idx_code, idx_name)
                    break
                if best is None and (q_clean in in_clean or (len(in_clean) >= 2 and in_clean in q_clean)):
                    best = (idx_code, idx_name)
            if best and best[1].replace("概念", "") == q_clean:
                break
        if best:
            matched_idx[tname] = best

    if not matched_idx:
        return {}

    uniq_codes = sorted({v[0] for v in matched_idx.values()})
    snap = optional(fetch, "a-share-index/prices/snapshot", {"thscodes": ",".join(uniq_codes[:40])}, 600) or {}
    pct_by_idx = {}
    for x in snap.get("item") or []:
        ic = str(x.get("thscode") or "")
        chg = x.get("price_change_ratio_pct")
        if ic and chg is not None:
            pct_by_idx[ic] = round(float(chg), 2)

    # Sync official constituents for top 4 matched mainline themes into persistent concept_gene_map (cached 7 days!)
    extra_genes: dict[str, list[str]] = {}
    for tname, (ic, iname) in list(matched_idx.items())[:4]:
        cons = optional(fetch, "a-share-index/constituents/ths-stock-list", {"thscode": ic}, 7 * 86400) or {}
        for row in (cons.get("item") or [])[:180]:
            tk = str(row.get("ticker") or "")
            if len(tk) == 6:
                extra_genes.setdefault(tk, []).append(tname)
    if extra_genes:
        update_concept_gene_map(extra_code_tags=extra_genes)

    resonance = {}
    for t in themes[:8]:
        tname = t.get("name")
        if tname not in matched_idx:
            continue
        ic, iname = matched_idx[tname]
        ipct = pct_by_idx.get(ic)
        if ipct is None:
            continue
        if ipct >= 2.0:
            tag, delta = f"★ 板块指数放量共振({iname} {ipct:+.2f}%)", 8
        elif ipct <= -1.2:
            tag, delta = f"⚠ 板块指数背离走弱({iname} {ipct:+.2f}%，防独苗补跌)", -14
        else:
            tag, delta = f"板块指数平稳({iname} {ipct:+.2f}%)", 0
        t["sector_index"] = {"code": ic, "name": iname, "pct": ipct, "tag": tag}
        resonance[tname] = {"code": ic, "name": iname, "pct": ipct, "tag": tag, "score_delta": delta}
    return resonance


# ---------------------------------------------------------------- 4. Persistent Stock->Concept Gene Library & 30-Day Space-Dragon 2nd Wave


def update_concept_gene_map(archives=None, extra_code_tags=None):
    """Build and persist a cumulative {code: [canonical_or_raw_concepts]} dictionary across all local archives."""
    genes: dict[str, list[str]] = {}
    if GENE_FILE.exists():
        try:
            genes = json.loads(GENE_FILE.read_text())
        except (OSError, ValueError):
            genes = {}

    from stocklab.services.close_plans import CANONICAL_FAMILIES

    def normalize_tag(raw_t):
        for fam, kws in CANONICAL_FAMILIES:
            if any(raw_t == kw or (len(kw) >= 2 and kw in raw_t) for kw in kws):
                return fam
        return raw_t

    for rec in (archives or {}).values():
        for code, pinfo in (rec.get("pool") or {}).items():
            for t in SPLIT.split(pinfo.get("reason") or ""):
                cl = t.strip()[:20]
                if cl:
                    norm = normalize_tag(cl)
                    bucket = genes.setdefault(code, [])
                    if norm not in bucket:
                        bucket.insert(0, norm)
                    if cl not in bucket:
                        bucket.append(cl)
                    del bucket[8:]
        for core in ((rec.get("radar") or {}).get("capacity_cores") or []):
            for kw in core.get("keywords") or []:
                cl = str(kw).strip()[:20]
                if cl:
                    norm = normalize_tag(cl)
                    bucket = genes.setdefault(core["code"], [])
                    if norm not in bucket:
                        bucket.insert(0, norm)
                    del bucket[8:]

    for code, tags in (extra_code_tags or {}).items():
        for t in tags:
            cl = str(t).strip()[:20]
            if cl:
                norm = normalize_tag(cl)
                bucket = genes.setdefault(code, [])
                if norm not in bucket:
                    bucket.insert(0, norm)
                del bucket[8:]

    try:
        write_json(GENE_FILE, genes)
    except OSError:
        pass
    return genes


def match_mainline_gene(code, active_theme_names, gene_map):
    """Check if an unsealed stock has historical limit-up/catalyst genes matching today's active mainline themes."""
    tags = gene_map.get(code) or []
    for th in active_theme_names:
        if any(t == th or (len(t) >= 2 and (t in th or th in t)) for t in tags):
            return th
    return tags[0] if tags else None


def find_second_wave_dragons(recent_rows, day, active_theme_names=None, gene_map=None, stock_name_fn=None, hot_map=None):
    """Detect 30-day former space dragons (>=3 boards or >=45% 10d surge 5..25 sessions ago) pulling back on shrinking volume to MA10/MA20."""
    if recent_rows is None or recent_rows.empty:
        return []
    hot_map = hot_map or {}
    df = recent_rows.copy()
    df["d"] = pd.to_datetime(df["d"]).dt.date
    all_days = sorted(d for d in df["d"].unique() if d <= day)
    if len(all_days) < 12:
        return []

    today_df = df[df["d"] == all_days[-1]].set_index("code")
    prior_window = set(all_days[-min(30, len(all_days)) : -4])
    if not prior_window:
        return []
    hist = df[df["d"].isin(prior_window)]
    if hist.empty:
        return []

    agg = hist.groupby("code").agg(
        peak_board=("board", "max"),
        peak_ret10=("ret10", "max"),
        peak_ac=("ac", "max"),
        peak_vol=("v", "max"),
    )
    leaders = agg[(agg["peak_board"] >= 3) | (agg["peak_ret10"] >= 48.0)]
    if leaders.empty:
        return []

    gene_map = gene_map or {}
    active_theme_names = active_theme_names or []
    picks = []
    for code, row in leaders.iterrows():
        if code not in today_df.index:
            continue
        cur = today_df.loc[code]
        if isinstance(cur, pd.DataFrame):
            cur = cur.iloc[-1]
        if bool(cur["zt"]) or bool(cur["dt"]) or float(cur["amt"] or 0) < 3.0e8:
            continue
        nm = stock_name_fn(code) if stock_name_fn else code
        if not nm or "ST" in str(nm).upper():
            continue
        cur_ac = float(cur["ac"])
        ma10 = float(cur["ma10"] or 0)
        ma20 = float(cur["ma20"] or 0)
        if ma20 <= 0 or cur_ac < ma20 * 0.96 or cur_ac > float(row["peak_ac"]) * 0.96:
            continue
        # Huanle Haian (欢乐海岸) Dragon-Turnaround Golden Criteria:
        # 1) Pullback from peak 5%..22% (>22% = broken trend, skip!)
        # 2) Extreme volume contraction <=60% of peak volume (ideal 20%..45%), never heavy-volume selloff
        # 3) Stabilized daily bar (-4.5%..+4.5%) holding MA10/MA20 lifeline + BIAS5 in sweet spot
        drawdown_from_peak_pct = (1.0 - cur_ac / max(0.01, float(row["peak_ac"]))) * 100.0
        cur_ret = float(cur.get("ret") or 0.0)
        vol_shrink = float(cur["v"]) / max(1.0, float(row["peak_vol"]))
        if (
            not (4.0 <= drawdown_from_peak_pct <= 23.0)
            or vol_shrink > 0.65
            or not (-4.5 <= cur_ret <= 4.5)
            or float(cur.get("ret10") or 0) > 45.0
        ):
            continue
        code_hist = df[df["code"] == code].sort_values("d")
        vp_sw = compute_volume_price_and_indicators(code, code_hist, board_num=0) or {}
        macd_tag = f"｜{vp_sw['macd_state']}" if "水上" in str(vp_sw.get("macd_state") or "") else ""
        bias5_v = vp_sw.get("bias5_pct", 0.0)
        theme_hit = match_mainline_gene(code, active_theme_names, gene_map)
        hot_rk = (hot_map.get(code) or {}).get("rank")
        hot_badge = f"｜★ 热榜第{hot_rk}名人气未散" if (hot_rk and hot_rk <= 60) else ""
        badge = f"前最高{int(row['peak_board'])}板老龙头" if int(row["peak_board"]) >= 3 else f"前波10日+{row['peak_ret10']:.0f}%人气妖股"
        golden_tag = "★★★ 欢乐海岸标准龙回头" if (vol_shrink <= 0.42 and drawdown_from_peak_pct <= 16.0) else "二波缩量蓄势"
        picks.append({
            "code": code,
            "name": nm,
            "theme": theme_hit or "前期空间人气老龙",
            "is_mainline": theme_hit in active_theme_names,
            "hot_rank": hot_rk,
            "peak_board": int(row["peak_board"]),
            "drawdown_pct": round(drawdown_from_peak_pct, 1),
            "vol_ratio_vs_peak": round(vol_shrink, 2),
            "bias5_pct": bias5_v,
            "macd_state": vp_sw.get("macd_state"),
            "background": (
                f"[{golden_tag}] {badge}{hot_badge}｜距前高回调 -{drawdown_from_peak_pct:.1f}%（未破趋势红线），"
                f"极致缩量至峰量 {vol_shrink:.0%}（BIAS5 {bias5_v:+.1f}%{macd_tag}），今日 {cur_ret:+.2f}%（成交 {float(cur['amt']) / 1e8:.2f}亿）"
            ),
            "buy_trigger": "龙回头右侧买点：守住 10/20 日生命线，明日见『早盘放量(量比>1.5)站稳分时均线并突破近3日小平台』由缩转放时介入（放量大阴破位严禁抄底）",
            "stop_rule": "跌破回调低点/20日线或次日低开 ≤ -4.5% 无条件止损（欢乐海岸铁律：回撤>22%绝不恋战）",
        })
    picks.sort(key=lambda x: (-int(x["is_mainline"]), -int(x["vol_ratio_vs_peak"] <= 0.42), -int(bool(x["hot_rank"] and x["hot_rank"] <= 60)), -x["peak_board"], x["vol_ratio_vs_peak"]))
    return picks[:4]


# ---------------------------------------------------------------- 4B. Daily Hot-Stock Crowding, Official Ladder, IPO Drain & Futures Macro


def fetch_hot_stock_map(day, is_latest=True):
    """Fetch THS Top-100 retail attention hot-stock list (or historical Top-30) to detect retail crowding & dragon retention."""
    if is_latest:
        raw = optional(fetch, "a-share/special-data/hot-stock-list", {"period": "day", "limit": 100}, 900) or {}
    else:
        raw = optional(fetch, "a-share/special-data/hot-stock-list-history", {"date": day.isoformat()}, 86400) or {}
    out = {}
    for x in raw.get("item") or []:
        tk = str(x.get("ticker") or "")
        rk = x.get("rank")
        if len(tk) == 6 and rk is not None:
            out[tk] = {
                "rank": int(rk),
                "name": x.get("name"),
                "rank_change": x.get("rank_change"),
                "trend": x.get("rank_trend"),
            }
    return out


FUTURES_THEME_MAP = (
    ("AU", "沪金", "黄金/贵金属"),
    ("AG", "沪银", "白银/贵金属"),
    ("CU", "沪铜", "有色铜/高速铜缆"),
    ("LC", "碳酸锂", "固态/锂电材料"),
    ("SC", "原油", "油气/化工航运"),
)
HEAD_FUTURES_BROKERS = ("中信期货", "国泰君安", "海通期货", "东证期货", "华泰期货")


def fetch_daily_ladder_ipo_and_futures(day, is_latest=True):
    """Daily-granularity official limit-up ladder, IPO liquidity drain calendar, and IM/IC/IF + commodity futures expectation radar."""
    # 1. Official Limit-Up Ladder (2-board -> 7+ board)
    ladder_tiers = []
    lad_raw = optional(fetch, "a-share/special-data/limit-up-ladder", {}, 1800) if is_latest else None
    day_compact = day.strftime("%Y%m%d")
    chosen_row = None
    for row in (lad_raw or {}).get("item") or []:
        if str(row.get("date") or "") == day_compact:
            chosen_row = row
            break
    if chosen_row is None and ((lad_raw or {}).get("item") or []):
        chosen_row = lad_raw["item"][0]
    if chosen_row and isinstance(chosen_row.get("boards"), dict):
        bmap = chosen_row["boards"]
        for bkey, blabel in (
            ("seven_over", "7板及以上空间龙"),
            ("six_board", "6板"),
            ("five_board", "5板"),
            ("four_board", "4板"),
            ("three_board", "3板"),
            ("two_board", "2板"),
        ):
            arr = bmap.get(bkey) or []
            if arr:
                ladder_tiers.append({
                    "tier": blabel,
                    "count": len(arr),
                    "stocks": [{"code": str(s.get("ticker") or ""), "name": s.get("name"), "board": int(s.get("board_num") or 2)} for s in arr],
                })

    # 1B. Official Limit-Up Statistics (exact per-tier promotion rates) & Ladder Height-Gap / Calendar Diagnosis
    stat_raw = optional(fetch, "a-share/special-data/limit-up-statistics", {"date": day.isoformat()}, 3600) or {}
    promo_by_tier = {}
    for pb in stat_raw.get("page_boards") or []:
        lvl = str(pb.get("board_level") or "")
        pr = pb.get("promotion_rate")
        if lvl and pr is not None:
            promo_by_tier[lvl] = round(float(pr) * 100.0, 1)

    tier_nums = sorted({s["board"] for t in ladder_tiers for s in (t.get("stocks") or []) if s.get("board")}, reverse=True)
    max_h = tier_nums[0] if tier_nums else 1
    second_h = tier_nums[1] if len(tier_nums) >= 2 else (1 if max_h >= 2 else 0)
    height_gap = max(0, max_h - second_h)
    top_count = sum(1 for t in ladder_tiers for s in (t.get("stocks") or []) if s.get("board") == max_h)
    if max_h >= 4 and height_gap >= 2:
        gap_alert = f"⚠ 连板梯队出现高度断层（最高 {max_h} 板 → 次高 {second_h} 板，中间断档 {height_gap - 1} 层）：高位接力匮乏谨防空间龙A杀，优先高低切做 1~2 板卡位补涨龙"
    elif max_h >= 4 and top_count == 1 and len(tier_nums) <= 2:
        gap_alert = f"⚠ 空间高标 {max_h} 板孤立独苗且中位梯队单薄：谨防高标分歧补跌，资金易切换低位新主线首板/一进二"
    else:
        gap_alert = f"✓ 连板梯队结构完整（最高 {max_h} 板，2板晋级率 {promo_by_tier.get('two', '—')}% / 3板晋级率 {promo_by_tier.get('three', '—')}%）"

    # Calendar pre-weekend / pre-holiday risk factor on T+1
    from stocklab.calendar import get_next_trading_date

    next_td = optional(get_next_trading_date, "cn", day)
    after_next_td = optional(get_next_trading_date, "cn", next_td) if next_td else None
    cal_gap_days = (after_next_td - next_td).days if (next_td and after_next_td) else 1
    if cal_gap_days >= 4:
        calendar_note = f"📅 节前效应预警（下一交易日 {next_td} 后休市 {cal_gap_days - 1} 天）：长假前游资普遍避险兑现，下午严防中高标抢跑核按钮，总仓位建议再缩减 30%"
    elif cal_gap_days == 3 or (next_td and next_td.weekday() == 4):
        calendar_note = f"📅 周五效应提示（下一交易日 {next_td} 为周五）：午后 14:00 谨防高位连板获利盘避险抢跑，放弃缩量高标硬顶，优选有周末催化预期的低位主线前排或容量核心低吸"
    else:
        calendar_note = None

    ladder_diagnosis = {
        "max_board": max_h,
        "second_board": second_h,
        "height_gap": height_gap,
        "has_gap_risk": bool((max_h >= 4 and height_gap >= 2) or (max_h >= 4 and top_count == 1 and len(tier_nums) <= 2)),
        "promotion_rates_pct": promo_by_tier,
        "headline": gap_alert,
        "calendar_note": calendar_note,
    }

    # 2. Upcoming IPO Listing & Subscription Liquidity Drain Calendar
    ipo_items = []
    if is_latest:
        for mkt in ("sh_sz", "bj"):
            for st in ("awaiting_listing", "subscribable"):
                ipo_raw = optional(fetch, "a-share/ipo/calendar-list", {"market": mkt, "status": st}, 21600) or {}
                for it in (ipo_raw.get("item") or [])[:6]:
                    ipo_items.append({
                        "code": str(it.get("ticker") or ""),
                        "name": it.get("name"),
                        "market": "沪深" if mkt == "sh_sz" else "北交",
                        "stage": "待上市抽血留意" if st == "awaiting_listing" else "今日/近期申购",
                        "listing_date": it.get("listing_date"),
                        "subscription_date": it.get("subscription_date"),
                        "issue_price": it.get("issue_price"),
                    })

    # 3. Daily Index Futures (IM/IC/IF) Institutional Short Changes, Basis & Commodity Theme Anchors
    var_raw = optional(fetch, "futures/positions/variety-daily", {"date": day.isoformat()}, 7200) or {}
    comp_raw = optional(fetch, "futures/positions/company-variety-daily", {"date": day.isoformat(), "varieties": "IM,IC,IF"}, 7200) or {}
    basis_raw = optional(fetch, "futures/basis/main-continuous-latest", {}, 3600) if is_latest else {}

    var_by_code = {str(x.get("variety_code") or "").upper(): x for x in (var_raw.get("item") or []) if x.get("variety_code")}
    basis_by_code = {str(x.get("ticker") or "").upper(): x for x in ((basis_raw or {}).get("item") or []) if x.get("ticker")}

    # Aggregate top institutional brokers' net short change on IM & IC (positive net_short_chg = institutions adding shorts!)
    inst_short_chg: dict[str, int] = {"IM": 0, "IC": 0, "IF": 0}
    citic_im_chg = 0
    for row in comp_raw.get("item") or []:
        vc = str(row.get("variety_code") or "").upper()
        cname = str(row.get("company_name") or "")
        if vc in inst_short_chg and any(b in cname for b in HEAD_FUTURES_BROKERS):
            s_chg = int(float(row.get("short_position_change") or 0))
            l_chg = int(float(row.get("long_position_change") or 0))
            net_s = s_chg - l_chg
            inst_short_chg[vc] += net_s
            if vc == "IM" and "中信" in cname:
                citic_im_chg += net_s

    idx_futures = []
    for vc, vlabel in (("IM", "中证1000期指(微盘题材锚)"), ("IC", "中证500期指"), ("IF", "沪深300期指")):
        vr = var_by_code.get(vc) or {}
        bs = basis_by_code.get(vc) or {}
        chg_ratio = vr.get("main_change_ratio")
        pct_v = round(float(chg_ratio) * 100.0, 2) if chg_ratio is not None else None
        b_rate = bs.get("close_basis_rate")
        b_pct = round(float(b_rate) * 100.0, 2) if b_rate is not None else None
        ns = inst_short_chg.get(vc, 0)
        if pct_v is not None or ns != 0 or b_pct is not None:
            idx_futures.append({
                "code": vc,
                "name": vlabel,
                "change_pct": pct_v,
                "basis_rate_pct": b_pct,
                "head_net_short_chg": ns,
                "citic_net_short_chg": citic_im_chg if vc == "IM" else None,
            })

    im_ns = inst_short_chg["IM"]
    im_row = next((x for x in idx_futures if x["code"] == "IM"), None)
    if im_ns >= 1500:
        fut_expect = f"⚠ 头部期指席位今日在 IM(中证1000) 净加空单 +{im_ns}手（中信 {citic_im_chg:+d}手）：微盘小票明日早盘存在期指对冲压制预期，严禁竞价盲目追高后排"
    elif im_ns <= -1500:
        fut_expect = f"★ 头部期指席位今日在 IM(中证1000) 大幅减空/净加多 {abs(im_ns)}手（中信 {citic_im_chg:+d}手）：微盘短线明日具备期指修复顺风预期"
    elif im_row and im_row.get("change_pct") is not None:
        fut_expect = f"IM 中证1000期指今日 {im_row['change_pct']:+.2f}%（头部席位净空变动 {im_ns:+d}手），微盘期指情绪中性平稳"
    else:
        fut_expect = "期指日频持仓待交易所盘后披露更新"

    commodities = []
    for vc, vname, mapped_theme in FUTURES_THEME_MAP:
        vr = var_by_code.get(vc) or {}
        chg_ratio = vr.get("main_change_ratio")
        if chg_ratio is None:
            continue
        pct_c = round(float(chg_ratio) * 100.0, 2)
        net_chg = int(float(vr.get("net_position_change") or 0))
        exp = "次日对应A股板块高开助攻预期" if pct_c >= 1.5 else ("次日对应资源板块承压低开预期" if pct_c <= -1.5 else "价格平稳，A股独立走自身逻辑")
        commodities.append({
            "code": vc,
            "name": vname,
            "mapped_theme": mapped_theme,
            "change_pct": pct_c,
            "net_pos_chg": net_chg,
            "expectation": exp,
        })

    return {
        "limit_up_ladder": ladder_tiers,
        "ladder_diagnosis": ladder_diagnosis,
        "ipo_calendar": ipo_items[:8],
        "futures_macro": {
            "headline": fut_expect,
            "index_futures": idx_futures,
            "commodities": commodities,
        },
    }


# ---------------------------------------------------------------- 5. Account-Level Rolling Full-Market Portfolio Backtester


def account_rolling_backtest(
    days=250,
    capital=100000.0,
    max_positions=2,
    stop_loss_pct=4.5,
    weak_open_pct=-2.0,
    rush_slip_bp=15.0,
    source=None,
):
    """Simulate real RMB account compounding day-by-day across all 5,500 A-shares using our state gates, tactic circuit-breakers, and T+1 rules."""
    from stocklab.services import close_sentiment as cs

    src = source or close_market.DAILY
    if not src.exists():
        raise ValueError("本地全市场日K未同步，无法运行账户级回测")

    ind = close_market.indicators(src)
    idx = optional(cs.index_frame, ind["date"].iloc[-1])
    if idx is not None:
        ind = ind.merge(idx, on="date", how="left")
    classified = cs.classify(cs.score(ind))
    sim_frame = classified.tail(max(20, min(int(days), 750))).reset_index(drop=True)
    start_d, end_d = sim_frame["date"].iloc[0], sim_frame["date"].iloc[-1]

    rows = close_market.stock_rows(start_d - timedelta(days=25), end_d + timedelta(days=10), source=src)
    if rows.empty:
        raise ValueError("区间内无有效股票日K记录")
    rows["d"] = pd.to_datetime(rows["d"]).dt.date

    # Pre-score daily candidates across the full market (no lookahead: only uses day T and prior columns!)
    bfac_r1 = (rows["bfac1"].fillna(rows["bfac"]) / rows["bfac"].where(rows["bfac"] > 0, 1.0)).fillna(1.0)
    rows["next_ret_est"] = ((rows["c1"] * bfac_r1) / rows["c"] - 1.0) * 100.0
    rows = rows.sort_values(["code", "d"]).reset_index(drop=True)

    # Strictly causal (<= day T) Stock Limit-Up DNA & 25-day Dragon-Turnaround Rolling Features (ZERO lookahead!)
    rows["touched_f"] = rows["touched"].astype(float)
    rows["zt_f"] = rows["zt"].astype(float)
    grp_c = rows.groupby("code", sort=False)
    rows["dna_touch_120"] = grp_c["touched_f"].transform(lambda s: s.shift(1).rolling(120, min_periods=1).sum()).fillna(0.0)
    rows["dna_seal_120"] = grp_c["zt_f"].transform(lambda s: s.shift(1).rolling(120, min_periods=1).sum()).fillna(0.0)
    rows["dna_seal_rate"] = np.where(rows["dna_touch_120"] > 0, rows["dna_seal_120"] / rows["dna_touch_120"], 1.0)
    rows["dna_is_trap"] = (rows["dna_touch_120"] >= 3) & (rows["dna_seal_rate"] <= 0.50)
    rows["dna_is_demon"] = (rows["dna_seal_120"] >= 2) & (rows["dna_seal_rate"] >= 0.72)

    # Prior [T-25 .. T-4] peak board, peak ac, peak volume for Huanle Haian Dragon-Turnaround (欢乐海岸龙回头)
    rows["prior_peak_board"] = grp_c["board"].transform(lambda s: s.shift(4).rolling(22, min_periods=3).max()).fillna(0.0)
    rows["prior_peak_ret10"] = grp_c["ret10"].transform(lambda s: s.shift(4).rolling(22, min_periods=3).max()).fillna(0.0)
    rows["prior_peak_ac"] = grp_c["ac"].transform(lambda s: s.shift(4).rolling(22, min_periods=3).max()).fillna(0.0)
    rows["prior_peak_vol"] = grp_c["v"].transform(lambda s: s.shift(4).rolling(22, min_periods=3).max()).fillna(0.0)
    rows["bias5_est"] = np.where(rows["ma5"] > 0, (rows["ac"] / rows["ma5"] - 1.0) * 100.0, 0.0)

    from stocklab.services.close_plans import _stock_name

    st_codes = {c for c in rows["code"].unique() if "ST" in str(_stock_name(c) or "").upper()}
    if st_codes:
        rows = rows[~rows["code"].isin(st_codes)]

    by_day = {d: g for d, g in rows.groupby("d")}
    state_map = dict(zip(sim_frame["date"], sim_frame["state"]))
    hs_map = dict(zip(sim_frame["date"], sim_frame.get("hs300", pd.Series(dtype=float))))

    POS_CAP_BY_STATE = {
        "冰点候选": 0.0,
        "退潮": 0.0,
        "样本不足": 0.0,
        "混沌/试错": 0.20,
        "高潮/分化": 0.30,
        "修复": 0.45,
        "启动/确认": 0.70,
        "主升/扩散": 0.85,
    }
    AUCTION_WINDOW = {
        "P1": (1.0, 5.5),
        "P2": (0.5, 5.8),
        "REBOUND": (-1.5, 3.2),
        "DRAGON_TURN": (-1.8, 3.5),
        "TREND": (-2.5, 1.5),
    }

    equity = float(capital)
    blind_equity = float(capital)
    zero_friction_equity = float(capital)
    total_friction_yuan = 0.0
    peak_eq = equity
    max_dd = 0.0
    consec_loss_days = 0
    dna_filtered_count = 0
    kill_zone_blocked_days = 0
    ecg_throttled_days = 0
    curve, trades = [], []
    wins = total_trades = 0
    gross_win = gross_loss = 0.0
    recent_tactic_rets: dict[str, list[float]] = {"P1": [], "P2": [], "REBOUND": [], "DRAGON_TURN": [], "TREND": []}
    tactic_ledger: dict[str, dict] = {}
    monthly_stats: dict[str, dict] = {}

    hs_valid = [hs_map[d] for d in sim_frame["date"] if d in hs_map and pd.notna(hs_map[d])]
    hs_base = hs_valid[0] if hs_valid else None

    for d in sim_frame["date"]:
        state = state_map.get(d, "混沌/试错")
        # Account consecutive-loss drawdown auto-brake: halve sizing after 2 consecutive losing signal days!
        brake_mult = 0.5 if consec_loss_days >= 2 else 1.0
        g = by_day.get(d)
        bench_eq = round(capital * (hs_map[d] / hs_base), 2) if (hs_base and pd.notna(hs_map.get(d))) else capital

        # Same-day Battle Anatomy on yesterday's limit-up cohort (pboard >= 1, known at 15:00 on day d!)
        ecg_mult = 1.0
        killed_tiers: set[int] = set()
        if g is not None and not g.empty and "pboard" in g.columns:
            prev_zt_g = g[g["pboard"].fillna(0) >= 1]
            if len(prev_zt_g) >= 3:
                pc_g = prev_zt_g["pc"].where(prev_zt_g["pc"] > 0, prev_zt_g["c"])
                o_pcts = (prev_zt_g["o"] / pc_g - 1.0) * 100.0
                spans = (prev_zt_g["h"] - prev_zt_g["l"]).clip(lower=0.05)
                vigors = (prev_zt_g["c"] - prev_zt_g["l"]) / spans * 100.0
                if float(o_pcts.median()) >= 0.6 and float(prev_zt_g["ret"].median()) <= -1.0 and float(vigors.median()) <= 30.0:
                    ecg_mult = 0.72
                    ecg_throttled_days += 1
                for tier_b in (1, 2, 3):
                    t_sub = prev_zt_g[prev_zt_g["pboard"] == tier_b] if tier_b < 3 else prev_zt_g[prev_zt_g["pboard"] >= 3]
                    if len(t_sub) >= 2:
                        nuke_r = float((t_sub["ret"] <= -6.5).mean())
                        promo_r = float(t_sub["zt"].astype(bool).mean())
                        if nuke_r >= 0.35 and promo_r < 0.30:
                            killed_tiers.add(tier_b)
                if killed_tiers:
                    kill_zone_blocked_days += 1

        cap_ratio = POS_CAP_BY_STATE.get(state, 0.2) * brake_mult * ecg_mult

        if g is None or g.empty or cap_ratio <= 0.0:
            cur_dd = round((equity / peak_eq - 1.0) * 100.0, 2)
            curve.append({"date": str(d), "equity": round(equity, 2), "blind_open_equity": round(blind_equity, 2), "zero_friction_equity": round(zero_friction_equity, 2), "benchmark": bench_eq, "drawdown_pct": cur_dd, "state": state})
            continue

        # Select post-close watchlist on day T (zero lookahead: strictly day T & prior columns!)
        base_f = g[
            (g["o1"].notna())
            & (g["o1"] > 0)
            & (g["c1"].notna())
            & (g["ret10"].fillna(0) < 76.0)
            & (g["amt"] >= 3.5e8)
            & (g["amt"] <= 8.0e9)
        ]
        dna_traps_today = int(base_f[base_f["board"] >= 1]["dna_is_trap"].sum())
        dna_filtered_count += dna_traps_today
        picks_today = []

        # Circuit breaker: auto-mute a tactic if its last 10 trades averaged < -0.8%
        def tactic_ok(tk):
            hist_r = recent_tactic_rets.get(tk) or []
            return len(hist_r) < 8 or (sum(hist_r[-10:]) / len(hist_r[-10:]) > -0.8)

        if state in ("启动/确认", "主升/扩散") and tactic_ok("P2"):
            p2 = base_f[
                (base_f["board"] >= 2)
                & (base_f["board"] <= 4)
                & (~base_f["yizi"].astype(bool))
                & (~base_f["dna_is_trap"].astype(bool))
                & (base_f["ac"] > base_f["ma10"])
            ]
            if 2 in killed_tiers:
                p2 = p2[p2["board"] != 2]
            if 3 in killed_tiers:
                p2 = p2[p2["board"] < 3]
            p2 = p2.sort_values(["dna_is_demon", "board", "amt"], ascending=[False, False, False])
            for r in p2.head(4).itertuples():
                picks_today.append(("P2", "连板核心晋级", r))
        if state in ("修复", "启动/确认") and tactic_ok("P1") and (1 not in killed_tiers):
            p1 = base_f[
                (base_f["board"] == 1)
                & (~base_f["yizi"].astype(bool))
                & (~base_f["dna_is_trap"].astype(bool))
                & (base_f["ac"] > base_f["ma10"])
                & (base_f["ma10"] >= base_f["ma20"])
                & (base_f["v"] >= base_f["vol5"].where(base_f["vol5"] > 0, base_f["v"]) * 1.15)
            ].sort_values(["dna_is_demon", "amt"], ascending=[False, False])
            for r in p1.head(5).itertuples():
                picks_today.append(("P1", "一进二倍量前排", r))
        if state in ("启动/确认", "主升/扩散", "高潮/分化") and tactic_ok("REBOUND"):
            rb = base_f[
                (base_f["had_zt5"] == 1)
                & (~base_f["zt"].astype(bool))
                & (~base_f["dt"].astype(bool))
                & (~base_f["dna_is_trap"].astype(bool))
                & (base_f["ret"] >= -5.0)
                & (base_f["ret"] <= 2.5)
                & (base_f["bias5_est"] <= 8.5)
                & (base_f["ac"] >= base_f["ma10"])
                & (base_f["v"] <= base_f["vol5"] * 0.95)
            ].sort_values(["dna_is_demon", "amt"], ascending=[False, False])
            for r in rb.head(4).itertuples():
                picks_today.append(("REBOUND", "断板缩量反包", r))
        if state in ("修复", "启动/确认", "主升/扩散") and tactic_ok("DRAGON_TURN"):
            dt_pool = base_f[
                (~base_f["zt"].astype(bool))
                & (~base_f["dt"].astype(bool))
                & (~base_f["dna_is_trap"].astype(bool))
                & ((base_f["prior_peak_board"] >= 3) | (base_f["prior_peak_ret10"] >= 48.0))
                & (base_f["prior_peak_ac"] > 0)
                & (base_f["ac"] <= base_f["prior_peak_ac"] * 0.95)
                & (base_f["ac"] >= base_f["prior_peak_ac"] * 0.80)
                & (base_f["ac"] >= base_f["ma20"])
                & (base_f["ma10"] >= base_f["ma20"] * 0.99)
                & (base_f["v"] <= base_f["prior_peak_vol"] * 0.50)
                & (base_f["ret"].between(-3.5, 3.5))
            ].sort_values(["dna_is_demon", "amt"], ascending=[False, False])
            for r in dt_pool.head(3).itertuples():
                picks_today.append(("DRAGON_TURN", "欢乐海岸龙回头二波", r))
        if state in ("混沌/试错", "主升/扩散", "修复") and tactic_ok("TREND"):
            tr = base_f[
                (~base_f["zt"].astype(bool))
                & (base_f["amt"] >= 1.2e9)
                & (base_f["ac"] > base_f["ma10"])
                & (base_f["ma10"] > base_f["ma20"])
                & (base_f["bias5_est"] <= 7.5)
                & ((base_f["ac"] / base_f["ma10"] - 1.0).abs() <= 0.022)
                & (base_f["v"] <= base_f["vol5"] * 0.92)
            ].sort_values("amt", ascending=False)
            for r in tr.head(4).itertuples():
                picks_today.append(("TREND", "容量趋势缩量回踩", r))

        # T+1 09:25 auction verification filter (known before market open at 09:25, zero lookahead into T+1 intraday!)
        chosen, seen_c = [], set()
        for tk, tlabel, r in picks_today:
            if r.code in seen_c:
                continue
            o1, h1, l1, c1 = float(r.o1), float(r.h1), float(r.l1), float(r.c1)
            pc1 = float(r.pc1 if pd.notna(r.pc1) and r.pc1 > 0 else r.c)
            up1 = float(r.up_px1)
            mult = 2.0 if str(r.code).startswith(("30", "68")) else 1.0
            lo_w, hi_w = AUCTION_WINDOW[tk]
            open_gap_pct = (o1 / pc1 - 1.0) * 100.0
            instant_seal = (o1 >= up1 - 0.001) or (o1 >= up1 * 0.985 and l1 >= o1 - 0.001 and c1 >= up1 - 0.001)
            if instant_seal or open_gap_pct < lo_w * mult or open_gap_pct > min(hi_w * mult, 8.5 * mult):
                continue
            seen_c.add(r.code)
            chosen.append((tk, tlabel, r, open_gap_pct))
            if len(chosen) >= max_positions:
                break

        if not chosen:
            cur_dd = round((equity / peak_eq - 1.0) * 100.0, 2)
            curve.append({"date": str(d), "equity": round(equity, 2), "blind_open_equity": round(blind_equity, 2), "zero_friction_equity": round(zero_friction_equity, 2), "benchmark": bench_eq, "drawdown_pct": cur_dd, "state": state})
            continue

        slot_yuan = (equity * cap_ratio) / len(chosen)
        blind_slot = (blind_equity * POS_CAP_BY_STATE.get(state, 0.2)) / len(chosen)
        zf_slot = (zero_friction_equity * cap_ratio) / len(chosen)
        day_pnl = 0.0
        blind_day_pnl = 0.0
        zf_day_pnl = 0.0
        took_confirm_trade = False
        for tk, tlabel, r, open_gap_pct in chosen:
            o1, h1, l1, c1 = float(r.o1), float(r.h1), float(r.l1), float(r.c1)
            lot = 200 if str(r.code).startswith("68") else 100
            in_slip = (5.0 + (rush_slip_bp if open_gap_pct >= 3.0 else 0.0)) / 10000.0
            buy_px = min(h1, o1 * (1.0 + in_slip))

            # T+1 -> T+2 exit with T+1 hard stop / weak-open exit & limit-down lock deferral
            o2 = float(r.o2) if pd.notna(r.o2) and r.o2 > 0 else c1
            c2 = float(r.c2) if pd.notna(r.c2) and r.c2 > 0 else o2
            l2 = float(r.l2) if pd.notna(r.l2) and r.l2 > 0 else min(o2, c2)
            h2 = float(r.h2) if pd.notna(r.h2) and r.h2 > 0 else max(o2, c2)
            f2 = float(r.bfac2 / r.bfac1) if (pd.notna(r.bfac2) and pd.notna(r.bfac1) and r.bfac1 > 0) else 1.0
            dn2 = float(r.dn_px2) if pd.notna(r.dn_px2) else 0.0

            if h2 <= dn2 + 0.001 and pd.notna(r.o3) and r.o3 > 0:
                f3 = float(r.bfac3 / r.bfac1) if (pd.notna(r.bfac3) and pd.notna(r.bfac1) and r.bfac1 > 0) else f2
                raw_exit, exit_reason = float(r.o3) * f3, "T+2一字跌停顺延T+3出"
            elif c1 < buy_px * (1.0 - stop_loss_pct / 100.0):
                raw_exit, exit_reason = o2 * f2, "T+1收盘破止损·T+2开盘去弱"
            elif (o2 * f2 / c1 - 1.0) * 100.0 <= weak_open_pct:
                raw_exit = o2 * f2
                exit_reason = "T+2竞价转弱·早盘止盈落袋" if raw_exit >= buy_px * 1.003 else "T+2竞价低开不及预期·早盘去弱"
            elif (l2 * f2) <= buy_px * (1.0 - stop_loss_pct / 100.0):
                raw_exit, exit_reason = min(o2 * f2, buy_px * (1.0 - stop_loss_pct / 100.0)), "T+2盘中触发硬止损"
            else:
                raw_exit, exit_reason = c2 * f2, "T+2收盘正常兑现"

            sell_px = raw_exit * (1.0 - 0.0005)
            tax_r = 0.0005 if d >= date(2023, 8, 28) else 0.0010

            # Curve B: 09:30 blind open execution (no intraday follow-through filter, no drawdown brake)
            b_qty = int(blind_slot // (buy_px * lot)) * lot
            if b_qty >= lot:
                b_notional = b_qty * buy_px
                b_buy_fee = max(5.0, b_notional * 0.0003)
                b_proc = b_qty * sell_px
                b_sell_fee = max(5.0, b_proc * 0.0003) + b_proc * tax_r
                blind_day_pnl += b_proc - b_sell_fee - b_notional - b_buy_fee

            # Curve A: Simulated 09:45 follow-through confirmation (skip unilateral open=high waterfall dumps where h1 < o1*1.006)
            has_intraday_bid = h1 >= o1 * 1.006
            if not has_intraday_bid:
                continue
            qty = int(slot_yuan // (buy_px * lot)) * lot
            if qty < lot:
                continue
            took_confirm_trade = True
            notional = qty * buy_px
            buy_fee = max(5.0, notional * 0.0003)
            proceeds = qty * sell_px
            sell_fee = max(5.0, proceeds * 0.0003) + proceeds * tax_r
            pnl = proceeds - sell_fee - notional - buy_fee
            slip_cost = qty * ((buy_px - o1) + (raw_exit - sell_px))
            total_friction_yuan += buy_fee + sell_fee + max(0.0, slip_cost)

            zf_qty = int(zf_slot // (o1 * lot)) * lot
            if zf_qty >= lot:
                zf_day_pnl += zf_qty * (raw_exit - o1)

            ret_pct = pnl / (notional + buy_fee) * 100.0
            day_pnl += pnl
            total_trades += 1
            ym_key = str(d)[:7]
            ms_rec = monthly_stats.setdefault(ym_key, {"trades": 0, "wins": 0})
            ms_rec["trades"] += 1
            if pnl > 0:
                ms_rec["wins"] += 1
            if pnl > 0:
                wins += 1
                gross_win += pnl
            else:
                gross_loss += abs(pnl)
            recent_tactic_rets.setdefault(tk, []).append(ret_pct)
            tl = tactic_ledger.setdefault(tlabel, {"trades": 0, "wins": 0, "sum_ret": 0.0, "net_pnl": 0.0})
            tl["trades"] += 1
            if pnl > 0:
                tl["wins"] += 1
            tl["sum_ret"] += ret_pct
            tl["net_pnl"] += pnl
            suffix_notes = []
            if brake_mult < 1.0:
                suffix_notes.append("半仓刹车")
            if ecg_mult < 1.0:
                suffix_notes.append("心电控仓")
            trades.append({
                "signal_date": str(d),
                "code": r.code,
                "tactic": tlabel + (f"({'+'.join(suffix_notes)})" if suffix_notes else ""),
                "state": state,
                "buy_price": round(buy_px, 3),
                "sell_price": round(sell_px, 3),
                "shares": qty,
                "net_pnl": round(pnl, 2),
                "ret_pct": round(ret_pct, 2),
                "reason": exit_reason,
            })

        if took_confirm_trade:
            consec_loss_days = consec_loss_days + 1 if day_pnl < 0 else 0
        equity += day_pnl
        blind_equity += blind_day_pnl
        zero_friction_equity += zf_day_pnl
        peak_eq = max(peak_eq, equity)
        dd = (equity / peak_eq - 1.0) * 100.0
        max_dd = min(max_dd, dd)
        curve.append({"date": str(d), "equity": round(equity, 2), "blind_open_equity": round(blind_equity, 2), "zero_friction_equity": round(zero_friction_equity, 2), "benchmark": bench_eq, "drawdown_pct": round(dd, 2), "state": state})

    tot_ret = (equity / capital - 1.0) * 100.0
    blind_ret = (blind_equity / capital - 1.0) * 100.0
    zf_ret = (zero_friction_equity / capital - 1.0) * 100.0
    friction_erosion_pct = round(max(0.0, zf_ret - tot_ret), 2)

    monthly_matrix = []
    prev_m_eq = float(capital)
    by_month_eq: dict[str, float] = {}
    for pt in curve:
        by_month_eq[pt["date"][:7]] = float(pt["equity"])
    for ym, end_eq in by_month_eq.items():
        m_ret = round((end_eq / prev_m_eq - 1.0) * 100.0, 2) if prev_m_eq > 0 else 0.0
        prev_m_eq = end_eq
        ms_info = monthly_stats.get(ym) or {"trades": 0, "wins": 0}
        tr_n = ms_info["trades"]
        monthly_matrix.append({
            "month": ym,
            "return_pct": m_ret,
            "trades": tr_n,
            "win_rate_pct": round(ms_info["wins"] / tr_n * 100.0, 0) if tr_n else None,
        })
    bench_ret = ((curve[-1]["benchmark"] / capital - 1.0) * 100.0) if curve else 0.0
    n_days = max(1, len(curve))
    ann_ret = ((equity / capital) ** (250.0 / n_days) - 1.0) * 100.0 if equity > 0 else -100.0
    eq_series = pd.Series([c["equity"] for c in curve], dtype=float).pct_change().dropna()
    sharpe = float(eq_series.mean() / eq_series.std() * math.sqrt(250.0)) if (len(eq_series) > 5 and eq_series.std() > 0) else 0.0

    tactic_breakdown = [
        {
            "tactic": tk_name,
            "trades": info["trades"],
            "win_rate_pct": round(info["wins"] / info["trades"] * 100.0, 1) if info["trades"] else 0.0,
            "avg_ret_pct": round(info["sum_ret"] / info["trades"], 2) if info["trades"] else 0.0,
            "net_pnl_yuan": round(info["net_pnl"], 2),
        }
        for tk_name, info in sorted(tactic_ledger.items(), key=lambda kv: -kv[1]["net_pnl"])
    ]

    for t in trades[-30:]:
        t["name"] = _stock_name(t["code"])

    return {
        "span": f"{start_d} 至 {end_d}",
        "days": len(curve),
        "initial_capital": round(capital, 2),
        "final_equity": round(equity, 2),
        "blind_open_final_equity": round(blind_equity, 2),
        "zero_friction_final_equity": round(zero_friction_equity, 2),
        "total_return_pct": round(tot_ret, 2),
        "blind_open_return_pct": round(blind_ret, 2),
        "zero_friction_return_pct": round(zf_ret, 2),
        "friction_erosion_pct": friction_erosion_pct,
        "total_friction_yuan": round(total_friction_yuan, 2),
        "intraday_confirm_gain_pct": round(tot_ret - blind_ret, 2),
        "annualized_return_pct": round(ann_ret, 2),
        "benchmark_return_pct": round(bench_ret, 2),
        "alpha_pct": round(tot_ret - bench_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "total_trades": total_trades,
        "win_rate_pct": round(wins / total_trades * 100.0, 1) if total_trades else None,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
        "dna_filtered_count": dna_filtered_count,
        "kill_zone_blocked_days": kill_zone_blocked_days,
        "ecg_throttled_days": ecg_throttled_days,
        "note": (
            f"全闭环实测口径：主曲线（期末 {equity:,.0f}元 / {tot_ret:+.2f}%）已全量闭环启用「股性基因过滤（累计拦截惯性炸板渣男股 {dna_filtered_count} 股次）+ "
            f"断魂身位规避（{kill_zone_blocked_days} 日）+ 四相心电派发控仓（{ecg_throttled_days} 日）+ 量价倍量/BIAS5过滤 + 欢乐海岸龙回头二波 + "
            f"连亏2日半仓刹车 + 09:45承接确认」；对照09:30盲买曲线为 {blind_equity:,.0f}元（{blind_ret:+.2f}%），闭环风控增益 {tot_ret - blind_ret:+.2f}%。"
        ),
        "curve": curve,
        "monthly_matrix": monthly_matrix,
        "tactic_breakdown": tactic_breakdown,
        "recent_trades": list(reversed(trades[-25:])),
    }


# ---------------------------------------------------------------- 6. Fuzzy Stock Search & Single-Stock 5-Gate Short-Term Checkup


def _sanitize_json(obj):
    """Recursively convert numpy scalars and non-finite floats into pure JSON-safe Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return _sanitize_json(obj.item())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def search_tickers(query: str, limit: int = 12):
    """Fast local + HiThink fuzzy search by 6-digit A-share/ETF code, prefix, or Chinese name."""
    from stocklab.services import close_sentiment as cs
    from stocklab.services.close_plans import _name_index

    q = (query or "").strip()
    if not q:
        return []
    q_up = q.upper()
    q_clean = re.sub(r"\.(SH|SZ|BJ)$", "", q_up)
    local_idx = _name_index()

    # Boost stocks that are active in the latest sentiment pool / watchlist so leaders rank first!
    hot_today = set()
    try:
        latest_rec = cs.load(cutoff())
        if latest_rec:
            hot_today.update((latest_rec.get("pool") or {}).keys())
            for c in latest_rec.get("candidates") or []:
                if c.get("code"):
                    hot_today.add(c["code"])
    except Exception:  # noqa: BLE001
        pass

    scored = []
    for code, name in local_idx.items():
        c_str = str(code or "").strip()
        if not name or not re.fullmatch(r"\d{6}", c_str):
            continue
        # Only valid A-share & exchange-traded ETF prefixes (exclude 5-digit HK or B-share 900/200)
        if not c_str.startswith(("00", "30", "60", "68", "43", "83", "87", "92", "51", "56", "58", "15")):
            continue
        nm_up = name.upper()
        if c_str == q_clean or nm_up == q_up:
            rank = 0
        elif c_str.startswith(q_clean) and q_clean.isdigit():
            rank = 1
        elif nm_up.startswith(q_up):
            rank = 2
        elif q_up in nm_up or (q_clean.isdigit() and q_clean in c_str):
            rank = 3
        else:
            continue
        is_st = "ST" in nm_up
        in_hot = c_str in hot_today
        board_tag = (
            "ETF" if c_str.startswith(("51", "56", "58", "15"))
            else ("科创20cm" if c_str.startswith("68") else ("创业20cm" if c_str.startswith("30") else ("北证30cm" if c_str.startswith(("4", "8", "92")) else "主板10cm")))
        )
        scored.append((rank, 0 if in_hot else 1, int(is_st), c_str, name, board_tag))
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    out = [{"code": c, "name": nm, "board_tag": bt, "active_today": c in hot_today} for _, _, _, c, nm, bt in scored[:limit]]
    seen = {x["code"] for x in out}
    if not out:
        remote = optional(fetch, "meta/tickers/search", {"q": q, "asset_type": "a-share,fund-etf", "limit": limit}, 600) or {}
        for it in remote.get("item") or []:
            tk = str(it.get("ticker") or "").strip()
            nm = str(it.get("name") or "").strip()
            if re.fullmatch(r"\d{6}", tk) and nm and tk not in seen:
                seen.add(tk)
                bt = "ETF" if it.get("asset_type") == "fund-etf" else ("科创20cm" if tk.startswith("68") else ("创业20cm" if tk.startswith("30") else "主板10cm"))
                out.append({"code": tk, "name": nm, "board_tag": bt, "active_today": tk in hot_today})
                if len(out) >= limit:
                    break
    return out


def _score_dna_frame(code: str, df_one: pd.DataFrame):
    if df_one is None or len(df_one) < 15:
        return None
    band = 0.30 if str(code).startswith(("4", "8", "92")) else (0.20 if str(code).startswith(("30", "68")) else 0.10)
    sub = df_one[df_one["pc"].notna() & (df_one["pc"] > 0)].tail(250).copy()
    if sub.empty:
        return None
    up_px = (sub["pc"].astype(float) * (1.0 + band) + 1e-9).round(2)
    touched = sub["h"].astype(float) >= (up_px - 0.005)
    sealed = sub["c"].astype(float) >= (up_px - 0.005)

    touch_n = int(touched.sum())
    seal_n = int(sealed.sum())
    bomb_n = max(0, touch_n - seal_n)
    seal_rate = round(seal_n / touch_n * 100.0, 1) if touch_n > 0 else None

    max_streak, cur_streak = 0, 0
    for flag in sealed.tolist():
        cur_streak = cur_streak + 1 if flag else 0
        max_streak = max(max_streak, cur_streak)

    sealed_next = sub[sealed & sub["o1"].notna() & (sub["o1"] > 0) & sub["c1"].notna()]
    if not sealed_next.empty:
        next_opens = (sealed_next["o1"].astype(float) / sealed_next["c"].astype(float) - 1.0) * 100.0
        next_closes = (sealed_next["c1"].astype(float) / sealed_next["c"].astype(float) - 1.0) * 100.0
        avg_open = round(float(next_opens.mean()), 2)
        win_next = round(float((next_closes > 0).mean() * 100.0), 1)
        nuke_rate = round(float((next_opens <= -3.5).mean() * 100.0), 1)
    else:
        avg_open, win_next, nuke_rate = None, None, None

    score_delta = 0
    if touch_n <= 1:
        badge = "🌱 筹码干净新面孔"
        verdict = f"近一年仅触板 {touch_n} 次，无老庄反复骗炮历史包袱，按首板/新核逻辑评估"
    elif touch_n >= 3 and ((seal_rate is not None and seal_rate <= 52.0) or (avg_open is not None and avg_open <= -1.2)):
        badge = "🚨 惯性炸板骗炮体质(渣男股)"
        verdict = (
            f"近一年触板 {touch_n} 次炸板 {bomb_n} 次(封死率仅 {seal_rate}%)"
            + (f"，封板次日平均竞价 {avg_open:+.2f}%" if avg_open is not None else "")
            + " —— 历史股性极爱冲高回落闷人，打板严防老庄/量化骗炮！"
        )
        score_delta = -8
    elif seal_n >= 3 and (seal_rate or 0) >= 72.0 and (avg_open is not None and avg_open >= 2.0):
        badge = "🔥 顶级妖股溢价血统"
        verdict = (
            f"近一年封板 {seal_n}/{touch_n} 次(封成率 {seal_rate}%，最高 {max_streak} 连板)，"
            f"涨停次日平均高开溢价 {avg_open:+.2f}%(收红率 {win_next}%) —— 资金记忆极佳，游资敢锁仓接力！"
        )
        score_delta = 6
    else:
        badge = "✓ 活跃良性股性"
        verdict = (
            f"近一年封板 {seal_n}/{touch_n} 次(封成率 {seal_rate}%，最高 {max_streak} 板)"
            + (f"，封板次日平均竞价 {avg_open:+.2f}%" if avg_open is not None else "")
        )
        score_delta = 2

    return {
        "touch_count_1y": touch_n,
        "seal_count_1y": seal_n,
        "bomb_count_1y": bomb_n,
        "seal_success_pct": seal_rate,
        "max_streak_1y": max_streak,
        "avg_next_open_pct": avg_open,
        "next_win_rate_pct": win_next,
        "nuke_after_seal_pct": nuke_rate,
        "dna_badge": badge,
        "dna_verdict": verdict,
        "dna_score_delta": score_delta,
    }


def compute_stock_limit_up_dna_batch(codes, target_day: date, source=None):
    """Vectorized single-query DuckDB batch profiler for 1-year Limit-Up DNA across all candidate & playbook tickers."""
    src = source or close_market.DAILY
    if not codes or not src.exists():
        return {}
    ths_to_code = {}
    for raw_c in dict.fromkeys(codes):
        c6 = str(raw_c or "")[:6]
        if re.fullmatch(r"\d{6}", c6):
            try:
                ths_to_code[symbol(c6)] = c6
            except ValueError:
                continue
    if not ths_to_code:
        return {}
    try:
        import duckdb

        start_ms = int(datetime.combine(target_day - timedelta(days=380), dtime(), TZ).timestamp() * 1000)
        end_ms = int(datetime.combine(target_day, dtime(23, 59), TZ).timestamp() * 1000)
        in_clause = ",".join(f"'{t}'" for t in ths_to_code)
        con = duckdb.connect()
        try:
            df = con.execute(
                f"""
                SELECT thscode,
                       CAST(timezone('Asia/Shanghai', to_timestamp(date_ms / 1000.0)) AS DATE) AS d,
                       open_price AS o, high_price AS h, low_price AS l, close_price AS c,
                       lag(close_price) OVER (PARTITION BY thscode ORDER BY date_ms) AS pc,
                       lead(open_price) OVER (PARTITION BY thscode ORDER BY date_ms) AS o1,
                       lead(close_price) OVER (PARTITION BY thscode ORDER BY date_ms) AS c1
                FROM read_parquet('{src.as_posix()}')
                WHERE thscode IN ({in_clause}) AND date_ms BETWEEN {start_ms} AND {end_ms} AND close_price > 0
                ORDER BY thscode, date_ms
                """
            ).df()
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return {}
    if df is None or df.empty:
        return {}
    out = {}
    for ths, grp in df.groupby("thscode", sort=False):
        c6 = ths_to_code.get(str(ths))
        if c6:
            scored = _score_dna_frame(c6, grp)
            if scored:
                out[c6] = scored
    return out


def compute_stock_limit_up_dna(code: str, target_day: date):
    """Scan local 250-session daily bars to profile a stock's historical Limit-Up DNA (妖股溢价血统 vs 惯性炸板骗炮渣男股)."""
    c6 = str(code or "")[:6]
    return compute_stock_limit_up_dna_batch([c6], target_day).get(c6)


def stock_five_gate_checkup(code: str, day: date | None = None):
    """Comprehensive 5-Gate Short-Term Quant Checkup for any A-share ticker:
    Gate 1: Regime & Tactic Circuit-Breaker Fit
    Gate 2: Volume-Price Ladder & Technical Indicators (放量/缩量/锁仓/加速/BIAS5/MACD)
    Gate 3: Predatory Dragon-Tiger Seat Forensics
    Gate 4: Exchange Surveillance Window, Exact Tomorrow Safe Max Price & 60d Trapped Chips
    Gate 5: Quarterly Financial *ST Redlines, Free-Float Lockup & 45d Filing Overhang
    """
    from stocklab.services import close_plans as cp, close_sentiment as cs

    if not re.fullmatch(r"\d{6}", str(code or "")):
        raise ValueError("请输入有效的6位A股代码")
    target_day = day or cutoff()
    is_latest = target_day == cutoff()
    rec = cs.load(target_day) or cs.analyze(target_day, ai=False)

    # Pull 65-day daily bars from local Parquet dump (or REST fallback)
    hist_df = None
    if close_market.DAILY.exists():
        ths = symbol(code)
        df_all = close_market.stock_rows(target_day - timedelta(days=110), target_day)
        sub = df_all[df_all["thscode"] == ths].sort_values("d")
        if not sub.empty:
            hist_df = sub.copy()
    if hist_df is None or hist_df.empty:
        bars = cp._bars_for_holding(code, target_day)
        if not bars:
            raise ValueError(f"未找到 {code} 的收盘日线数据")
        bdf = pd.DataFrame(bars)
        bdf["d"] = pd.to_datetime(bdf["date"]).dt.date
        bdf["code"] = code
        bdf["o"] = bdf["open"].astype(float)
        bdf["h"] = bdf["high"].astype(float)
        bdf["l"] = bdf["low"].astype(float)
        bdf["c"] = bdf["close"].astype(float)
        bdf["ac"] = bdf["c"]
        bdf["bfac"] = 1.0
        bdf["v"] = bdf.get("volume", pd.Series(1.0, index=bdf.index)).astype(float)
        bdf["amt"] = bdf.get("amount", bdf["c"] * bdf["v"]).astype(float)
        bdf["ret"] = bdf["c"].pct_change().fillna(0.0) * 100.0
        bdf["zt"] = bdf["ret"] >= (cp._limit_pct(code) - 0.3)
        bdf["touched"] = bdf["h"] >= bdf["c"].shift(1) * (1.0 + (cp._limit_pct(code) - 0.3) / 100.0)
        bdf["board"] = bdf["zt"].astype(int)
        hist_df = bdf

    cur = hist_df.iloc[-1]
    name = cp._stock_name(code) or code
    is_st = "ST" in name.upper()
    pool_info = ((rec.get("pool") or {}).get(code)) or {}
    board_num = int(pool_info.get("board") or cur.get("board") or 0)
    yizi = bool(pool_info.get("yizi") or cur.get("yizi", False))
    ltime = str(pool_info.get("time") or "")
    seal = float(pool_info.get("seal") or 0.0)
    cur_c = float(cur["c"])
    cur_amt = float(cur.get("amt") or 0.0)
    cur_ret = round(float(cur.get("ret") or 0.0), 2)
    med60_amt = float(hist_df["amt"].tail(60).median() or 0.0) if "amt" in hist_df.columns else 0.0

    # Gate 5 & Float Turnover first so free_turnover_pct feeds Gate 2
    fin_map = batch_financials_and_mcap(
        [code],
        {code: cur_c},
        {code: cur_amt},
        {code: seal},
        median_amt_by_code={code: med60_amt},
        is_latest=True,
    )
    fin = fin_map.get(code) or {}
    overhangs = check_ongoing_overhang([code], target_day, is_latest=True).get(code) or []

    # Gate 2: Volume-Price & Technical Indicators
    vp = compute_volume_price_and_indicators(
        code,
        hist_df,
        board_num=board_num,
        yizi=yizi,
        limit_up_time=ltime,
        seal_money=seal,
        free_turnover_pct=fin.get("free_turnover_pct") or fin.get("turnover_pct"),
    ) or {}

    # Gate 3: Dragon-Tiger Forensics
    dt_map = cp._dragon_tiger_map(target_day)
    seat = inspect_stock_seats(
        code,
        target_day,
        dt_map.get(code),
        board_num=max(1, board_num),
        lhasa_override=cp._lhasa_count(code, target_day) if code in dt_map else 0,
        fetch_fn=fetch,
    )

    # Gate 4: Exchange Surveillance + Exact Safe Max Price + 60d Overhead Chips
    mon = (cp._monitor_map(target_day) if is_latest else {}).get(code)
    bench_s = fetch_benchmark_closes(target_day) if is_latest else {}
    abn = compute_stock_abnormal_and_chips(code, hist_df, bench_s) or {}

    # Gate 1: Regime, Mainline Gene & Circuit-Breaker Fit
    state = rec.get("state") or "未知"
    pb = rec.get("playbook") or {}
    themes = rec.get("themes") or []
    mainlines = [t["name"] for t in themes[:5] if t.get("name") and "高危一日游" not in str(t.get("verdict") or "")]
    genes = update_concept_gene_map()
    matched_theme = match_mainline_gene(code, mainlines, genes)
    in_mainline = matched_theme in mainlines
    cbs = [c["reason"] for c in (pb.get("circuit_breakers") or [])]

    hard_vetoes = []
    cautions = []
    if is_st:
        hard_vetoes.append("ST/*ST风险警示标的（本策略正向选股池一票否决）")
    if mon:
        if mon.get("type") in (1, 2) or "严重" in str(mon.get("label")):
            hard_vetoes.append(f"处于交易所官方{mon.get('label')}监控期({mon.get('window') or '现行黑屋'})")
        else:
            cautions.append(f"处于交易所{mon.get('label')}名单({mon.get('window') or '现行'})")
    if fin.get("fin_veto") and fin.get("fin_flag"):
        hard_vetoes.append(fin["fin_flag"])
    elif fin.get("fin_flag"):
        cautions.append(fin["fin_flag"])
    if fin.get("float_warn"):
        cautions.append(fin["float_warn"])
    for ov in overhangs:
        if "解禁" in ov:
            hard_vetoes.append(ov)
        else:
            cautions.append(ov)
    if seat["toxic_level"] == "severe":
        hard_vetoes.extend(seat["toxic_flags"][:2] or [seat["seat_tag"]])
    elif seat["toxic_level"] == "caution":
        cautions.extend(seat["toxic_flags"][:2])
    if abn.get("safe_max_pct") is not None and abn["safe_max_pct"] <= 0.0:
        hard_vetoes.append(abn.get("abnormal_tag") or "已触及严重异动红线")
    elif abn.get("safe_max_pct") is not None and abn["safe_max_pct"] < cp._limit_pct(code):
        cautions.append(abn.get("abnormal_tag") or "明日涨停将触发严重异动红线")
    if "🚨" in str(vp.get("vp_pattern") or ""):
        hard_vetoes.append(vp["vp_pattern"])
    elif "⚠" in str(vp.get("vp_pattern") or ""):
        cautions.append(vp["vp_pattern"])

    dna = compute_stock_limit_up_dna(code, target_day) or {}
    if "渣男股" in str(dna.get("dna_badge") or ""):
        cautions.append(dna["dna_badge"])

    score = 62
    score += 10 if in_mainline else -4
    score += int(vp.get("vp_score_delta") or 0)
    score += int(seat.get("seat_score_delta") or 0)
    score += int(abn.get("chip_score_delta") or 0)
    score += int(dna.get("dna_score_delta") or 0)
    if hard_vetoes:
        score = min(score, 25)
    elif cautions:
        score -= 6 * min(3, len(cautions))
    score = int(max(5, min(98, score)))

    if hard_vetoes:
        verdict = "🚨 命中硬雷 · 一票否决（0%仓位回避）"
        action = "；".join(hard_vetoes[:3]) + " —— 严禁盲目打板或左侧接飞刀。"
    elif score >= 74:
        verdict = "★ 五关全过 · 短线优等生（可按买点积极关注）"
        action = f"{vp.get('vp_next_rule') or ''}｜盘中务必结合 09:45 分时均线确认承接。"
    elif score >= 55:
        verdict = "⚖ 局部达标 · 仅限分歧低吸（禁无脑追高）"
        action = f"{vp.get('vp_next_rule') or ''}" + (f"｜留意：{'；'.join(cautions[:2])}" if cautions else "")
    else:
        verdict = "△ 性价比偏低 · 建议观望放弃"
        action = "；".join(cautions[:2]) or "非当前主线核心且量价/情绪共振不足，不建议浪费试错仓位。"

    gates = [
        {
            "gate": "第1关：情绪周期与主线适配",
            "status": "pass" if in_mainline and state not in ("冰点候选", "退潮") else ("warn" if in_mainline or state not in ("冰点候选", "退潮") else "fail"),
            "summary": f"当前周期【{state}】（总仓上限 {(pb.get('regime') or {}).get('total_pos_cap', '—')}）｜题材基因：{matched_theme or '独立支线'}{'（★当前真主线）' if in_mainline else ''}",
            "detail": f"近期熔断战法：{'；'.join(cbs) if cbs else '无触发熔断'}",
        },
        {
            "gate": "第2关：量价阶梯与技术指标",
            "status": "fail" if "🚨" in str(vp.get("vp_pattern") or "") else ("warn" if "⚠" in str(vp.get("vp_pattern") or "") else "pass"),
            "summary": f"{vp.get('vp_pattern', '—')}｜5日量比 {vp.get('vol_ratio_5d', '—')}x（较昨 {vp.get('prev_vol_mult', '—')}x）｜BIAS5 {vp.get('bias5_pct', 0):+.1f}%｜{vp.get('macd_state', '—')}｜RSI6={vp.get('rsi6', '—')}",
            "detail": f"明日量能要求：{vp.get('vp_next_rule', '—')}｜持仓纪律：{vp.get('lock_signal', '—')}",
        },
        {
            "gate": "第3关：龙虎榜恶劣席位鉴毒",
            "status": "fail" if seat["toxic_level"] == "severe" else ("warn" if seat["toxic_level"] == "caution" else "pass"),
            "summary": seat["seat_tag"],
            "detail": (
                f"买榜前五：{'、'.join(seat['buy_depts'][:3]) or '未披露'}｜卖榜前五：{'、'.join(seat['sell_depts'][:3]) or '未披露'}"
                if (seat["buy_depts"] or seat["sell_depts"])
                else "当日未登龙虎榜，无明牌恶庄/对倒席位记录"
            ),
        },
        {
            "gate": "第4关：控异动限高价与筹码阻力",
            "status": "fail" if (mon and "严重" in str(mon.get("label"))) or (abn.get("safe_max_pct") is not None and abn["safe_max_pct"] <= 0) else ("warn" if mon or (abn.get("safe_max_pct") is not None and abn["safe_max_pct"] < cp._limit_pct(code)) or (abn.get("overhead_chip_pct") or 0) >= 32 else "pass"),
            "summary": f"{abn.get('abnormal_tag', '异动余量正常')}｜10日偏离 {abn.get('dev10_pct', 0) or 0:+.1f}%｜明日安全限高 {abn.get('safe_max_price') or '无限制'}元({abn.get('safe_max_pct', 99):+.1f}%)",
            "detail": f"{abn.get('chip_tag', '—')}" + (f"｜交易所监控：{mon['label']}({mon.get('window')})" if mon else "｜不在交易所重点监控黑屋名单"),
        },
        {
            "gate": "第5关：财务准ST与减持解禁排雷",
            "status": "fail" if fin.get("fin_veto") or any("解禁" in o for o in overhangs) else ("warn" if fin.get("fin_flag") or fin.get("float_warn") or overhangs else "pass"),
            "summary": (
                f"真实自由流通 {fin.get('free_float_mcap_yi') or '—'}亿 / 总市值 {fin.get('mcap_yi') or '—'}亿｜实换 {fin.get('free_turnover_pct') or fin.get('turnover_pct') or '—'}%"
            ),
            "detail": "；".join(filter(None, [fin.get("fin_flag"), fin.get("float_warn"), *overhangs])) or "✓ 最新季报净资产/营收远离准ST红线，近45日无控股股东减持或限售解禁雷",
        },
    ]

    return _sanitize_json({
        "date": str(target_day),
        "code": code,
        "name": name,
        "close": round(cur_c, 3),
        "ret_pct": cur_ret,
        "amount_yi": round(cur_amt / 1e8, 2),
        "board_num": board_num,
        "theme": matched_theme,
        "in_mainline": in_mainline,
        "score": score,
        "verdict": verdict,
        "action": action,
        "hard_vetoes": hard_vetoes,
        "cautions": cautions,
        "volume_price": vp,
        "abnormal_chips": abn,
        "seat_forensics": seat,
        "financials": fin,
        "stock_dna": dna,
        "gates": gates,
    })


def build_master_council(record, ladder_diag=None):
    """Synthesize live data-driven tactical diagnostics from top A-share hot-money legends (trading-mastery framework)."""
    state = record.get("state") or "混沌/试错"
    scores = record.get("scores") or {}
    h = float((scores.get("heat") or {}).get("value") or 50)
    f = float((scores.get("feedback") or {}).get("value") or 50)
    lo = float((scores.get("loss") or {}).get("value") or 50)
    m = record.get("metrics") or {}
    zt = int(m.get("zt") or 0)
    dt = int(m.get("dt") or 0)
    brk = round(float(m.get("break_rate") or 0) * 100.0, 1)
    max_b = int(m.get("max_board") or 1)
    quad = record.get("quadrant") or {}
    idx_bad = quad.get("index") == "恶化"
    ld = ladder_diag or ((record.get("radar") or {}).get("ladder_diagnosis") or {})
    has_gap = bool(ld.get("has_gap_risk"))

    # Chaogu Yangjia 0-100 Emotion Thermometer (blending Heat + Feedback + inverse Loss)
    thermo = int(round(max(3.0, min(98.0, 0.35 * h + 0.40 * f + 0.25 * (100.0 - lo)))))
    if thermo <= 25:
        thermo_zone = "❄ 冰点极寒区（0-25° · 养家铁律：空仓是最高美德，等跌停锐减信号）"
    elif thermo <= 45:
        thermo_zone = "⚖ 低温试错区（26-45° · 中小周期谨慎，只做唯一破局先锋≤20%仓）"
    elif thermo <= 70:
        thermo_zone = "🔥 回暖发酵区（46-70° · 买在分歧转一致，围绕主线龙头与中军重点进攻）"
    elif thermo <= 86:
        thermo_zone = "🚀 主升沸腾区（71-86° · 龙头锁仓让利润奔跑，禁频繁换股丢主线筹码）"
    else:
        thermo_zone = "⚠ 过热高潮区（87-100° · 卖在一致高潮，兑现后排跟风防次日大分化）"

    # Medium-cycle x Short-cycle resonance check (fupan-1010_2 standardization)
    if idx_bad and state in ("混沌/试错", "退潮", "冰点候选") and max_b <= 4:
        dual_cycle = f"🚨 双周期共振预警：大盘中周期弱势(指数MA20下) × 短线{state}(最高仅{max_b}板/跌停{dt}家)，属最易回撤的『低迷混沌叠加期』，严格控仓≤20%！"
    elif not idx_bad and state in ("启动/确认", "主升/扩散", "修复"):
        dual_cycle = f"★ 双周期多头共振：指数站稳均线 × 短线{state}(涨停{zt}家)，具备孕育跨周主升空间龙土壤！"
    else:
        dual_cycle = f"⚖ 指数{quad.get('index', '震荡')} × 短线{state}：局部结构性行情，重主线核心轻边缘支线。"

    cards = [
        {
            "master": "炒股养家 · 情绪温度与分歧一致",
            "tag": f"温度 {thermo}°",
            "quote": "买在分歧，卖在一致；空仓是一种美德。",
            "verdict": (
                f"今日炸板率 {brk}%、跌停 {dt} 家（{thermo_zone}）。"
                + ("亏钱效应尚未出清，绝不追早盘缩量一致高开股，只看 09:45 经受分歧检验仍站稳均线的唯一真核心。" if thermo <= 45 else "情绪处于可操作窗口，优先在主线分歧回踩时拿先手，次日一致加速时享受溢价。")
            ),
        },
        {
            "master": "赵老哥 & Asking · 龙头辨识与三级止损",
            "tag": "二板定龙 · 10:00分界",
            "quote": "只做最先封板、封单最大的真龙头；凡是后排好买的，必有大阴线在后。",
            "verdict": (
                f"当前最高 {max_b} 板。选股严守『10:00前早封+万手封单+板块联动』三要素；跟风股次日必卖绝不格局。"
                "持仓执行三级铁律止损：L1 炸板≥3次次日走；L2 竞价低开≤-4%无条件砍；L3 板块龙头易主立即切换。"
            ),
        },
        {
            "master": "92科比 & 退学炒股 · 哑铃法则砍中位",
            "tag": "高低哑铃 · 禁中位杂毛",
            "quote": "要么做最高辨识度龙头，要么切低位新题材首板/1进2，中位跟风风险最大。",
            "verdict": (
                "当前连板存在断层/独苗压制，严禁接力 2~3 板非龙头中位跟风股！重点留意高标分歧日率先爆量换手的低位 1进2 卡位先锋。"
                if (has_gap or max_b <= 4)
                else "梯队完整，但仍须规避同板块第 3 只以后的中位跟风，把仓位集中在板块第 1 身位与大中军。"
            ),
        },
        {
            "master": "欢乐海岸 & 章盟主 · 龙回头与三门火炮",
            "tag": "缩量30% · 三大狙击点",
            "quote": "第一波3-7板后回调5-18%、缩量至峰量30%不破生命线，放量突破走二波。",
            "verdict": (
                "当前优先动用章盟主『加农炮（龙头首阴/老龙缩量回踩5-20日线）』与『迫击炮（弃旧高标切新主线早盘首板）』，紧盯二波潜伏池中缩量至峰量45%以内的主线老龙右侧放量信号。"
                if thermo <= 55
                else "主升阶段动用章盟主『高射炮（主线突破爆发）』与大容量中军趋势锁仓，回调不超 18% 且未放量破位前不轻易下车。"
            ),
        },
    ]

    sop_clock = [
        {"window": "09:15–09:25 竞价定调", "rule": "核对昨涨停溢价、跌停核按钮家数与 9:20 后撤单诱多；高标大面积核按钮则全天收缩防守"},
        {"window": "09:30–10:00 黄金龙头窗", "rule": "赵老哥/Asking 铁律：只打 10:00 前率先封死的主线前排首板与 1进2 倍量换手卡位板"},
        {"window": "10:00–13:30 分歧检验窗", "rule": "观察 09:45 分时均线(VWAP)承接，做百亿容量中军回踩均线低吸，不打午间跟风杂毛板"},
        {"window": "14:30–15:00 尾盘风控窗", "rule": "过滤 14:30 后尾盘缩量偷袭诱多板；仅在情绪分歧尾声低吸抗跌真龙头首阴拿次日先手"},
    ]

    return {
        "thermometer": thermo,
        "thermometer_zone": thermo_zone,
        "dual_cycle_note": dual_cycle,
        "cards": cards,
        "intraday_sop": sop_clock,
    }


def compute_short_term_battle_anatomy(day, prev_zt_map, today_sets, today_rows, themes, archives, stock_name_fn=None):
    """StockLab-native short-term structural forensics:
    1. Intraday 4-Phase Emotion ECG Vector (OHLC reconstruction on yesterday's limit-up cohort + live intraday pulses)
    2. Relay Tier Kill-Zone Anatomy (identifies which board height suffered nuclear buttons vs high tolerance)
    3. 5-Session Theme Capital Lifecycle & Divergence-Reflow Second-Wave Radar
    """
    prev_zt_map = {
        c: b
        for c, b in (prev_zt_map or {}).items()
        if "ST" not in str((stock_name_fn(c) if stock_name_fn else "") or "").upper()
    }
    today_sets = today_sets or {}
    zt_today = today_sets.get("zt") or {}
    zb_today = today_sets.get("zb") or set()
    dt_today = today_sets.get("dt") or set()
    moves = today_sets.get("moves") or {}

    row_map = {}
    if today_rows is not None and len(today_rows):
        for r in today_rows.itertuples():
            row_map[r.code] = r

    # 1. Yesterday's Limit-Up Cohort Intraday 4-Phase Battle Vector
    opens, highs, lows, closes, vigors = [], [], [], [], []
    for c in prev_zt_map:
        r = row_map.get(c)
        if r is not None and getattr(r, "pc", 0) and float(r.pc) > 0:
            pc = float(r.pc)
            o_p = (float(r.o) / pc - 1.0) * 100.0
            h_p = (float(r.h) / pc - 1.0) * 100.0
            l_p = (float(r.l) / pc - 1.0) * 100.0
            c_p = float(r.ret)
            span = max(0.05, float(r.h) - float(r.l))
            vigor = (float(r.c) - float(r.l)) / span * 100.0
            opens.append(o_p)
            highs.append(h_p)
            lows.append(l_p)
            closes.append(c_p)
            vigors.append(vigor)
        elif c in moves:
            closes.append(float(moves[c]))

    if opens:
        med_o = round(float(np.median(opens)), 2)
        med_h = round(float(np.median(highs)), 2)
        med_l = round(float(np.median(lows)), 2)
        med_c = round(float(np.median(closes)), 2)
        med_v = round(float(np.median(vigors)), 1)
        if med_o >= 0.6 and med_c <= -1.0 and med_v <= 30.0:
            ecg_pattern = "📉 竞价诱多 · 全天单边派发杀"
            ecg_implication = f"昨涨停竞价高开 {med_o:+.2f}% 后一路杀至收盘 {med_c:+.2f}%（日内承接回升力仅 {med_v:.0f}%）：日内追高盘全线被闷，明日早盘惯性下杀/补跌风险极高，严禁竞价抢跑抄底！"
        elif med_l <= -3.2 and med_v >= 55.0 and med_c >= med_o + 0.6:
            ecg_pattern = "📈 早盘恐慌释放 · 深V反核回暖"
            ecg_implication = f"昨涨停盘中一度深杀至 {med_l:+.2f}%，但承接资金进场拉回至 {med_c:+.2f}%（日内反核修复力达 {med_v:.0f}%）：空头核按钮已在盘中宣泄，明日早盘易迎弱转强共振！"
        elif med_o >= 1.2 and med_c >= 1.2 and med_v >= 60.0:
            ecg_pattern = "🔥 全天高举高打 · 强一致锁仓"
            ecg_implication = f"昨涨停开盘 {med_o:+.2f}% → 收盘 {med_c:+.2f}%（承接力 {med_v:.0f}%），接力赚钱效应极强，谨防次日缩量加速后的一致转分歧。"
        else:
            ecg_pattern = "🌪 日内宽幅巨震 · 淘汰赛大换手"
            ecg_implication = f"昨涨停日内冲高 {med_h:+.2f}% / 回踩 {med_l:+.2f}% → 收于 {med_c:+.2f}%（承接回升力 {med_v:.0f}%），资金围绕核心剧烈换手去弱留强。"
    else:
        med_o = med_h = med_l = med_c = med_v = None
        ecg_pattern = "日内四相待收盘日K合成"
        ecg_implication = "待全市场日K同步后生成四相承接心电向量。"

    live_pts = []
    ecg_file = CACHE / "emotion_ecg" / f"{day.isoformat()}.jsonl"
    if ecg_file.exists():
        try:
            for ln in ecg_file.read_text().splitlines()[-30:]:
                if ln.strip():
                    live_pts.append(json.loads(ln))
        except (OSError, ValueError):
            live_pts = []

    intraday_ecg = {
        "anchor_open_pct": med_o,
        "bull_peak_pct": med_h,
        "bear_trough_pct": med_l,
        "final_close_pct": med_c,
        "rebound_vigor_pct": med_v,
        "pattern": ecg_pattern,
        "implication": ecg_implication,
        "live_checkpoints": live_pts[-12:],
    }

    # 2. Relay Tier Kill-Zone Anatomy
    tier_defs = (
        ("1_to_2", "昨首板 → 今1进2海选", lambda b: b == 1),
        ("2_to_3", "昨2板 → 今2进3定龙", lambda b: b == 2),
        ("3_to_4", "昨3板 → 今3进4渡劫", lambda b: b == 3),
        ("high_relay", "昨4板+ → 今空间高标", lambda b: b >= 4),
    )
    tier_kill_zones = []
    worst_tier = None
    for tkey, tlabel, pred in tier_defs:
        cohort = [c for c, b in prev_zt_map.items() if pred(int(b or 1))]
        if not cohort:
            continue
        n_c = len(cohort)
        sealed_c = [c for c in cohort if c in zt_today]
        bombed_c = [c for c in cohort if (c not in zt_today) and (c in zb_today or (row_map.get(c) is not None and bool(getattr(row_map[c], "touched", False))))]
        rets_c = []
        nuked_c = []
        fallen_samples = []
        for c in cohort:
            r_c = float(row_map[c].ret) if c in row_map else (float(moves[c]) if c in moves else None)
            if r_c is not None:
                rets_c.append(r_c)
                if c in dt_today or r_c <= -6.5:
                    nuked_c.append(c)
                if c not in zt_today:
                    nm = stock_name_fn(c) if stock_name_fn else c
                    fallen_samples.append((r_c, f"{c} {nm or ''}({r_c:+.1f}%)"))
        fallen_samples.sort(key=lambda x: x[0])
        promo_pct = round(len(sealed_c) / n_c * 100.0, 1)
        nuke_pct = round(len(nuked_c) / n_c * 100.0, 1)
        avg_ret = round(float(np.mean(rets_c)), 2) if rets_c else None
        red_pct = round(sum(1 for x in rets_c if x > 0) / len(rets_c) * 100.0, 1) if rets_c else None

        if (nuke_pct >= 34.0 and promo_pct < 35.0) or (avg_ret is not None and avg_ret <= -3.8):
            zone_tag = "🗡 接力断魂重灾区"
            if worst_tier is None or (avg_ret or 0) < (worst_tier[1] or 0):
                worst_tier = (tlabel, avg_ret, nuke_pct)
        elif (red_pct is not None and red_pct >= 55.0) or (avg_ret is not None and avg_ret >= 1.5):
            zone_tag = "🛡 高容错溢价层"
        else:
            zone_tag = "⚡ 残酷分歧淘汰层"

        tier_kill_zones.append({
            "key": tkey,
            "tier": tlabel,
            "prev_count": n_c,
            "sealed_count": len(sealed_c),
            "bombed_count": len(bombed_c),
            "nuked_count": len(nuked_c),
            "promo_pct": promo_pct,
            "nuke_pct": nuke_pct,
            "red_survival_pct": red_pct,
            "avg_close_pct": avg_ret,
            "zone_tag": zone_tag,
            "worst_fallen": [s for _, s in fallen_samples[:3]],
        })

    if worst_tier:
        kz_headline = f"🗡 今日死神镰刀砍在【{worst_tier[0]}】（平均收盘 {worst_tier[1]:+.2f}%，核按钮大面率 {worst_tier[2]:.0f}%）—— 明日严禁硬顶该断魂身位跟风股！"
    else:
        kz_headline = "🛡 今日各连板身位未出现系统性集中核按钮屠杀，断板股整体具备承接容错度。"

    # 3. 5-Session Theme Capital Lifecycle & Divergence-Reflow Second-Wave Radar
    arch_days = sorted(d for d in (archives or {}) if d < day)[-4:]
    wave_dates = [str(d)[5:] for d in arch_days] + [str(day)[5:]]
    theme_waves = []
    for t in (themes or [])[:8]:
        tname = t.get("name")
        if not tname:
            continue
        counts = []
        for d_prev in arch_days:
            prev_ths = (archives.get(d_prev) or {}).get("themes") or []
            hit_cnt = 0
            for pt in prev_ths:
                pn = str(pt.get("name") or "")
                if pn == tname or (len(pn) >= 3 and len(tname) >= 3 and (pn[:3] in tname or tname[:3] in pn)):
                    hit_cnt = max(hit_cnt, int(pt.get("count") or 0))
            counts.append(hit_cnt)
        c0 = int(t.get("count") or 0)
        counts.append(c0)

        prior4 = counts[:-1]
        d_minus_1 = prior4[-1] if prior4 else 0
        earlier_peak = max(prior4[:-1]) if len(prior4) >= 2 else 0

        if earlier_peak >= 3 and d_minus_1 <= max(1, int(earlier_peak * 0.5)) and c0 >= d_minus_1 + 1 and c0 >= 2:
            phase = "♻ 分歧洗盘→资金回流(二波黄金点)"
        elif len(counts) >= 3 and counts[-3] < counts[-2] <= c0 and c0 >= 4:
            phase = "🚀 连阳扩容主升浪"
        elif max(prior4 or [0]) <= 1 and c0 >= 2:
            phase = "🌱 首日新核点火试盘"
        elif max(prior4 or [0]) >= 5 and c0 <= int(max(prior4) * 0.45):
            phase = "🥀 峰值退潮余温(禁追后排)"
        else:
            phase = "⚖ 主线存量抱团延续"

        theme_waves.append({
            "theme": tname,
            "max_board": t.get("max_board"),
            "dates": wave_dates,
            "counts": counts,
            "phase": phase,
        })

    return {
        "intraday_ecg": intraday_ecg,
        "kill_zone_headline": kz_headline,
        "tier_kill_zones": tier_kill_zones,
        "theme_waves": theme_waves,
    }
