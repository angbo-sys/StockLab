#!/usr/bin/env python3
"""Post-close short-term quant workflow & structured CLI for Agents and scheduled jobs.

Commands:
  sync [--full] [--factors]
  live [--refresh] [--watch SECONDS] [--iterations N] [--json]
  today [--date YYYY-MM-DD] [--refresh] [--no-ai] [--json]
  picks [--date YYYY-MM-DD] [--json]
  styles [--date YYYY-MM-DD] [--json]
  night-veto [--date YYYY-MM-DD] [--no-refresh] [--json]
  overnight [--date YYYY-MM-DD] [--refresh] [--json]
  auction [--date YYYY-MM-DD] [--refresh] [--json]
  opening [--date YYYY-MM-DD] [--refresh] [--json]
  ledger [--json]
  account-backtest [--days 250] [--capital 100000] [--max-positions 2] [--json]
  journal [--add-code 002439 --pnl-pct -3.5 [--pnl-yuan -350] [--name NAME]] [--import-file PATH] [--clear] [--json]
  alerts [--limit 15] [--json]
  checkup --code 002439 [--date YYYY-MM-DD] [--json]
  search --query 启明 [--limit 12]
  tags [--date YYYY-MM-DD]
  apply-themes --clusters JSON [--date YYYY-MM-DD] [--actor NAME]
  align-themes [--ai]
  holdings --positions JSON [--state STATE] [--json]
  replay --code 300033 [--additional ...] [--strategy all] [--rush-slip 15] [--stop-loss 4.5] [--trail 8] [--weak-open -2] [--json]
  backfill [--days 20] [--ai]
  eval [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _compact_record(record: dict) -> dict:
    """Keep Agent context lean by omitting 60-day chart series and raw pool map."""
    return {k: v for k, v in record.items() if k not in ("series", "pool")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sync = sub.add_parser("sync", help="download and merge the HiThink daily-K / adjustment-factors dump")
    sync.add_argument("--full", action="store_true", help="download the 10-year file")
    sync.add_argument("--factors", action="store_true", help="download full corporate-action adjustment factors only")

    today = sub.add_parser("today", help="analyze one closed session and archive it")
    today.add_argument("--date", type=date.fromisoformat)
    today.add_argument("--refresh", action="store_true")
    today.add_argument("--no-ai", action="store_true", help="disable external LLM theme clustering")
    today.add_argument("--json", action="store_true", help="emit compact JSON for Agent consumption")

    auc = sub.add_parser("auction", help="verify T+1 9:25 call auction against a closed-day plan")
    auc.add_argument("--date", type=date.fromisoformat, help="plan date (defaults to previous session)")
    auc.add_argument("--refresh", action="store_true")
    auc.add_argument("--json", action="store_true")

    opn = sub.add_parser("opening", help="verify T+1 09:45 VWAP follow-through & bull-trap falsification")
    opn.add_argument("--date", type=date.fromisoformat, help="plan date (defaults to previous session)")
    opn.add_argument("--refresh", action="store_true")
    opn.add_argument("--json", action="store_true")

    nv = sub.add_parser("night-veto", help="00:00 midnight scan of post-close bad-news announcements on frozen candidates")
    nv.add_argument("--date", type=date.fromisoformat, help="plan date (defaults to latest closed session)")
    nv.add_argument("--no-refresh", action="store_true")
    nv.add_argument("--json", action="store_true")

    ov = sub.add_parser("overnight", help="fetch M1 overnight global indices & USD/CNH macro risk alert")
    ov.add_argument("--date", type=date.fromisoformat)
    ov.add_argument("--refresh", action="store_true")
    ov.add_argument("--json", action="store_true")

    lg = sub.add_parser("ledger", help="aggregate multi-day archive funnel performance ledger")
    lg.add_argument("--json", action="store_true")

    abt = sub.add_parser("account-backtest", help="run 100k RMB full-market rolling compounding short-term account backtest")
    abt.add_argument("--days", type=int, default=250)
    abt.add_argument("--capital", type=float, default=100000.0)
    abt.add_argument("--max-positions", type=int, default=2)
    abt.add_argument("--json", action="store_true")

    jn = sub.add_parser("journal", help="inspect or record real trade outcomes for consecutive-loss drawdown auto-brake")
    jn.add_argument("--add-code", default=None)
    jn.add_argument("--name", default="")
    jn.add_argument("--pnl-pct", type=float, default=0.0)
    jn.add_argument("--pnl-yuan", type=float, default=0.0)
    jn.add_argument("--import-file", type=Path, default=None, help="import local broker delivery-order text/CSV file")
    jn.add_argument("--clear", action="store_true")
    jn.add_argument("--json", action="store_true")

    al = sub.add_parser("alerts", help="list recent active risk/signal push alerts")
    al.add_argument("--limit", type=int, default=15)
    al.add_argument("--json", action="store_true")

    chk = sub.add_parser("checkup", help="run 5-gate short-term quant + volume-price & seat forensic checkup on one stock")
    chk.add_argument("--code", required=True)
    chk.add_argument("--date", type=date.fromisoformat)
    chk.add_argument("--json", action="store_true")

    srch = sub.add_parser("search", help="fuzzy search A-share/ETF tickers by Chinese name or code prefix")
    srch.add_argument("--query", required=True)
    srch.add_argument("--limit", type=int, default=12)

    pk = sub.add_parser("picks", help="generate plain-Chinese next-day stock selection, board-hitting & low-suck playbook")
    pk.add_argument("--date", type=date.fromisoformat)
    pk.add_argument("--json", action="store_true")

    lv = sub.add_parser("live", help="real-time intraday emotion pulse, hourly skyrockets, hot topics, flashes & watchlist signals")
    lv.add_argument("--refresh", action="store_true")
    lv.add_argument("--watch", type=int, default=0, help="continuously poll every N seconds (>=10)")
    lv.add_argument("--iterations", type=int, default=0, help="max watch loops (0 = unlimited)")
    lv.add_argument("--json", action="store_true")

    st = sub.add_parser("styles", help="probe the last 10 sessions for prevailing A-share short-term tactics & fan-rotation risk")
    st.add_argument("--date", type=date.fromisoformat)
    st.add_argument("--json", action="store_true")

    align = sub.add_parser("align-themes", help="unify theme grouping & persistence across all local archives")
    align.add_argument("--ai", action="store_true")

    tags = sub.add_parser("tags", help="export raw limit-up tags and stocks from archive for Agent clustering")
    tags.add_argument("--date", type=date.fromisoformat)

    apply_t = sub.add_parser("apply-themes", help="write Agent/LLM theme clusters back into the archive")
    apply_t.add_argument("--date", type=date.fromisoformat)
    apply_t.add_argument("--clusters", required=True, help='JSON list: [{"theme":"...","tags":[...],"logic":"..."}]')
    apply_t.add_argument("--actor", default="agent")

    hold = sub.add_parser("holdings", help="diagnose T+1 sellability, breakeven, stops, and expectation status")
    hold.add_argument("--positions", required=True, help='JSON list: [{"code":"300033","buy_date":"YYYY-MM-DD","buy_price":15.2,"shares":1000,"pattern":"P1"}]')
    hold.add_argument("--state", default=None, help="override current market sentiment state")
    hold.add_argument("--json", action="store_true")

    rep = sub.add_parser("replay", help="run realistic T+1 strategy replay on one stock or equal-weight basket")
    rep.add_argument("--code", required=True)
    rep.add_argument("--additional", default="")
    rep.add_argument("--strategy", default="all")
    rep.add_argument("--capital", type=float, default=100000.0)
    rep.add_argument("--fee-bp", type=float, default=3.0)
    rep.add_argument("--slip-bp", type=float, default=5.0)
    rep.add_argument("--rush-slip", type=float, default=15.0)
    rep.add_argument("--tax-bp", type=float, default=5.0)
    rep.add_argument("--stop-loss", type=float, default=None)
    rep.add_argument("--trail", type=float, default=None)
    rep.add_argument("--weak-open", type=float, default=None)
    rep.add_argument("--json", action="store_true")

    back = sub.add_parser("backfill", help="archive past sessions oldest-first")
    back.add_argument("--days", type=int, default=20)
    back.add_argument("--ai", action="store_true")

    ev = sub.add_parser("eval", help="10-year event study with realistic slippage & adverse selection")
    ev.add_argument("--out", type=Path, default=ROOT / "data" / "close_cache" / "sentiment" / "eval.md")
    args = parser.parse_args()

    from stocklab.services import close_market, close_plans, close_sentiment

    if args.command == "sync":
        out = close_market.sync_factors() if args.factors else close_market.sync(full=args.full)
        print(json.dumps(out, ensure_ascii=False))
    elif args.command == "today":
        record = close_sentiment.analyze(args.date, refresh=args.refresh, ai=not args.no_ai)
        if args.json:
            print(json.dumps(_compact_record(record), ensure_ascii=False, indent=2))
        else:
            print(close_sentiment.text(record))
            tm = record.get("theme_meta") or {}
            print(
                f"candidates={len(record['candidates'])} nodes={len(record['nodes'])} "
                f"themes={tm.get('mode','rule')} source={record['source']}"
            )
    elif args.command == "auction":
        res = close_sentiment.verify_auction(args.date, refresh=args.refresh)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            ov_info = res.get("overnight") or {}
            if ov_info.get("headline"):
                print(f"外盘风向：{ov_info['headline']}")
            print(f"竞价核对：{res['plan_date']} -> {res['auction_date']}（{res['mode_label']}）"
                  f" 昨涨停竞价中位={res['prev_zt_median_pct']}%")
            for r in res["items"]:
                print(f"  {r['code']} {r.get('name') or ''} [{r['pattern']}] "
                      f"竞价={r.get('auction_pct')}% 判定={r['verdict']} | {r['action']}")
            if res.get("market_discoveries"):
                print("[🌟 9:25 全市场突发竞价新发酵异动池（昨晚池外）]")
                for d in res["market_discoveries"]:
                    print(f"  {d['code']} {d['name']} ({d['time']} {d['warn_name']}) 竞价={d['bid_pct']:+.2f}% 金额={d.get('bid_amount_wan')}万 [{d['block']}] | {d['tip']}")
    elif args.command == "night-veto":
        res = close_sentiment.verify_night_veto(args.date, refresh=not args.no_refresh)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"晚间公告排雷：{res['plan_date']} 窗口={res['window']} 扫描={res['scanned_codes']}只 命中否决={res['vetoed_count']}只")
            for h in res.get("hits") or []:
                print(f"  [否决] {h['code']} {h.get('name') or ''} 命中「{h['keyword']}」 {h['published_at']} | {h['title']}")
    elif args.command == "overnight":
        res = close_plans.overnight_macro(args.date, refresh=args.refresh)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"{res['trade_date']} [{res['level']}] {res['headline']}\n建议：{res['advice']}")
            for it in res.get("items") or []:
                print(f"  {it['name']}: {it['value']} ({it['change_pct']:+.2f}%)")
    elif args.command == "ledger":
        res = close_sentiment.funnel_ledger()
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"精选漏斗跨日账本：已完结 {res['completed_days']} 日（{res['span']}），总样本 {res.get('total_signals', 0)} 笔")
            for t in res.get("takeaways") or []:
                print(" - " + t)
            for title, key in (("门控与排雷对比", "gate_comparison"), ("竞价与09:45承接对比", "intraday_comparison"), ("龙虎榜席位对比", "seat_comparison")):
                print(f"[{title}]")
                for r in res.get(key) or []:
                    print(f"  {r['group']}: 信号={r['signals']} 成交={r['filled']} 净均值={r['net_mean_pct']}% 中位={r['net_median_pct']}% 大面率={r['big_loss_rate_pct']}%")
    elif args.command == "account-backtest":
        from stocklab.services import close_forensics

        res = close_forensics.account_rolling_backtest(
            days=args.days,
            capital=args.capital,
            max_positions=args.max_positions,
        )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"【全市场短线选股系统 · 账户级滚动复利回测】区间={res['span']} ({res['days']}个交易日)")
            print(
                f"盘中承接+连亏刹车净值：{res['initial_capital']:.0f}元 -> {res['final_equity']:.2f}元 ({res['total_return_pct']:+.2f}%, 年化={res['annualized_return_pct']:+.2f}%) | "
                f"对照09:30盲买开盘={res.get('blind_open_final_equity')}元 ({res.get('blind_open_return_pct'):+.2f}%, 确认保护增益={res.get('intraday_confirm_gain_pct'):+.2f}%)"
            )
            print(
                f"同期沪深300={res['benchmark_return_pct']:+.2f}% (超额Alpha={res['alpha_pct']:+.2f}%) | "
                f"最大回撤={res['max_drawdown_pct']:.2f}% | 夏普比率={res['sharpe']} | "
                f"总成交={res['total_trades']}笔 | 胜率={res['win_rate_pct']}% | 盈亏比={res['profit_factor']} | "
                f"摩擦损耗=-{res.get('friction_erosion_pct', 0)}% ({res.get('total_friction_yuan', 0)}元)"
            )
            if res.get("tactic_breakdown"):
                print("各战法净贡献：" + " | ".join(f"{tb['tactic']}({tb['trades']}笔·胜{tb['win_rate_pct']}%·{tb['net_pnl_yuan']:+.0f}元)" for tb in res["tactic_breakdown"]))
            for t in (res.get("recent_trades") or [])[:10]:
                print(
                    f"  {t['signal_date']} {t['code']} {t.get('name') or ''} [{t['tactic']}·{t['state']}] "
                    f"买={t['buy_price']} 卖={t['sell_price']} ({t['shares']}股) 净利={t['net_pnl']:+.2f}元 ({t['ret_pct']:+.2f}%) | {t['reason']}"
                )
    elif args.command == "journal":
        from stocklab.services import close_notify

        if args.clear:
            res = close_notify.clear_journal()
        elif args.import_file:
            res = close_notify.import_broker_records(args.import_file.read_text(encoding="utf-8", errors="ignore"))
        elif args.add_code:
            res = close_notify.record_journal_trade(args.add_code, name=args.name, pnl_pct=args.pnl_pct, pnl_yuan=args.pnl_yuan)
        else:
            res = close_notify.evaluate_account_brake()
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"{res['headline']} (仓位系数={res['pos_scale']}x | 连亏={res['consecutive_losses']}笔 | 阶段回撤={res['recent_drawdown_pct']:+.2f}%)\n  {res['advice']}")
            for dm_line in ((res.get("demon_diagnosis") or {}).get("demon_alerts") or []):
                print(f"  {dm_line}")
    elif args.command == "alerts":
        from stocklab.services import close_notify

        items = close_notify.load_alerts(limit=args.limit)
        if args.json:
            print(json.dumps({"items": items}, ensure_ascii=False, indent=2))
        else:
            for a in items:
                print(f"[{a['time']} · {a['level']}] {a['title']} — {a['body']}")
    elif args.command == "checkup":
        from stocklab.services import close_forensics

        res = close_forensics.stock_five_gate_checkup(args.code, day=args.date)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"【单股五关短线体检】{res['code']} {res['name']} ({res['date']}) 收={res['close']} ({res['ret_pct']:+.2f}%) 额={res['amount_yi']}亿")
            print(f"综合评分={res['score']}/100 -> {res['verdict']}\n执行指引：{res['action']}")
            dna = res.get("stock_dna") or {}
            if dna.get("dna_badge"):
                print(f"股性基因：{dna['dna_badge']} — {dna.get('dna_verdict')}")
            for g in res.get("gates") or []:
                icon = "✓" if g["status"] == "pass" else ("⚠" if g["status"] == "warn" else "✗")
                print(f"  [{icon}] {g['gate']}: {g['summary']}\n      {g['detail']}")
    elif args.command == "search":
        from stocklab.services import close_forensics

        print(json.dumps({"items": close_forensics.search_tickers(args.query, limit=args.limit)}, ensure_ascii=False, indent=2))
    elif args.command == "picks":
        rec = close_sentiment.analyze(args.date)
        pb = rec.get("playbook") or {}
        mm = rec.get("market_meta") or {}
        rd = rec.get("radar") or {}
        if args.json:
            print(json.dumps({
                "date": rec["date"],
                "state": rec["state"],
                "adaptive_calibration": rec.get("adaptive_calibration"),
                "market_meta": mm,
                "themes": (rec.get("themes") or [])[:8],
                "limit_up_ladder": rd.get("limit_up_ladder"),
                "futures_macro": rd.get("futures_macro"),
                "hot_stocks": (rd.get("hot_stocks") or [])[:12],
                "ipo_calendar": rd.get("ipo_calendar"),
                "battle_anatomy": rec.get("battle_anatomy"),
                "night_veto_review": rec.get("night_veto_review"),
                "playbook": pb,
            }, ensure_ascii=False, indent=2))
        else:
            rg = pb.get("regime") or {}
            ba = rec.get("battle_anatomy") or {}
            print(f"【明日选股与打板作战方案】基准收盘日={rec['date']} | 情绪周期={rec['state']}")
            print(f"总定调：{rg.get('headline')} | 建议总仓位={rg.get('total_pos_cap')}")
            if (ba.get("intraday_ecg") or {}).get("pattern"):
                print(f"日内四相心电：{ba['intraday_ecg']['pattern']} — {ba['intraday_ecg'].get('implication')}")
            if ba.get("kill_zone_headline"):
                print(f"接力断魂解剖：{ba['kill_zone_headline']}")
            for clr in rg.get("closed_loop_rules") or []:
                print(f"闭环调节：{clr}")
            if rg.get("adaptive_note"):
                print(f"周期校准：{rg['adaptive_note']}")
            if rg.get("futures_expectation"):
                print(f"期指风向：{rg['futures_expectation']}")
            if mm.get("headline"):
                print(f"流行战法探针：{mm['headline']} | 电风扇指数={mm.get('fan_index')} ({mm.get('ecosystem')})")
            print(f"主打战法：{rg.get('main_tactics')}")
            print(f"红线禁忌：{rg.get('forbidden')}")
            ab = pb.get("account_brake") or {}
            if ab.get("headline"):
                print(f"账户风控刹车：{ab['headline']}")
            if pb.get("circuit_breakers"):
                print("⚡ 战法失效自动熔断：" + "；".join(c["reason"] for c in pb["circuit_breakers"]))
            if rd.get("limit_up_ladder"):
                lad_str = " | ".join(
                    f"{t['tier']}: " + "、".join(f"{s['code']} {s['name']}" for s in t["stocks"])
                    for t in rd["limit_up_ladder"]
                )
                print(f"官方连板天梯：{lad_str}")
            print("\n[〇、主流题材高潮、一日游与官方板块指数共振鉴定]")
            for t in (rec.get("themes") or [])[:5]:
                sec_txt = f" | {(t.get('sector_index') or {}).get('tag')}" if t.get("sector_index") else ""
                print(f"  • {t['name']} ({t['count']}家涨停/最高{t['max_board']}板) -> {t.get('verdict')} [一日游风险={t.get('oneday_risk')}]{sec_txt} | {t.get('next_day_script')}")
            print("\n[一、明日打板 / 连板晋级精选池]")
            for x in pb.get("daban_pool") or []:
                cap_txt = f" | 控异动安全限高={x['safe_max_price']}元({x['safe_max_pct']:+.1f}%)" if (x.get("safe_max_price") and (x.get("safe_max_pct") or 99) < 25) else ""
                print(f"  {x['code']} {x.get('name') or ''} ({x['theme']} · {x['role']}) 评分={x['score']} | {x['seal_desc']} | 席位={x['seat_tag']}{cap_txt}")
                print(f"    竞价门槛：{x['auction_must']}")
                print(f"    打板买点：{x['hit_trigger']}")
                print(f"    仓位建议：{x['pos_advice']}")
            print("\n[二、主动断板反包 / 涨停双响炮 & 5日线绕异动抱团池]")
            for x in pb.get("rebound_wrap_pool") or []:
                print(f"  {x['code']} {x.get('name') or ''} [{x['tactic']}] {x['background']}")
                print(f"    反包/抱团买点：{x['buy_trigger']} | 止损={x['stop_rule']} | 仓位={x['pos_advice']}")
            print("\n[三、10cm定锚 -> 20cm/30cm 创业科创高弹性套利池]")
            for x in pb.get("elastic_20cm_pool") or []:
                print(f"  {x['code']} {x.get('name') or ''} [{x['style']}] {x['logic']}")
                print(f"    套利买点：{x['buy_trigger']} | 止损={x['stop_rule']} | 仓位={x['pos_advice']}")
            print("\n[四、大容量趋势中军 & 缩量回踩低吸半路池]")
            for x in pb.get("low_suck_pool") or []:
                print(f"  {x['code']} {x.get('name') or ''} [{x['style']}] {x['theme_or_why']}")
                print(f"    买点区间：{x['buy_zone']} | 止损={x['stop_rule']} | 仓位={x['pos_advice']}")
            if pb.get("second_wave_pool"):
                print("\n[四B、30日空间老龙头缩量回调 · 二波/龙回头潜伏池]")
                for x in pb["second_wave_pool"]:
                    print(f"  {x['code']} {x.get('name') or ''} [{x['theme']}] {x['background']}")
                    print(f"    右侧启动点：{x['buy_trigger']} | 止损={x['stop_rule']} | 仓位={x['pos_advice']}")
            print("\n[五、明日早盘 09:30-10:00 首板打板挖掘方向]")
            for d in ((pb.get("first_board_radar") or {}).get("directions") or []):
                print(f"  • {d['theme']}（{d['heat']}）-> {d['hunting_tip']}")
            if pb.get("blacklist"):
                print("\n[六、排雷与负向席位高危回避名单]")
                for b in pb["blacklist"]:
                    print(f"  ⚠ {b['code']} {b.get('name') or ''} ({b['pattern']}): {b['reason']}")
    elif args.command == "styles":
        rec = close_sentiment.analyze(args.date)
        mm = rec.get("market_meta") or {}
        if args.json:
            print(json.dumps({"date": rec["date"], "market_meta": mm, "themes": (rec.get("themes") or [])[:8]}, ensure_ascii=False, indent=2))
        else:
            print(f"【近期大A流行战法探针】截至 {rec['date']}（窗口 {mm.get('window_days')} 交易日）")
            print(f"市场生态：{mm.get('ecosystem')}（电风扇指数={mm.get('fan_index')}/100）\n结论：{mm.get('headline')}\n建议：{mm.get('advice')}")
            for t in mm.get("tactics") or []:
                print(f"  [{t['hot_score']}分 {t['temperature']}] {t['name']}: 10日样本={t['samples_10d']} 次日净均={t['avg_next_ret_pct']}% 胜率={t['win_rate_pct']}% 大面率={t['big_loss_rate_pct']}% | {t['how_to']}")
    elif args.command == "live":
        import time as _time
        from stocklab.services import close_live

        loops = 0
        interval = max(10, args.watch) if args.watch > 0 else 0
        while True:
            loops += 1
            res = close_live.live_pulse(refresh=args.refresh or loops > 1)
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2 if not interval else None), flush=True)
            else:
                st_info = res["stats"]
                print(f"[{res['as_of']}] {res['phase']['label']} | {res['mood']}", flush=True)
                print(f"  实时涨停={st_info['zt']}(昨{st_info['prev_zt']}) 炸板={st_info['zb']} 跌停={st_info['dt']}(昨{st_info['prev_dt']}) 封板率={st_info['seal_rate_pct']}% 最高={st_info['max_board']}板", flush=True)
                if res.get("live_themes"):
                    print("  盘中题材：" + " | ".join(f"{t['name']}({t['count']}家·{t.get('verdict','')})" for t in res["live_themes"][:4]), flush=True)
                for w in (res.get("watch_signals") or [])[:8]:
                    print(f"  {w['signal']} {w['code']} {w.get('name') or ''} [{w['pool']}] 现={w['last']}({w['pct']:+.2f}%) 均线={w['vwap']} | {w['tip']}", flush=True)
                for fl in (res.get("flashes") or [])[:3]:
                    print(f"  [快讯·{fl['tag']} {fl['time']}] {fl['title']}", flush=True)
            if not interval or (args.iterations > 0 and loops >= args.iterations):
                break
            _time.sleep(interval)
    elif args.command == "opening":
        res = close_sentiment.verify_opening(args.date, refresh=args.refresh)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"09:45承接复核：{res['plan_date']} -> {res['session_date']}（{res['mode_label']}）"
                  f" 确认={res['confirmed_count']} 高开跳水诱多={res['trap_count']}")
            for r in res["items"]:
                print(f"  {r['code']} {r.get('name') or ''} [{r['pattern']}] "
                      f"9:25={r.get('auction_verdict')} 开={r.get('open_pct')}% 现={r.get('now_pct')}% "
                      f"均线={r.get('vwap')} -> {r['verdict']} | {r['action']}")
    elif args.command == "align-themes":
        print(json.dumps(close_sentiment.align_archives(use_ai=args.ai), ensure_ascii=False))
    elif args.command == "tags":
        day = args.date or close_sentiment.cutoff()
        rec = close_sentiment.load(day) or close_sentiment.analyze(day, ai=False)
        pool = rec.get("pool") or {}
        split = re.compile(r"[+＋、,，;；/|]")
        counts: dict[str, int] = {}
        for x in pool.values():
            for t in {s.strip()[:20] for s in split.split(x.get("reason") or "") if s.strip()}:
                counts[t] = counts.get(t, 0) + 1
        out = {
            "date": str(day),
            "tags": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "stocks": [{"code": c, **v} for c, v in pool.items()],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.command == "apply-themes":
        clusters = json.loads(args.clusters)
        rec = close_sentiment.apply_agent_themes(args.date, clusters, actor=args.actor)
        print(json.dumps({"date": rec["date"], "theme_meta": rec["theme_meta"], "themes": rec["themes"][:10]},
                         ensure_ascii=False, indent=2))
    elif args.command == "holdings":
        raw_pos = json.loads(args.positions)
        for p in raw_pos:
            p["buy_date"] = date.fromisoformat(str(p["buy_date"])[:10])
        state = args.state
        if state is None:
            latest = close_sentiment.load(close_sentiment.cutoff())
            state = latest["state"] if latest else None
        res = close_plans.diagnose_holdings(raw_pos, sentiment_state=state)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            for p in res["items"]:
                extra = (
                    f" 已落袋={p['realized_pnl']:+.2f}元 底仓总保本={p['remaining_breakeven']} 总净盈亏={p['total_net_pnl_yuan']:+.2f}元"
                    if p.get("realized_pnl")
                    else ""
                )
                print(f"{p['code']} ({p['t1_status']}) 现参考={p['ref_price']} 保本={p['breakeven_price']}{extra} "
                      f"净盈亏={p['net_pnl_pct']:+.2f}% 防守={p['active_stop']}[{p['stop_type']}] -> {p['verdict']} | {p['action']}")
    elif args.command == "replay":
        from stocklab.services.close_plans import _bars_for_holding
        from stocklab.services.close_strategies import registry, simulate, simulate_portfolio

        end = close_sentiment.cutoff()
        entries, errs = registry()
        codes = [args.code, *[c.strip() for c in args.additional.split(",") if c.strip()]]
        series = {}
        for c in codes:
            bars = _bars_for_holding(c, end) if close_market.DAILY.exists() else None
            if not bars:
                from stocklab.services.close_data import history

                bars = history(c, end)
            else:
                df = close_market.stock_rows(end - timedelta(days=550), end)
                from stocklab.services.close_data import symbol

                sub = df[df["thscode"] == symbol(c)].sort_values("d")
                bars = [{"date": str(r.d), "open": float(r.o), "high": float(r.h), "low": float(r.l),
                         "close": float(r.c), "volume": float(r.v), "amount": float(r.amt)} for r in sub.itertuples()]
            series[c] = bars
        opts = dict(capital=args.capital, fee_bp=args.fee_bp, slip_bp=args.slip_bp, tax_bp=args.tax_bp,
                    rush_slip_bp=args.rush_slip, stop_loss_pct=args.stop_loss, trail_pct=args.trail,
                    weak_open_pct=args.weak_open)
        items = []
        for k, entry in entries.items():
            if args.strategy not in ("all", k):
                continue
            item = simulate_portfolio(series, entry, **opts) if len(codes) > 1 else simulate(series[args.code], args.code, entry, **opts)
            items.append({
                "key": k, "name": item["name"], "start": item["start"], "end": item["end"],
                "total_return": item["total_return"], "benchmark": item["benchmark"],
                "max_drawdown": item["max_drawdown"], "win_rate": item["win_rate"],
                "trades_count": len(item["trades"]), "blocked": item["blocked"],
                "recent_trades": item["trades"][-5:],
            })
        payload = {"codes": codes, "settings": opts, "items": items, "errors": errs}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.command == "backfill":
        from stocklab.calendar import get_trading_dates
        from stocklab.services.close_data import cutoff

        end = cutoff()
        sessions = get_trading_dates("cn", end - timedelta(days=args.days * 2 + 20), end)
        days = [d.date() for d in sessions][-min(max(args.days, 1), 120):]
        for day in days:
            try:
                record = close_sentiment.analyze(day, refresh=True, ai=args.ai)
                print(f"{day} {record['state']} themes={len(record['themes'])} nodes={len(record['nodes'])}")
            except Exception as exc:  # noqa: BLE001
                print(f"{day} failed: {type(exc).__name__}")
    else:
        frame = close_sentiment.score(close_market.indicators())
        idx = None
        try:
            idx = close_sentiment.index_frame(frame["date"].iloc[-1])
        except Exception as exc:  # noqa: BLE001
            print(f"index unavailable: {type(exc).__name__}")
        if idx is not None:
            frame = frame.merge(idx, on="date", how="left")
        frame = close_sentiment.classify(frame)
        table = close_sentiment.evaluate(frame, close_market.events(), close_market.baseline())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(close_sentiment.report(frame, table), encoding="utf-8")
        print(f"report={args.out} days={len(frame)} rows={len(table)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
