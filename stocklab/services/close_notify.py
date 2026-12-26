"""Deduplicated active risk/signal alert dispatcher (macOS banner + multi-channel webhook + local feed)
and personal account streak/drawdown brake journal.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import sys
from datetime import date, datetime, timedelta

from stocklab.services.close_data import CACHE, TZ, write_json

LOG = logging.getLogger(__name__)
ALERTS_FILE = CACHE / "alerts_feed.json"
JOURNAL_FILE = CACHE / "account_journal.json"


def load_alerts(limit=20):
    if not ALERTS_FILE.exists():
        return []
    try:
        items = json.loads(ALERTS_FILE.read_text())
        return items[:limit] if isinstance(items, list) else []
    except (OSError, ValueError):
        return []


def emit_alert(category, title, body, level="warn", desktop=True, push_channels=True):
    """Persist deduplicated alert and push to macOS Notification Center & configured DSA channels."""
    import os

    if "PYTEST_CURRENT_TEST" in os.environ and ALERTS_FILE == CACHE / "alerts_feed.json":
        return {"sent": False, "reason": "pytest_guard"}
    now = datetime.now(TZ)
    day_key = now.strftime("%Y-%m-%d")
    dedup_id = hashlib.sha1(f"{day_key}|{category}|{title}|{body[:80]}".encode()).hexdigest()[:16]
    existing = load_alerts(limit=80)
    if any(a.get("id") == dedup_id for a in existing):
        return {"sent": False, "reason": "duplicate", "id": dedup_id}

    entry = {
        "id": dedup_id,
        "time": now.isoformat(timespec="seconds"),
        "category": category,
        "level": level,  # info | warn | critical
        "title": str(title)[:90],
        "body": str(body)[:280],
    }
    updated = [entry, *existing][:60]
    try:
        write_json(ALERTS_FILE, updated)
    except OSError:
        pass

    desktop_ok = False
    if desktop and sys.platform == "darwin":
        safe_t = entry["title"].replace('"', "'").replace("\\", "")
        safe_b = entry["body"].replace('"', "'").replace("\\", "").replace("\n", " ")[:140]
        script = f'display notification "{safe_b}" with title "StockLab 短线预警" subtitle "{safe_t}"'
        try:
            subprocess.run(["osascript", "-e", script], timeout=2.5, check=False, capture_output=True)
            desktop_ok = True
        except Exception as exc:  # noqa: BLE001
            LOG.debug("macOS desktop notification skipped: %s", type(exc).__name__)

    channel_ok = False
    if push_channels:
        try:
            from stocklab.llm import send_webhook_markdown

            md = f"### 🚨 StockLab 短线策略预警 · {entry['title']}\n- 时间：{entry['time']}\n- 级别：{level}\n- 详情：{entry['body']}"
            channel_ok = bool(send_webhook_markdown(md, title=entry["title"]))
        except Exception as exc:  # noqa: BLE001
            LOG.debug("External channel push skipped: %s", type(exc).__name__)

    return {"sent": True, "id": dedup_id, "desktop": desktop_ok, "channels": channel_ok, "alert": entry}


# ---------------------------------------------------------------- Account Consecutive-Loss & Drawdown Auto-Brake


def load_journal():
    if not JOURNAL_FILE.exists():
        return {"trades": []}
    try:
        data = json.loads(JOURNAL_FILE.read_text())
        return data if isinstance(data, dict) and isinstance(data.get("trades"), list) else {"trades": []}
    except (OSError, ValueError):
        return {"trades": []}


def _lookup_trade_context(code: str, d_str: str):
    """Cross-reference a real trade's date & code against local StockLab archives to tag regime, temperature & system-plan purity."""
    c6 = str(code or "")[:6]
    arch_dir = CACHE / "sentiment"
    state = "未归档日"
    thermo = None
    in_plan = None
    try:
        t_day = date.fromisoformat(d_str[:10])
    except ValueError:
        return {"state": state, "thermo": thermo, "in_plan": in_plan}

    day_file = arch_dir / f"{t_day.isoformat()}.json"
    if day_file.exists():
        try:
            rec = json.loads(day_file.read_text())
            state = rec.get("state") or state
            sc = rec.get("scores") or {}
            hv = float((sc.get("heat") or {}).get("value") or 50)
            fv = float((sc.get("feedback") or {}).get("value") or 50)
            lv = float((sc.get("loss") or {}).get("value") or 50)
            thermo = int(round(0.35 * hv + 0.40 * fv + 0.25 * (100.0 - lv)))
        except (OSError, ValueError):
            pass

    # Check if c6 was in the preceding archived session's StockLab playbook / allowed candidates
    prior_files = sorted(p for p in arch_dir.glob("????-??-??.json") if p.stem < t_day.isoformat())
    if prior_files:
        try:
            prev_rec = json.loads(prior_files[-1].read_text())
            plan_codes = set()
            pb = prev_rec.get("playbook") or {}
            for pk in ("daban_pool", "rebound_wrap_pool", "second_wave_pool", "low_suck_pool", "elastic_20cm_pool"):
                for item in pb.get(pk) or []:
                    adv = str(item.get("pos_advice") or "")
                    if item.get("code") and float(item.get("rec_pos_pct", 1.0) or 0.0) > 0 and not re.search(r"(?<!\d)0%", adv):
                        plan_codes.add(item["code"])
            for cand in prev_rec.get("candidates") or []:
                if cand.get("allowed") and not cand.get("veto"):
                    plan_codes.add(cand["code"])
            in_plan = c6 in plan_codes
        except (OSError, ValueError):
            in_plan = None
    return {"state": state, "thermo": thermo, "in_plan": in_plan}


def record_journal_trade(code, name="", pnl_pct=0.0, pnl_yuan=0.0, trade_date=None, note="", in_plan=None):
    """Append a closed real trade to account journal, auto-enriching StockLab regime & plan purity, and return updated brake + demon profile."""
    from stocklab.services.close_plans import _stock_name

    j = load_journal()
    d_str = str(trade_date or datetime.now(TZ).date())[:10]
    c6 = str(code)[:6]
    ctx = _lookup_trade_context(c6, d_str)
    resolved_plan = bool(in_plan) if in_plan is not None else ctx["in_plan"]
    j["trades"].append({
        "date": d_str,
        "code": c6,
        "name": str(name or _stock_name(c6) or "")[:16],
        "pnl_pct": round(float(pnl_pct), 2),
        "pnl_yuan": round(float(pnl_yuan), 2),
        "state": ctx["state"],
        "thermo": ctx["thermo"],
        "in_plan": resolved_plan,
        "note": str(note)[:60],
        "logged_at": datetime.now(TZ).isoformat(timespec="seconds"),
    })
    j["trades"] = j["trades"][-120:]
    write_json(JOURNAL_FILE, j)
    return evaluate_account_brake(j["trades"])


def import_broker_records(raw_text: str):
    """100% local offline parser for broker delivery orders (CSV/TSV buy->sell pairing) OR quick summary lines ('2026-12-24 002439 +6.5% 650')."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("粘贴内容为空")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # Pass 1: detect raw buy/sell execution legs (date, code, side 买/卖, price, shares)
    exec_legs = []
    direct_trades = []
    date_re = re.compile(r"(20\d{2}[-/.]?\d{2}[-/.]?\d{2})")
    code_re = re.compile(r"(?<!\d)([036489]\d{5})(?!\d)")

    for ln in lines:
        if any(h in ln for h in ("证券代码", "成交均价", "发生日期", "买卖标志")):
            continue
        cm = code_re.search(ln)
        if not cm:
            continue
        c6 = cm.group(1)
        dm = date_re.search(ln)
        if dm:
            raw_d = dm.group(1).replace("/", "-").replace(".", "-")
            d_str = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}" if len(raw_d) == 8 else raw_d[:10]
        else:
            d_str = str(datetime.now(TZ).date())

        is_buy = bool(re.search(r"(证券买入|买入|买|BUY)", ln, re.IGNORECASE)) and not bool(re.search(r"(卖出|卖|SELL)", ln, re.IGNORECASE))
        is_sell = bool(re.search(r"(证券卖出|卖出|卖|SELL)", ln, re.IGNORECASE)) and not is_buy

        # Remove date and 6-digit code before extracting numeric tokens
        scrubbed = ln
        if dm:
            scrubbed = scrubbed.replace(dm.group(1), " ", 1)
        scrubbed = scrubbed.replace(c6, " ", 1)
        nums = [float(x.replace("%", "")) for x in re.findall(r"[+-]?\d+(?:\.\d+)?%?", scrubbed)]

        if (is_buy or is_sell) and len(nums) >= 2:
            # Heuristic: shares is >=100 integer multiple, price is >0 and usually <2000
            qty_cands = [n for n in nums if n >= 100 and abs(n - round(n)) < 1e-6 and int(round(n)) % 100 == 0]
            px_cands = [n for n in nums if 0.2 <= n < 3000 and n not in qty_cands[:1]]
            if qty_cands and px_cands:
                exec_legs.append({
                    "date": d_str,
                    "code": c6,
                    "side": "B" if is_buy else "S",
                    "price": float(px_cands[0]),
                    "qty": int(round(qty_cands[0])),
                })
                continue

        if nums:
            pct_v = nums[0]
            yuan_v = nums[1] if len(nums) >= 2 else 0.0
            direct_trades.append({"date": d_str, "code": c6, "pnl_pct": pct_v, "pnl_yuan": yuan_v})

    # Pair FIFO buy->sell execution legs per ticker with realistic A-share commission (min 5 RMB) + 5bp stamp tax
    paired = []
    open_books: dict[str, dict] = {}
    for leg in sorted(exec_legs, key=lambda x: (x["date"], 0 if x["side"] == "B" else 1)):
        c6 = leg["code"]
        if leg["side"] == "B":
            bk = open_books.setdefault(c6, {"date": leg["date"], "qty": 0, "cost": 0.0})
            amt = leg["price"] * leg["qty"]
            fee = max(5.0, amt * 0.0003)
            if bk["qty"] == 0:
                bk["date"] = leg["date"]
            bk["qty"] += leg["qty"]
            bk["cost"] += amt + fee
        else:
            bk = open_books.get(c6)
            if bk and bk["qty"] > 0:
                sell_q = min(bk["qty"], leg["qty"])
                leg_cost = bk["cost"] * (sell_q / bk["qty"])
                gross = leg["price"] * sell_q
                etf = c6.startswith(("51", "56", "58", "15"))
                sell_fee = max(5.0, gross * 0.0003) + (0.0 if etf else gross * 0.0005)
                net_yuan = round(gross - sell_fee - leg_cost, 2)
                net_pct = round(net_yuan / max(1.0, leg_cost) * 100.0, 2)
                paired.append({"date": bk["date"], "code": c6, "pnl_pct": net_pct, "pnl_yuan": net_yuan, "note": f"交割单配对({sell_q}股→{leg['date']}平)"})
                bk["qty"] -= sell_q
                bk["cost"] -= leg_cost

    all_new = paired + direct_trades
    if not all_new:
        raise ValueError("未识别出有效记录：支持粘贴券商交割单(含日期/代码/买卖/均价/股数)或简明格式(如 2026-12-24 002439 -3.5 -350)")

    for tr in all_new[:80]:
        record_journal_trade(
            code=tr["code"],
            pnl_pct=tr["pnl_pct"],
            pnl_yuan=tr.get("pnl_yuan", 0.0),
            trade_date=tr["date"],
            note=tr.get("note", "批量导入"),
        )
    res = evaluate_account_brake()
    res["imported_count"] = min(80, len(all_new))
    return res


def analyze_trader_demons(trades):
    """Profile the trader's 3 fatal short-term demons: Off-Plan Impulse, Cold-Cycle Overtrading, and Asymmetric Loss-Holding."""
    if not trades:
        return None
    n = len(trades)
    wins = [t for t in trades if float(t.get("pnl_pct") or 0) > 0]
    losses = [t for t in trades if float(t.get("pnl_pct") or 0) < 0]
    avg_win = round(sum(float(t["pnl_pct"]) for t in wins) / len(wins), 2) if wins else 0.0
    avg_loss = round(sum(float(t["pnl_pct"]) for t in losses) / len(losses), 2) if losses else 0.0

    plan_tr = [t for t in trades if t.get("in_plan") is True]
    wild_tr = [t for t in trades if t.get("in_plan") is False]
    cold_tr = [
        t for t in trades
        if t.get("state") in ("冰点候选", "退潮", "混沌/试错") or (t.get("thermo") is not None and int(t["thermo"]) <= 35)
    ]
    warm_tr = [
        t for t in trades
        if t.get("state") in ("修复", "启动/确认", "主升/扩散") or (t.get("thermo") is not None and int(t["thermo"]) > 35)
    ]

    def _grp(arr):
        if not arr:
            return {"count": 0, "win_rate_pct": None, "avg_pct": None, "sum_yuan": 0.0}
        w_r = round(sum(1 for x in arr if float(x.get("pnl_pct") or 0) > 0) / len(arr) * 100.0, 1)
        a_p = round(sum(float(x.get("pnl_pct") or 0) for x in arr) / len(arr), 2)
        s_y = round(sum(float(x.get("pnl_yuan") or 0) for x in arr), 2)
        return {"count": len(arr), "win_rate_pct": w_r, "avg_pct": a_p, "sum_yuan": s_y}

    demons = []
    g_plan, g_wild = _grp(plan_tr), _grp(wild_tr)
    if g_wild["count"] >= 1 and (g_wild["avg_pct"] or 0) < 0:
        demons.append(f"⚡ 心魔一【盘中手痒野单】：模式外临时起意交易 {g_wild['count']} 笔，单笔均亏 {g_wild['avg_pct']:+.2f}%（合计 {g_wild['sum_yuan']:+.0f}元）—— 严禁买昨晚作战单以外的脉冲杂毛！")
    g_cold, g_warm = _grp(cold_tr), _grp(warm_tr)
    if g_cold["count"] >= 2 and (g_cold["avg_pct"] or 0) < -0.5:
        demons.append(f"❄ 心魔二【低温逆势管不住手】：在冰点/退潮/低温混沌期强行出手 {g_cold['count']} 笔，胜率仅 {g_cold['win_rate_pct']}%（均亏 {g_cold['avg_pct']:+.2f}%）—— 牢记养家『空仓是美德』！")
    if wins and losses and abs(avg_loss) > avg_win * 1.15:
        demons.append(f"⚖ 心魔三【赚小钱跑、亏大钱扛】：平均止盈仅 +{avg_win:.2f}% 却平均割肉 {avg_loss:.2f}%（盈亏比倒挂）—— 盈利真龙触发🔒信号要敢锁仓，触及 L2 低开止损线必须一刀砍！")
    if not demons:
        demons.append("★ 纪律健康：暂未检出明显模式外手痒或盈亏比倒挂心魔，继续保持模式内复利节奏。")

    return {
        "total_trades": n,
        "overall_win_rate_pct": round(len(wins) / n * 100.0, 1),
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "in_plan_stats": g_plan,
        "off_plan_stats": g_wild,
        "cold_regime_stats": g_cold,
        "warm_regime_stats": g_warm,
        "demon_alerts": demons,
    }


def clear_journal():
    write_json(JOURNAL_FILE, {"trades": []})
    return evaluate_account_brake([])


def evaluate_account_brake(trades=None, open_holdings_diag=None):
    """Compute consecutive loss streak & recent 5-trade drawdown to auto-throttle position caps."""
    if trades is None:
        trades = load_journal().get("trades") or []
    recent = list(trades)[-15:]

    # Count trailing consecutive losing trades
    consec_losses = 0
    for t in reversed(recent):
        if float(t.get("pnl_pct") or 0.0) < -0.15 or float(t.get("pnl_yuan") or 0.0) < -20.0:
            consec_losses += 1
        elif float(t.get("pnl_pct") or 0.0) > 0.20 or float(t.get("pnl_yuan") or 0.0) > 20.0:
            break

    #Also factor in severe active open holding losses (<= -4.5%)
    severe_open_loss = 0
    for h in open_holdings_diag or []:
        if float(h.get("net_pnl_pct") or 0.0) <= -4.5:
            severe_open_loss += 1

    eq = 1.0
    peak = 1.0
    for t in recent[-6:]:
        r = max(-0.30, min(0.40, float(t.get("pnl_pct") or 0.0) / 100.0))
        eq *= 1.0 + r
        peak = max(peak, eq)
    dd_pct = round((eq / peak - 1.0) * 100.0, 2)

    eff_losses = consec_losses + severe_open_loss
    if eff_losses >= 3 or dd_pct <= -12.0:
        scale = 0.0
        mode = "halt"
        headline = f"🛑 账户强制停手冷静期（近期连亏 {eff_losses} 笔 / 阶段回撤 {dd_pct:+.1f}%）"
        advice = "短线节奏与盘面严重错位：今日系统强制将所有新开仓上限降至 0%（空仓休息 1 日），彻底切断情绪化报复性交易。"
    elif eff_losses == 2 or dd_pct <= -6.0:
        scale = 0.5
        mode = "half"
        headline = f"⚠ 账户连亏/回撤半仓刹车已启动（连亏 {eff_losses} 笔 / 近6笔回撤 {dd_pct:+.1f}%）"
        advice = "自动将所有战法建议仓位砍半（×50%），只准围绕唯一最高分真主线做 1 笔确定性试错，盈利 1 笔后自动解除刹车。"
    else:
        scale = 1.0
        mode = "normal"
        headline = "✓ 账户状态健康（无连亏/深回撤惩罚，按周期标准上限执行）"
        advice = "保持去弱留强纪律，若后续连续止损 2 笔将自动触发半仓保护。"

    return {
        "mode": mode,
        "pos_scale": scale,
        "consecutive_losses": consec_losses,
        "severe_open_losses": severe_open_loss,
        "recent_drawdown_pct": dd_pct,
        "recorded_trades": len(trades),
        "recent_trades": list(reversed(recent[-12:])),
        "demon_diagnosis": analyze_trader_demons(trades),
        "headline": headline,
        "advice": advice,
    }
