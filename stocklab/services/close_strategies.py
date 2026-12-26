"""Long/cash strategy registry and next-open daily simulator."""

import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass

from stocklab.client import is_etf_code as _is_etf_code
from stocklab.config import ROOT

FOLDER = ROOT / "custom_strategies"


@dataclass
class Strategy:
    key: str
    name: str
    params: dict
    signal: object
    version: str


def registry():
    strategies, errors = {}, []
    for path in sorted(FOLDER.glob("*.py")):
        if path.name.startswith("_") or path.is_symlink():
            continue
        try:
            if not re.fullmatch("[a-z][a-z0-9_]{0,40}", path.stem):
                raise ValueError("文件名应为小写英文、数字和下划线")
            source = path.read_bytes()
            # Trusted local files only. No API for uploading/executing user strings.
            spec = importlib.util.spec_from_file_location("lab_" + path.stem, path)
            if spec is None or spec.loader is None:
                raise ValueError("无法加载本地策略")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            scope = vars(module)
            params = scope["PARAMS"]
            if (
                not isinstance(params, dict)
                or not callable(scope["signal"])
                or not all(
                    isinstance(k, str) and type(v) is int and 1 <= v <= 250
                    for k, v in params.items()
                )
            ):
                raise ValueError("检查参数和 signal 函数")
            strategies[path.stem] = Strategy(
                path.stem,
                str(scope["NAME"]),
                params,
                scope["signal"],
                hashlib.sha256(source).hexdigest()[:12],
            )
        except Exception as exc:  # noqa: BLE001 - isolate broken local modules
            errors.append(f"{path.name}: {type(exc).__name__}")
    return strategies, errors


def decide(strategy, bars, params):
    decision = strategy.signal([b.copy() for b in bars], params.copy())
    if type(decision) is not int or decision not in (-1, 0, 1):
        raise ValueError("策略只能返回 -1、0、1")
    return decision


def simulate(
    bars,
    code,
    strategy,
    overrides=None,
    capital=100000.0,
    fee_bp=3.0,
    slip_bp=5.0,
    tax_bp=5.0,
    limit_pct=None,
    start=None,
    end=None,
    rush_slip_bp=0.0,
    stop_loss_pct=None,
    trail_pct=None,
    weak_open_pct=None,
):
    params = {**strategy.params, **(overrides or {})}
    if params.keys() != strategy.params.keys() or any(
        type(v) is not int or not 1 <= v <= 250 for v in params.values()
    ):
        raise ValueError("参数名称错误或不在 1–250 范围内")
    if not (
        100 <= capital <= 1e10
        and all(0 <= x <= 200 for x in (fee_bp, slip_bp, tax_bp, rush_slip_bp))
    ):
        raise ValueError("资金或费率不合法")
    if stop_loss_pct is not None and not 0.5 <= stop_loss_pct <= 50:
        raise ValueError("硬止损范围应为 0.5%–50%")
    if trail_pct is not None and not 1.0 <= trail_pct <= 80:
        raise ValueError("移动止盈回撤范围应为 1%–80%")
    if weak_open_pct is not None and not -30 <= weak_open_pct <= 5:
        raise ValueError("次日不及预期开盘阈值范围应为 -30%–5%")
    etf = _is_etf_code(code)
    if limit_pct is None:
        limit_pct = (
            30
            if code.startswith(("4", "8", "92"))
            else (20 if code.startswith(("30", "68", "588", "589")) else 10)
        )
    if not 1 <= limit_pct <= 100:
        raise ValueError("请检查涨跌幅限制")
    lot = 200 if code.startswith("68") else 100
    tick = 0.001 if etf else 0.01
    fee, slip, tax = fee_bp / 10000, slip_bp / 10000, 0 if etf else tax_bp / 10000
    rush = rush_slip_bp / 10000
    cash = peak = capital
    shares = blocked = 0
    trades, curve = [], []
    drawdown = cost = entry_price = pos_peak = 0.0
    held_days = 0
    wins = exits = 0
    first = None
    last_signal = 0

    def sell_position(raw_price, bar, sig_date, reason, *, at_open=False):
        nonlocal cash, shares, wins, exits, blocked
        prev = bars[i - 1]["close"]
        dn_cap = prev * (1 - limit_pct / 100)
        ref = bar["open"] if at_open else bar["high"]
        if bar["volume"] <= 0 or ref - dn_cap <= tick * 0.50001:
            blocked += 1
            return False
        price = max(bar["low"], min(bar["high"], raw_price * (1 - slip)))
        value = shares * price
        charge = max(5, value * fee) + value * tax
        cash += value - charge
        wins += int(value - charge > cost)
        exits += 1
        trades.append(
            {
                "date": bar["date"],
                "side": "卖出",
                "signal_date": sig_date,
                "price": round(price, 4),
                "quantity": shares,
                "fees": round(charge, 2),
                "reason": reason,
            }
        )
        shares = 0
        return True

    for i, b in enumerate(bars):
        if start and b["date"] < start:
            continue
        if end and b["date"] > end:
            break
        if first is None:
            first = b["close"]
        elif b["date"] <= curve[-1]["date"]:
            raise ValueError("交易日期须严格递增")

        exited_today = False
        # T+1 expectation management & stops: only active on sessions strictly after entry.
        if curve and shares:
            held_days += 1
            prev = bars[i - 1]["close"]
            open_chg = (b["open"] / prev - 1) * 100 if prev > 0 else 0.0
            stop_px = entry_price * (1 - stop_loss_pct / 100) if stop_loss_pct else None
            trail_px = (
                pos_peak * (1 - trail_pct / 100)
                if (trail_pct and pos_peak >= entry_price * 1.03)
                else None
            )
            if held_days == 1 and weak_open_pct is not None and open_chg <= weak_open_pct:
                exited_today = sell_position(b["open"], b, bars[i - 1]["date"], "T+1竞价不及预期", at_open=True)
            elif last_signal == -1:
                exited_today = sell_position(b["open"], b, bars[i - 1]["date"], "策略信号", at_open=True)
            elif stop_px is not None and b["low"] <= stop_px:
                exited_today = sell_position(min(b["open"], stop_px), b, b["date"], "T+1硬止损")
            elif trail_px is not None and b["low"] <= trail_px:
                exited_today = sell_position(min(b["open"], trail_px), b, b["date"], "移动止盈保护")
            if shares:
                pos_peak = max(pos_peak, b["high"])

        # Only yesterday's buy instruction may execute today. No same-session round trips.
        if curve and not shares and not exited_today and last_signal == 1:
            prev = bars[i - 1]["close"]
            cap = prev * (1 + limit_pct / 100)
            near_seal = (
                rush > 0
                and b["open"] >= prev * (1 + max(1.0, limit_pct - 1.5) / 100)
                and b["low"] >= b["open"] - tick
                and b["close"] >= cap - tick
            )
            if b["volume"] <= 0 or b["open"] - cap >= -tick * 0.50001 or near_seal:
                blocked += 1
            else:
                eff_slip = slip + (rush if b["open"] >= prev * 1.03 else 0.0)
                price = max(b["low"], min(b["high"], b["open"] * (1 + eff_slip)))
                qty = int(cash / (price * (1 + fee)) / lot) * lot
                while qty and qty * price + max(5, qty * price * fee) > cash:
                    qty -= lot
                if qty:
                    value = qty * price
                    charge = max(5, value * fee)
                    cash -= value + charge
                    shares += qty
                    cost = value + charge
                    entry_price = price
                    pos_peak = b["close"]
                    held_days = 0
                    trades.append(
                        {
                            "date": b["date"],
                            "side": "买入",
                            "signal_date": bars[i - 1]["date"],
                            "price": round(price, 4),
                            "quantity": qty,
                            "fees": round(charge, 2),
                            "reason": "策略入场",
                        }
                    )
                else:
                    blocked += 1
        equity = cash + shares * b["close"]
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1)
        curve.append(
            {
                "date": b["date"],
                "equity": round(equity, 2),
                "benchmark": round(capital * b["close"] / first, 2),
            }
        )
        last_signal = decide(strategy, bars[: i + 1], params)
    if len(curve) < 2:
        raise ValueError("所选区间不足两个交易日")
    return {
        "name": strategy.name,
        "version": strategy.version,
        "params": params,
        "start": curve[0]["date"],
        "end": curve[-1]["date"],
        "curve": curve,
        "trades": trades,
        "latest": last_signal,
        "shares": shares,
        "blocked": blocked,
        "limit_pct": limit_pct,
        "total_return": round(100 * (equity / capital - 1), 2),
        "benchmark": round(100 * (curve[-1]["benchmark"] / capital - 1), 2),
        "max_drawdown": round(100 * drawdown, 2),
        "win_rate": round(wins * 100 / exits, 2) if exits else None,
        "snapshot": hashlib.sha256(
            json.dumps(
                [b for b in bars if b["date"] <= curve[-1]["date"]], sort_keys=True
            ).encode()
        ).hexdigest()[:16],
    }


def simulate_portfolio(series, strategy, *, capital, start=None, end=None, **kwargs):
    """Equal initial sleeves, no cross-subsidies or synthetic fills during suspensions."""
    first = max(rows[0]["date"] for rows in series.values())
    last = min(rows[-1]["date"] for rows in series.values())
    if (start and start < first) or (end and end > last):
        raise ValueError(f"组合共同可用区间为 {first} 至 {last}")
    start, end = start or first, end or last
    parts = {
        code: simulate(
            rows,
            code,
            strategy,
            capital=capital / len(series),
            start=start,
            end=end,
            **kwargs,
        )
        for code, rows in series.items()
    }
    dates = sorted({row["date"] for part in parts.values() for row in part["curve"]})
    lookup = {
        code: {row["date"]: row for row in part["curve"]}
        for code, part in parts.items()
    }
    held = {
        code: {"equity": capital / len(series), "benchmark": capital / len(series)}
        for code in parts
    }
    peak, dd = capital, 0.0
    curve = []
    for d in dates:
        for code, values in lookup.items():
            if d in values:
                held[code] = values[d]
        equity = sum(row["equity"] for row in held.values())
        peak = max(peak, equity)
        dd = min(dd, equity / peak - 1)
        curve.append(
            {
                "date": d,
                "equity": round(equity, 2),
                "benchmark": round(sum(v["benchmark"] for v in held.values()), 2),
            }
        )
    trades = sorted(
        [
            dict(code=code, **trade)
            for code, part in parts.items()
            for trade in part["trades"]
        ],
        key=lambda t: t["date"],
    )
    return {
        "name": strategy.name,
        "version": strategy.version,
        "params": next(iter(parts.values()))["params"],
        "start": dates[0],
        "end": dates[-1],
        "curve": curve,
        "trades": trades,
        "positions": {code: p["shares"] for code, p in parts.items()},
        "blocked": sum(p["blocked"] for p in parts.values()),
        "win_rate": None,
        "total_return": round(100 * (curve[-1]["equity"] / capital - 1), 2),
        "benchmark": round(100 * (curve[-1]["benchmark"] / capital - 1), 2),
        "max_drawdown": round(dd * 100, 2),
        "snapshot": hashlib.sha256(
            json.dumps(
                {k: v["snapshot"] for k, v in parts.items()}, sort_keys=True
            ).encode()
        ).hexdigest()[:16],
        "components": {
            k: {
                field: value
                for field, value in v.items()
                if field not in ("curve", "trades")
            }
            for k, v in parts.items()
        },
    }
