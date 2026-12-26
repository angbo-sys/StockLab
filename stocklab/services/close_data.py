"""Closed-session data and cached HiThink Fuyao gateway for domestic A-shares and ETFs."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from stocklab.calendar import get_effective_trading_date
from stocklab.client import DataFetchError, HiThinkClient, date_to_ms, is_etf_code, normalize_symbol
from stocklab.config import ROOT, get_config

TZ = ZoneInfo("Asia/Shanghai")
CACHE = get_config().cache_dir
LOG = logging.getLogger(__name__)
_NET_FAIL_COUNT = 0
_CIRCUIT_UNTIL = 0.0


def reset_circuit():
    global _NET_FAIL_COUNT, _CIRCUIT_UNTIL
    _NET_FAIL_COUNT = 0
    _CIRCUIT_UNTIL = 0.0


def parallel_map(fn, items, max_workers=4):
    """Bounded concurrent mapper preserving input order; falls back inline for <=1 item."""
    seq = list(items)
    if len(seq) <= 1:
        return [fn(x) for x in seq]
    with ThreadPoolExecutor(min(max_workers, len(seq))) as pool:
        return list(pool.map(fn, seq))


def enabled(config):
    key = getattr(config, "hithink_finance_api_key", None)
    return (
        isinstance(key, str)
        and bool(key.strip())
        and getattr(config, "enable_realtime_quote", True) is False
    )


def cutoff(now=None):
    now = now or datetime.now(TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=TZ)
    now = now.astimezone(TZ)
    end = now.date() - timedelta(days=int(now.hour < 15))
    return min(end, get_effective_trading_date("cn", current_time=now))


def symbol(code):
    return normalize_symbol(code)


def day(ms):
    return datetime.fromtimestamp(int(ms) / 1000, TZ).date().isoformat()


def number(v):
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def candles(rows, end):
    valid = {}
    for row in rows or []:
        d = day(row["date_ms"])
        if d > end.isoformat():
            continue
        o, h, low, c, v = [
            number(row.get(k))
            for k in ("open_price", "high_price", "low_price", "close_price", "volume")
        ]
        if None in (o, h, low, c, v) or not (
            0 < low <= min(o, c) <= max(o, c) <= h and v >= 0
        ):
            raise ValueError("日线价格或成交量异常")
        bar = {
            "date": d,
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "volume": v,
            "amount": number(row.get("turnover")),
        }
        if d in valid and valid[d] != bar:
            raise ValueError("同日行情冲突")
        valid[d] = bar
    return [valid[d] for d in sorted(valid)]


def window(end, days):
    return {
        "interval": "1d",
        "start": date_to_ms((end - timedelta(days=days)).isoformat()),
        "end": date_to_ms(end.isoformat(), end_of_day=True),
    }


def fetch(path, params, ttl=1800, refresh=False):
    global _NET_FAIL_COUNT, _CIRCUIT_UNTIL
    cfg = get_config()
    key = cfg.hithink_finance_api_key
    if not key:
        raise DataFetchError("HiThink not configured")
    name = hashlib.sha256(
        json.dumps([path, params], sort_keys=True).encode()
    ).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / (name + ".json")
    if not refresh and target.exists() and time.time() - target.stat().st_mtime < ttl:
        try:
            return json.loads(target.read_text())
        except (ValueError, OSError):
            pass
    now_t = time.time()
    use_cb = "PYTEST_CURRENT_TEST" not in os.environ
    if use_cb and now_t < _CIRCUIT_UNTIL:
        if target.exists():
            try:
                return json.loads(target.read_text())
            except (ValueError, OSError):
                pass
        raise DataFetchError("HiThink circuit breaker open")
    client = HiThinkClient(key, base_url=cfg.hithink_base_url, timeout=4.0)
    try:
        data = client.request("/api/" + path, params).get("data")
        _NET_FAIL_COUNT = 0
    except DataFetchError as exc:
        msg = str(exc)
        if use_cb and "daily_limited" in msg:
            _CIRCUIT_UNTIL = time.time() + 300.0
            raise
        if msg not in {"HiThink request failed", "HiThink request timed out"}:
            raise
        _NET_FAIL_COUNT += 1
        if use_cb and _NET_FAIL_COUNT >= 3:
            _CIRCUIT_UNTIL = time.time() + 15.0
            raise
        time.sleep(0.35)
        try:
            data = client.request("/api/" + path, params).get("data")
            _NET_FAIL_COUNT = 0
        except DataFetchError:
            _NET_FAIL_COUNT += 1
            if use_cb and _NET_FAIL_COUNT >= 3:
                _CIRCUIT_UNTIL = time.time() + 15.0
            raise
    if not isinstance(data, dict):
        raise DataFetchError("Invalid HiThink data")
    if data and data.get("item") != []:
        write_json(target, data)
    return data


def write_json(target, data):
    """Atomic write; a failed dump never leaves a partial cache or temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=target.parent, suffix=".tmp", delete=False
    ) as tmp:
        name = tmp.name
        try:
            json.dump(data, tmp, ensure_ascii=False)
        except (TypeError, ValueError):
            tmp.close()
            os.unlink(name)
            raise
    os.replace(name, target)


def optional(fn, *args):
    try:
        return fn(*args)
    except (
        ValueError,
        TypeError,
        DataFetchError,
        KeyError,
        OSError,
        OverflowError,
    ) as exc:
        LOG.warning(
            "Optional closing data unavailable: %s %s", fn.__name__, type(exc).__name__
        )
        return None


def load_stock_names() -> dict[str, str]:
    """Load 6-digit ticker -> Chinese name map from bundled baseline + optional live HiThink sync."""
    baseline_file = ROOT / "stocklab" / "data" / "ashare_names.json"
    base: dict[str, str] = {}
    if baseline_file.exists():
        try:
            loaded = json.loads(baseline_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base.update(loaded)
        except (OSError, ValueError):
            pass

    cache_file = CACHE / "stock_names.json"
    if cache_file.exists() and time.time() - cache_file.stat().st_mtime < 7 * 86400:
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                base.update(data)
                return base
        except (OSError, ValueError):
            pass

    if base or "PYTEST_CURRENT_TEST" in os.environ or not get_config().hithink_finance_api_key:
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    base.update(data)
            except (OSError, ValueError):
                pass
        return base

    out: dict[str, str] = dict(base)
    offset = 0
    for _ in range(10):
        page = optional(fetch, "meta/tickers/list", {"asset_type": "a-share", "limit": 1000, "offset": offset}, 86400)
        items = (page or {}).get("item") or []
        for row in items:
            raw_code = str(row.get("ticker") or row.get("thscode") or "")[:6]
            nm = str(row.get("name") or row.get("stock_name") or "").strip()
            if re.fullmatch(r"\d{6}", raw_code) and nm:
                out[raw_code] = nm
        if len(items) < 1000:
            break
        offset += 1000
    if out:
        try:
            write_json(cache_file, out)
        except OSError:
            pass
    return out


def history(code, end, days=540, refresh=False):
    etf = is_etf_code(code)
    params = dict(thscode=symbol(code), **window(end, days))
    path = "fund/market/historical" if etf else "a-share/prices/historical"
    if not etf:
        params["adjust"] = "none"
    data = fetch(path, params, 21600, refresh)
    bars = candles(data.get("item"), end)
    if len(bars) < 2:
        raise ValueError("同花顺可用日线不足两条")
    return bars


def fund_profile(code):
    rows = (
        fetch("fund/profile/detail", {"thscode": symbol(code)}, 86400).get("item") or []
    )
    return next(
        (
            {k: r.get(k) for k in ("fund_name", "manager_name", "main_index_name")}
            for r in rows
            if r["thscode"] == symbol(code)
        ),
        None,
    )


def holdings(code):
    data = fetch("fund/portfolio/holdings", {"thscode": symbol(code)}, 86400)
    return [
        {
            "code": x["ticker"],
            "name": x["stock_name"],
            "weight": x.get("hold_ratio"),
            "period": day(x["end_date_ms"]) if x.get("end_date_ms") else None,
            "published": day(x["publish_date_ms"])
            if x.get("publish_date_ms")
            else None,
        }
        for x in data.get("item", [])
        if x.get("asset_type") == "stock"
    ][:10]


def financials(code, end):
    labels = {
        "calculate_operating_income_yoy_growth_ratio": "营收同比",
        "calculate_parent_holder_net_profit_yoy_growth_ratio": "归母净利润同比",
        "index_weighted_avg_roe": "加权ROE",
        "sale_gross_margin": "毛利率",
        "assets_debt_ratio": "资产负债率",
    }
    quarter = end.year * 4 + (end.month - 1) // 3 - 1
    for q in [quarter, quarter - 1]:
        report = f"{q // 4}-{q % 4 + 1}"
        data = (
            optional(
                fetch,
                "a-share/financials/indicators",
                {"thscode": symbol(code), "report": report},
                43200,
            )
            or {}
        )
        values = {
            labels[v["index_id"]]: round(number(v["value"]), 2)
            for group in data.get("abilities") or []
            for v in group["indicators"]
            if v.get("index_id") in labels and number(v["value"]) is not None
        }
        if values:
            return {"report": report, "metrics_pct": values}


def articles(code, fund=False):
    path = "fund/news/article-list" if fund else "news/stock/timeline-list"
    params = {"thscode": symbol(code)}
    params.update({"limit": 20} if fund else {"offset": "first", "size": 20})
    data = fetch(path, params, 600)
    now = datetime.now(TZ)
    since = now - timedelta(days=max(1, get_config().news_max_age_days))
    result = []
    for x in data.get("item" if fund else "items") or []:
        if not x.get("publish_time_ms") or not x.get("title"):
            continue
        stamp = datetime.fromtimestamp(int(x["publish_time_ms"]) / 1000, TZ)
        if not since <= stamp <= now:
            continue
        url = x.get("url") or x.get("jump_url") or ""
        result.append(
            {
                "subject": code,
                "title": x["title"][:150],
                "source": x.get("source"),
                "date": stamp.isoformat(),
                "url": url if url.startswith(("https://", "http://")) else "",
            }
        )
    return result[:6]


def timeline_news(code: str, limit: int = 20) -> dict:
    """Fetch stock/ETF timeline news for the standalone news terminal page."""
    ths = symbol(code)
    etf = is_etf_code(code)
    path = "fund/news/article-list" if etf else "news/stock/timeline-list"
    params = {"thscode": ths}
    params.update({"limit": limit} if etf else {"offset": "first", "size": limit})
    data = fetch(path, params, 300)
    items = []
    for x in (data.get("item" if etf else "items") or [])[:limit]:
        if not x.get("publish_time_ms") or not x.get("title"):
            continue
        stamp = datetime.fromtimestamp(int(x["publish_time_ms"]) / 1000, TZ)
        url = x.get("url") or x.get("jump_url") or ""
        items.append(
            {
                "title": str(x["title"])[:180],
                "source": str(x.get("source") or "同花顺资讯"),
                "published_date": stamp.isoformat(),
                "url": url if url.startswith(("https://", "http://")) else "",
                "snippet": str(x.get("summary") or x.get("digest") or "")[:240],
            }
        )
    return {"symbol": ths, "provider": "HiThink", "items": items}


def volume_profile(bars):
    rows = bars[-60:]
    points = []
    for b in rows:
        if b["volume"] <= 0:
            continue
        price = (b["amount"] or 0) / b["volume"]
        if not b["low"] <= price <= b["high"]:
            price = (b["low"] + b["high"] + b["close"]) / 3
        points.append((price, b["volume"]))
    if not points:
        return None
    lo, hi = min(p for p, _ in points), max(p for p, _ in points)
    width = (hi - lo) / 12 or 0.001
    counts = [0.0] * 12
    for price, vol in points:
        counts[min(11, int((price - lo) / width))] += vol
    i = counts.index(max(counts))
    return {
        "sessions": len(points),
        "low": round(lo + i * width, 3),
        "high": round(lo + (i + 1) * width, 3),
        "volume_pct": round(100 * counts[i] / sum(counts), 2),
    }


INDEX = {
    "000001.SH": "上证指数",
    "399001.SZ": "深证成指",
    "000300.SH": "沪深300",
    "399006.SZ": "创业板指",
}


def index_rows(names, end):
    params = dict(thscodes=",".join(names), **window(end, 23))
    data = fetch("a-share-index/prices/historical-batch", params, 10800)
    result = []
    for series in data.get("item") or []:
        bars = candles(series.get("item"), end)
        if len(bars) < 2:
            continue
        b = bars[-1]
        prev = bars[-2]["close"]
        code = series["thscode"]
        result.append(
            dict(
                **b,
                code=code,
                name=names[code],
                prev=prev,
                change_pct=round((b["close"] / prev - 1) * 100, 2),
            )
        )
    return sorted(result, key=lambda r: -r["change_pct"])


def market(end):
    def group(tag):
        catalog = fetch("a-share-index/catalog/ths-index-list", {"tag": tag}, 86400)
        names = {x["thscode"]: x["name"] for x in catalog["item"][:10]}
        return index_rows(names, end) if names else []

    with ThreadPoolExecutor(4) as pool:
        breadth = pool.submit(
            optional,
            fetch,
            "a-share/special-data/limit-up-statistics",
            {"date": end.isoformat()},
            10800,
        )
        jobs = {
            "indices": pool.submit(optional, index_rows, INDEX, end),
            "sectors": pool.submit(optional, group, "industry"),
            "concepts": pool.submit(optional, group, "cn_concept"),
        }
        result = {k: f.result() or [] for k, f in jobs.items()}
    last = max((v["date"] for v in result["indices"]), default=end.isoformat())
    counts = breadth.result() or {}
    if counts.get("trade_date") != last:
        counts = {}
    return dict(
        limits={
            k: counts.get(k)
            for k in ("limit_up_stock_count", "open_stock_count", "seal_rate")
        },
        date=last,
        **{k: [v for v in rows if v["date"] == last] for k, rows in result.items()},
    )


def evidence(code, end, refresh=False):
    etf = is_etf_code(code)
    with ThreadPoolExecutor(4) as pool:
        hist = pool.submit(history, code, end, 540, refresh)
        extra = (
            pool.submit(optional, holdings, code)
            if etf
            else pool.submit(optional, financials, code, end)
        )
        direct = pool.submit(optional, articles, code, etf)
        overview = pool.submit(market, end)
        profile = pool.submit(optional, fund_profile, code) if etf else None
        info = extra.result()
        if etf and info:
            info = [
                h for h in info if h["published"] and h["published"] <= end.isoformat()
            ]
        news = direct.result() or []
        if etf and not news and info:
            jobs = [
                pool.submit(optional, articles, x["code"])
                for x in info[:3]
                if re.fullmatch("[0-9]{6}", x["code"])
            ]
            for job in jobs:
                news.extend((job.result() or [])[:2])
        bars = hist.result()
    return {
        "symbol": symbol(code),
        "asof": bars[-1]["date"],
        "source": "同花顺 · 场内基金日线" if etf else "同花顺 · 不复权日线",
        "fund": profile.result() if profile else None,
        "bars": bars,
        "holdings": info if etf else None,
        "financials": None if etf else info,
        "profile": volume_profile(bars),
        "news": list({x["url"] or x["title"]: x for x in news}.values()),
        "market": overview.result(),
    }
