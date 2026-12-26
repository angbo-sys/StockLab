"""Full-market unadjusted daily bars from HiThink Parquet dumps, aggregated with DuckDB.

Limit states are derived from OHLC and the previous close, so ST stocks (5% band),
ex-rights reference prices and IPO sessions are approximations; see docs/close-lab.md.
"""

import logging
import os
import tempfile
import time
from datetime import date, datetime, time as dtime, timedelta, timezone

import duckdb
import pandas as pd
import requests

from stocklab.client import DataFetchError, HiThinkClient
from stocklab.config import get_config
from stocklab.services.close_data import CACHE

STORE = CACHE / "market"
DAILY = STORE / "daily_k.parquet"
FACTORS = STORE / "adjustment_factors.parquet"
INDICATORS = STORE / "indicators.parquet"
DUMPS = {"full": "daily-k", "recent": "daily-k-10d", "factors": "adjustment-factors"}
COLUMNS = "thscode, date_ms, open_price, high_price, low_price, close_price, volume, turnover"
LOG = logging.getLogger(__name__)

# Ordinary A-share stocks only: SH 60/68, SZ 00/30, BJ 4/8/92. Funds and B shares excluded.
STOCKS = r"^((60|68)\d{4}\.SH|(00|30)\d{4}\.SZ|(4|8|92)\d{4,5}\.BJ)$"


def _quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def _connect(threads=2, memory="512MB"):
    con = duckdb.connect()
    con.execute(f"SET threads = {int(threads)}; SET memory_limit = '{memory}'")
    return con


def _day_ms(day):
    return int(datetime.combine(day, dtime(), timezone(timedelta(hours=8))).timestamp() * 1000)


def _download(kind, target):
    key = get_config().hithink_finance_api_key
    if not key:
        raise DataFetchError("HiThink not configured")
    client = HiThinkClient(key, timeout=30.0)
    payload = client._request(f"/api/dump/market-dumps/{DUMPS[kind]}/download-url", {})
    url = (payload.get("data") or {}).get("presigned_url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise DataFetchError("Invalid dump URL")
    # The presigned URL is a short-lived credential: never logged or persisted.
    with requests.get(url, stream=True, timeout=(10, 600)) as resp:
        if resp.status_code != 200:
            raise DataFetchError(f"Dump download HTTP {resp.status_code}")
        with open(target, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)


def status():
    if not DAILY.exists():
        return {"available": False}
    con = _connect(threads=1, memory="128MB")
    rows, first, last = con.execute(
        f"SELECT count(*), min(date_ms), max(date_ms) FROM read_parquet({_quote(DAILY)})"
    ).fetchone()
    day = lambda ms: str(pd.Timestamp(ms + 28800000, unit="ms").date()) if ms else None
    return {
        "available": True,
        "rows": rows,
        "first": day(first),
        "last": day(last),
        "factors": FACTORS.exists(),
        "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(DAILY.stat().st_mtime)),
    }


def sync_factors():
    """Download full-history corporate action events (~52k rows) for ex-rights adjustment."""
    STORE.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(dir=STORE, suffix=".factors")
    os.close(fd)
    try:
        _download("factors", raw)
        con = _connect(threads=2, memory="256MB")
        count = con.execute(f"SELECT count(*) FROM read_parquet({_quote(raw)})").fetchone()[0]
        if count < 1000:
            raise DataFetchError("Adjustment factors dump is unexpectedly small")
        os.replace(raw, FACTORS)
        INDICATORS.unlink(missing_ok=True)
        LOG.info("Adjustment factors synced: rows=%s", count)
        return {"factors_rows": count}
    finally:
        if os.path.exists(raw):
            os.unlink(raw)


def sync(full=False):
    """Download a dump and merge it into the local store with (thscode, date_ms) upsert."""
    STORE.mkdir(parents=True, exist_ok=True)
    full = full or not DAILY.exists()
    fd, raw = tempfile.mkstemp(dir=STORE, suffix=".download")
    os.close(fd)
    merged = raw + ".parquet"
    try:
        _download("full" if full else "recent", raw)
        con = _connect(threads=4, memory="1GB")
        fresh = f"SELECT {COLUMNS}, 0 AS src FROM read_parquet({_quote(raw)})"
        if full:
            body = fresh
        else:
            body = f"{fresh} UNION ALL SELECT {COLUMNS}, 1 AS src FROM read_parquet({_quote(DAILY)})"
        con.execute(
            f"""COPY (
              SELECT {COLUMNS} FROM (
                SELECT *, row_number() OVER (PARTITION BY thscode, date_ms ORDER BY src) AS rn
                FROM ({body})
              ) WHERE rn = 1 ORDER BY date_ms, thscode
            ) TO {_quote(merged)} (FORMAT parquet, COMPRESSION zstd)"""
        )
        count = con.execute(f"SELECT count(*) FROM read_parquet({_quote(merged)})").fetchone()[0]
        if count < 100000:
            raise DataFetchError("Merged dump is unexpectedly small")
        os.replace(merged, DAILY)
        INDICATORS.unlink(missing_ok=True)
        LOG.info("Market dump synced: kind=%s rows=%s", "full" if full else "recent", count)
        if not FACTORS.exists() or time.time() - FACTORS.stat().st_mtime > 43200:
            try:
                sync_factors()
            except Exception as exc:  # noqa: BLE001
                LOG.warning("Adjustment factors sync skipped: %s", type(exc).__name__)
    finally:
        for path in (raw, merged):
            if os.path.exists(path):
                os.unlink(path)
    return status()


def _stock_sql(source, min_date=None, max_date=None, factors=None):
    """Per-stock daily rows with ex-rights reference prices, limit flags, MAs and multi-day returns."""
    bounds = ""
    if min_date is not None:
        bounds += f" AND date_ms >= {_day_ms(min_date)}"
    if max_date is not None:
        bounds += f" AND date_ms <= {_day_ms(max_date) + 86399999}"
    fac = factors if factors is not None else (FACTORS if source == DAILY and FACTORS.exists() else None)
    if fac and os.path.exists(fac):
        adj_cte = f"""adj_ev AS (
          SELECT thscode, CAST(epoch_ms(ex_date_ms + 28800000) AS DATE) AS d,
                 sum(COALESCE(dividend_per_share, 0.0)) AS div_d,
                 sum(COALESCE(per_share_bonus, 0.0)) AS bonus_s,
                 sum(COALESCE(allotment_ratio, 0.0)) AS allot_r,
                 max(COALESCE(allotment_price, 0.0)) AS allot_p
          FROM read_parquet({_quote(fac)})
          GROUP BY thscode, d
        ),"""
        adj_join = "LEFT JOIN adj_ev USING (thscode, d)"
        pc_expr = (
            "CASE WHEN adj_ev.div_d IS NOT NULL AND (1.0 + adj_ev.bonus_s + adj_ev.allot_r) > 0 "
            "AND (raw_pc - adj_ev.div_d + adj_ev.allot_r * adj_ev.allot_p) > 0 "
            "THEN (raw_pc - adj_ev.div_d + adj_ev.allot_r * adj_ev.allot_p) "
            "/ (1.0 + adj_ev.bonus_s + adj_ev.allot_r) ELSE raw_pc END"
        )
    else:
        adj_cte = ""
        adj_join = ""
        pc_expr = "raw_pc"
    return f"""
    WITH {adj_cte}
    base AS (
      SELECT thscode, split_part(thscode, '.', 1) AS code,
             CAST(epoch_ms(date_ms + 28800000) AS DATE) AS d,
             open_price AS o, high_price AS h, low_price AS l, close_price AS c,
             volume AS v, turnover AS amt
      FROM read_parquet({_quote(source)})
      WHERE regexp_matches(thscode, '{STOCKS}') AND volume > 0 AND close_price > 0{bounds}
    ),
    days AS (SELECT d, row_number() OVER (ORDER BY d) AS di FROM (SELECT DISTINCT d FROM base)),
    raw_seq AS (
      SELECT b.*, days.di,
        lag(c) OVER w AS raw_pc, lag(days.di) OVER w AS pdi, row_number() OVER w AS age
      FROM base b JOIN days USING (d)
      WINDOW w AS (PARTITION BY thscode ORDER BY d)
    ),
    ex_seq AS (
      SELECT raw_seq.thscode, raw_seq.code, raw_seq.d, raw_seq.o, raw_seq.h, raw_seq.l, raw_seq.c,
        raw_seq.v, raw_seq.amt, raw_seq.di, raw_seq.raw_pc, raw_seq.pdi, raw_seq.age,
        {pc_expr} AS pc
      FROM raw_seq {adj_join}
    ),
    adj_seq AS (
      SELECT *,
        exp(sum(ln(CASE WHEN pc > 0 AND raw_pc > 0 THEN raw_pc / pc ELSE 1.0 END)) OVER (
          PARTITION BY thscode ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )) AS bfac
      FROM ex_seq
    ),
    seq AS (
      SELECT *, c * bfac AS ac,
        lead(o) OVER w AS o1, lead(h) OVER w AS h1, lead(l) OVER w AS l1, lead(c) OVER w AS c1,
        lead(pc) OVER w AS pc1, lead(bfac) OVER w AS bfac1, lead(di) OVER w AS di1,
        lead(o, 2) OVER w AS o2, lead(h, 2) OVER w AS h2, lead(l, 2) OVER w AS l2, lead(c, 2) OVER w AS c2,
        lead(pc, 2) OVER w AS pc2, lead(bfac, 2) OVER w AS bfac2, lead(di, 2) OVER w AS di2,
        lead(o, 3) OVER w AS o3, lead(bfac, 3) OVER w AS bfac3, lead(di, 3) OVER w AS di3
      FROM adj_seq
      WINDOW w AS (PARTITION BY thscode ORDER BY d)
    ),
    lim AS (
      SELECT *, CASE
        WHEN thscode LIKE '%.BJ' THEN 0.3
        WHEN code LIKE '68%' THEN 0.2
        WHEN code LIKE '30%' AND d >= DATE '2020-08-24' THEN 0.2
        ELSE 0.1 END AS band
      FROM seq WHERE pc IS NOT NULL AND age > 5
    ),
    px AS (
      SELECT *, round(pc * (1 + band) + 1e-9, 2) AS up_px, round(pc * (1 - band) + 1e-9, 2) AS dn_px,
        round(COALESCE(pc1, c) * (1 + band) + 1e-9, 2) AS up_px1,
        round(COALESCE(pc1, c) * (1 - band) + 1e-9, 2) AS dn_px1,
        round(COALESCE(pc2, c1) * (1 - band) + 1e-9, 2) AS dn_px2
      FROM lim
    ),
    f AS (
      SELECT *, (c / pc - 1) * 100 AS ret, (o / pc - 1) * 100 AS open_ret,
        c >= up_px - 0.001 AS zt, h >= up_px - 0.001 AS touched, c <= dn_px + 0.001 AS dt,
        (l >= up_px - 0.001) AS yizi, pdi = di - 1 AS contiguous
      FROM px
    ),
    g AS (
      SELECT *, row_number() OVER (PARTITION BY thscode ORDER BY d)
             - row_number() OVER (PARTITION BY thscode, zt ORDER BY d) AS grp
      FROM f
    ),
    s AS (
      SELECT *, CASE WHEN zt THEN row_number() OVER (PARTITION BY thscode, zt, grp ORDER BY d)
                ELSE 0 END AS board
      FROM g
    ),
    t AS (
      SELECT *,
        CASE WHEN contiguous THEN lag(board) OVER w2 END AS pboard,
        CASE WHEN contiguous THEN lag(touched AND NOT zt) OVER w2 END AS pzb,
        CASE WHEN contiguous THEN lag(dt) OVER w2 END AS pdt,
        avg(ac) OVER (PARTITION BY thscode ORDER BY d ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
        avg(ac) OVER (PARTITION BY thscode ORDER BY d ROWS BETWEEN 9 PRECEDING AND CURRENT ROW) AS ma10,
        avg(ac) OVER (PARTITION BY thscode ORDER BY d ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS ma5,
        avg(v) OVER (PARTITION BY thscode ORDER BY d ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS vol5,
        max(zt::INT) OVER (PARTITION BY thscode ORDER BY d ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS had_zt5,
        sum(zt::INT) OVER (PARTITION BY thscode ORDER BY d ROWS BETWEEN 9 PRECEDING AND CURRENT ROW) AS zt_cnt10,
        (ac / NULLIF(lag(ac, 10) OVER w2, 0) - 1) * 100 AS ret10,
        (ac / NULLIF(lag(ac, 30) OVER w2, 0) - 1) * 100 AS ret30
      FROM s WINDOW w2 AS (PARTITION BY thscode ORDER BY d)
    )
    SELECT *, max(pboard) OVER (PARTITION BY d) AS pmax, max(board) OVER (PARTITION BY d) AS bmax,
      lag(ma20, 5) OVER (PARTITION BY thscode ORDER BY d) AS ma20_5
    FROM t
    """


def stock_rows(start, end=None, source=None):
    """Per-stock rows between two dates (inclusive) for event studies and live joins."""
    con = _connect(threads=2, memory="512MB")
    end_sql = f"AND d <= DATE '{end.isoformat()}'" if end else ""
    min_date = start - timedelta(days=120)
    max_date = (end + timedelta(days=15)) if end else None
    frame = con.execute(
        f"SELECT * FROM ({_stock_sql(source or DAILY, min_date, max_date)}) "
        f"WHERE d >= DATE '{start.isoformat()}' {end_sql} ORDER BY d, thscode"
    ).df()
    frame["d"] = pd.to_datetime(frame["d"]).dt.date
    return frame


def _indicator_sql(source):
    # Big moves are scaled to each board's limit: half the band (5% main, 10% 20cm, 15% BJ).
    return f"""
    WITH rows AS ({_stock_sql(source)}),
    q AS (SELECT d, quantile_cont(amt, 0.95) AS amt95 FROM rows GROUP BY d)
    SELECT d AS date, count(*) AS n,
      avg((ret > 0)::INT) AS up_ratio, median(ret) AS median_ret, avg(ret) AS mean_ret,
      sum((ret >= 50 * band)::INT) AS big_up, sum((ret <= -50 * band)::INT) AS big_down,
      sum(amt) / 1e8 AS amount_yi,
      sum(amt) FILTER (WHERE amt >= amt95) / sum(amt) AS amt_top5,
      sum(zt::INT) AS zt, sum(touched::INT) AS touched, sum((touched AND NOT zt)::INT) AS zb,
      sum(dt::INT) AS dt, sum((yizi AND zt)::INT) AS yizi, max(board) AS max_board,
      bool_or(NOT yizi) FILTER (WHERE board = bmax AND board > 0) AS top_tradable,
      sum((board = 1)::INT) AS b1, sum((board = 2)::INT) AS b2,
      sum((board = 3)::INT) AS b3, sum((board >= 4)::INT) AS b4,
      sum((pboard = 1)::INT) AS p1n, sum((pboard = 1 AND zt)::INT) AS p1h,
      sum((pboard = 2)::INT) AS p2n, sum((pboard = 2 AND zt)::INT) AS p2h,
      sum((pboard = 3)::INT) AS p3n, sum((pboard = 3 AND zt)::INT) AS p3h,
      sum((pboard >= 4)::INT) AS p4n, sum((pboard >= 4 AND zt)::INT) AS p4h,
      sum((pboard > 0)::INT) AS prev_zt_n, sum((pboard > 0 AND dt)::INT) AS prev_zt_dt,
      median(open_ret) FILTER (WHERE pboard > 0) AS fb_open,
      median((c / o - 1) * 100) FILTER (WHERE pboard > 0 AND o < up_px - 0.001) AS fb_intraday,
      median(ret) FILTER (WHERE pboard > 0) AS fb_close,
      quantile_cont(ret, 0.1) FILTER (WHERE pboard > 0) AS fb_p10,
      avg((ret <= -50 * band)::INT) FILTER (WHERE pboard > 0) AS fb_bigloss,
      avg((ret < 0)::INT) FILTER (WHERE pboard > 0) AS fb_loss,
      median(ret) FILTER (WHERE pboard >= 2) AS fb_multi,
      avg(ret) FILTER (WHERE pboard >= 2 AND NOT zt) AS lb_fail,
      median(ret) FILTER (WHERE pboard = pmax AND pboard >= 2) AS core_ret,
      median(ret) FILTER (WHERE pzb) AS fb_zb,
      avg((ret > 0)::INT) FILTER (WHERE pdt) AS dt_repair
    FROM rows JOIN q USING (d) GROUP BY d ORDER BY d
    """


def indicators(source=None):
    """Daily market indicators; cached until the underlying dump changes."""
    source = source or DAILY
    if not os.path.exists(source):
        raise DataFetchError("Full-market dump not synced")
    if (
        source == DAILY
        and INDICATORS.exists()
        and INDICATORS.stat().st_mtime >= DAILY.stat().st_mtime
        and (not FACTORS.exists() or INDICATORS.stat().st_mtime >= FACTORS.stat().st_mtime)
    ):
        return pd.read_parquet(INDICATORS)
    frame = _connect(threads=4, memory="1GB").execute(_indicator_sql(source)).df()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    if source == DAILY:
        frame.to_parquet(INDICATORS)
    return frame


def latest_date():
    try:
        return date.fromisoformat(status().get("last") or "")
    except (ValueError, TypeError, duckdb.Error):
        return None


FAMILY_SQL = """CASE
  WHEN board = 1 AND NOT yizi THEN 'P1'
  WHEN board >= 2 AND board = bmax AND NOT yizi THEN 'P2'
  WHEN pboard >= 2 AND NOT zt AND ret < 0 AND ret > -50 * band THEN 'P3'
  WHEN pboard = pmax AND pboard >= 3 AND NOT zt THEN 'P4'
  WHEN touched AND NOT zt AND ret >= 50 * band THEN 'P5'
  WHEN NOT zt AND ac > ma20 AND ma20 > ma20_5 AND abs(ac / ma10 - 1) <= 0.02 AND v < vol5 THEN 'P6'
END"""


def _exit_sql(fee_bp=3.0, slip_bp=5.0, rush_bp=15.0, ticket_yuan=10000.0):
    """Realistic short-term fills (spec 6.1 upgraded for rush slippage, adverse selection & min 5 RMB fee).

    1. Adverse selection: T+1 one-price limit-ups (o1 >= up_px1) AND near-limit instant seals that
       never open below o1 (o1 >= up_px1 * 0.985 AND l1 >= o1 AND c1 >= up_px1 - 0.001) are marked
       unfillable (`filled = FALSE`), whereas high opens that touch limit-up and break (`c1 < up_px1`)
       DO fill — capturing retail queue adverse selection on broken boards.
    2. Rush slippage: base `slip_bp` + `rush_bp` when T+1 gaps up >= 3% (`o1 >= c * 1.03`), capped at `h1`.
    3. Small-account min 5 RMB commission: per-side fee = `GREATEST(fee_bp, 50000 / ticket_yuan)` bp.
    4. Exits: X1 T+2 open; X2 T+2 close; X3 T+1 expectation management (if T+1 closes < entry * 0.97
       or T+2 opens weak < c1 * 0.982, exit immediately at T+2 open; else hold to T+2 close).
       One-price limit-down on T+2 (`h2 <= dn_px2`) delays exit to T+3 open.
    """
    eff_fee = max(float(fee_bp), 50000.0 / max(float(ticket_yuan), 100.0))
    stamp = "CASE WHEN d >= DATE '2023-08-28' THEN 5.0 ELSE 10.0 END"
    in_slip = f"(CASE WHEN o1 >= COALESCE(pc1, c) * 1.03 THEN {float(slip_bp) + float(rush_bp)} ELSE {float(slip_bp)} END)"
    entry_px = f"LEAST(h1, o1 * (1 + {in_slip} / 10000.0))"
    buy = f"({entry_px} * (1 + {eff_fee} / 10000.0))"
    sell = f"(1 - ({eff_fee + float(slip_bp)} + {stamp}) / 10000.0)"
    locked = "h2 <= dn_px2 + 0.001"
    unfillable = "(o1 >= up_px1 - 0.001) OR (o1 >= up_px1 * 0.985 AND l1 >= o1 - 0.001 AND c1 >= up_px1 - 0.001)"
    f2 = "COALESCE(bfac2 / NULLIF(bfac1, 0), 1.0)"
    f3 = "COALESCE(bfac3 / NULLIF(bfac1, 0), 1.0)"
    x1 = f"CASE WHEN {locked} THEN o3 * {f3} ELSE o2 * {f2} END"
    x2 = f"CASE WHEN {locked} THEN o3 * {f3} ELSE c2 * {f2} END"
    x3 = f"CASE WHEN {locked} THEN o3 * {f3} WHEN c1 < {entry_px} * 0.97 OR o2 * {f2} < c1 * 0.982 THEN o2 * {f2} ELSE c2 * {f2} END"
    return f"""
      di1 = di + 1 AND di2 = di + 2 AND (NOT ({locked}) OR di3 = di + 3) AS tradable,
      NOT ({unfillable}) AS filled,
      ({locked}) AS locked,
      {x1} * {sell} / {buy} - 1 AS x1,
      {x2} * {sell} / {buy} - 1 AS x2,
      {x3} * {sell} / {buy} - 1 AS x3"""


def events(source=None, fee_bp=3.0, slip_bp=5.0, rush_bp=15.0, ticket_yuan=10000.0):
    """Daily-K proxies of spec patterns P1-P6 with realistic rush slippage & adverse selection."""
    source = source or DAILY
    frame = _connect(threads=4, memory="1GB").execute(
        f"""
        SELECT d AS date, thscode, family, {_exit_sql(fee_bp, slip_bp, rush_bp, ticket_yuan)}
        FROM (SELECT *, {FAMILY_SQL} AS family FROM ({_stock_sql(source)}))
        WHERE family IS NOT NULL AND o1 IS NOT NULL
        """
    ).df()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame


def baseline(source=None, fee_bp=3.0, slip_bp=5.0, rush_bp=15.0, ticket_yuan=10000.0):
    """Spec 6.1 market baseline: every tradable stock, equal weight, same realistic fills."""
    source = source or DAILY
    frame = _connect(threads=4, memory="1GB").execute(
        f"""
        SELECT date, count(*) AS events, sum(filled::INT) AS filled,
          avg(x1) FILTER (WHERE filled) AS x1, avg(x2) FILTER (WHERE filled) AS x2,
          avg(x3) FILTER (WHERE filled) AS x3
        FROM (SELECT d AS date, {_exit_sql(fee_bp, slip_bp, rush_bp, ticket_yuan)} FROM ({_stock_sql(source)})
              WHERE o1 IS NOT NULL)
        WHERE tradable GROUP BY date ORDER BY date
        """
    ).df()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame


def adjust_bars(code, bars, factors_source=None):
    """Forward-adjust (qfq) a stock's OHLC bars using local corporate-action events, anchored at last bar."""
    fac = factors_source or FACTORS
    if not bars or len(bars) < 2 or not os.path.exists(fac):
        return bars
    from stocklab.services.close_data import symbol

    try:
        thscode = symbol(code)
    except ValueError:
        return bars
    con = _connect(threads=1, memory="128MB")
    events_df = con.execute(
        f"""
        SELECT CAST(epoch_ms(ex_date_ms + 28800000) AS VARCHAR) AS d,
               sum(COALESCE(dividend_per_share, 0.0)) AS div_d,
               sum(COALESCE(per_share_bonus, 0.0)) AS bonus_s,
               sum(COALESCE(allotment_ratio, 0.0)) AS allot_r,
               max(COALESCE(allotment_price, 0.0)) AS allot_p
        FROM read_parquet({_quote(fac)})
        WHERE thscode = {_quote(thscode)}
        GROUP BY d ORDER BY d
        """
    ).df()
    if events_df.empty:
        return bars
    ev_list = list(events_df.itertuples(index=False))
    bfac = [1.0] * len(bars)
    ev_idx = 0
    cur = 1.0
    for i in range(1, len(bars)):
        prev_d, cur_d = bars[i - 1]["date"], bars[i]["date"]
        raw_pc = bars[i - 1]["close"]
        while ev_idx < len(ev_list) and ev_list[ev_idx].d <= prev_d:
            ev_idx += 1
        while ev_idx < len(ev_list) and prev_d < ev_list[ev_idx].d <= cur_d:
            ev = ev_list[ev_idx]
            denom = raw_pc - ev.div_d + ev.allot_r * ev.allot_p
            mult = 1.0 + ev.bonus_s + ev.allot_r
            if raw_pc > 0 and denom > 0 and mult > 0:
                cur *= (raw_pc * mult) / denom
            ev_idx += 1
        bfac[i] = cur
    last_f = bfac[-1] or 1.0
    if abs(last_f - 1.0) < 1e-9:
        return bars
    out = []
    for b, f in zip(bars, bfac):
        q = f / last_f
        out.append({
            **b,
            "open": round(b["open"] * q, 4),
            "high": round(b["high"] * q, 4),
            "low": round(b["low"] * q, 4),
            "close": round(b["close"] * q, 4),
        })
    return out
